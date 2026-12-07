//! Clean-room user-mode trap emulation for AMD Zen 2 / x86-64 ISA extensions absent on some
//! host PC processors.
//!
//! Implemented directly from the public hardware specifications:
//! - *AMD64 Architecture Programmer's Manual, Vol. 3: General-Purpose and System Instructions*
//!   (`CLZERO`, `MONITORX`, `MWAITX`, `RDPRU`, `CLWB`, `RDPID`, legacy/REX prefix rules)
//! - *AMD64 Architecture Programmer's Manual, Vol. 4: 128-Bit and 256-Bit Media Instructions*
//!   (SSE4a `EXTRQ` and `INSERTQ` immediate and register encodings)
//!
//! Licensed under GPL-3.0-or-later.

use std::cell::Cell;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering::Relaxed};
use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS,
    PAGE_READWRITE, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Performance::{
    QueryPerformanceCounter, QueryPerformanceFrequency,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessorNumber, GetCurrentThreadId,
};

/// Maximum bulk range (2 GiB) fused by a single `CLZERO` loop trap.
const MAX_FUSED_ZERO_BYTES: usize = 2usize << 30;
/// Number of cache hits before a thread's `VirtualQuery` writable-span cache flushes.
const REGION_CACHE_TTL: u32 = 4096;

/// Decoded guest instruction and its byte length from `RIP` (or fused loop span).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodedInsn {
    pub op: Zen2Op,
    pub byte_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Zen2Op {
    /// `66 [REX] 0F AE /6` (memory operand): cache-line writeback hint.
    Clwb,
    /// `0F 01 FC`: zero 64-byte aligned cache line containing `RAX` (or `EAX` with `0x67`).
    Clzero { addr32: bool },
    /// Fused 12-byte idiom: `clzero; add rax, 0x40; cmp rax, <end_gpr>; jb -12`.
    ClzeroInlineLoop { end_gpr: u8 },
    /// Candidate 15-byte pointer-stepped idiom faulting at `clzero` (`RIP`..`RIP+8` matched;
    /// caller validates the 7-byte prologue at `RIP-7`..`RIP`).
    ClzeroSteppedLoop { cursor_gpr: u8, limit_gpr: u8 },
    /// `0F 01 FA`: arm address monitor hint (`RAX`).
    Monitorx,
    /// `0F 01 FB`: timed monitor wait hint.
    Mwaitx,
    /// `0F 01 FD`: read processor register (`ECX` 0 = MPERF, 1 = APERF) into `EDX:EAX`.
    Rdpru,
    /// `F3 [REX] 0F C7 /7` (register operand): read logical processor ID.
    Rdpid { dst_gpr: u8 },
    /// `66 [REX] 0F 78 /0 ib ib`: SSE4a immediate bitfield extract on `xmm[dst][63:0]`.
    Sse4aExtrqImm { dst_xmm: u8, bit_len: u8, bit_lsb: u8 },
    /// `66 [REX] 0F 79 /r`: SSE4a register bitfield extract using `xmm[mask][13:0]`.
    Sse4aExtrqReg { dst_xmm: u8, mask_xmm: u8 },
    /// `F2 [REX] 0F 78 /r ib ib`: SSE4a immediate bitfield insert into `xmm[dst][63:0]`.
    Sse4aInsertqImm {
        dst_xmm: u8,
        src_xmm: u8,
        bit_len: u8,
        bit_lsb: u8,
    },
    /// `F2 [REX] 0F 79 /r`: SSE4a register bitfield insert using `xmm[src][77:64]`.
    Sse4aInsertqReg { dst_xmm: u8, src_xmm: u8 },
    /// `0F 0B`: architectural `#UD` trap (must never be stepped over).
    Ud2,
}

impl Zen2Op {
    fn tag_bit(self) -> u16 {
        let shift = match self {
            Self::Clwb => 0,
            Self::Clzero { .. } => 1,
            Self::ClzeroInlineLoop { .. } => 2,
            Self::ClzeroSteppedLoop { .. } => 3,
            Self::Monitorx => 4,
            Self::Mwaitx => 5,
            Self::Rdpru => 6,
            Self::Rdpid { .. } => 7,
            Self::Sse4aExtrqImm { .. } | Self::Sse4aExtrqReg { .. } => 8,
            Self::Sse4aInsertqImm { .. } | Self::Sse4aInsertqReg { .. } => 9,
            Self::Ud2 => 10,
        };
        1u16 << shift
    }
}

#[derive(Clone, Copy)]
struct MonitorWaitState {
    armed_addr: usize,
    armed_target: u64,
    start_us: u64,
    last_us: u64,
    wait_addr: usize,
    wait_target: u64,
    trips: u32,
}

impl MonitorWaitState {
    const EMPTY: Self = Self {
        armed_addr: 0,
        armed_target: 0,
        start_us: 0,
        last_us: 0,
        wait_addr: 0,
        wait_target: 0,
        trips: 0,
    };
}

thread_local! {
    /// Per-thread 4-slot ring of recently queried committed writable `[base, end)` spans.
    static WRITABLE_RING: Cell<([(usize, usize); 4], u32)> = const { Cell::new(([(0, 0); 4], 0)) };
    /// Per-thread 8-slot ring of 4 KiB pages already confirmed readable for instruction fetch.
    static CODE_PAGES: Cell<[usize; 8]> = const { Cell::new([0; 8]) };
    /// Per-thread `MONITORX` / `MWAITX` dwell tracker.
    static MWAIT_STATE: Cell<MonitorWaitState> = const { Cell::new(MonitorWaitState::EMPTY) };
}

static LOGGED_OPS: AtomicU16 = AtomicU16::new(0);
static TOTAL_TRAPS: AtomicU64 = AtomicU64::new(0);
static VQUERY_CALLS: AtomicU64 = AtomicU64::new(0);
static BYTES_ZEROED: AtomicU64 = AtomicU64::new(0);
static OP_COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static WAIT_BUCKETS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static WAIT_SAMPLES: AtomicU64 = AtomicU64::new(0);
static LAST_SUMMARY_MS: AtomicU64 = AtomicU64::new(0);

const IDX_CLZERO_SINGLE: usize = 0;
const IDX_CLZERO_INLINE: usize = 1;
const IDX_CLZERO_STEPPED: usize = 2;
const IDX_MONITORX: usize = 3;
const IDX_MWAITX: usize = 4;
const IDX_OTHER: usize = 5;
const IDX_STEPPED_LINES: usize = 6;

static CACHE_REGIONS: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("VICTORY_CLZERO_ASK").is_none_or(|v| v != "1"));

static FUSE_STEPPED_LOOP: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("VICTORY_CLZERO_LOOP15").is_none_or(|v| v != "0"));

static QPC_FREQ: LazyLock<u64> = LazyLock::new(|| {
    let mut hz = 0i64;
    // SAFETY: `hz` is a valid stack out-pointer for `QueryPerformanceFrequency`.
    unsafe { QueryPerformanceFrequency(&mut hz) };
    (hz.max(1)) as u64
});

#[inline]
fn cache_regions_enabled() -> bool {
    *CACHE_REGIONS
}

#[inline]
fn fuse_stepped_loop_enabled() -> bool {
    *FUSE_STEPPED_LOOP
}

fn qpc_micros() -> u64 {
    let freq = *QPC_FREQ;
    let mut ticks = 0i64;
    // SAFETY: `ticks` is a valid stack out-pointer for `QueryPerformanceCounter`.
    unsafe { QueryPerformanceCounter(&mut ticks) };
    ((ticks.max(0) as u128) * 1_000_000 / (freq as u128)) as u64
}

/// Aligns detailed `MWAITX` logging with `victory_gpu::fence::pace` (first 4 s of each 120 s UTC window).
fn in_diagnostic_window() -> bool {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .is_ok_and(|d| d.as_secs() % 120 < 4)
}

/// Normalizes SSE4a 6-bit length field (`0` encodes 64 bits per AMD64 APM Vol. 4).
#[inline]
fn sse4a_width(raw_len: u8) -> u32 {
    match raw_len & 0x3F {
        0 => 64,
        n => u32::from(n),
    }
}

/// Evaluates AMD64 SSE4a `EXTRQ` on the lower 64-bit lane.
#[inline]
pub(crate) fn eval_extrq(low_qword: u64, raw_len: u8, raw_lsb: u8) -> u64 {
    let width = sse4a_width(raw_len);
    let lsb = u32::from(raw_lsb & 0x3F);
    let shifted = low_qword.checked_shr(lsb).unwrap_or(0);
    if width >= 64 {
        shifted
    } else {
        shifted & ((1u64 << width) - 1)
    }
}

/// Evaluates AMD64 SSE4a `INSERTQ` into `dst_low` from `src_low`.
#[inline]
pub(crate) fn eval_insertq(dst_low: u64, src_low: u64, raw_len: u8, raw_lsb: u8) -> u64 {
    let width = sse4a_width(raw_len);
    let lsb = u32::from(raw_lsb & 0x3F);
    let field_mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let placed_mask = field_mask.checked_shl(lsb).unwrap_or(0);
    let placed_bits = (src_low & field_mask).checked_shl(lsb).unwrap_or(0) & placed_mask;
    (dst_low & !placed_mask) | placed_bits
}

/// Computes the byte length of a ModRM memory addressing tail (`ModRM` + optional `SIB` + displacement).
fn modrm_memory_tail_len(tail: &[u8]) -> Option<usize> {
    let modrm = *tail.first()?;
    let mode = modrm >> 6;
    let rm = modrm & 7;
    if mode == 0b11 {
        return Some(1);
    }
    let mut bytes = 1usize;
    let base_reg = if rm == 0b100 {
        let sib = *tail.get(1)?;
        bytes += 1;
        sib & 7
    } else {
        rm
    };
    bytes += match mode {
        0b00 if base_reg == 0b101 => 4,
        0b00 => 0,
        0b01 => 1,
        _ => 4,
    };
    (tail.len() >= bytes).then_some(bytes)
}

/// Checks whether the 7 bytes immediately preceding `CLZERO` encode
/// `mov rax, <cursor_gpr>; add <cursor_gpr>, 0x40`.
pub(crate) fn has_stepped_loop_prologue(prologue: &[u8], cursor_gpr: u8) -> bool {
    if prologue.len() != 7 || cursor_gpr == 0 || cursor_gpr == 4 || cursor_gpr >= 16 {
        return false;
    }
    let ext_bit = (cursor_gpr >> 3) & 1;
    let reg_low = cursor_gpr & 7;
    let mov_rex = 0x48 | (ext_bit << 2);
    let mov_modrm = 0xC0 | (reg_low << 3);
    let add_rex = 0x48 | ext_bit;
    let add_modrm = 0xC0 | reg_low;
    prologue[0] == mov_rex
        && prologue[1] == 0x89
        && prologue[2] == mov_modrm
        && prologue[3] == add_rex
        && prologue[4] == 0x83
        && prologue[5] == add_modrm
        && prologue[6] == 0x40
}

/// Decodes a supported Zen 2 / x86-64 extension instruction at the beginning of `stream`.
pub(crate) fn decode_at(stream: &[u8]) -> Option<DecodedInsn> {
    let mut pos = 0usize;
    let mut has_66 = false;
    let mut has_67 = false;
    let mut has_f3 = false;
    let mut last_rep: u8 = 0;
    let mut active_rex: u8 = 0;

    while let Some(&b) = stream.get(pos) {
        if pos >= 14 {
            return None;
        }
        match b {
            0x66 => {
                has_66 = true;
                active_rex = 0;
            }
            0x67 => {
                has_67 = true;
                active_rex = 0;
            }
            0xF2 => {
                last_rep = 0xF2;
                active_rex = 0;
            }
            0xF3 => {
                has_f3 = true;
                last_rep = 0xF3;
                active_rex = 0;
            }
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {
                active_rex = 0;
            }
            0x40..=0x4F => {
                // AMD64 APM Vol. 3 §1.2.7: REX applies only when immediately preceding the opcode escape.
                active_rex = b;
            }
            _ => break,
        }
        pos += 1;
    }

    if *stream.get(pos)? != 0x0F {
        return None;
    }
    let op1 = *stream.get(pos + 1)?;

    match op1 {
        0x0B => {
            let byte_len = pos + 2;
            (byte_len <= 15).then_some(DecodedInsn {
                op: Zen2Op::Ud2,
                byte_len,
            })
        }
        0x01 => {
            let op2 = *stream.get(pos + 2)?;
            let insn_len = pos + 3;
            if insn_len > 15 {
                return None;
            }
            match op2 {
                0xFA => Some(DecodedInsn {
                    op: Zen2Op::Monitorx,
                    byte_len: insn_len,
                }),
                0xFB => Some(DecodedInsn {
                    op: Zen2Op::Mwaitx,
                    byte_len: insn_len,
                }),
                0xFD => Some(DecodedInsn {
                    op: Zen2Op::Rdpru,
                    byte_len: insn_len,
                }),
                0xFC => {
                    // Check 12-byte loop idiom: `clzero; add rax, 0x40; cmp rax, <reg>; jb -12`.
                    if !has_67
                        && stream.len() >= pos + 12
                        && stream[pos + 3..pos + 7] == [0x48, 0x83, 0xC0, 0x40]
                        && (stream[pos + 7] == 0x48 || stream[pos + 7] == 0x4C)
                        && stream[pos + 8] == 0x39
                        && (stream[pos + 9] & 0xC7) == 0xC0
                        && stream[pos + 10..pos + 12] == [0x72, 0xF4]
                    {
                        let end_gpr =
                            ((stream[pos + 9] >> 3) & 7) | ((stream[pos + 7] & 0x04) << 1);
                        return Some(DecodedInsn {
                            op: Zen2Op::ClzeroInlineLoop { end_gpr },
                            byte_len: pos + 12,
                        });
                    }
                    // Check 15-byte pointer-stepped loop tail: `clzero; cmp <cursor>, <limit>; jb -15`.
                    if pos == 0
                        && stream.len() >= 8
                        && (stream[3] & 0xFA) == 0x48
                        && stream[4] == 0x39
                        && (stream[5] >> 6) == 0b11
                        && stream[6..8] == [0x72, 0xF1]
                    {
                        let cmp_rex = stream[3];
                        let cmp_modrm = stream[5];
                        let cursor_gpr = (cmp_modrm & 7) | ((cmp_rex & 0x01) << 3);
                        let limit_gpr = ((cmp_modrm >> 3) & 7) | ((cmp_rex & 0x04) << 1);
                        return Some(DecodedInsn {
                            op: Zen2Op::ClzeroSteppedLoop {
                                cursor_gpr,
                                limit_gpr,
                            },
                            byte_len: 3,
                        });
                    }
                    Some(DecodedInsn {
                        op: Zen2Op::Clzero { addr32: has_67 },
                        byte_len: insn_len,
                    })
                }
                _ => None,
            }
        }
        0xAE => {
            let modrm = *stream.get(pos + 2)?;
            if !has_66 || last_rep != 0 || (modrm >> 6) == 0b11 || ((modrm >> 3) & 7) != 6 {
                return None;
            }
            let tail_len = modrm_memory_tail_len(&stream[pos + 2..])?;
            let byte_len = pos + 2 + tail_len;
            (byte_len <= 15).then_some(DecodedInsn {
                op: Zen2Op::Clwb,
                byte_len,
            })
        }
        0xC7 => {
            let modrm = *stream.get(pos + 2)?;
            let byte_len = pos + 3;
            if !has_f3 || (modrm >> 6) != 0b11 || ((modrm >> 3) & 7) != 7 || byte_len > 15 {
                return None;
            }
            let dst_gpr = (modrm & 7) | ((active_rex & 0x01) << 3);
            Some(DecodedInsn {
                op: Zen2Op::Rdpid { dst_gpr },
                byte_len,
            })
        }
        0x78 | 0x79 => {
            let modrm = *stream.get(pos + 2)?;
            if (modrm >> 6) != 0b11 {
                return None;
            }
            let reg_xmm = ((modrm >> 3) & 7) | ((active_rex & 0x04) << 1);
            let rm_xmm = (modrm & 7) | ((active_rex & 0x01) << 3);

            // AMD64 APM Vol. 4: among 66/F2/F3, last-seen F3 causes #UD, F2 selects INSERTQ,
            // and 66 without F2/F3 selects EXTRQ.
            if last_rep == 0xF3 {
                return None;
            }
            if last_rep == 0xF2 {
                if op1 == 0x78 {
                    let bit_len = *stream.get(pos + 3)?;
                    let bit_lsb = *stream.get(pos + 4)?;
                    let byte_len = pos + 5;
                    (byte_len <= 15).then_some(DecodedInsn {
                        op: Zen2Op::Sse4aInsertqImm {
                            dst_xmm: reg_xmm,
                            src_xmm: rm_xmm,
                            bit_len,
                            bit_lsb,
                        },
                        byte_len,
                    })
                } else {
                    let byte_len = pos + 3;
                    (byte_len <= 15).then_some(DecodedInsn {
                        op: Zen2Op::Sse4aInsertqReg {
                            dst_xmm: reg_xmm,
                            src_xmm: rm_xmm,
                        },
                        byte_len,
                    })
                }
            } else if has_66 {
                if op1 == 0x78 {
                    if ((modrm >> 3) & 7) != 0 {
                        return None;
                    }
                    let bit_len = *stream.get(pos + 3)?;
                    let bit_lsb = *stream.get(pos + 4)?;
                    let byte_len = pos + 5;
                    (byte_len <= 15).then_some(DecodedInsn {
                        op: Zen2Op::Sse4aExtrqImm {
                            dst_xmm: rm_xmm,
                            bit_len,
                            bit_lsb,
                        },
                        byte_len,
                    })
                } else {
                    let byte_len = pos + 3;
                    (byte_len <= 15).then_some(DecodedInsn {
                        op: Zen2Op::Sse4aExtrqReg {
                            dst_xmm: reg_xmm,
                            mask_xmm: rm_xmm,
                        },
                        byte_len,
                    })
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn gpr_mut(ctx: &mut CONTEXT, idx: u8) -> &mut u64 {
    match idx & 15 {
        0 => &mut ctx.Rax,
        1 => &mut ctx.Rcx,
        2 => &mut ctx.Rdx,
        3 => &mut ctx.Rbx,
        4 => &mut ctx.Rsp,
        5 => &mut ctx.Rbp,
        6 => &mut ctx.Rsi,
        7 => &mut ctx.Rdi,
        8 => &mut ctx.R8,
        9 => &mut ctx.R9,
        10 => &mut ctx.R10,
        11 => &mut ctx.R11,
        12 => &mut ctx.R12,
        13 => &mut ctx.R13,
        14 => &mut ctx.R14,
        _ => &mut ctx.R15,
    }
}

fn page_is_readable(page_base: usize) -> bool {
    if cache_regions_enabled() {
        let pages = CODE_PAGES.with(Cell::get);
        if pages.contains(&page_base) {
            return true;
        }
    }
    // SAFETY: `MEMORY_BASIC_INFORMATION` is a POD struct populated by `VirtualQuery`.
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `mbi` points to a valid buffer of `size_of::<MEMORY_BASIC_INFORMATION>()` bytes.
    let queried = unsafe { VirtualQuery(page_base as *const _, &mut mbi, size_of_val(&mbi)) };
    VQUERY_CALLS.fetch_add(1, Relaxed);
    let ok = queried != 0
        && mbi.State == MEM_COMMIT
        && (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0
        && (mbi.BaseAddress as usize) + mbi.RegionSize >= page_base + 0x1000;
    if ok && cache_regions_enabled() {
        CODE_PAGES.with(|slot| {
            let mut pages = slot.get();
            pages.rotate_right(1);
            pages[0] = page_base;
            slot.set(pages);
        });
    }
    ok
}

fn readable_code_len(rip: usize, max_bytes: usize) -> usize {
    if rip == 0 {
        return 0;
    }
    let first_page = rip & !0xFFF;
    if !page_is_readable(first_page) {
        return 0;
    }
    let room_in_page = 0x1000 - (rip & 0xFFF);
    if room_in_page >= max_bytes {
        return max_bytes;
    }
    if let Some(next_page) = first_page.checked_add(0x1000)
        && page_is_readable(next_page)
    {
        return max_bytes;
    }
    room_in_page
}

/// Returns the upper bound (clamped to `limit`) of the committed `PAGE_READWRITE` /
/// `PAGE_EXECUTE_READWRITE` region covering `addr`, or `None` if `addr` is guarded or non-writable.
fn query_writable_limit(addr: usize, limit: usize) -> Option<usize> {
    let use_cache = cache_regions_enabled();
    if use_cache {
        let (ring, hits) = WRITABLE_RING.with(Cell::get);
        if let Some(&(_, hi)) = ring.iter().find(|&&(lo, hi)| lo <= addr && addr < hi) {
            let next_state = if hits >= REGION_CACHE_TTL {
                ([(0, 0); 4], 0)
            } else {
                (ring, hits + 1)
            };
            WRITABLE_RING.with(|cell| cell.set(next_state));
            return Some(hi.min(limit));
        }
    }

    // SAFETY: `MEMORY_BASIC_INFORMATION` is a POD struct initialized to zero.
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `mbi` points to a valid stack structure of exact `size_of_val(&mbi)` bytes.
    let queried = unsafe { VirtualQuery(addr as *const _, &mut mbi, size_of_val(&mbi)) };
    VQUERY_CALLS.fetch_add(1, Relaxed);
    if queried == 0
        || mbi.State != MEM_COMMIT
        || (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
        || (mbi.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE)) == 0
    {
        return None;
    }
    let region_lo = mbi.BaseAddress as usize;
    let region_hi = region_lo.saturating_add(mbi.RegionSize);
    if addr >= region_hi {
        return None;
    }
    if use_cache {
        WRITABLE_RING.with(|cell| {
            let (mut ring, hits) = cell.get();
            ring.rotate_right(1);
            ring[0] = (region_lo, region_hi);
            cell.set((ring, hits));
        });
    }
    Some(region_hi.min(limit))
}

/// Computes the exclusive upper address zeroed by the 15-byte pointer-stepped `CLZERO` loop
/// starting from its state at `CLZERO` (`rax` aligned to 64 bytes, `cursor == rax + 64`).
fn stepped_loop_target_end(rax: usize, cursor: usize, limit: usize) -> Option<usize> {
    if (rax & 63) != 0 || cursor != rax.wrapping_add(64) || cursor < rax {
        return None;
    }
    let extra_lines = if cursor < limit {
        (limit - cursor).div_ceil(64)
    } else {
        0
    };
    let final_cursor = cursor.checked_add(extra_lines.checked_mul(64)?)?;
    ((final_cursor - rax) < MAX_FUSED_ZERO_BYTES).then_some(final_cursor)
}

enum SteppedOutcome {
    NotMatched,
    FirstLineNotWritable,
    PausedAtBoundary,
    Completed,
}

fn try_fuse_stepped_clzero(
    ctx: &mut CONTEXT,
    rip: usize,
    cursor_gpr: u8,
    limit_gpr: u8,
) -> SteppedOutcome {
    if limit_gpr == 0 || limit_gpr == cursor_gpr || rip < 7 {
        return SteppedOutcome::NotMatched;
    }
    let prologue_addr = rip - 7;
    if (rip & 0xFFF) < 7 && !page_is_readable(prologue_addr & !0xFFF) {
        return SteppedOutcome::NotMatched;
    }
    // SAFETY: `[rip - 7 .. rip)` lies in a verified readable page (either same page as `rip` or checked above).
    let prologue = unsafe { std::slice::from_raw_parts(prologue_addr as *const u8, 7) };
    if !has_stepped_loop_prologue(prologue, cursor_gpr) {
        return SteppedOutcome::NotMatched;
    }

    let rax = ctx.Rax as usize;
    let cursor = *gpr_mut(ctx, cursor_gpr) as usize;
    let limit = *gpr_mut(ctx, limit_gpr) as usize;
    let Some(target_end) = stepped_loop_target_end(rax, cursor, limit) else {
        return SteppedOutcome::NotMatched;
    };

    let mut cur = rax;
    while cur < target_end {
        let Some(chunk_end) = query_writable_limit(cur, target_end) else {
            break;
        };
        // SAFETY: `[cur .. chunk_end)` was verified committed and writable by `VirtualQuery`.
        unsafe { std::ptr::write_bytes(cur as *mut u8, 0, chunk_end - cur) };
        cur = chunk_end;
    }

    if cur == rax {
        return SteppedOutcome::FirstLineNotWritable;
    }

    let cleared = cur - rax;
    BYTES_ZEROED.fetch_add(cleared as u64, Relaxed);
    OP_COUNTS[IDX_STEPPED_LINES].fetch_add((cleared / 64) as u64, Relaxed);

    if cur < target_end {
        // Leave `ctx.Rip` on `clzero` so the next instruction fault lands directly on the non-writable boundary.
        ctx.Rax = cur as u64;
        *gpr_mut(ctx, cursor_gpr) = (cur + 64) as u64;
        return SteppedOutcome::PausedAtBoundary;
    }

    ctx.Rax = (target_end - 64) as u64;
    *gpr_mut(ctx, cursor_gpr) = target_end as u64;
    SteppedOutcome::Completed
}

fn record_mwait_completion(start_us: u64, end_us: u64, addr: usize, target: u64, trips: u32) {
    let elapsed_us = end_us.saturating_sub(start_us);
    for (slot, floor_us) in [0u64, 1_000, 5_000, 20_000].into_iter().enumerate() {
        if elapsed_us >= floor_us {
            WAIT_BUCKETS[slot * 2].fetch_add(1, Relaxed);
            WAIT_BUCKETS[slot * 2 + 1].fetch_add(elapsed_us, Relaxed);
        }
    }
    if elapsed_us >= 500 && (in_diagnostic_window() || WAIT_SAMPLES.fetch_add(1, Relaxed) < 32) {
        // SAFETY: `GetCurrentThreadId` has no preconditions.
        let tid = unsafe { GetCurrentThreadId() };
        tracing::info!(
            thread = tid,
            waited_ms = format_args!("{:.1}", elapsed_us as f64 / 1_000.0),
            addr = format_args!("{addr:#x}"),
            target,
            trips,
            "zen2_insn: mwaitx spin episode completed"
        );
    }
}

fn note_mwaitx_trip() {
    let now_us = qpc_micros();
    MWAIT_STATE.with(|cell| {
        let mut st = cell.get();
        if st.start_us != 0
            && st.wait_addr == st.armed_addr
            && st.wait_target == st.armed_target
            && now_us.saturating_sub(st.last_us) < 2_000
        {
            st.last_us = now_us;
            st.trips = st.trips.saturating_add(1);
            cell.set(st);
            return;
        }
        if st.start_us != 0 {
            record_mwait_completion(
                st.start_us,
                st.last_us,
                st.wait_addr,
                st.wait_target,
                st.trips,
            );
        }
        st.start_us = now_us;
        st.last_us = now_us;
        st.wait_addr = st.armed_addr;
        st.wait_target = st.armed_target;
        st.trips = 1;
        cell.set(st);
    });
}

fn maybe_emit_periodic_telemetry() {
    let now_ms = qpc_micros() / 1_000;
    let prev_ms = LAST_SUMMARY_MS.load(Relaxed);
    if now_ms < prev_ms + 5_000
        || LAST_SUMMARY_MS
            .compare_exchange(prev_ms, now_ms, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    if prev_ms == 0 {
        return;
    }
    let dt = ((now_ms - prev_ms) as f64 / 1_000.0).max(0.001);
    let ops: [f64; 7] = std::array::from_fn(|i| OP_COUNTS[i].swap(0, Relaxed) as f64 / dt);
    let waits: [f64; 8] = std::array::from_fn(|i| WAIT_BUCKETS[i].swap(0, Relaxed) as f64);
    tracing::info!(
        "zen2_insn traps/s: clzero={:.0} inline_loop={:.0} stepped_loop={:.0} ({:.0} lines/s) monitorx={:.0} mwaitx={:.0} other={:.0} | mwait_episodes/s={:.0} ({:.1} ms/s, >=1ms {:.1}, >=5ms {:.1}, >=20ms {:.1})",
        ops[IDX_CLZERO_SINGLE],
        ops[IDX_CLZERO_INLINE],
        ops[IDX_CLZERO_STEPPED],
        ops[IDX_STEPPED_LINES],
        ops[IDX_MONITORX],
        ops[IDX_MWAITX],
        ops[IDX_OTHER],
        waits[0] / dt,
        waits[1] / dt / 1_000.0,
        waits[2] / dt,
        waits[4] / dt,
        waits[6] / dt,
    );
}

/// Attempts to decode and emulate a Zen 2 user-mode extension instruction at `ctx.Rip`.
///
/// Returns `true` when the trap was handled (caller returns `EXCEPTION_CONTINUE_EXECUTION`),
/// or `false` when unhandled or when a write-guarded target page must be faulted open first.
///
/// # Safety
/// `ctx` must reference the faulting thread's live `CONTEXT` supplied by the Windows exception dispatcher.
pub(crate) unsafe fn try_emulate(ctx: &mut CONTEXT) -> bool {
    let rip = ctx.Rip as usize;
    let avail = readable_code_len(rip, 16);
    if avail < 2 {
        return false;
    }
    // SAFETY: `readable_code_len` confirmed `[rip .. rip + avail)` lies in committed readable pages.
    let insn_bytes = unsafe { std::slice::from_raw_parts(rip as *const u8, avail) };
    let Some(decoded) = decode_at(insn_bytes) else {
        return false;
    };
    if decoded.op == Zen2Op::Ud2 {
        return false;
    }

    let bit = decoded.op.tag_bit();
    if (LOGGED_OPS.load(Relaxed) & bit) == 0 && (LOGGED_OPS.fetch_or(bit, Relaxed) & bit) == 0 {
        tracing::warn!(
            op = ?decoded.op,
            rip = format_args!("{rip:#x}"),
            "zen2_insn: emulating guest CPU instruction unsupported by host processor (logged once per kind)"
        );
    }

    let mut advance_rip = true;
    match decoded.op {
        Zen2Op::Ud2 => return false,
        Zen2Op::Clwb => {
            OP_COUNTS[IDX_OTHER].fetch_add(1, Relaxed);
            // x86-64 host DRAM hierarchy is cache-coherent for normal WB mappings; hot-patch to NOPs
            // when code pages permit temporary write access so future passes incur zero traps.
            let mut prev_prot = 0u32;
            // SAFETY: `[rip .. rip + decoded.byte_len)` are the decoded `CLWB` instruction's own bytes.
            unsafe {
                if VirtualProtect(
                    rip as *const _,
                    decoded.byte_len,
                    PAGE_EXECUTE_READWRITE,
                    &mut prev_prot,
                ) != 0
                {
                    std::slice::from_raw_parts_mut(rip as *mut u8, decoded.byte_len).fill(0x90);
                    VirtualProtect(rip as *const _, decoded.byte_len, prev_prot, &mut prev_prot);
                }
            }
        }
        Zen2Op::Monitorx => {
            OP_COUNTS[IDX_MONITORX].fetch_add(1, Relaxed);
            let armed_addr = ctx.Rax as usize;
            let armed_target = ctx.Rsi;
            MWAIT_STATE.with(|cell| {
                let mut st = cell.get();
                st.armed_addr = armed_addr;
                st.armed_target = armed_target;
                cell.set(st);
            });
        }
        Zen2Op::Mwaitx => {
            OP_COUNTS[IDX_MWAITX].fetch_add(1, Relaxed);
            note_mwaitx_trip();
            std::hint::spin_loop();
        }
        Zen2Op::ClzeroSteppedLoop {
            cursor_gpr,
            limit_gpr,
        } if fuse_stepped_loop_enabled() => {
            match try_fuse_stepped_clzero(ctx, rip, cursor_gpr, limit_gpr) {
                SteppedOutcome::Completed => {
                    OP_COUNTS[IDX_CLZERO_STEPPED].fetch_add(1, Relaxed);
                }
                SteppedOutcome::PausedAtBoundary => {
                    OP_COUNTS[IDX_CLZERO_STEPPED].fetch_add(1, Relaxed);
                    advance_rip = false;
                }
                SteppedOutcome::FirstLineNotWritable => return false,
                SteppedOutcome::NotMatched => {
                    OP_COUNTS[IDX_CLZERO_SINGLE].fetch_add(1, Relaxed);
                    let line_base = (ctx.Rax as usize) & !63;
                    if query_writable_limit(line_base, line_base + 64) != Some(line_base + 64) {
                        return false;
                    }
                    // SAFETY: `[line_base .. line_base + 64)` is committed and writable.
                    unsafe { std::ptr::write_bytes(line_base as *mut u8, 0, 64) };
                }
            }
        }
        Zen2Op::Clzero { .. } | Zen2Op::ClzeroSteppedLoop { .. } => {
            let is_addr32 = matches!(decoded.op, Zen2Op::Clzero { addr32: true });
            OP_COUNTS[IDX_CLZERO_SINGLE].fetch_add(1, Relaxed);
            let raw_addr = if is_addr32 {
                (ctx.Rax & 0xFFFF_FFFF) as usize
            } else {
                ctx.Rax as usize
            };
            let line_base = raw_addr & !63;
            if query_writable_limit(line_base, line_base + 64) != Some(line_base + 64) {
                return false;
            }
            // SAFETY: `[line_base .. line_base + 64)` is committed and writable.
            unsafe { std::ptr::write_bytes(line_base as *mut u8, 0, 64) };
        }
        Zen2Op::ClzeroInlineLoop { end_gpr } => {
            OP_COUNTS[IDX_CLZERO_INLINE].fetch_add(1, Relaxed);
            let start = ctx.Rax as usize;
            let limit = *gpr_mut(ctx, end_gpr) as usize;
            if limit > start && (limit - start) < MAX_FUSED_ZERO_BYTES {
                let mut cur = start;
                while cur < limit {
                    let Some(chunk_end) = query_writable_limit(cur, limit) else {
                        break;
                    };
                    // SAFETY: `[cur .. chunk_end)` is committed and writable.
                    unsafe { std::ptr::write_bytes(cur as *mut u8, 0, chunk_end - cur) };
                    cur = chunk_end;
                }
                if cur == start {
                    return false;
                }
                BYTES_ZEROED.fetch_add((cur - start) as u64, Relaxed);
                if cur < limit {
                    ctx.Rax = cur as u64;
                    advance_rip = false;
                } else {
                    ctx.Rax = limit as u64;
                }
            } else {
                ctx.Rax = limit as u64;
            }
        }
        Zen2Op::Rdpru => {
            OP_COUNTS[IDX_OTHER].fetch_add(1, Relaxed);
            let mut counter = 0i64;
            // SAFETY: `counter` is a valid stack out-pointer.
            unsafe { QueryPerformanceCounter(&mut counter) };
            let val = if (ctx.Rcx as u32) <= 1 {
                counter as u64
            } else {
                0
            };
            ctx.Rax = val & 0xFFFF_FFFF;
            ctx.Rdx = val >> 32;
        }
        Zen2Op::Rdpid { dst_gpr } => {
            OP_COUNTS[IDX_OTHER].fetch_add(1, Relaxed);
            // SAFETY: `GetCurrentProcessorNumber` has no preconditions.
            let proc_id = unsafe { GetCurrentProcessorNumber() } as u64;
            *gpr_mut(ctx, dst_gpr) = proc_id;
        }
        Zen2Op::Sse4aExtrqImm {
            dst_xmm,
            bit_len,
            bit_lsb,
        } => {
            OP_COUNTS[IDX_OTHER].fetch_add(1, Relaxed);
            // SAFETY: Windows captures `FltSave.XmmRegisters` in exception `CONTEXT` on x86-64.
            let xmms = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let dst = &mut xmms[usize::from(dst_xmm & 15)];
            dst.Low = eval_extrq(dst.Low, bit_len, bit_lsb);
            dst.High = 0;
        }
        Zen2Op::Sse4aExtrqReg { dst_xmm, mask_xmm } => {
            OP_COUNTS[IDX_OTHER].fetch_add(1, Relaxed);
            // SAFETY: Windows captures `FltSave.XmmRegisters` in exception `CONTEXT` on x86-64.
            let xmms = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let ctl = xmms[usize::from(mask_xmm & 15)].Low;
            let dst = &mut xmms[usize::from(dst_xmm & 15)];
            dst.Low = eval_extrq(dst.Low, ctl as u8, (ctl >> 8) as u8);
            dst.High = 0;
        }
        Zen2Op::Sse4aInsertqImm {
            dst_xmm,
            src_xmm,
            bit_len,
            bit_lsb,
        } => {
            OP_COUNTS[IDX_OTHER].fetch_add(1, Relaxed);
            // SAFETY: Windows captures `FltSave.XmmRegisters` in exception `CONTEXT` on x86-64.
            let xmms = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let src_low = xmms[usize::from(src_xmm & 15)].Low;
            let dst = &mut xmms[usize::from(dst_xmm & 15)];
            dst.Low = eval_insertq(dst.Low, src_low, bit_len, bit_lsb);
            dst.High = 0;
        }
        Zen2Op::Sse4aInsertqReg { dst_xmm, src_xmm } => {
            OP_COUNTS[IDX_OTHER].fetch_add(1, Relaxed);
            // SAFETY: Windows captures `FltSave.XmmRegisters` in exception `CONTEXT` on x86-64.
            let xmms = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let src = xmms[usize::from(src_xmm & 15)];
            let ctl = src.High as u64;
            let dst = &mut xmms[usize::from(dst_xmm & 15)];
            dst.Low = eval_insertq(dst.Low, src.Low, ctl as u8, (ctl >> 8) as u8);
            dst.High = 0;
        }
    }

    if advance_rip {
        ctx.Rip = ctx.Rip.wrapping_add(decoded.byte_len as u64);
    }
    maybe_emit_periodic_telemetry();
    let count = TOTAL_TRAPS.fetch_add(1, Relaxed) + 1;
    if count >= (1 << 16) && count.is_power_of_two() {
        tracing::info!(
            traps = count,
            vquery_calls = VQUERY_CALLS.load(Relaxed),
            zeroed_mib = BYTES_ZEROED.load(Relaxed) >> 20,
            "zen2_insn: cumulative trap emulation summary"
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_stepped_loop(mut rax: usize, mut cursor: usize, limit: usize) -> (usize, usize, usize) {
        let mut line_count = 1usize;
        while cursor < limit {
            rax = cursor;
            cursor += 64;
            line_count += 1;
        }
        (line_count, rax, cursor)
    }

    fn assemble_stepped_loop(cursor_gpr: u8, limit_gpr: u8) -> Vec<u8> {
        let (c_hi, c_lo) = (cursor_gpr >> 3, cursor_gpr & 7);
        let (l_hi, l_lo) = (limit_gpr >> 3, limit_gpr & 7);
        vec![
            0x48 | (c_hi << 2),
            0x89,
            0xC0 | (c_lo << 3), // mov rax, <cursor>
            0x48 | c_hi,
            0x83,
            0xC0 | c_lo,
            0x40, // add <cursor>, 0x40
            0x0F,
            0x01,
            0xFC, // clzero
            0x48 | (l_hi << 2) | c_hi,
            0x39,
            0xC0 | (l_lo << 3) | c_lo, // cmp <cursor>, <limit>
            0x72,
            0xF1, // jb -15
            0x90,
        ]
    }

    #[test]
    fn sse4a_extrq_and_insertq_match_amd64_apm_vol4() {
        assert_eq!(eval_extrq(0x1234_5678_9ABC_DEF0, 8, 16), 0xBC);
        assert_eq!(eval_extrq(0x1234_5678_9ABC_DEF0, 0, 0), 0x1234_5678_9ABC_DEF0);
        assert_eq!(eval_extrq(0x8000_0000_0000_0000, 1, 63), 1);
        assert_eq!(
            eval_insertq(0xFFFF_FFFF_FFFF_FFFF, 0xAB, 8, 8),
            0xFFFF_FFFF_FFFF_ABFF
        );
        assert_eq!(eval_insertq(0, 0x1FF, 4, 60), 0xF000_0000_0000_0000);
        assert_eq!(
            eval_insertq(0x1111, 0xDEAD_BEEF_0000_0000, 0, 0),
            0xDEAD_BEEF_0000_0000
        );
        for (val, width, lsb) in [
            (0x0123_4567_89AB_CDEFu64, 12u8, 20u8),
            (u64::MAX, 63, 1),
            (0x55, 3, 0),
        ] {
            assert_eq!(
                eval_extrq(eval_insertq(0, val, width, lsb), width, lsb),
                eval_extrq(val, width, 0)
            );
        }
    }

    #[test]
    fn decoder_covers_zen2_opcodes_and_prefix_precedence() {
        assert_eq!(
            decode_at(&[0x0F, 0x01, 0xFC]),
            Some(DecodedInsn {
                op: Zen2Op::Clzero { addr32: false },
                byte_len: 3
            })
        );
        assert_eq!(
            decode_at(&[0x67, 0x0F, 0x01, 0xFC]),
            Some(DecodedInsn {
                op: Zen2Op::Clzero { addr32: true },
                byte_len: 4
            })
        );
        assert_eq!(
            decode_at(&[
                0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xD0, 0x72, 0xF4
            ]),
            Some(DecodedInsn {
                op: Zen2Op::ClzeroInlineLoop { end_gpr: 10 },
                byte_len: 12
            })
        );
        assert_eq!(
            decode_at(&[
                0x67, 0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4
            ]),
            Some(DecodedInsn {
                op: Zen2Op::Clzero { addr32: true },
                byte_len: 4
            })
        );
        assert_eq!(
            decode_at(&[0x0F, 0x01, 0xFC, 0x4D, 0x39, 0xDA, 0x72, 0xF1]),
            Some(DecodedInsn {
                op: Zen2Op::ClzeroSteppedLoop {
                    cursor_gpr: 10,
                    limit_gpr: 11
                },
                byte_len: 3
            })
        );
        assert!(has_stepped_loop_prologue(
            &[0x4C, 0x89, 0xD0, 0x49, 0x83, 0xC2, 0x40],
            10
        ));
        assert!(!has_stepped_loop_prologue(
            &[0x4C, 0x89, 0xD0, 0x49, 0x83, 0xC2, 0x80],
            10
        ));

        assert_eq!(
            decode_at(&[0x0F, 0x01, 0xFA]),
            Some(DecodedInsn {
                op: Zen2Op::Monitorx,
                byte_len: 3
            })
        );
        assert_eq!(
            decode_at(&[0x0F, 0x01, 0xFB]),
            Some(DecodedInsn {
                op: Zen2Op::Mwaitx,
                byte_len: 3
            })
        );
        assert_eq!(
            decode_at(&[0x0F, 0x01, 0xFD]),
            Some(DecodedInsn {
                op: Zen2Op::Rdpru,
                byte_len: 3
            })
        );
        assert_eq!(
            decode_at(&[0x0F, 0x0B]),
            Some(DecodedInsn {
                op: Zen2Op::Ud2,
                byte_len: 2
            })
        );

        // CLWB addressing modes
        assert_eq!(
            decode_at(&[0x66, 0x0F, 0xAE, 0x30]),
            Some(DecodedInsn {
                op: Zen2Op::Clwb,
                byte_len: 4
            })
        );
        assert_eq!(
            decode_at(&[0x66, 0x0F, 0xAE, 0x74, 0x24, 0x08]),
            Some(DecodedInsn {
                op: Zen2Op::Clwb,
                byte_len: 6
            })
        );
        assert_eq!(
            decode_at(&[0x66, 0x0F, 0xAE, 0x35, 1, 2, 3, 4]),
            Some(DecodedInsn {
                op: Zen2Op::Clwb,
                byte_len: 8
            })
        );
        assert_eq!(decode_at(&[0x0F, 0xAE, 0x30]), None);
        assert_eq!(decode_at(&[0x66, 0x0F, 0xAE, 0x38]), None);

        // RDPID
        assert_eq!(
            decode_at(&[0xF3, 0x41, 0x0F, 0xC7, 0xF9]),
            Some(DecodedInsn {
                op: Zen2Op::Rdpid { dst_gpr: 9 },
                byte_len: 5
            })
        );

        // SSE4a prefix arbitration & REX shadowing
        let expected_insertq = Some(DecodedInsn {
            op: Zen2Op::Sse4aInsertqImm {
                dst_xmm: 0,
                src_xmm: 1,
                bit_len: 16,
                bit_lsb: 16,
            },
            byte_len: 7,
        });
        for seq in [
            [0x66, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10],
            [0xF2, 0x66, 0x0F, 0x78, 0xC1, 0x10, 0x10],
            [0xF3, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10],
            [0x41, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10],
        ] {
            assert_eq!(decode_at(&seq), expected_insertq);
        }
        for invalid in [
            [0xF2, 0xF3, 0x0F, 0x78, 0xC1, 0x10, 0x10],
            [0x66, 0xF3, 0x0F, 0x78, 0xC0, 0x10, 0x10],
        ] {
            assert_eq!(decode_at(&invalid), None);
        }
        assert_eq!(
            decode_at(&[0xF2, 0x45, 0x0F, 0x79, 0xC1]),
            Some(DecodedInsn {
                op: Zen2Op::Sse4aInsertqReg {
                    dst_xmm: 8,
                    src_xmm: 9
                },
                byte_len: 5
            })
        );
        assert_eq!(
            decode_at(&[0x66, 0x0F, 0x78, 0xC2, 0x04, 0x08]),
            Some(DecodedInsn {
                op: Zen2Op::Sse4aExtrqImm {
                    dst_xmm: 2,
                    bit_len: 4,
                    bit_lsb: 8
                },
                byte_len: 6
            })
        );
        assert_eq!(
            decode_at(&[0x66, 0x0F, 0x79, 0xCA]),
            Some(DecodedInsn {
                op: Zen2Op::Sse4aExtrqReg {
                    dst_xmm: 1,
                    mask_xmm: 2
                },
                byte_len: 4
            })
        );
    }

    #[test]
    fn stepped_loop_target_bounds_match_per_line_execution() {
        for (base, span) in [
            (0x1000usize, 7040usize),
            (0x1000, 3264),
            (0x4000, 64),
            (0x4000, 65),
            (0x4000, 1),
            (0x4000, 0),
        ] {
            let (lines, end_rax, end_cursor) = reference_stepped_loop(base, base + 64, base + span);
            let computed = stepped_loop_target_end(base, base + 64, base + span).unwrap();
            assert_eq!(computed, end_cursor);
            assert_eq!(computed - 64, end_rax);
            assert_eq!((computed - base) / 64, lines);
        }
        assert_eq!(stepped_loop_target_end(0x1008, 0x1048, 0x2000), None);
        assert_eq!(stepped_loop_target_end(0x1000, 0x1080, 0x2000), None);
        assert_eq!(
            stepped_loop_target_end(0x1000, 0x1040, 0x1000 + (3usize << 30)),
            None
        );
    }

    #[test]
    fn stepped_loop_emulation_zeroes_exact_span_and_preserves_exit_registers() {
        for (cursor_reg, limit_reg, span) in [
            (10u8, 11u8, 7040usize),
            (9, 10, 3264),
            (2, 8, 896),
            (10, 11, 64),
            (10, 11, 100),
        ] {
            let seq = assemble_stepped_loop(cursor_reg, limit_reg);
            let mut arena = vec![0xA5u8; 16384];
            let aligned = (arena.as_mut_ptr() as usize + 4096 + 63) & !63;
            // SAFETY: POD `CONTEXT` struct zero-initialized for unit test.
            let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
            ctx.Rip = seq.as_ptr() as u64 + 7;
            ctx.Rax = aligned as u64;
            *gpr_mut(&mut ctx, cursor_reg) = (aligned + 64) as u64;
            *gpr_mut(&mut ctx, limit_reg) = (aligned + span) as u64;

            // SAFETY: `ctx.Rip` and target registers point into live `seq` and `arena` allocations.
            assert!(unsafe { try_emulate(&mut ctx) });

            let (lines, exp_rax, exp_cursor) =
                reference_stepped_loop(aligned, aligned + 64, aligned + span);
            assert_eq!(ctx.Rip, seq.as_ptr() as u64 + 10);
            assert_eq!(ctx.Rax as usize, exp_rax);
            assert_eq!(*gpr_mut(&mut ctx, cursor_reg) as usize, exp_cursor);
            assert_eq!(*gpr_mut(&mut ctx, limit_reg) as usize, aligned + span);

            let off = aligned - arena.as_ptr() as usize;
            let cleared = lines * 64;
            assert!(arena[off..off + cleared].iter().all(|&b| b == 0));
            assert!(arena[..off].iter().all(|&b| b == 0xA5));
            assert!(arena[off + cleared..].iter().all(|&b| b == 0xA5));
        }
    }

    #[test]
    fn mismatched_prologue_executes_single_cache_line_only() {
        let mut seq = assemble_stepped_loop(10, 11);
        seq[6] = 0x80; // `add r10, -128` breaks the 64-byte step invariant
        let mut arena = vec![0x5Au8; 8192];
        let aligned = (arena.as_mut_ptr() as usize + 2048 + 63) & !63;
        // SAFETY: POD `CONTEXT` struct zero-initialized for unit test.
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = seq.as_ptr() as u64 + 7;
        ctx.Rax = aligned as u64;
        ctx.R10 = (aligned + 64) as u64;
        ctx.R11 = (aligned + 640) as u64;

        // SAFETY: `ctx.Rip` and `ctx.Rax` point into live `seq` and `arena` buffers.
        assert!(unsafe { try_emulate(&mut ctx) });
        assert_eq!(ctx.Rip, seq.as_ptr() as u64 + 10);
        assert_eq!(ctx.Rax as usize, aligned);
        assert_eq!(ctx.R10 as usize, aligned + 64);

        let off = aligned - arena.as_ptr() as usize;
        assert!(arena[off..off + 64].iter().all(|&b| b == 0));
        assert!(arena[off + 64..].iter().all(|&b| b == 0x5A));
    }
}
