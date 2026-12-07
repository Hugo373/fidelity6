//! VIcky, structural stage 6 (`VICTORY_CARD_SYNC_BATCH=1|alt|check`; off by
//! default): the card's send-and-hash list (`Host::card_before`) recorded in
//! three steps over all its copies, not copy by copy: every copy's patches
//! and changed ranges first, then one barrier call for all the copies whose
//! pieces are hashed, then the hash pipeline bound once and every hash pass.
//!
//! Adapts batched independent upload and hash work on the direct queue: only
//! with at least [`MIN_HOLDERS`] distinct copies that are hashed after a copy,
//! and copy by copy as before when a copy is listed twice. Batched recording
//! lowers GPU time spent in these lists. Ours carries the masked patches of
//! `crate::shadow::dense_patch` too: they go with their copy's ranges in the
//! first step, before them, as copy by copy.
//!
//! Why (stage 6): our
//! send-and-hash lists take 24-26 ms of the card a frame in 7-10 lists
//! (510-575 hash passes), of a card busy 67-77 ms. Nothing waits for the
//! card today; this moves its floor for the stages that take the submitting
//! thread and the title's
//! turn under it.
//!
//! Why the order may change: a copy's ranges and patches write that copy's
//! card side only, and its hash passes read that card side and write that
//! copy's own hashes; no hash pass reads what another copy's ranges write.
//! Each copy's barrier (copy destination to shader resource) still comes
//! after all of its copies and before its hash passes. A copy listed twice
//! would have its second copies after its first hash: copy by copy then.
//!
//! What a wrong order would do: a hash taken before its piece landed flags
//! the piece at the compare after the lists, and the piece is fetched and
//! merged for nothing (its bytes are what went up); no texture copy is
//! reordered, so `crate::copykeep`'s copy destinations are not in reach.
//!
//! `check`: the two orders on alternate submissions (of those that would be
//! batched); the compare's results of each plan are counted for the order
//! its list was recorded in: pieces compared, and flagged as written by
//! shaders. The two rates must agree within the run-to-run spread (a wrong
//! order shows as more pieces flagged). Plans whose flags the compare's own
//! list fetches (`inflight_fetch`) are not counted.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

use super::{CARD_PASSES, CardPlan, CardWork, PatchPass, record_card_patches, rehash_runs, transition};
use crate::shadow::Shadow;

/// `VICTORY_CARD_SYNC_BATCH`; with `alt`, the phases of `VICTORY_FRONT_WIDE`
/// when that one is `alt` too.
pub(crate) static CARD_SYNC_BATCH: crate::alt::Alt = crate::alt::Alt::following(
    "VICTORY_CARD_SYNC_BATCH",
    "the card's send-and-hash list in three steps: all copies, one barrier call, all hash passes (structural stage 6)",
    &super::frontwide::FRONT_WIDE,
);

/// The fewest distinct copies hashed after a copy for the three steps.
const MIN_HOLDERS: usize = 4;

/// Whether a list over `dirty` may be recorded in three steps: no copy is
/// listed twice, and at least [`MIN_HOLDERS`] are hashed after a copy of
/// theirs (`hashed`: has its hashes, and ranges or patches to send). Pure.
pub(super) fn batchable<K: PartialEq>(dirty: &[(K, bool)]) -> bool {
    for (i, (key, _)) in dirty.iter().enumerate() {
        if dirty[..i].iter().any(|(other, _)| other == key) {
            return false;
        }
    }
    dirty.iter().filter(|d| d.1).count() >= MIN_HOLDERS
}

#[cfg(test)]
thread_local! {
    /// Tests: (on, check) for this thread, whatever the switch.
    static TEST_MODE: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

/// (on now, set to `check`).
fn mode() -> (bool, bool) {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.get() {
        return mode;
    }
    (CARD_SYNC_BATCH.on(), CARD_SYNC_BATCH.check())
}

/// Since the line before: lists that could be batched, of them batched;
/// `check`, per order (copy by copy, batched): plans read, pieces compared,
/// pieces flagged.
static COUNT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const ABLE: usize = 0;
const BATCHED: usize = 1;
/// Per order: plans, compared, flagged (`ORDER + 3 * batched`).
const ORDER: usize = 2;

/// One copy's hash passes, recorded after all the copies in three steps.
struct Hash<'a> {
    shadow: &'a Arc<Shadow>,
    before: ID3D12Resource,
    size: u64,
    /// Ranges or patches went up: its card side moves from the copy
    /// destination state to be read.
    barrier: bool,
    /// Its pieces to hash: all of them (the first time), or those of its
    /// ranges and patched pages.
    runs: Vec<crate::shadow::CardSpan>,
}

/// Records the send-and-hash list's work into `list` (open), over `dirty`
/// (copy, changed ranges), with the patches of `passes`, the copies hashed
/// whole for the first time in `whole`, and bytes packed into `source` (an
/// owned upload or a copy-queue landing), or read from CPU staging.
/// `Some(batched)` when the list could be recorded in three steps
/// ([`batchable`]), whether it was; `None` otherwise.
///
/// # Safety
/// As `Host::card_record`'s recording: an open list whose last run
/// finished; live buffers, and the ranges lie in them.
pub(super) unsafe fn record(
    list: &ID3D12GraphicsCommandList,
    work: &CardWork,
    dirty: &[(Arc<Shadow>, Vec<(usize, usize)>)],
    source: Option<&ID3D12Resource>,
    had_before: Option<&[bool]>,
    passes: &[(Arc<Shadow>, Vec<PatchPass>, Vec<(usize, usize)>)],
    whole: &[Arc<Shadow>],
) -> Option<bool> {
    let patched_of = |shadow: &Arc<Shadow>| passes.iter().find(|p| Arc::ptr_eq(&p.0, shadow)).filter(|_| work.patch.is_some());
    let has_before = |idx, shadow: &Shadow| had_before.map_or_else(|| shadow.card_has_before(), |h| h[idx]);
    let able = {
        let keys: Vec<(usize, bool)> = dirty
            .iter()
            .enumerate()
            .map(|(idx, (shadow, ranges))| {
                let hashed = has_before(idx, shadow) && (!ranges.is_empty() || patched_of(shadow).is_some());
                (Arc::as_ptr(shadow) as usize, hashed)
            })
            .collect();
        batchable(&keys)
    };
    let batched = able && {
        let (on, check) = mode();
        if check {
            // The two orders on alternate submissions.
            static TURN: AtomicU64 = AtomicU64::new(0);
            TURN.fetch_add(1, Relaxed) % 2 == 1
        } else {
            on
        }
    };
    if able {
        COUNT[ABLE].fetch_add(1, Relaxed);
        COUNT[BATCHED].fetch_add(u64::from(batched), Relaxed);
    }
    let mut hashes: Vec<Hash<'_>> = Vec::new();
    // Where the next range lies in the landing buffer.
    let mut at = 0u64;
    for (copy_idx, (shadow, ranges)) in dirty.iter().enumerate() {
        let Some((staging, before, size)) = shadow.card_sides() else {
            continue;
        };
        let before = before.filter(|_| had_before.is_none_or(|h| h[copy_idx]));
        // VIcky (`crate::shadow::dense_patch`): the masked patches first,
        // so that a range noted after a page (newer bytes of the CPU's
        // side) goes over it.
        let patched = match (patched_of(shadow), &work.patch) {
            (Some((_, own, spans)), Some((root, pso))) => {
                // SAFETY: the caller's.
                unsafe { record_card_patches(list, root, pso, &shadow.buffer, own) };
                Some(spans)
            }
            _ => None,
        };
        for &(a, b) in ranges {
            let (source, offset) = source.map_or((staging, a as u64), |buffer| (buffer, at));
            // SAFETY: the caller's (live buffers, the ranges in them).
            unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, offset, (b - a) as u64) };
            at += (b - a) as u64;
            crate::shadow::CARD_STATS[0].fetch_add((b - a) as u64, Relaxed);
        }
        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Relaxed);
        crate::census::sent(shadow.census(), ranges.iter().map(|&(a, b)| (b - a) as u64).sum(), ranges.len() as u64);
        let Some(before) = before else {
            continue;
        };
        // No twin (it cost the card the copy's size again, 399 MB in run
        // 75): `before` holds a 128-bit hash of each 64 KiB piece. The
        // pieces just sent up are hashed again, all of them the first
        // time; the compare after the lists hashes the declared pieces and
        // flags those whose hash is another. (A patched copy is in that
        // state too.)
        let runs: Vec<crate::shadow::CardSpan> = if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
            vec![shadow.card_run(0, usize::MAX)]
        } else {
            // The patched pages' pieces are hashed again too.
            ranges.iter().chain(patched.into_iter().flatten()).map(|&(a, b)| shadow.card_run(a, b)).collect()
        };
        let hash = Hash { shadow, before, size, barrier: !ranges.is_empty() || patched.is_some(), runs };
        if batched {
            hashes.push(hash);
        } else {
            // SAFETY: the caller's.
            unsafe {
                if hash.barrier {
                    list.ResourceBarrier(&[to_read(&hash)]);
                }
                bind(list, work);
                record_hash(list, hash);
            }
        }
    }
    if !hashes.is_empty() {
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = hashes.iter().filter(|h| h.barrier).map(to_read).collect();
        // SAFETY: the caller's.
        unsafe {
            if !barriers.is_empty() {
                list.ResourceBarrier(&barriers);
            }
            bind(list, work);
            for hash in hashes {
                record_hash(list, hash);
            }
        }
    }
    able.then_some(batched)
}

/// A copy's card side, from the copy destination state to be read.
fn to_read(hash: &Hash<'_>) -> D3D12_RESOURCE_BARRIER {
    transition(&hash.shadow.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
}

/// The hash pipeline bound, with what all its passes share.
///
/// # Safety
/// An open list.
unsafe fn bind(list: &ID3D12GraphicsCommandList, work: &CardWork) {
    // SAFETY: an open list; the pipeline's own objects.
    unsafe {
        list.SetComputeRootSignature(&work.root);
        list.SetPipelineState(&work.pso);
        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
    }
}

/// A copy's hash passes, the pipeline bound ([`bind`]).
///
/// # Safety
/// An open list; live buffers.
unsafe fn record_hash(
    list: &ID3D12GraphicsCommandList,
    hash: Hash<'_>,
) {
    let Hash { shadow, before, size, runs, .. } = hash;
    // The same pieces in fewer passes (`rehash_runs`).
    let runs = if rehash_runs() { crate::shadow::joined_piece_runs(runs) } else { runs };
    CARD_PASSES[0].fetch_add(runs.len() as u64, Relaxed);
    CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Relaxed);
    // SAFETY: an open list; live buffers.
    unsafe {
        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
        for run in runs {
            // The bytes hashed: as the compare takes them
            // (`VICTORY_CARD_HASH_LEN`, `Shadow::card_hashed_len`).
            let constants = [run.first, run.skew, shadow.card_hashed_len(size) as u32, run.pieces, 0, 0];
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(run.pieces.div_ceil(64), 1, 1);
        }
    }
}

/// Whether the plans keep their list's order for the check's counts.
pub(super) fn checking() -> bool {
    mode().1
}

/// `check`: a plan's compare results (`differs`, the compare's dwords) are
/// read: its pieces compared, and those flagged as written by shaders, for
/// the order its send-and-hash list was recorded in (`CardPlan::order`).
pub(super) fn results(plan: &CardPlan, differs: &[u32]) {
    let Some(batched) = plan.order else {
        return;
    };
    let (compared, flagged) = tally(plan.ranges.iter().filter(|r| r.compared).map(|r| (r.at, r.span.pieces)), differs);
    let at = ORDER + 3 * usize::from(batched);
    COUNT[at].fetch_add(1, Relaxed);
    COUNT[at + 1].fetch_add(compared, Relaxed);
    COUNT[at + 2].fetch_add(flagged, Relaxed);
}

/// Of compared ranges (first dword, pieces): pieces, and those whose dword
/// in `differs` is set. Pure.
fn tally(ranges: impl Iterator<Item = (u32, u32)>, differs: &[u32]) -> (u64, u64) {
    let (mut compared, mut flagged) = (0, 0);
    for (first, pieces) in ranges {
        compared += u64::from(pieces);
        flagged += (first..first + pieces).filter(|&d| differs.get(d as usize).is_some_and(|&v| v != 0)).count() as u64;
    }
    (compared, flagged)
}

/// Once a frame-rate line, with the switch set: per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !(CARD_SYNC_BATCH.set() || CARD_SYNC_BATCH.check()) {
        return;
    }
    let c: Vec<u64> = COUNT.iter().map(|n| n.swap(0, Relaxed)).collect();
    tracing::info!("{}", text(&c, frames, CARD_SYNC_BATCH.said()));
}

/// [`line`]'s text.
fn text(c: &[u64], frames: f64, said: &str) -> String {
    let frames = frames.max(1.0);
    let check = if said == "check" {
        let order = |batched: usize| {
            let at = ORDER + 3 * batched;
            format!(
                "{:.2} flagged per 100 pieces compared ({} plans, {} pieces)",
                100.0 * c[at + 2] as f64 / c[at + 1].max(1) as f64,
                c[at],
                c[at + 1]
            )
        };
        format!("; check, flagged by the compare: copy by copy {}, in three steps {}", order(0), order(1))
    } else {
        String::new()
    };
    format!(
        "the card's send-and-hash lists (VICTORY_CARD_SYNC_BATCH {said}; structural stage 6), per frame: {:.1} could go in three \
         steps ({MIN_HOLDERS} copies hashed or more, none twice), {:.1} did{check}",
        c[ABLE] as f64 / frames,
        c[BATCHED] as f64 / frames,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three steps only with four distinct copies hashed after a copy, and
    /// never with a copy listed twice.
    #[test]
    fn three_steps_need_four_hashed_copies_none_twice() {
        assert!(batchable(&[(1, true), (2, true), (3, true), (4, true)]));
        assert!(batchable(&[(1, true), (2, false), (3, true), (4, true), (5, true)]));
        assert!(!batchable(&[(1, true), (2, true), (3, true), (4, false)]), "three hashed");
        assert!(!batchable(&[(1, true), (2, true), (3, true), (4, true), (2, false)]), "a copy twice");
        assert!(!batchable::<u32>(&[]));
    }

    /// On the software adapter only, as `host::queue2_tests` (it does
    /// nothing unless the host device is the software adapter and the copies
    /// are in the card's memory: `VICTORY_D3D12_WARP=1
    /// VICTORY_CARD_BUFFERS_MIN_MB=1 cargo test -p victory-gpu --features
    /// diagnostics cardsync`): five copies in the card's memory, one
    /// submission a round with a shader per copy that reads the title's new
    /// dword and writes a sum in a range declared as shader-written. Copy by
    /// copy and in three steps, the sums come back into title memory and
    /// nothing else moves.
    #[test]
    fn warp_three_steps_bring_back_what_copy_by_copy_brings_back() {
        use super::super::{WHY_SYNC, compile, host, late, settle_now};
        use windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_FLAG_SOFTWARE;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const ADD: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), UAV(u0)"
cbuffer What : register(b0) { uint to; uint from; uint add; uint spin; };
RWByteAddressBuffer memory : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { memory.Store(to, memory.Load(from) + add + spin * 0u); }
"#;
        let Some(host) = host() else {
            return;
        };
        let software = host
            .adapter
            .as_ref()
            .and_then(|a| {
                // SAFETY: querying the description of a live DXGI adapter.
                unsafe { a.GetDesc1() }.ok()
            })
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        if !software {
            eprintln!("cardsync: skipped, the host device is not the software adapter (VICTORY_D3D12_WARP=1, diagnostics)");
            return;
        }
        const PIECE: usize = 64 << 10;
        const LEN: usize = 4 << 20;
        const COPIES: usize = 5;
        let titles: Vec<*mut u8> = (0..COPIES)
            .map(|_| {
                // SAFETY: a plain allocation of our own.
                unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>()
            })
            .collect();
        assert!(titles.iter().all(|t| !t.is_null()));
        let dword = |c: usize, at: usize| {
            // SAFETY: callers only pass byte offsets within each `LEN`-byte allocation.
            unsafe { titles[c].add(at).cast::<u32>() }
        };
        let mut copies = Vec::new();
        for (c, &title) in titles.iter().enumerate() {
            for i in 0..LEN / 4 {
                // SAFETY: inside the allocation.
                unsafe { dword(c, i * 4).write_volatile(0x5B00_0000 | i as u32) };
            }
            crate::shadow::register(0x51_6000 + c, title as u64, LEN as u64);
            let shadow = crate::shadow::find(title as u64, LEN as u64).expect("a host copy");
            if !shadow.carded() {
                eprintln!("cardsync: skipped, the copies are not in the card's memory (VICTORY_CARD_BUFFERS_MIN_MB=1)");
                return;
            }
            copies.push(shadow);
        }
        let code = compile(ADD, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("the test's shader");
        // SAFETY: the shader's own root signature; plain creation.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).expect("a root signature");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .expect("a pipeline");
            (root, pso)
        };
        let from = |k: usize| (1 + k) * PIECE + 4 * k + 64;
        let to = |k: usize| (30 + k) * PIECE + 8 * k + 128;
        let value = |c: usize, k: usize| 0x0100_0000 + 0x1000 * k as u32 + 0x10 * c as u32 + 7;
        let batched_before = COUNT[BATCHED].load(Relaxed);
        let mut lists = Vec::new();
        let mut k = 0;
        for batched in [false, true] {
            TEST_MODE.set(Some((batched, false)));
            for _ in 0..3 {
                let list = host.new_list().expect("a host list");
                for (c, shadow) in copies.iter().enumerate() {
                    // SAFETY: inside the allocation.
                    unsafe { dword(c, from(k)).write_volatile(value(c, k)) };
                    shadow.refresh(&list, titles[c] as u64, LEN as u64);
                    shadow.gpu_writes(&list, (titles[c] as usize + (30 + k) * PIECE) as u64, PIECE as u64);
                    // SAFETY: an open list; the copy's buffer, with unordered
                    // access; the shader's own root signature.
                    unsafe {
                        list.list.SetComputeRootSignature(&root);
                        list.list.SetPipelineState(&pso);
                        let constants = [to(k) as u32, from(k) as u32, c as u32, 0];
                        list.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                        list.list.SetComputeRootUnorderedAccessView(1, shadow.buffer.GetGPUVirtualAddress());
                        list.list.Dispatch(1, 1, 1);
                    }
                }
                list.close();
                if late() {
                    host.execute_own(&list);
                } else {
                    host.execute(&[&list]);
                }
                lists.push(list);
                k += 1;
            }
            settle_now(WHY_SYNC);
        }
        TEST_MODE.set(None);
        assert!(COUNT[BATCHED].load(Relaxed) > batched_before, "no list went in three steps");
        for c in 0..COPIES {
            for round in 0..k {
                // SAFETY: inside the allocation.
                let (sum, kept) = unsafe { (dword(c, to(round)).read_volatile(), dword(c, from(round)).read_volatile()) };
                assert_eq!(kept, value(c, round), "copy {c}, round {round}: the title's own dword changed");
                assert_eq!(sum, value(c, round) + c as u32, "copy {c}, round {round}: the shader's sum did not come back");
            }
            let touched: std::collections::HashSet<usize> = (0..k).flat_map(|r| [from(r), to(r)]).collect();
            for i in (0..LEN / 4).filter(|i| !touched.contains(&(i * 4))) {
                // SAFETY: inside the allocation.
                let got = unsafe { dword(c, i * 4).read_volatile() };
                assert_eq!(got, 0x5B00_0000 | i as u32, "copy {c}: dword {i} of title memory changed");
            }
        }
        drop(lists);
    }

    /// Pieces compared and flagged per range of dwords; a dword past the
    /// results is not flagged.
    #[test]
    fn the_check_counts_pieces_flagged_by_the_compare() {
        let differs = [0, 1, 0, 0, 7, 1, 0];
        assert_eq!(tally([(0u32, 2u32), (3, 3)].into_iter(), &differs), (5, 3));
        assert_eq!(tally([(6u32, 3u32)].into_iter(), &differs), (3, 0));
        let mut c = [0u64; 8];
        (c[ABLE], c[BATCHED]) = (40, 20);
        (c[ORDER], c[ORDER + 1], c[ORDER + 2]) = (10, 1000, 25);
        (c[ORDER + 3], c[ORDER + 4], c[ORDER + 5]) = (10, 800, 20);
        let text = text(&c, 10.0, "check");
        assert!(text.contains("4.0 could go in three steps (4 copies hashed or more, none twice), 2.0 did"), "{text}");
        assert!(text.contains("copy by copy 2.50 flagged per 100 pieces compared (10 plans, 1000 pieces), in three steps 2.50"), "{text}");
    }
}
