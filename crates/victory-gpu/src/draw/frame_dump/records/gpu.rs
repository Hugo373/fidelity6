//! VIcky (`VICTORY_DUMP_RECORD=gpu`; off by default): what the GPU itself
//! reads for the draws of chosen material records.
//!
//! A clean run and a broken run of the printed shirt (record BASE 7680)
//! agree in every input the CPU side can see: the record bytes (title, host
//! and card copies), the print textures read back from the card, the vertex
//! streams, the sampler, the layer index counts. But "the host resource a
//! slot shows" is the runtime's bookkeeping (`HostHeap::slot_shown`), not
//! the descriptor that sits in the shader-visible heap when the card runs
//! the draw. This module asks the card.
//!
//! For each draw of a chosen record (`VICTORY_DUMP_RECORD_BASE`, else
//! flags bit 0, as for `card`), in a window, at most once every [`EVERY`]
//! presented frames per record, right after the draw and in the same list
//! (so with the same shader-visible view heap bound), a compute dispatch of
//! ours, one group of [`COORDS`] threads ([`State::gpu_probe`]):
//!
//! - **Texture words** (the head words +0/4/8/12, the print words
//!   +2064+16k, and the decal words +0/+4/+8 of decal entries J and J + 1
//!   as title memory's chain gives them at the draw, where the shader takes
//!   them as texture indices and the title slot holds a 2D texture view;
//!   index 0 names none): (a) through the heap slot the pixel
//!   shader reads, the index as the record holds it with the translator's
//!   heap map (`Lower::heap_remap`: itself below the identity window, the
//!   bitwise not of the map's entry past it) and clamp to the guard slot
//!   (`Shader::heap_handle`) applied on the card, from the map the card
//!   reads; (b) through a fresh view of the host resource the bookkeeping
//!   says the slot shows (`HostHeap::slot_shown`), made as the host makes the
//!   title's view there (`HostHeap::probe_view_at`) in a dynamic slot the
//!   probe holds, written at the list's submission, after the heap sync
//!   ([`submitted`]), so as the card will find the heap. Each side: the
//!   view's width, height and levels, and level 0 and the last level at
//!   [`COORDS`] fixed points spread over each ([`coords`]), loaded as
//!   float4.
//! - **The record** ([`RECORD_WORDS`], 16 dwords: the 12 texture words, the
//!   flags +3600, the first sampler word +2192 and the first colour words
//!   +528 and +656): (a) through table entry `s0+160` as the shader reads
//!   it (a raw buffer through the table's heap slot: the user-data value the
//!   draw's bind gave the table, `State::probe_tables`, plus 640 bytes, over
//!   32), (b) through a fresh raw view of the record's host copy.
//! - **The decal chain** (`form::chain`):
//!   the probe redoes it through the draw's own table slots (the user-data
//!   values the bind gave tables 0 and 1, as for the record): `inst` from
//!   `s1+8`, `e` from `s0+712`, `x` from `s1+0`, J from `s0+656`, and the
//!   200 bytes of entries J and J + 1 of `s0+192`. The CPU compares them
//!   with title memory's chain at the draw and the host copies' at the
//!   submission, and the card's copies of the bytes the host's chain read
//!   are read back with the output.
//!
//! The output (a region of a buffer of ours, [`RING`] probes in the air at
//! most) is copied back at a later present, as the card reads are, and
//! compared on the lines' thread ([`finish`]): `same` when (a) and (b) agree
//! bit for bit in size and texels (the descriptor in the heap is what the
//! bookkeeping says), `differ` when not (the descriptor the card reads views
//! another resource, or another format or range of it). Lines `t:
//! gpu_probe` and `t: decal` ([`finish_decal`]) per probe in
//! `records-<tag>.jsonl`; a `material records gpu:` line every 5 s.
//!
//! The pipeline is ours, compiled once with the system's HLSL compiler at
//! run time (FXC, `cs_5_1`, as the host's other compute programs are): SM
//! 6.6's `ResourceDescriptorHeap[i]` is there two unbounded tables (2D
//! textures, raw buffers) rooted at the bound heap's first slot, which name
//! the same descriptor at the same index. Its root signature is in the
//! source (the host's pattern): [`K_COUNT`] root constants, the output as a
//! root UAV, the two tables (descriptors volatile: the heap sync writes the
//! heap after the list is recorded).
//!
//! shortcut: the probe reads 2D views only; the texture states are the
//! draw's (shader resources stay readable from compute, `draw.rs`
//! `SHADER_RESOURCE`); for an indirect draw, the table offsets are its
//! bind's.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};

use victory_shader::{ResourceType, RootType};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use super::form::{self, Obj, RECORD, Role};
use super::{Job, lock, send};
use crate::descriptor::View;
use crate::descriptor::host::slot_audit::{ProbeView, Seen};
use crate::draw::{State, bake_uploads};
use crate::host::HostList;
use crate::object::This;

/// Presented frames between two probes of one record.
pub(super) const EVERY: u64 = 30;
/// Probes recorded and not read back yet, at most: each holds a region of
/// the output buffer until then.
const RING: usize = 16;
/// Bytes of one probe's output region.
const SLOT_BYTES: u64 = 32 << 10;
/// Texture words probed: the head words and the print words (the record's),
/// then the decal words (+0/+4/+8 of entries J and J + 1).
const RECORD_TEX: usize = 12;
const DECAL_TEX: usize = form::DECALS * form::DECAL_TEXTURES.len();
const WORDS: usize = RECORD_TEX + DECAL_TEX;
/// The print's words: +2064 + 16k.
const PRINT: u32 = 2064;
/// The decal chain's tables, and the dwords of one decal entry.
const TABLES: usize = form::TABLES.len();
const ENTRY_DWORDS: usize = form::DECAL_BYTES / 4;
/// The record's words read through the table: the texture words, the
/// flags, the first sampler word, the first words of the two colour arrays.
pub(super) const RECORD_WORDS: [u32; 16] = [0, 4, 8, 12, 2064, 2080, 2096, 2112, 2128, 2144, 2160, 2176, 3600, 2192, 528, 656];
/// Points read per level, and threads of the probe's one group.
const COORDS: usize = 16;
const NONE: u32 = u32::MAX;
const MAGIC: u32 = 0x5052_4f42;
/// The table entry the pixel shader reads the record through: title root
/// parameter 0, dword 160.
const RECORD_ROOT: u8 = 0;
const RECORD_DWORDS: u32 = 160;
/// Dynamic slots a probe holds for its fresh views: the record's, then one
/// per texture word.
const SCRATCH: u32 = 1 + WORDS as u32;
/// Presents after which a probe whose list was neither submitted nor reset
/// is given up.
const WAIT_PRESENTS: u64 = 64;
const KEYS_MOST: usize = 4096;

// The root constants, by dword.
const K_SEQ: usize = 0;
const K_BASE: usize = 1;
const K_REC_TABLE: usize = 2;
const K_REC_SCRATCH: usize = 3;
const K_REC_DELTA: usize = 4;
const K_WINDOW: usize = 5;
const K_MAP_SLOT: usize = 6;
const K_LIMIT: usize = 7;
const K_MAP_ON: usize = 8;
const K_WORDS: usize = 9;
/// The first of the probe's dynamic slots: the record's fresh view; word
/// w's is the slot `first + 1 + w` ([`scratch_slot`]).
const K_FIRST: usize = 10;
/// 1 when every table of the decal chain has its slot ([`K_TABLES`]): the
/// probe redoes the chain.
const K_DECAL_ON: usize = 11;
/// The chain's table slots, in `form::TABLES`' order, before the clamp.
const K_TABLES: usize = 12;
const K_INDEX: usize = K_TABLES + TABLES;
const K_COUNT: usize = (K_INDEX + WORDS).next_multiple_of(4);
const _: () = assert!(K_COUNT % 4 == 0 && K_COUNT + 2 + 1 + 1 <= 64, "root constants in vectors, within the root signature's 64 dwords");

// The output, by dword.
const O_MAGIC: usize = 0;
const O_SEQ: usize = 1;
const O_REC_SLOT: usize = 2;
const O_REC_A: usize = 4;
const O_REC_B: usize = O_REC_A + RECORD_WORDS.len();
/// The decal chain as the card read it: `inst`, the word of `s0+712`, `x`,
/// J, then the table slots read (after the clamp), then the dwords of
/// entries J and J + 1 (zeros for J < 0).
const O_DEC: usize = 36;
const O_DEC_SLOTS: usize = O_DEC + 4;
const O_DEC_ENTRIES: usize = 48;
const O_WORDS: usize = 128;
/// Per texture word: the slot read, the map entry read, (a)'s width, height
/// and levels, (b)'s, then the texels: side, level (0, last), point, channel.
const WORD_HEAD: usize = 8;
const WORD_DWORDS: usize = WORD_HEAD + 2 * 2 * COORDS * 4;
const OUT_DWORDS: usize = O_WORDS + WORDS * WORD_DWORDS;
const _: () = assert!(
    O_REC_B + RECORD_WORDS.len() <= O_DEC
        && O_DEC_SLOTS + TABLES <= O_DEC_ENTRIES
        && O_DEC_ENTRIES + 2 * ENTRY_DWORDS <= O_WORDS
        && OUT_DWORDS * 4 <= SLOT_BYTES as usize
);

/// The probe's program, after the defines [`source`] puts before it.
const BODY: &str = r#"
cbuffer Probe : register(b0) { uint4 k[K_VECTORS]; };
RWByteAddressBuffer o : register(u0);
// The bound view heap from its first slot: [i] is the descriptor that
// ResourceDescriptorHeap[i] names.
Texture2D<float4> tex[] : register(t0, space1);
ByteAddressBuffer raw[] : register(t0, space2);

// The record's offsets read through the table (RECORD_WORDS).
static const uint REC_OFF[16] = { REC_OFFS };

uint K(uint i) { return k[i >> 2][i & 3]; }

void put(uint at, uint v) { o.Store(at << 2, v); }

// Lower::heap_remap, then Shader::heap_handle's clamp to the guard slot.
uint host_slot(uint index, out uint entry) {
    entry = 0;
    uint host = index;
    if (K(K_MAP_ON) != 0) {
        uint w = K(K_WINDOW);
        uint d = index - w;
        uint at = d < (1u << 30) ? d << 2 : 0xfffffffcu;
        uint e = raw[K(K_MAP_SLOT)].Load(at);
        if (index >= w) {
            entry = e;
            host = ~e;
        }
    }
    return min(host, K(K_LIMIT));
}

// Side `side` of the word at `at`: the view's size and levels, and point
// `c` of level 0 and of the last level.
void texels(uint t, uint at, uint side, uint c) {
    uint w0, h0, n;
    tex[t].GetDimensions(0, w0, h0, n);
    if (c == 0) {
        put(at + 2 + 3 * side, w0);
        put(at + 3 + 3 * side, h0);
        put(at + 4 + 3 * side, n);
    }
    uint last = n > 0 ? n - 1 : 0;
    [unroll] for (uint l = 0; l < 2; l++) {
        uint mip = l == 0 ? 0 : last;
        uint lw, lh, ln;
        tex[t].GetDimensions(mip, lw, lh, ln);
        int3 p = int3(lw * (2 * (c & 3) + 1) / 8, lh * (2 * (c >> 2) + 1) / 8, mip);
        o.Store4((at + WORD_HEAD + ((side * 2 + l) * COORDS + c) * 4) << 2, asuint(tex[t].Load(p)));
    }
}

// Table t of the decal chain at byte `at`, as the pixel shader loads it:
// the table's slot clamped to the guard slot; 0 past the view's end.
uint table_load(uint t, uint at) {
    return raw[min(K(K_TABLES + t), K(K_LIMIT))].Load(at);
}

// The decal chain, as the pixel shader computes it (form::chain): every
// offset a byte offset, in 32-bit arithmetic.
void decals(uint c) {
    uint inst = table_load(T_INST, INST_AT);
    uint e_word = table_load(T_INSTANCES, (inst * 48) | 4);
    uint x = table_load(T_X, X_AT);
    int j = asint(table_load(T_MAP, ((e_word & 0xffff) << 8) + (x << 2)));
    if (c == 0) {
        put(O_DEC, inst);
        put(O_DEC + 1, e_word);
        put(O_DEC + 2, x);
        put(O_DEC + 3, asuint(j));
        for (uint t = 0; t < TABLES; t++) {
            put(O_DEC_SLOTS + t, min(K(K_TABLES + t), K(K_LIMIT)));
        }
    }
    for (uint d = c; d < 2 * ENTRY_DWORDS; d += COORDS) {
        uint n = d / ENTRY_DWORDS;
        uint v = 0;
        if (j >= 0) {
            v = table_load(T_ENTRIES, (uint(j) + n) * ENTRY_BYTES + (d - n * ENTRY_DWORDS) * 4);
        }
        put(O_DEC_ENTRIES + d, v);
    }
}

[RootSignature(RS)]
[numthreads(COORDS, 1, 1)]
void main(uint c : SV_GroupIndex) {
    uint rec = K(K_REC_TABLE);
    uint off = REC_OFF[c];
    if (rec != NONE) {
        put(O_REC_A + c, raw[min(rec, K(K_LIMIT))].Load(K(K_BASE) + off));
    }
    uint scratch = K(K_REC_SCRATCH);
    if (scratch != NONE) {
        put(O_REC_B + c, raw[scratch].Load(K(K_REC_DELTA) + off));
    }
    if (K(K_DECAL_ON) != 0) {
        decals(c);
    }
    uint words = K(K_WORDS);
    for (uint w = 0; w < words; w++) {
        uint index = K(K_INDEX + w);
        if (index == 0) {
            continue;
        }
        uint at = O_WORDS + w * WORD_DWORDS;
        uint entry;
        uint slot = host_slot(index, entry);
        if (c == 0) {
            put(at, slot);
            put(at + 1, entry);
        }
        texels(slot, at, 0, c);
        texels(K(K_FIRST) + 1 + w, at, 1, c);
    }
    if (c == 0) {
        put(O_REC_SLOT, rec == NONE ? NONE : min(rec, K(K_LIMIT)));
        put(O_SEQ, K(K_SEQ));
        put(O_MAGIC, MAGIC);
    }
}
"#;

/// The probe's source: the layout's numbers as defines, then [`BODY`].
fn source() -> String {
    let rec_offs: Vec<String> = RECORD_WORDS.iter().map(|at| format!("{at}u")).collect();
    let defines: Vec<(&str, String)> = vec![
        (
            "RS",
            format!(
                "\"RootConstants(num32BitConstants={K_COUNT}, b0), UAV(u0), \
                 DescriptorTable(SRV(t0, space=1, numDescriptors=unbounded, flags=DESCRIPTORS_VOLATILE)), \
                 DescriptorTable(SRV(t0, space=2, numDescriptors=unbounded, flags=DESCRIPTORS_VOLATILE))\""
            ),
        ),
        ("K_SEQ", K_SEQ.to_string()),
        ("K_BASE", K_BASE.to_string()),
        ("K_REC_TABLE", K_REC_TABLE.to_string()),
        ("K_REC_SCRATCH", K_REC_SCRATCH.to_string()),
        ("K_REC_DELTA", K_REC_DELTA.to_string()),
        ("K_WINDOW", K_WINDOW.to_string()),
        ("K_MAP_SLOT", K_MAP_SLOT.to_string()),
        ("K_LIMIT", K_LIMIT.to_string()),
        ("K_MAP_ON", K_MAP_ON.to_string()),
        ("K_WORDS", K_WORDS.to_string()),
        ("K_FIRST", K_FIRST.to_string()),
        ("K_DECAL_ON", K_DECAL_ON.to_string()),
        ("K_TABLES", K_TABLES.to_string()),
        ("K_INDEX", K_INDEX.to_string()),
        ("K_VECTORS", (K_COUNT / 4).to_string()),
        ("REC_OFFS", rec_offs.join(",")),
        ("TABLES", format!("{TABLES}u")),
        ("T_INST", (form::Table::Inst as usize).to_string()),
        ("T_INSTANCES", (form::Table::Instances as usize).to_string()),
        ("T_X", (form::Table::X as usize).to_string()),
        ("T_MAP", (form::Table::Map as usize).to_string()),
        ("T_ENTRIES", (form::Table::Entries as usize).to_string()),
        ("INST_AT", format!("{}u", form::INST_AT)),
        ("X_AT", format!("{}u", form::X_AT)),
        ("ENTRY_BYTES", format!("{}u", form::DECAL_BYTES)),
        ("ENTRY_DWORDS", format!("{ENTRY_DWORDS}u")),
        ("O_MAGIC", O_MAGIC.to_string()),
        ("O_SEQ", O_SEQ.to_string()),
        ("O_REC_SLOT", O_REC_SLOT.to_string()),
        ("O_REC_A", O_REC_A.to_string()),
        ("O_REC_B", O_REC_B.to_string()),
        ("O_DEC", O_DEC.to_string()),
        ("O_DEC_SLOTS", O_DEC_SLOTS.to_string()),
        ("O_DEC_ENTRIES", O_DEC_ENTRIES.to_string()),
        ("O_WORDS", O_WORDS.to_string()),
        ("WORD_HEAD", WORD_HEAD.to_string()),
        ("WORD_DWORDS", WORD_DWORDS.to_string()),
        ("COORDS", COORDS.to_string()),
        ("MAGIC", format!("{MAGIC:#x}u")),
        ("NONE", format!("{NONE:#x}u")),
    ];
    let mut s: String = defines.iter().map(|(name, value)| format!("#define {name} {value}\n")).collect();
    s.push_str(BODY);
    s
}

/// `D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES`.
const UNBOUNDED_TABLES: u32 = 1 << 20;

/// The probe's program compiled (with its root signature inside).
fn compile() -> windows::core::Result<Vec<u8>> {
    let source = source();
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory-record-probe"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            UNBOUNDED_TABLES,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe { std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize()) };
            tracing::warn!("material records gpu: the probe does not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    Ok(unsafe { std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()) }.to_vec())
}

/// The probe's root signature and pipeline.
struct Probe {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Probe {}
// SAFETY: as above.
unsafe impl Sync for Probe {}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Probe> {
    let code = compile()?;
    // SAFETY: the shader's own root signature; plain creation calls.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })?;
        Ok(Probe { root, pso })
    }
}

/// The probe on the host device, made once.
fn probe() -> Option<&'static Probe> {
    static PROBE: OnceLock<Option<Probe>> = OnceLock::new();
    PROBE
        .get_or_init(|| {
            let host = crate::host::host()?;
            match make_for(&host.device) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "material records gpu: no probe pipeline, nothing probed");
                    None
                }
            }
        })
        .as_ref()
}

/// The output buffer: [`RING`] regions of [`SLOT_BYTES`], on the card,
/// written by the probes (promoted from the common state every list leaves
/// a buffer in) and copied back from.
struct Out {
    buffer: ID3D12Resource,
    gpu: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Out {}
// SAFETY: as above.
unsafe impl Sync for Out {}

fn uav_buffer(device: &ID3D12Device, bytes: u64) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)? };
    buffer.ok_or_else(windows::core::Error::empty)
}

fn out() -> Option<&'static Out> {
    static OUT: OnceLock<Option<Out>> = OnceLock::new();
    OUT.get_or_init(|| {
        let host = crate::host::host()?;
        match uav_buffer(&host.device, RING as u64 * SLOT_BYTES) {
            // SAFETY: a live buffer.
            Ok(buffer) => Some(Out { gpu: unsafe { buffer.GetGPUVirtualAddress() }, buffer }),
            Err(e) => {
                tracing::warn!(error = %e, "material records gpu: no output buffer, nothing probed");
                None
            }
        }
    })
    .as_ref()
}

/// Records the probe with constants `k` into `l`: its output at `out`, the
/// tables at `heap`.
///
/// # Safety
/// An open list whose bound view heap starts at `heap`; `out` the address
/// of [`SLOT_BYTES`] bytes of a buffer that allows unordered access, in the
/// common or unordered-access state.
unsafe fn record_probe(l: &ID3D12GraphicsCommandList, p: &Probe, k: &[u32; K_COUNT], out: u64, heap: D3D12_GPU_DESCRIPTOR_HANDLE) {
    // SAFETY: as the function's.
    unsafe {
        l.SetComputeRootSignature(&p.root);
        l.SetPipelineState(&p.pso);
        l.SetComputeRoot32BitConstants(0, K_COUNT as u32, k.as_ptr().cast(), 0);
        l.SetComputeRootUnorderedAccessView(1, out);
        l.SetComputeRootDescriptorTable(2, heap);
        l.SetComputeRootDescriptorTable(3, heap);
        l.Dispatch(1, 1, 1);
    }
}

// ---------------------------------------------------------------------
// Pure parts.

/// The texture words probed, in the output's order: the record's +0, +4,
/// +8, +12, then +2064 + 16k for k = 0 to 7 (offsets into the record);
/// then the decal words +0/+4/+8 of entry J, then of entry J + 1 (offsets
/// into the entry). Pure, for testing.
pub(super) fn probe_words() -> [(u32, Role); WORDS] {
    let head = form::HEAD.len();
    std::array::from_fn(|i| {
        if i < head {
            let at = form::HEAD[i];
            (at, if at == 0 { Role::Selector } else { Role::Head })
        } else if i < RECORD_TEX {
            let k = (i - head) as u32;
            (PRINT + form::STEP * k, Role::Layer(k as u8))
        } else {
            let d = i - RECORD_TEX;
            let per = form::DECAL_TEXTURES.len();
            (form::DECAL_TEXTURES[d % per], Role::Decal((d / per) as u8))
        }
    })
}

/// A probed word as the 5-second line names it: `+2064`, or `d1+8` (entry
/// J + 1's +8).
fn word_label((at, role): (u32, Role)) -> String {
    match role.decal() {
        Some(n) => format!("d{n}+{at}"),
        None => format!("+{at}"),
    }
}

/// The dynamic slot of word `w`'s fresh view, for a probe whose slots
/// begin at `first` (the record's fresh view). Pure, for testing.
pub(super) fn scratch_slot(first: u32, w: usize) -> u32 {
    first + 1 + w as u32
}

/// The points read of a level of `w` by `h` texels, as the probe computes
/// them: a 4 by 4 grid at the eighths 1, 3, 5, 7 of each side (rounded
/// down). Pure, for testing.
pub(super) fn coords(w: u32, h: u32) -> [(u32, u32); COORDS] {
    std::array::from_fn(|c| {
        let (i, j) = (c as u32 & 3, c as u32 >> 2);
        (w * (2 * i + 1) / 8, h * (2 * j + 1) / 8)
    })
}

/// The heap slot a table's entry at `dwords` is read from, for a table
/// whose user-data value is `value` (the byte offset of its first
/// descriptor, 32 bytes each): as translated shaders compute it, before the
/// clamp to the guard slot. Pure, for testing.
pub(super) fn table_slot(value: u32, dwords: u32) -> u32 {
    value.wrapping_add(dwords * 4) >> 5
}

/// The slot the card should read for a title slot whose host slot is
/// `host` (none: the guard slot) under clamp `limit` ([`NONE`]: none).
/// Pure, for testing.
pub(super) fn expected_slot(host: Option<u32>, limit: u32) -> u32 {
    host.unwrap_or(NONE).min(limit)
}

/// What a probe's constants are made from.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Setup {
    pub(super) seq: u32,
    pub(super) base: u32,
    /// The record's table slot (none: not probed).
    pub(super) table: Option<u32>,
    /// The first of the probe's dynamic slots, and whether the record's
    /// fresh view is made there (with the record's offset in it).
    pub(super) first: u32,
    pub(super) record_view: bool,
    pub(super) delta: u32,
    /// The translator's heap map (identity window, map slot) and clamp
    /// (0: none).
    pub(super) map: Option<(u32, u32)>,
    pub(super) limit: u32,
    /// The decal chain's table slots (`form::TABLES`' order; none: not all
    /// noted, and the chain is not redone).
    pub(super) tables: Option<[u32; TABLES]>,
}

/// The root constants of a probe of record `record` (its bytes from BASE)
/// with the decal words' indices `decals` (0: not probed). A word of index
/// 0 is not read. Pure, for testing.
pub(super) fn constants(s: &Setup, record: &[u8], decals: &[u32; DECAL_TEX]) -> [u32; K_COUNT] {
    let mut k = [0u32; K_COUNT];
    k[K_SEQ] = s.seq;
    k[K_BASE] = s.base;
    k[K_REC_TABLE] = s.table.unwrap_or(NONE);
    k[K_REC_SCRATCH] = if s.record_view { s.first } else { NONE };
    k[K_REC_DELTA] = s.delta;
    if let Some((window, slot)) = s.map {
        (k[K_WINDOW], k[K_MAP_SLOT], k[K_MAP_ON]) = (window, slot, 1);
    }
    k[K_LIMIT] = if s.limit == 0 { NONE } else { s.limit };
    k[K_WORDS] = WORDS as u32;
    k[K_FIRST] = s.first;
    k[K_DECAL_ON] = u32::from(s.tables.is_some());
    k[K_TABLES..K_TABLES + TABLES].copy_from_slice(&s.tables.unwrap_or([NONE; TABLES]));
    for (w, &(at, role)) in probe_words().iter().enumerate() {
        k[K_INDEX + w] = match role.decal() {
            Some(_) => decals[w - RECORD_TEX],
            None => form::word(record, at).unwrap_or(0),
        };
    }
    k
}

/// One side of a texture word as the probe read it: the view's width,
/// height and levels, and per level read (0, the last) the points' texels
/// as their bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Side {
    pub(super) dims: [u32; 3],
    pub(super) texels: [[[u32; 4]; COORDS]; 2],
}

impl Side {
    /// The cheap hash of its size and texels.
    fn hash(&self) -> u64 {
        let mut bytes = Vec::with_capacity(12 + 2 * COORDS * 16);
        for d in self.dims {
            bytes.extend_from_slice(&d.to_le_bytes());
        }
        for t in self.texels.iter().flatten().flatten() {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        form::quick(&bytes)
    }

    /// The last level's index (0 for a view with none).
    fn last(&self) -> u32 {
        self.dims[2].saturating_sub(1)
    }
}

/// A texture word's output: the slot (a) read, the map entry it read
/// there, and both sides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WordOut {
    pub(super) slot: u32,
    pub(super) entry: u32,
    pub(super) a: Side,
    pub(super) b: Side,
}

/// A probe's output region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Output {
    pub(super) magic: u32,
    pub(super) seq: u32,
    pub(super) record_slot: u32,
    pub(super) record_a: [u32; 16],
    pub(super) record_b: [u32; 16],
    /// The decal chain as the card read it (when the probe redid it):
    /// `inst`, the word of `s0+712`, `x`, J; the table slots it read; the
    /// entries' bytes.
    pub(super) chain: [u32; 4],
    pub(super) chain_slots: [u32; TABLES],
    pub(super) entries: [u8; form::DECALS * form::DECAL_BYTES],
    pub(super) words: Vec<WordOut>,
}

impl Output {
    /// The decal chain the card read.
    pub(super) fn gpu_chain(&self) -> form::Chain {
        let [inst, e_word, x, j] = self.chain;
        let j = j as i32;
        form::Chain { inst, e_word, x, j, entries: (j >= 0).then_some(self.entries) }
    }
}

/// The output region `bytes`, read as the probe lays it out. Pure, for
/// testing.
pub(super) fn parse(bytes: &[u8]) -> Option<Output> {
    if bytes.len() < OUT_DWORDS * 4 {
        return None;
    }
    let d = |i: usize| u32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]]);
    let side = |at: usize, s: usize| Side {
        dims: [d(at + 2 + 3 * s), d(at + 3 + 3 * s), d(at + 4 + 3 * s)],
        texels: std::array::from_fn(|l| {
            std::array::from_fn(|c| std::array::from_fn(|ch| d(at + WORD_HEAD + ((s * 2 + l) * COORDS + c) * 4 + ch)))
        }),
    };
    let mut entries = [0u8; form::DECALS * form::DECAL_BYTES];
    entries.copy_from_slice(&bytes[O_DEC_ENTRIES * 4..O_DEC_ENTRIES * 4 + form::DECALS * form::DECAL_BYTES]);
    Some(Output {
        magic: d(O_MAGIC),
        seq: d(O_SEQ),
        record_slot: d(O_REC_SLOT),
        record_a: std::array::from_fn(|i| d(O_REC_A + i)),
        record_b: std::array::from_fn(|i| d(O_REC_B + i)),
        chain: std::array::from_fn(|i| d(O_DEC + i)),
        chain_slots: std::array::from_fn(|i| d(O_DEC_SLOTS + i)),
        entries,
        words: (0..WORDS)
            .map(|w| {
                let at = O_WORDS + w * WORD_DWORDS;
                WordOut { slot: d(at), entry: d(at + 1), a: side(at, 0), b: side(at, 1) }
            })
            .collect(),
    })
}

/// What a texture word comes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum V {
    /// (a) and (b) agree bit for bit: the descriptor the card reads is the
    /// one the bookkeeping says.
    Same,
    /// They do not (`why` says where first).
    Differ,
    /// No fresh view could be made (the bookkeeping shows nothing, or no
    /// 2D view): (a) alone.
    NoB,
    /// The probe did not run (or its region was written by another).
    NotRun,
    /// Index 0: no texture.
    None,
}

impl V {
    pub(super) fn name(self) -> &'static str {
        match self {
            V::Same => "same",
            V::Differ => "differ",
            V::NoB => "no-b",
            V::NotRun => "not-run",
            V::None => "none",
        }
    }
}

/// The verdict on a texture word naming `index`, from a probe that `ran`,
/// with (b) made or not: and where (a) and (b) part first. Pure, for
/// testing.
pub(super) fn verdict(ran: bool, index: u32, b_made: bool, w: &WordOut) -> (V, &'static str) {
    if index == 0 {
        return (V::None, "index 0 names no texture");
    }
    if !ran {
        return (V::NotRun, "the probe's region does not hold its output");
    }
    if !b_made {
        return (V::NoB, "no fresh view: (a) alone");
    }
    if w.a.dims != w.b.dims {
        return (V::Differ, "the views' sizes or levels");
    }
    if w.a.texels[0] != w.b.texels[0] {
        return (V::Differ, "level 0");
    }
    if w.a.texels[1] != w.b.texels[1] {
        return (V::Differ, "the last level");
    }
    (V::Same, "")
}

/// Whether the output is the probe `seq`'s. Pure, for testing.
pub(super) fn ran(o: &Output, seq: u32) -> bool {
    o.magic == MAGIC && o.seq == seq
}

/// Where a title slot lies against the heap map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// Below the identity window: the host slot is the index itself.
    Below,
    /// Past it, with a slot of the pool.
    Pool,
    /// Past it, with no host slot: shaders read the guard slot.
    Guard,
}

impl Place {
    pub(super) fn name(self) -> &'static str {
        match self {
            Place::Below => "below the window",
            Place::Pool => "past the window: a pool slot",
            Place::Guard => "past the window: the guard slot",
        }
    }
}

/// Where title slot `index` lies, for a heap map whose identity window
/// ends at `window` (none: no map) and a host slot `host` (none: it has
/// none). Pure, for testing.
pub(super) fn place(index: u32, window: Option<u32>, host: Option<u32>) -> Option<Place> {
    let window = window?;
    Some(if index < window {
        Place::Below
    } else if host.is_some() {
        Place::Pool
    } else {
        Place::Guard
    })
}

// ---------------------------------------------------------------------
// The switch, the counts.

/// Whether `VICTORY_DUMP_RECORD=gpu` asks for the probes.
pub(super) fn on() -> bool {
    super::reading() && super::asked().gpu
}

/// Whether a bind notes its tables' offsets now (a probe may be due).
pub(super) fn noting() -> bool {
    on() && super::window_frame().is_some()
}

#[derive(Clone, Copy)]
enum C {
    Asked,
    Read,
    NotRun,
    Skipped,
    RingFull,
    NoSlots,
    NoPipeline,
    NoHeap,
    NoBase,
    NoView,
    NotRead,
    Reset,
    Late,
    ReadFailed,
    RecSame,
    RecDiffer,
    RecAlone,
    RecNone,
    RecHost,
    WordSame,
    WordDiffer,
    WordNoB,
    SlotDiffers,
    // The decal chain (`t: decal` lines).
    DecalLines,
    DecalNotProbed,
    DecalNone,
    DecalSome,
    DecalTitleHost,
    DecalHostGpu,
    DecalTitleGpu,
    DecalHostCard,
    DecalWordSame,
    DecalWordDiffer,
    DecalWordNoB,
    DecalWordUnmade,
    DecalWordPast,
    DecalWordPool,
    DecalWordGuard,
    DecalWordSkipped,
}

static COUNTS: [AtomicU64; 39] = [const { AtomicU64::new(0) }; 39];
/// Per texture word: same, differ, no fresh view.
static BY_WORD: [[AtomicU64; 3]; WORDS] = [const { [const { AtomicU64::new(0) }; 3] }; WORDS];

fn count(c: C, by: u64) {
    COUNTS[c as usize].fetch_add(by, Relaxed);
}

fn counted(c: C) -> u64 {
    COUNTS[c as usize].load(Relaxed)
}

// ---------------------------------------------------------------------
// Recording.

/// The output regions taken.
static RING_TAKEN: Mutex<[bool; RING]> = Mutex::new([false; RING]);

fn take_ring() -> Option<usize> {
    let mut r = lock(&RING_TAKEN);
    let i = r.iter().position(|t| !t)?;
    r[i] = true;
    Some(i)
}

fn free_ring(i: usize) {
    if let Some(t) = lock(&RING_TAKEN).get_mut(i) {
        *t = false;
    }
}

/// By record (view address, BASE): the frame of its last probe.
static KEYS: LazyLock<Mutex<HashMap<(u64, u32), u64>>> = LazyLock::new(Mutex::default);
static SEQ: AtomicU32 = AtomicU32::new(1);

/// A probe recorded in a list, waiting for the list's submission.
struct Ask {
    seq: u32,
    ring: usize,
    frame: u64,
    presented: u64,
    key: String,
    ps: String,
    base: u32,
    /// The record view (`s0+160`), its address and length; the record's
    /// address and the bytes of it in the view.
    view: View,
    view_addr: u64,
    view_len: u64,
    addr: u64,
    in_view: usize,
    /// The title view heap (its object), its host heap's identity, the
    /// first of the probe's dynamic slots.
    heap: usize,
    host_id: u64,
    first: u32,
    /// The stage that reads the record and the table's user-data value it
    /// was given (none: not noted).
    stage: Option<usize>,
    table_value: Option<u32>,
    k: [u32; K_COUNT],
    /// The record's words ([`RECORD_WORDS`]) in title memory at the draw.
    title_words: [u32; 16],
    /// The decal chain's tables (entries and views, `form::TABLES`' order)
    /// and title memory's chain, at the draw (none: the draw's shaders read
    /// no decal table); why the probe does not redo the chain, if it does
    /// not.
    chain_tables: Vec<(form::Entry, Option<View>)>,
    title_chain: Option<Result<form::Chain, &'static str>>,
    chain_note: &'static str,
}

/// The decal tables of `v` (`form::TABLES`' order) as `super::chains`
/// takes them.
fn tables_of(v: &[(form::Entry, Option<View>)]) -> Option<super::Tables<'_>> {
    (v.len() == TABLES).then(|| std::array::from_fn(|i| (&v[i].0, v[i].1.as_ref())))
}

/// Whether title slot `index` of `heap` holds a view the probe may read as
/// a 2D texture: a texture view of dimension 2D, or a texture's own view.
fn texture_2d(heap: &crate::descriptor::Heap, index: u32) -> bool {
    const TEXTURE2D: u32 = 4;
    let Some(view) = heap.handle(index).and_then(crate::descriptor::view) else {
        return false;
    };
    if !crate::descriptor::host::is_texture_view(&view) {
        return false;
    }
    match &view {
        View::Shader(_, Some(d)) => d[1] == TEXTURE2D,
        View::Placed(_, _, d) => d[1] == TEXTURE2D,
        View::Shader(_, None) => true,
        _ => false,
    }
}

static PENDING: LazyLock<Mutex<HashMap<usize, Vec<Ask>>>> = LazyLock::new(Mutex::default);
static ANY_PENDING: AtomicBool = AtomicBool::new(false);

impl State {
    /// `VICTORY_DUMP_RECORD=gpu`: after a draw the host recorded in `list`,
    /// the probe of its record if it is chosen and due, recorded right after
    /// the draw; the graphics pipeline set again after it, the compute root
    /// signature marked as not the title's. Its fresh views are made at the
    /// list's submission ([`submitted`]).
    pub(crate) fn gpu_probe(&mut self, list: &HostList) {
        if !on() {
            return;
        }
        // This draw's bind's table offsets, used once: a bind that noted
        // none (at a window's edge) leaves nothing for a later probe.
        let tables = std::mem::take(&mut self.probe_tables);
        let Some(frame) = super::window_frame() else {
            return;
        };
        if let Err(Some(c)) = self.probe_after(list, frame, &tables) {
            count(c, 1);
            count(C::Skipped, 1);
        }
    }

    fn probe_after(&mut self, list: &HostList, frame: u64, tables: &[(u8, u8, u32)]) -> Result<(), Option<C>> {
        let p = crate::pipeline::host_pipeline(self.pipeline as This).ok_or(None)?;
        if p.compute {
            return Err(None);
        }
        let (vs, ps, _) = super::super::shaders(p);
        if !super::asked().vs.iter().any(|v| vs.starts_with(v.as_str())) {
            return Err(None);
        }
        let (consts, _) = self.record_entry(p, "s1+56", (1, 56), 32);
        let base = consts.words.get(super::BASE_WORD).copied().ok_or(Some(C::NoBase))?;
        let bases = &super::asked().bases;
        if !bases.is_empty() && !bases.contains(&base) {
            return Err(None);
        }
        let (entry, view) = self.record_entry(p, "s0+160", (u32::from(RECORD_ROOT), RECORD_DWORDS), 0);
        let view = view.filter(|_| entry.kind == "buffer").ok_or(Some(C::NoView))?;
        let (view_addr, view_len) = (entry.addr, entry.len);
        let due = {
            let keys = lock(&KEYS);
            match keys.get(&(view_addr, base)) {
                Some(&at) => frame >= at + EVERY,
                None => keys.len() < KEYS_MOST,
            }
        };
        if !due {
            return Err(None);
        }
        let addr = view_addr + u64::from(base);
        // The shaders read zeros past the view's end.
        let in_view = view_len.saturating_sub(u64::from(base)).min(RECORD as u64) as usize;
        let mut record = vec![0u8; RECORD];
        if in_view > 0 && !crate::host::read_into(addr as *const u8, &mut record[..in_view]) {
            return Err(Some(C::NotRead));
        }
        if !form::base_chosen(bases, base, form::word(&record, form::FLAGS)) {
            return Err(None);
        }
        lock(&KEYS).insert((view_addr, base), frame);
        let heap_at = self.heaps.iter().copied().find(|&h| h != 0 && !crate::descriptor::heap(h as This).samplers()).ok_or(Some(C::NoHeap))?;
        let heap = crate::descriptor::heap(heap_at as This);
        let host = heap.host().ok_or(Some(C::NoHeap))?;
        let (pipe, out) = probe().zip(out()).ok_or(Some(C::NoPipeline))?;
        // The stage that reads the record (the pixel shader), and the
        // table offset its bind gave it.
        let stage = p.stages.iter().rposition(|s| {
            s.translated().used.iter().any(|u| {
                u.root == RootType::Table && u.kind != ResourceType::Sampler && u.slot == RECORD_ROOT && u.table_offset_dwords == RECORD_DWORDS
            })
        });
        let table_value = stage
            .and_then(|si| tables.iter().find(|&&(s, slot, _)| usize::from(s) == si && slot == RECORD_ROOT))
            .map(|&(_, _, v)| v);
        // The decal chain: its tables as the draw found them, title
        // memory's chain now, and the slots the stage that reads each table
        // reads it through (from the table offsets its bind gave it).
        let chain_tables: Vec<(form::Entry, Option<View>)> = form::TABLES
            .iter()
            .map(|t| {
                let (root, dwords) = t.entry();
                self.record_entry(p, t.label(), (u32::from(root), dwords), 0)
            })
            .collect();
        let title_chain = tables_of(&chain_tables).and_then(|t| super::chain_side(&t, false));
        let mut slots = [NONE; TABLES];
        let mut noted = true;
        for (slot, t) in slots.iter_mut().zip(form::TABLES) {
            let (root, dwords) = t.entry();
            let reader = p.stages.iter().rposition(|s| {
                s.translated().used.iter().any(|u| {
                    u.root == RootType::Table && u.kind != ResourceType::Sampler && u.slot == root && u.table_offset_dwords == dwords
                })
            });
            match reader.and_then(|si| tables.iter().find(|&&(s, r, _)| usize::from(s) == si && r == root)) {
                Some(&(_, _, value)) => *slot = table_slot(value, dwords),
                None => noted = false,
            }
        }
        let chain_note = match (&title_chain, noted) {
            (None, _) => "not probed: the draw's shaders read no decal table",
            (Some(_), false) => "not probed: a decal table's offset was not noted",
            (Some(_), true) => "",
        };
        // The decal words probed: those the shader takes as texture indices
        // in title memory's chain, whose title slot holds a 2D texture view
        // (others are not read as textures).
        let decal_index: [u32; DECAL_TEX] = match &title_chain {
            Some(Ok(c)) => form::decal_words(c).map(|w| if w.index != 0 && texture_2d(heap, w.index) { w.index } else { 0 }),
            _ => [0; DECAL_TEX],
        };
        // The record's fresh view starts on 16 bytes (a raw view's rule):
        // the record lies `delta` bytes into it.
        let copy = crate::descriptor::host::buffer_copy(&view).map(|c| c.0);
        let delta = copy.as_ref().and_then(|s| s.offset_in(addr).map(|_| (s.offset(addr) % 16) as u32));
        let ring = take_ring().ok_or(Some(C::RingFull))?;
        let Some(first) = host.dynamic(SCRATCH) else {
            free_ring(ring);
            return Err(Some(C::NoSlots));
        };
        self.dynamic.push((std::ptr::from_ref(heap) as usize, host.id(), first, SCRATCH));
        // Null until the submission makes them.
        host.null_raw_at(first);
        for w in 0..WORDS {
            host.make_null(scratch_slot(first, w));
        }
        let seq = SEQ.fetch_add(1, Relaxed);
        let limit = victory_shader::emit::view_heap_limit();
        let setup = Setup {
            seq,
            base,
            table: table_value.map(|v| table_slot(v, RECORD_DWORDS)),
            first,
            record_view: delta.is_some(),
            delta: delta.unwrap_or(0),
            map: victory_shader::emit::view_heap_map(),
            limit,
            tables: (chain_note.is_empty()).then_some(slots),
        };
        let k = constants(&setup, &record, &decal_index);
        // SAFETY: the open list the draw was recorded in, its view heap (the
        // host heap of `heap`) bound by the draw's bind; our region of the
        // output buffer. Then the draw's pipeline again.
        unsafe {
            record_probe(&list.list, pipe, &k, out.gpu + ring as u64 * SLOT_BYTES, host.gpu_handle(0));
            list.list.SetPipelineState(&p.pso);
        }
        self.host_pipeline = p.pso.as_raw() as usize;
        self.host_roots[1] = 0;
        count(C::Asked, 1);
        let ask = Ask {
            seq,
            ring,
            frame,
            presented: crate::queue::presented(),
            key: format!("{view_addr:#x}+{base}"),
            ps,
            base,
            view,
            view_addr,
            view_len,
            addr,
            in_view,
            heap: heap_at,
            host_id: host.id(),
            first,
            stage,
            table_value,
            k,
            title_words: RECORD_WORDS.map(|at| form::word(&record, at).unwrap_or(0)),
            chain_tables,
            title_chain,
            chain_note,
        };
        // (At most [`RING`] wait: each holds an output region.)
        lock(&PENDING).entry(bake_uploads::list_key(list)).or_default().push(ask);
        ANY_PENDING.store(true, Relaxed);
        Ok(())
    }
}

// ---------------------------------------------------------------------
// At the submission: the fresh views.

/// The record's side, at the submission: its host copy and the fresh raw
/// view made of it (offset in the copy's buffer and bytes; or why none),
/// and the words the copy's CPU side holds.
struct RecordFacts {
    copy: Option<form::HostCopy>,
    view: Result<(u64, u64), &'static str>,
    host_words: [Option<u32>; 16],
}

/// A texture word's side, at the submission.
struct WordFacts {
    at: u32,
    role: Role,
    index: u32,
    seen: Option<Seen>,
    /// Its host slot and map entries (the pool's, the mapped buffer's).
    host_slot: Option<u32>,
    entries: Option<(u32, u32)>,
    /// The resource the slot shows, the texture's own copy (interface
    /// pointers; 0: none), and the fresh view made of the first.
    shown: usize,
    own: usize,
    view: Result<ProbeView, &'static str>,
}

/// The bytes of the decal chain the card's copies are read for (the host
/// chain's reads, [`spots`]): the dword `inst`, `e`'s word, `x`, J, then
/// entries J and J + 1.
const SPOTS: [&str; 6] = ["inst", "e_word", "x", "j", "entry 0", "entry 1"];

/// Where a spot's card bytes come from.
enum SpotRead {
    /// A copy in the card's memory: read back at its title address.
    Card(std::sync::Arc<crate::shadow::Shadow>, u64),
    /// The copy is not in the card's memory: the card reads the host copy.
    Host,
    /// Not read (why).
    Not(&'static str),
}

/// A spot of the host chain: its table, byte, bytes inside the view, and
/// where the card's bytes come from.
struct Spot {
    table: form::Table,
    at: u32,
    len: usize,
    read: SpotRead,
}

/// The decal chain's side at the submission.
struct DecalFacts {
    /// The chain from title memory and from the host copies (none: the
    /// draw's shaders read no decal table).
    title: Option<Result<form::Chain, &'static str>>,
    host: Option<Result<form::Chain, &'static str>>,
    /// The tables' host copies (their state over the view; none: no copy).
    copies: [Option<form::HostCopy>; TABLES],
    /// The host chain's spots ([`SPOTS`]' order; the entries only for J >=
    /// 0).
    spots: Vec<Spot>,
}

/// The byte and size of each spot the host chain `c` read ([`SPOTS`]'
/// order; the entries only for J >= 0). Pure, for testing.
pub(super) fn spots(c: &form::Chain) -> Vec<(form::Table, u32, usize)> {
    use form::Table::*;
    let mut out = vec![(Inst, form::INST_AT, 4), (Instances, form::e_at(c.inst), 4), (X, form::X_AT, 4), (Map, form::j_at(c.e(), c.x), 4)];
    if c.j >= 0 {
        out.push((Entries, form::entry_at(c.j, 0), form::DECAL_BYTES));
        out.push((Entries, form::entry_at(c.j, 1), form::DECAL_BYTES));
    }
    out
}

/// A probe whose list went to the card, waiting to be read back.
struct Done {
    ask: Ask,
    submitted: u64,
    record: RecordFacts,
    words: Vec<WordFacts>,
    decal: DecalFacts,
}

static READS: Mutex<Vec<Done>> = Mutex::new(Vec::new());

/// After the heap sync of a submission (`super::submitted`), before its
/// lists go to the card: the probes of its lists get their fresh views,
/// made from what the bookkeeping says now.
pub(super) fn submitted(runs: &[&HostList]) {
    if !ANY_PENDING.load(Relaxed) {
        return;
    }
    let asks: Vec<Ask> = {
        let mut pending = lock(&PENDING);
        let out = runs.iter().flat_map(|l| pending.remove(&bake_uploads::list_key(l)).unwrap_or_default()).collect();
        ANY_PENDING.store(!pending.is_empty(), Relaxed);
        out
    };
    for ask in asks {
        let done = fresh_views(ask);
        lock(&READS).push(done);
    }
}

/// At the reset of `list` (`super::reset`): its probes never ran.
pub(super) fn reset(list: &HostList) {
    if !ANY_PENDING.load(Relaxed) {
        return;
    }
    let gone = lock(&PENDING).remove(&bake_uploads::list_key(list)).unwrap_or_default();
    for a in gone {
        free_ring(a.ring);
        count(C::Reset, 1);
    }
}

/// `ask`'s fresh views made in its dynamic slots, and what the bookkeeping
/// says of its slots now.
fn fresh_views(ask: Ask) -> Done {
    let heap = crate::descriptor::heap(ask.heap as This);
    let host = heap.host().filter(|h| h.id() == ask.host_id);
    let mut record = RecordFacts { copy: None, view: Err("no host heap"), host_words: [None; 16] };
    let mut words = Vec::with_capacity(WORDS);
    if let Some(host) = host {
        if let Some((shadow, ..)) = crate::descriptor::host::buffer_copy(&ask.view) {
            record.copy = Some(super::copy_state(&shadow, ask.addr, ask.in_view as u64));
            for (w, &at) in record.host_words.iter_mut().zip(&RECORD_WORDS) {
                let mut b = [0u8; 4];
                *w = if at as usize + 4 > ask.in_view { Some(0) } else { shadow.host_bytes(ask.addr + u64::from(at), &mut b).then(|| u32::from_le_bytes(b)) };
            }
            record.view = match shadow.offset_in(ask.addr) {
                _ if ask.k[K_REC_SCRATCH] == NONE => Err("no fresh view: the record was not in its host copy at the draw"),
                None => Err("the record is not in its host copy now"),
                Some(_) if shadow.offset(ask.addr) % 16 != u64::from(ask.k[K_REC_DELTA]) => Err("the record moved in its host copy since the draw"),
                Some(_) => {
                    let delta = u64::from(ask.k[K_REC_DELTA]);
                    let start = shadow.offset(ask.addr) - delta;
                    let len = (ask.in_view as u64).min(shadow.left(ask.addr)) + delta;
                    host.raw_at(ask.first, &shadow.buffer, start, len);
                    Ok((start, len))
                }
            };
        } else {
            record.view = Err("the record view has no host copy now");
        }
        for (w, &(at, role)) in probe_words().iter().enumerate() {
            let index = ask.k[K_INDEX + w];
            let mut f = WordFacts { at, role, index, seen: None, host_slot: None, entries: None, shown: 0, own: 0, view: Err("index 0") };
            if index != 0 {
                let handle = heap.handle(index);
                f.seen = handle.and_then(|h| host.slot_audit(&[(index, h)]).first().copied());
                (f.host_slot, f.entries) = host.probe_slot(index);
                let shown = host.slot_shown(index);
                f.shown = shown.as_ref().map_or(0, |s| s.as_raw() as usize);
                f.own = f
                    .seen
                    .and_then(|s| crate::resource::host_copy_now(s.resource as This))
                    .map_or(0, |o| o.texture.as_raw() as usize);
                let view = handle.and_then(crate::descriptor::view);
                f.view = match (view, shown) {
                    (None, _) => Err("the title slot holds no view"),
                    (Some(_), None) => Err("the bookkeeping says the slot shows no host resource"),
                    (Some(v), Some(s)) => host.probe_view_at(scratch_slot(ask.first, w), &v, &s),
                };
            }
            words.push(f);
        }
    }
    let decal = decal_facts(&ask);
    Done { ask, submitted: crate::queue::presented(), record, words, decal }
}

/// `ask`'s decal chain at the submission: the host copies' chain, the
/// tables' copies, and where the card's bytes of the host chain's reads
/// come from.
fn decal_facts(ask: &Ask) -> DecalFacts {
    let mut facts = DecalFacts { title: None, host: None, copies: [None; TABLES], spots: Vec::new() };
    let Some(tables) = tables_of(&ask.chain_tables) else {
        return facts;
    };
    facts.title = super::chain_side(&tables, false);
    let Some(found) = super::chain_tables(&tables, true) else {
        return facts;
    };
    let found = match found {
        Ok(t) => t,
        Err(why) => {
            facts.host = Some(Err(why));
            return facts;
        }
    };
    for (i, copy) in facts.copies.iter_mut().enumerate() {
        let (addr, len) = found.views[i];
        *copy = found.copies[i].as_ref().map(|s| super::copy_state(s, addr, len));
    }
    let host = super::read_chain(&found, true);
    if let Ok(c) = &host {
        facts.spots = spots(c)
            .into_iter()
            .map(|(table, at, size)| {
                let i = table as usize;
                let (addr, view_len) = found.views[i];
                let len = form::in_view(view_len, at, size);
                let address = addr + u64::from(at);
                let read = match &found.copies[i] {
                    _ if len == 0 => SpotRead::Not("past the view's end: the shader reads zeros"),
                    None => SpotRead::Not("no host copy"),
                    Some(s) if !s.carded() => SpotRead::Host,
                    Some(s) if s.offset_in(address).is_some() && s.left(address) >= len as u64 => SpotRead::Card(s.clone(), address),
                    Some(_) => SpotRead::Not("not inside its host copy"),
                };
                Spot { table, at, len, read }
            })
            .collect();
    }
    facts.host = Some(host);
    facts
}

// ---------------------------------------------------------------------
// The reads at a present, and the lines.

/// At the present of frame `presented` (`super::presented`): probes whose
/// list was neither submitted nor reset in time given up; the probes
/// submitted read back in a batch (a list of ours, waited for: after the
/// lists they ran in), compared on the lines' thread.
pub(super) fn reads(presented: u64) {
    if !on() {
        return;
    }
    if ANY_PENDING.load(Relaxed) {
        let late: Vec<Ask> = {
            let mut pending = lock(&PENDING);
            let mut late = Vec::new();
            for v in pending.values_mut() {
                let (gone, keep): (Vec<Ask>, Vec<Ask>) = std::mem::take(v).into_iter().partition(|a| a.presented + WAIT_PRESENTS < presented);
                *v = keep;
                late.extend(gone);
            }
            pending.retain(|_, v| !v.is_empty());
            ANY_PENDING.store(!pending.is_empty(), Relaxed);
            late
        };
        for a in late {
            free_ring(a.ring);
            count(C::Late, 1);
        }
    }
    // Probes submitted at an earlier present only: a submission between
    // its heap sync and the card is then not one of them.
    let ready: Vec<Done> = {
        let mut reads = lock(&READS);
        let earlier = |d: &Done| d.submitted + 1 < presented;
        let Some(oldest) = reads.iter().filter(|d| earlier(d)).map(|d| d.submitted).min() else {
            return;
        };
        if reads.iter().filter(|d| earlier(d)).count() < super::CARD_BATCH && oldest + super::CARD_WAIT > presented {
            return;
        }
        let (ready, keep): (Vec<Done>, Vec<Done>) = std::mem::take(&mut *reads).into_iter().partition(earlier);
        *reads = keep;
        ready
    };
    let release = |ready: &[Done]| ready.iter().for_each(|d| free_ring(d.ask.ring));
    let host = crate::host::host();
    let short = super::super::commit_free() < super::super::COMMIT_FLOOR;
    // The output regions, then the card's copies of the decal spots: per
    // probe and spot, where its bytes land in the readback.
    let mut bytes = ready.len() as u64 * SLOT_BYTES;
    let landing: Vec<Vec<Option<u64>>> = ready
        .iter()
        .map(|d| {
            d.decal
                .spots
                .iter()
                .map(|s| {
                    matches!(s.read, SpotRead::Card(..)).then(|| {
                        let at = bytes;
                        bytes += s.len as u64;
                        at
                    })
                })
                .collect()
        })
        .collect();
    let read = (|| {
        let host = host.filter(|_| !short)?;
        let out = out()?;
        let buffer = super::super::readback_buffer(&host.device, bytes)?;
        let list = host.new_list().ok()?;
        for (i, d) in ready.iter().enumerate() {
            // SAFETY: an open list of ours; our output buffer (promoted to a
            // copy source from the common state every list leaves it in) and
            // our readback buffer of `bytes` bytes.
            unsafe { list.list.CopyBufferRegion(&buffer, i as u64 * SLOT_BYTES, &out.buffer, d.ask.ring as u64 * SLOT_BYTES, SLOT_BYTES) };
            for (s, at) in d.decal.spots.iter().zip(&landing[i]) {
                if let (SpotRead::Card(shadow, address), Some(at)) = (&s.read, at) {
                    // SAFETY: as above; the copy's buffer on the card (held
                    // by the probe; promoted to a copy source from the
                    // common state every list leaves it in) holds the range.
                    unsafe { list.list.CopyBufferRegion(&buffer, *at, &shadow.buffer, shadow.offset(*address), s.len as u64) };
                }
            }
        }
        list.close();
        host.execute(&[&list]);
        Some(buffer)
    })();
    // The copies have run (the submission waits): the regions are free.
    release(&ready);
    super::CARD_BYTES.fetch_add(bytes, Relaxed);
    let note = match (&read, short) {
        (Some(_), _) => format!("read at the present of frame {presented}"),
        (None, true) => "not read: under 2 GB left to commit".into(),
        (None, false) => "not read: no list or buffer".into(),
    };
    send(Job::Card(Box::new(move || {
        let data = read.as_ref().and_then(|b| {
            let mut data = std::ptr::null_mut();
            // SAFETY: our readback buffer, its list waited for.
            unsafe { b.Map(0, None, Some(&mut data)).ok()? };
            if data.is_null() {
                return None;
            }
            // SAFETY: mapped above; unmapped right after the copy.
            let v = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes as usize) }.to_vec();
            // SAFETY: mapped above.
            unsafe { b.Unmap(0, None) };
            Some(v)
        });
        if read.is_some() && data.is_none() {
            count(C::ReadFailed, ready.len() as u64);
        }
        ready
            .into_iter()
            .zip(landing)
            .enumerate()
            .flat_map(|(i, (d, landing))| {
                let region = data.as_ref().and_then(|v| v.get(i * SLOT_BYTES as usize..(i + 1) * SLOT_BYTES as usize));
                let out = region.and_then(parse);
                // The card's bytes of each spot: read back, or the host
                // copy's CPU side when the card reads that (none: not read).
                let host_chain = d.decal.host.as_ref().and_then(|h| h.as_ref().ok());
                let card: Vec<Option<Vec<u8>>> = d
                    .decal
                    .spots
                    .iter()
                    .zip(&landing)
                    .enumerate()
                    .map(|(n, (s, at))| match (&s.read, at) {
                        (SpotRead::Card(..), Some(at)) => {
                            data.as_ref().and_then(|v| v.get(*at as usize..*at as usize + s.len)).map(<[u8]>::to_vec)
                        }
                        (SpotRead::Host, _) => host_chain.and_then(|c| chain_spot(c, n)).map(|mut v| {
                            v.truncate(s.len);
                            v
                        }),
                        _ => None,
                    })
                    .collect();
                [finish(&d, out.as_ref(), presented, &note), finish_decal(&d, out.as_ref(), &card, presented)]
            })
            .collect()
    })));
}

/// The points (a) read, per level read (0, the last), from its size.
fn points_json(s: &Side) -> String {
    let (w, h, last) = (s.dims[0], s.dims[1], s.last());
    let level = |w: u32, h: u32| form::array(coords(w, h).iter().map(|(x, y)| format!("[{x},{y}]")));
    form::array([level(w, h), level((w >> last).max(1), (h >> last).max(1))])
}

fn texels_json(s: &Side) -> String {
    form::array(s.texels.iter().map(|level| {
        form::array(level.iter().map(|t| form::array(t.iter().map(|&b| form::float(f32::from_bits(b))))))
    }))
}

fn view_json(v: &Result<ProbeView, &'static str>) -> String {
    match v {
        Err(why) => Obj::new().str("note", why).done(),
        Ok(v) => {
            let r = Obj::new()
                .raw("dimension", v.dimension)
                .raw("format", v.format)
                .raw("w", v.width)
                .raw("h", v.height)
                .raw("depth", v.depth)
                .raw("mips", v.levels)
                .done();
            let view = match v.view {
                None => "\"the resource's own: all of it\"".to_string(),
                Some((format, first, levels, clamp)) => Obj::new()
                    .raw("format", format)
                    .raw("first", first)
                    .raw("levels", if levels == u32::MAX { "\"all\"".to_string() } else { levels.to_string() })
                    .raw("clamp", form::float(clamp))
                    .done(),
            };
            Obj::new().raw("resource", r).raw("view", view).done()
        }
    }
}

/// On the lines' thread: a probe's output (none: not read) compared; its
/// line.
fn finish(d: &Done, out: Option<&Output>, read_at: u64, note: &str) -> String {
    let a = &d.ask;
    let ran = out.as_ref().is_some_and(|o| ran(o, a.seq));
    if out.is_some() {
        count(C::Read, 1);
        if !ran {
            count(C::NotRun, 1);
        }
    }
    let limit = a.k[K_LIMIT];
    // The record.
    let probed = a.k[K_REC_TABLE] != NONE;
    let made = d.record.view.is_ok();
    let dwords = form::array(RECORD_WORDS.iter().enumerate().map(|(i, &at)| {
        let o = Obj::new().raw("at", at).raw("title", format_args!("\"{:#x}\"", a.title_words[i]));
        let o = match d.record.host_words[i] {
            Some(h) => o.raw("host", format_args!("\"{h:#x}\"")),
            None => o.raw("host", "null"),
        };
        let gpu = |v: &[u32; 16], on: bool| if ran && on { format!("\"{:#x}\"", v[i]) } else { "null".into() };
        match &out {
            Some(x) => o.raw("a", gpu(&x.record_a, probed)).raw("b", gpu(&x.record_b, made)).done(),
            None => o.raw("a", "null").raw("b", "null").done(),
        }
    }));
    let record_v = match (&out, ran, probed, made) {
        (Some(_), true, false, _) => "not probed: no table offset noted",
        (Some(x), true, true, true) if x.record_a == x.record_b => "same",
        (Some(_), true, true, true) => "differ",
        (Some(_), true, true, false) => "a alone",
        (Some(_), false, ..) => "not-run",
        (None, ..) => "not read",
    };
    if ran {
        count(
            match record_v {
                "same" => C::RecSame,
                "differ" => C::RecDiffer,
                "a alone" => C::RecAlone,
                _ => C::RecNone,
            },
            1,
        );
        if probed
            && let Some(x) = &out
            && x.record_a.iter().zip(&d.record.host_words).any(|(&g, h)| h.is_some_and(|h| h != g))
        {
            count(C::RecHost, 1);
        }
    }
    let copy = d.record.copy.map_or("null".to_string(), |c| {
        Obj::new().raw("copy", c.id).raw("carded", c.carded).raw("in_place", c.in_place).raw("pending", c.pending).done()
    });
    let record = Obj::new()
        .str("entry", "s0+160")
        .opt("stage", a.stage)
        .opt("table_value", a.table_value)
        .raw("slot", if probed { a.k[K_REC_TABLE].min(limit).to_string() } else { "null".into() })
        .raw("gpu_slot", match &out {
            Some(x) if ran && probed => x.record_slot.to_string(),
            _ => "null".into(),
        })
        .raw("scratch", a.first)
        .raw("view", format_args!("[\"{:#x}\",{}]", a.view_addr, a.view_len))
        .raw("in_view", a.in_view)
        .raw("host_copy", copy)
        .raw("fresh_view", match &d.record.view {
            Ok((offset, len)) => Obj::new().raw("offset", offset).raw("len", len).raw("delta", a.k[K_REC_DELTA]).done(),
            Err(why) => Obj::new().str("note", why).done(),
        })
        .str("v", record_v)
        .raw("dwords", dwords)
        .done();
    // The texture words.
    let words = form::array(d.words.iter().enumerate().map(|(w, f)| {
        let mut o = Obj::new().raw("at", f.at);
        if let Some(n) = f.role.decal() {
            o = o.raw("decal", n);
        }
        let o = o.raw("index", f.index);
        if f.index == 0 {
            return o.str("v", V::None.name()).done();
        }
        let empty = WordOut::default();
        let x = out.as_ref().and_then(|x| x.words.get(w)).unwrap_or(&empty);
        let (v, why) = if out.is_none() { (V::NotRun, "not read") } else { verdict(ran, f.index, f.view.is_ok(), x) };
        let expected = expected_slot(f.host_slot, limit);
        if ran {
            let i = match v {
                V::Same => Some(0),
                V::Differ => Some(1),
                V::NoB => Some(2),
                _ => None,
            };
            if let Some(i) = i {
                BY_WORD[w][i].fetch_add(1, Relaxed);
                count([C::WordSame, C::WordDiffer, C::WordNoB][i], 1);
            }
            if x.slot != expected {
                count(C::SlotDiffers, 1);
            }
        }
        let title = match &f.seen {
            Some(s) => Obj::new()
                .str("kind", s.kind.name())
                .addr("addr", s.address)
                .raw("format", s.format)
                .raw("w", s.width)
                .raw("h", s.height)
                .addr("texture", s.resource as u64)
                .done(),
            None => "null".into(),
        };
        let map = match f.entries {
            Some((pool, published)) => Obj::new()
                .raw("pool", format_args!("\"{pool:#x}\""))
                .raw("published", format_args!("\"{published:#x}\""))
                .raw("gpu", if ran { format!("\"{:#x}\"", x.entry) } else { "null".into() })
                .done(),
            None => "null".into(),
        };
        let dims = |s: &Side, on: bool| if ran && on { format!("[{},{},{}]", s.dims[0], s.dims[1], s.dims[2]) } else { "null".into() };
        let mut o = o
            .str("v", v.name())
            .str("why", why)
            .raw("title", title)
            .opt("host_slot", f.host_slot)
            .raw("expected_slot", if expected == NONE { "null".to_string() } else { expected.to_string() })
            .raw("gpu_slot", if ran { x.slot.to_string() } else { "null".into() })
            .raw("map", map)
            .addr("shown", f.shown as u64)
            .addr("own_copy", f.own as u64)
            .raw("shown_is_own", f.shown != 0 && f.shown == f.own)
            .raw("fresh_view", view_json(&f.view))
            .raw("a_dims", dims(&x.a, true))
            .raw("b_dims", dims(&x.b, f.view.is_ok()))
            .raw("levels_read", if ran { format!("[0,{}]", x.a.last()) } else { "null".into() });
        if ran {
            o = o.raw("points", points_json(&x.a)).hash("a_hash", x.a.hash()).raw("a", texels_json(&x.a));
            if f.view.is_ok() {
                o = o.hash("b_hash", x.b.hash());
                if v == V::Differ {
                    o = o.raw("b", texels_json(&x.b));
                }
            }
        }
        o.done()
    }));
    let heap = Obj::new()
        .raw("window", if a.k[K_MAP_ON] != 0 { a.k[K_WINDOW].to_string() } else { "null".into() })
        .raw("map_slot", if a.k[K_MAP_ON] != 0 { a.k[K_MAP_SLOT].to_string() } else { "null".into() })
        .raw("limit", if limit == NONE { "null".to_string() } else { limit.to_string() })
        .addr("title_heap", a.heap as u64)
        .done();
    Obj::new()
        .str("t", "gpu_probe")
        .str("key", &a.key)
        .raw("base", a.base)
        .raw("frame", a.frame)
        .raw("submitted_at", d.submitted)
        .raw("read_at", read_at)
        .str("note", note)
        .str("ps", &a.ps)
        .raw("seq", a.seq)
        .raw("ran", ran)
        .raw("heap", heap)
        .raw("record", record)
        .raw("words", words)
        .done()
}

/// The bytes chain `c` read at spot `i` ([`SPOTS`]' order): the four
/// dwords, then entries J and J + 1 (none for J < 0).
fn chain_spot(c: &form::Chain, i: usize) -> Option<Vec<u8>> {
    let dword = |v: u32| Some(v.to_le_bytes().to_vec());
    match i {
        0 => dword(c.inst),
        1 => dword(c.e_word),
        2 => dword(c.x),
        3 => dword(c.j as u32),
        n => c.entry(n - 4).map(<[u8]>::to_vec),
    }
}

/// Bytes as a quoted hex string (null for none).
fn hex_or_null(b: Option<&[u8]>) -> String {
    b.map_or("null".into(), |b| form::quoted(&form::hex_bytes(b)))
}

/// A side of the chain that may not exist (none: the draw's shaders read
/// no decal table).
fn side_json(c: Option<&Result<form::Chain, &'static str>>) -> String {
    c.map_or_else(|| Obj::new().str("note", "the draw's shaders read no decal table").done(), |c| form::chain_json(c, false))
}

/// On the lines' thread: a probe's decal chain compared, and its line. The
/// chain from title memory at the draw (whose words the probe read) and at
/// the submission, from the host copies at the submission, from the card
/// (`out`, none: not read); the card's bytes of the host chain's spots
/// (`card`, [`DecalFacts::spots`]' order); the decal words' verdicts.
fn finish_decal(d: &Done, out: Option<&Output>, card: &[Option<Vec<u8>>], read_at: u64) -> String {
    let a = &d.ask;
    count(C::DecalLines, 1);
    let ran = out.is_some_and(|o| ran(o, a.seq));
    let probed = a.k[K_DECAL_ON] != 0;
    let gpu: Option<Result<form::Chain, &'static str>> = match out {
        _ if !probed => a.title_chain.as_ref().map(|_| Err(a.chain_note)),
        None => Some(Err("not read")),
        Some(_) if !ran => Some(Err("the probe did not run")),
        Some(o) => Some(Ok(o.gpu_chain())),
    };
    fn ok<'a>(c: Option<&'a Result<form::Chain, &'static str>>) -> Option<&'a form::Chain> {
        c.and_then(|r| r.as_ref().ok())
    }
    let (td, t, h, g) = (ok(a.title_chain.as_ref()), ok(d.decal.title.as_ref()), ok(d.decal.host.as_ref()), ok(gpu.as_ref()));
    if !probed {
        count(C::DecalNotProbed, 1);
    }
    if let Some(g) = g {
        count(if g.j < 0 { C::DecalNone } else { C::DecalSome }, 1);
    }
    let agree = |x: Option<&form::Chain>, y: Option<&form::Chain>| x.zip(y).map(|(x, y)| x == y);
    let pairs = [agree(td, t), agree(t, h), agree(h, g), agree(t, g)];
    for (same, c) in pairs[1..].iter().zip([C::DecalTitleHost, C::DecalHostGpu, C::DecalTitleGpu]) {
        if *same == Some(false) {
            count(c, 1);
        }
    }
    let flag = |v: Option<bool>| v.map_or("null".to_string(), |b| b.to_string());
    let chain = Obj::new()
        .raw("title_draw", side_json(a.title_chain.as_ref()))
        .raw("title", side_json(d.decal.title.as_ref()))
        .raw("host", side_json(d.decal.host.as_ref()))
        .raw("gpu", side_json(gpu.as_ref()))
        .raw("title_draw_title", flag(pairs[0]))
        .raw("title_host", flag(pairs[1]))
        .raw("host_gpu", flag(pairs[2]))
        .raw("title_gpu", flag(pairs[3]))
        .done();
    // The tables: as the draw found them, their host copies, the slots.
    let tables = form::array(form::TABLES.iter().enumerate().map(|(i, t)| {
        let mut o = Obj::new().str("table", t.label());
        if let Some((e, _)) = a.chain_tables.get(i) {
            o = o.str("kind", e.kind).addr("addr", e.addr).raw("len", e.len);
        }
        let copy = d.decal.copies[i].map_or("null".to_string(), |c| {
            Obj::new().raw("copy", c.id).raw("carded", c.carded).raw("in_place", c.in_place).raw("pending_over", c.pending_over).done()
        });
        let slot = a.k[K_TABLES + i];
        o.raw("host_copy", copy)
            .raw("slot", if probed && slot != NONE { slot.to_string() } else { "null".into() })
            .raw("gpu_slot", match out {
                Some(o) if ran && probed => o.chain_slots[i].to_string(),
                _ => "null".into(),
            })
            .done()
    }));
    // The reads: each side's bytes; the card's at the host chain's spots.
    let mut host_card_differ = false;
    let reads = form::array((0..SPOTS.len()).map(|i| {
        let side = |c: Option<&form::Chain>| hex_or_null(c.and_then(|c| chain_spot(c, i)).as_deref());
        let mut o = Obj::new().str("read", SPOTS[i]);
        let spot = d.decal.spots.get(i);
        if let Some(s) = spot {
            o = o.str("table", s.table.label()).raw("at", s.at).raw("len", s.len);
        }
        let got = card.get(i).and_then(Option::as_ref);
        if let (Some(c), Some(hb)) = (got, h.and_then(|h| chain_spot(h, i))) {
            host_card_differ |= hb.get(..c.len()) != Some(c.as_slice());
        }
        let note = match (spot.map(|s| &s.read), got) {
            (None, _) => "no spot: the host chain has none here",
            (Some(SpotRead::Card(..)), Some(_)) => "the card's copy, read back",
            (Some(SpotRead::Card(..)), None) => "the card's copy: not read",
            (Some(SpotRead::Host), _) => "not carded: the card reads the host copy",
            (Some(SpotRead::Not(why)), _) => why,
        };
        o.raw("title_draw", side(td))
            .raw("title", side(t))
            .raw("host", side(h))
            .raw("card", hex_or_null(got.map(Vec::as_slice)))
            .str("card_note", note)
            .raw("gpu", side(g))
            .done()
    }));
    if host_card_differ {
        count(C::DecalHostCard, 1);
    }
    // Each side's entries: their flags word and layer byte.
    let entries = form::array((0..form::DECALS).map(|n| {
        let of = |c: Option<&form::Chain>| {
            c.and_then(|c| c.entry(n)).map_or("null".to_string(), |e| {
                let (flags, layer) = form::decal_flags(e);
                Obj::new().raw("flags", format_args!("\"{flags:#x}\"")).raw("layer", layer).done()
            })
        };
        Obj::new().raw("n", n).raw("title_draw", of(td)).raw("title", of(t)).raw("host", of(h)).raw("gpu", of(g)).done()
    }));
    // The decal words: what each side's chain names, and the probe's
    // verdict on the one title memory named at the draw.
    let words_of = |c: Option<&form::Chain>| c.map(form::decal_words);
    let (wd, wt, wh, wg) = (words_of(td), words_of(t), words_of(h), words_of(g));
    let window = (a.k[K_MAP_ON] != 0).then_some(a.k[K_WINDOW]);
    let limit = a.k[K_LIMIT];
    let words = form::array((0..DECAL_TEX).map(|w| {
        let pw = RECORD_TEX + w;
        let (at, role) = probe_words()[pw];
        let index = a.k[K_INDEX + pw];
        let named = |x: &Option<[form::DecalWord; DECAL_TEX]>| {
            x.as_ref().map_or("null".to_string(), |x| {
                Obj::new().raw("word", format_args!("\"{:#x}\"", x[w].word)).str("use", x[w].used.name()).raw("index", x[w].index).done()
            })
        };
        let mut o = Obj::new()
            .raw("decal", role.decal().unwrap_or(0))
            .raw("at", at)
            .raw("title_draw", named(&wd))
            .raw("title", named(&wt))
            .raw("host", named(&wh))
            .raw("gpu", named(&wg))
            .raw("probed", index);
        let wanted = wd.as_ref().map_or(0, |x| x[w].index);
        if index == 0 {
            if wanted != 0 {
                count(C::DecalWordSkipped, 1);
            }
            let why = if wanted != 0 { "not probed: the title slot holds no 2D texture view" } else { "no index: the shader takes none here" };
            return o.str("v", V::None.name()).str("why", why).done();
        }
        let Some(f) = d.words.get(pw) else {
            return o.str("v", V::NotRun.name()).str("why", "no host heap at the submission").done();
        };
        let empty = WordOut::default();
        let x = out.and_then(|x| x.words.get(pw)).unwrap_or(&empty);
        let (v, why) = if out.is_none() { (V::NotRun, "not read") } else { verdict(ran, index, f.view.is_ok(), x) };
        let place = place(index, window, f.host_slot);
        let unmade = f.seen.is_some_and(|s| form::unmade_kind(s.kind));
        if ran {
            match v {
                V::Same => count(C::DecalWordSame, 1),
                V::Differ => count(C::DecalWordDiffer, 1),
                V::NoB => count(C::DecalWordNoB, 1),
                _ => {}
            }
        }
        count(C::DecalWordUnmade, u64::from(unmade));
        if let Some(p @ (Place::Pool | Place::Guard)) = place {
            count(C::DecalWordPast, 1);
            count(if p == Place::Pool { C::DecalWordPool } else { C::DecalWordGuard }, 1);
        }
        let expected = expected_slot(f.host_slot, limit);
        o = o
            .str("v", v.name())
            .str("why", why)
            .opt("place", place.map(|p| form::quoted(p.name())))
            .opt("kind", f.seen.map(|s| form::quoted(s.kind.name())))
            .raw("unmade", unmade)
            .opt("host_slot", f.host_slot)
            .raw("expected_slot", if expected == NONE { "null".to_string() } else { expected.to_string() })
            .raw("gpu_slot", if ran { x.slot.to_string() } else { "null".into() });
        if ran {
            o = o.hash("a_hash", x.a.hash());
            if f.view.is_ok() {
                o = o.hash("b_hash", x.b.hash());
            }
        }
        o.done()
    }));
    Obj::new()
        .str("t", "decal")
        .str("key", &a.key)
        .raw("base", a.base)
        .raw("frame", a.frame)
        .raw("submitted_at", d.submitted)
        .raw("read_at", read_at)
        .str("ps", &a.ps)
        .raw("seq", a.seq)
        .raw("ran", ran)
        .raw("probed", probed)
        .raw("tables", tables)
        .raw("chain", chain)
        .raw("reads", reads)
        .raw("entries", entries)
        .raw("words", words)
        .done()
}

/// The `material records gpu:` line (`super::status`, every 5 s).
pub(super) fn status() {
    if !on() || counted(C::Asked) + counted(C::Skipped) == 0 {
        return;
    }
    let per: Vec<String> = probe_words()
        .iter()
        .zip(&BY_WORD)
        .map(|(&w, n)| format!("{} {}/{}/{}", word_label(w), n[0].load(Relaxed), n[1].load(Relaxed), n[2].load(Relaxed)))
        .collect();
    tracing::info!(
        "material records gpu: {} probes recorded, {} read back ({} did not run), {} given up (list reset {}, not submitted in \
         time {}), {} reads failed; {} skipped (output regions taken {}, no dynamic slots {}, no pipeline {}, no view heap {}, \
         no BASE {}, no record view {}, record not read {}); record through s0+160 against its host copy: \
         same {}, differ {}, (a) alone {}, not probed {}, (a) not the host copy's CPU side {}; texture words, slot read against \
         fresh view: same {}, differ {}, no fresh view {}; slot read not the bookkeeping's {}; per word same/differ/no-b: {}; \
         decal: {} lines ({} not redone on the card), the card's J = -1 {}, J >= 0 {}; chain differs title/host {}, host/gpu {}, \
         title/gpu {}, card's bytes not the host's {}; decal words same {}, differ {}, no fresh view {}, unmade {}, past the \
         window {} (pool {}, guard {}), not probed (no 2D texture view) {}",
        counted(C::Asked),
        counted(C::Read),
        counted(C::NotRun),
        counted(C::Reset) + counted(C::Late),
        counted(C::Reset),
        counted(C::Late),
        counted(C::ReadFailed),
        counted(C::Skipped),
        counted(C::RingFull),
        counted(C::NoSlots),
        counted(C::NoPipeline),
        counted(C::NoHeap),
        counted(C::NoBase),
        counted(C::NoView),
        counted(C::NotRead),
        counted(C::RecSame),
        counted(C::RecDiffer),
        counted(C::RecAlone),
        counted(C::RecNone),
        counted(C::RecHost),
        counted(C::WordSame),
        counted(C::WordDiffer),
        counted(C::WordNoB),
        counted(C::SlotDiffers),
        per.join(", "),
        counted(C::DecalLines),
        counted(C::DecalNotProbed),
        counted(C::DecalNone),
        counted(C::DecalSome),
        counted(C::DecalTitleHost),
        counted(C::DecalHostGpu),
        counted(C::DecalTitleGpu),
        counted(C::DecalHostCard),
        counted(C::DecalWordSame),
        counted(C::DecalWordDiffer),
        counted(C::DecalWordNoB),
        counted(C::DecalWordUnmade),
        counted(C::DecalWordPast),
        counted(C::DecalWordPool),
        counted(C::DecalWordGuard),
        counted(C::DecalWordSkipped),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The words probed are the head words and the print's eight, then the
    /// six decal words; the record's 16 dwords cover the record's words,
    /// the flags and a sampler word. The constants fit the root signature.
    #[test]
    fn the_probe_covers_the_head_print_and_decal_words() {
        let words = probe_words();
        let record: Vec<u32> = words[..RECORD_TEX].iter().map(|w| w.0).collect();
        assert_eq!(record, [0, 4, 8, 12, 2064, 2080, 2096, 2112, 2128, 2144, 2160, 2176]);
        assert_eq!(words[0].1, Role::Selector);
        assert_eq!(words[11].1, Role::Layer(7));
        for at in record {
            assert!(RECORD_WORDS.contains(&at), "+{at} read through the table too");
        }
        assert_eq!(
            words[RECORD_TEX..],
            [(0, Role::Decal(0)), (4, Role::Decal(0)), (8, Role::Decal(0)), (0, Role::Decal(1)), (4, Role::Decal(1)), (8, Role::Decal(1))]
        );
        assert_eq!(word_label(words[4]), "+2064");
        assert_eq!(word_label(words[17]), "d1+8");
        assert!(RECORD_WORDS.contains(&form::FLAGS) && RECORD_WORDS.contains(&form::SAMPLERS.0));
        assert_eq!((K_INDEX, K_COUNT, SCRATCH), (17, 36, 19));
        assert_eq!(scratch_slot(500, 0), 501);
        assert_eq!(scratch_slot(500, WORDS - 1), 500 + SCRATCH - 1, "the last word's slot is the probe's last");
    }

    /// The spots of the host chain the card's copies are read at: the four
    /// dwords at the chain's own bytes, then the two entries (J >= 0 only).
    #[test]
    fn the_spots_follow_the_chain() {
        use form::Table::*;
        let c = form::Chain { inst: 3, e_word: 0xabcd_0002, x: 5, j: 7, entries: Some([0; 200]) };
        assert_eq!(spots(&c), [(Inst, 20, 4), (Instances, 148, 4), (X, 72, 4), (Map, 532, 4), (Entries, 700, 100), (Entries, 800, 100)]);
        assert_eq!(spots(&form::Chain { j: -1, entries: None, ..c }).len(), 4, "J < 0: no entry");
        assert_eq!(SPOTS.len(), 6);
        assert_eq!(chain_spot(&c, 1), Some(0xabcd_0002u32.to_le_bytes().to_vec()));
        assert_eq!(chain_spot(&c, 3), Some(7u32.to_le_bytes().to_vec()));
        assert_eq!(chain_spot(&c, 5).map(|v| v.len()), Some(100));
        assert_eq!(chain_spot(&form::Chain { j: -1, entries: None, ..c }, 4), None);
        // Where a slot lies against the heap map.
        assert_eq!(place(5, Some(131_072), Some(5)), Some(Place::Below));
        assert_eq!(place(131_072, Some(131_072), Some(900_001)), Some(Place::Pool));
        assert_eq!(place(200_000, Some(131_072), None), Some(Place::Guard));
        assert_eq!(place(200_000, None, None), None, "no map");
    }

    /// The points: a 4 by 4 grid at the odd eighths, rounded down, inside
    /// any level; a 1 by 1 level is read at its one texel.
    #[test]
    fn the_points_spread_over_the_level() {
        let c = coords(256, 256);
        assert_eq!(c[0], (32, 32));
        assert_eq!(c[1], (96, 32));
        assert_eq!(c[4], (32, 96));
        assert_eq!(c[15], (224, 224));
        assert_eq!(coords(256, 128)[15], (224, 112));
        assert_eq!(coords(5, 3)[15], (4, 2));
        assert!(coords(1, 1).iter().all(|&p| p == (0, 0)));
        for (w, h) in [(1, 1), (2, 1), (3, 5), (4, 4), (7, 9), (4096, 2048)] {
            assert!(coords(w, h).iter().all(|&(x, y)| x < w && y < h), "{w}x{h}");
        }
        // Distinct on a level of 4 or more texels a side.
        let mut seen: Vec<(u32, u32)> = coords(8, 8).to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), COORDS);
    }

    /// The record's table slot as translated shaders compute it: the table's
    /// byte offset plus 160 dwords, over 32 bytes a descriptor; the slot the
    /// card should read for a texture word, clamped to the guard slot.
    #[test]
    fn slots_follow_the_translator() {
        assert_eq!(table_slot(0, 160), 20);
        assert_eq!(table_slot(1000 * 32, 160), 1020);
        assert_eq!(expected_slot(Some(60_031), 999_999), 60_031);
        assert_eq!(expected_slot(None, 999_999), 999_999, "no host slot: the guard slot");
        assert_eq!(expected_slot(Some(5), NONE), 5);
        assert_eq!(expected_slot(None, NONE), NONE);
    }

    /// The constants: the record's indices in the words' order, then the
    /// decal words' as given; the first dynamic slot; the heap map and clamp
    /// as given (none: no clamp); the decal tables' slots, which follow the
    /// translator's (value + 4D) / 32.
    #[test]
    fn the_constants_follow_the_record() {
        let mut record = vec![0u8; RECORD];
        let mut put = |at: u32, v: u32| record[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
        put(0, 35_922);
        put(2064, 60_031);
        put(2064 + 32, 101_992);
        // Tables 0 and 1 at byte offsets 32,000 and 960: slot (value + 4D) / 32.
        let slots = form::TABLES.map(|t| {
            let (root, dwords) = t.entry();
            table_slot(if root == 0 { 1000 * 32 } else { 30 * 32 }, dwords)
        });
        assert_eq!(slots, [31, 1089, 30, 1082, 1024]);
        let s = Setup {
            seq: 9,
            base: 7680,
            table: Some(1020),
            first: 500,
            record_view: true,
            delta: 4,
            map: Some((131_072, 737_000)),
            limit: 999_999,
            tables: Some(slots),
        };
        let decals = [0, 0, 101_992, 12_345, 0, 0];
        let k = constants(&s, &record, &decals);
        assert_eq!((k[K_SEQ], k[K_BASE], k[K_REC_TABLE], k[K_REC_SCRATCH], k[K_REC_DELTA]), (9, 7680, 1020, 500, 4));
        assert_eq!((k[K_WINDOW], k[K_MAP_SLOT], k[K_MAP_ON], k[K_LIMIT], k[K_WORDS], k[K_FIRST]), (131_072, 737_000, 1, 999_999, 18, 500));
        assert_eq!(k[K_DECAL_ON], 1);
        assert_eq!(&k[K_TABLES..K_TABLES + TABLES], &slots);
        assert_eq!(k[K_INDEX], 35_922);
        assert_eq!(k[K_INDEX + 1], 0, "index 0: not read");
        assert_eq!((k[K_INDEX + 4], k[K_INDEX + 6]), (60_031, 101_992));
        assert_eq!(&k[K_INDEX + RECORD_TEX..K_INDEX + WORDS], &decals, "the decal words as given");
        assert!(k[K_INDEX + WORDS..].iter().all(|&v| v == 0), "the padding");
        let none = constants(&Setup { record_view: false, ..Setup::default() }, &record, &[0; DECAL_TEX]);
        assert_eq!((none[K_REC_TABLE], none[K_REC_SCRATCH], none[K_MAP_ON], none[K_LIMIT], none[K_DECAL_ON]), (NONE, NONE, 0, NONE, 0));
        assert!(none[K_TABLES..K_TABLES + TABLES].iter().all(|&t| t == NONE));
    }

    /// An output region as the probe writes it, read back, and the
    /// verdicts: same, a texel or size apart, no fresh view, not run; the
    /// decal chain the card read, and J = -1 reading no entry.
    #[test]
    fn outputs_parse_and_compare() {
        let mut d = vec![0u32; OUT_DWORDS];
        d[O_MAGIC] = MAGIC;
        d[O_SEQ] = 41;
        d[O_REC_SLOT] = 1020;
        for i in 0..16 {
            d[O_REC_A + i] = 100 + i as u32;
            d[O_REC_B + i] = 100 + i as u32;
        }
        d[O_DEC..O_DEC + 4].copy_from_slice(&[3, 0xabcd_0002, 5, 7]);
        d[O_DEC_SLOTS..O_DEC_SLOTS + TABLES].copy_from_slice(&[31, 1089, 30, 1082, 1024]);
        d[O_DEC_ENTRIES + 2] = 101_992;
        d[O_DEC_ENTRIES + ENTRY_DWORDS] = 12_345;
        let side = |d: &mut Vec<u32>, w: usize, s: usize, dims: [u32; 3], seed: u32| {
            let at = O_WORDS + w * WORD_DWORDS;
            d[at] = 60_031;
            d[at + 1] = 0;
            d[at + 2 + 3 * s..at + 5 + 3 * s].copy_from_slice(&dims);
            for l in 0..2 {
                for c in 0..COORDS {
                    for ch in 0..4 {
                        d[at + WORD_HEAD + ((s * 2 + l) * COORDS + c) * 4 + ch] = seed + (l * 1000 + c * 10 + ch) as u32;
                    }
                }
            }
        };
        side(&mut d, 0, 0, [256, 256, 7], 7);
        side(&mut d, 0, 1, [256, 256, 7], 7);
        side(&mut d, 1, 0, [256, 256, 7], 7);
        side(&mut d, 1, 1, [256, 256, 7], 8);
        side(&mut d, 2, 0, [256, 256, 7], 7);
        side(&mut d, 2, 1, [128, 128, 6], 7);
        side(&mut d, WORDS - 1, 1, [64, 64, 1], 9);
        let bytes: Vec<u8> = d.iter().flat_map(|w| w.to_le_bytes()).collect();
        let o = parse(&bytes).expect("a whole region");
        assert!(ran(&o, 41) && !ran(&o, 42), "another probe's sequence is not this one's output");
        assert_eq!(o.record_slot, 1020);
        assert_eq!(o.record_a, o.record_b);
        assert_eq!(o.record_a[3], 103);
        assert_eq!(o.words[0].slot, 60_031);
        assert_eq!(o.words[0].a.texels[1][3], [7 + 1030, 7 + 1031, 7 + 1032, 7 + 1033]);
        assert_eq!(o.words[WORDS - 1].b.dims, [64, 64, 1], "the last decal word's place");
        assert_eq!(verdict(true, 60_031, true, &o.words[0]), (V::Same, ""));
        assert_eq!(verdict(true, 60_031, true, &o.words[1]).0, V::Differ);
        assert_eq!(verdict(true, 60_031, true, &o.words[1]).1, "level 0");
        assert_eq!(verdict(true, 60_031, true, &o.words[2]).1, "the views' sizes or levels");
        assert_eq!(verdict(true, 60_031, false, &o.words[1]).0, V::NoB);
        assert_eq!(verdict(false, 60_031, true, &o.words[0]).0, V::NotRun);
        assert_eq!(verdict(true, 0, true, &o.words[0]).0, V::None);
        // The last level alone apart.
        let mut last = o.words[0];
        last.b.texels[1][15][3] ^= 1;
        assert_eq!(verdict(true, 1, true, &last).1, "the last level");
        assert_ne!(last.a.hash(), last.b.hash());
        // The chain.
        let c = o.gpu_chain();
        assert_eq!(c.values(), (3, 0xabcd_0002, 5, 7));
        assert_eq!(form::word(c.entry(0).unwrap(), 8), Some(101_992));
        assert_eq!(form::word(c.entry(1).unwrap(), 0), Some(12_345));
        assert_eq!(o.chain_slots, [31, 1089, 30, 1082, 1024]);
        let mut none = o.clone();
        none.chain[3] = u32::MAX;
        assert_eq!((none.gpu_chain().j, none.gpu_chain().entries), (-1, None), "J = -1: no entry");
        assert!(parse(&bytes[..bytes.len() - 4]).is_none(), "a short region");
    }

    /// A probe's lines: the `gpu_probe` line and the `decal` line, one JSON
    /// object each. The first with the record's and each word's verdict,
    /// both value sets where they differ, and the words that name no
    /// texture as `none`; the second with each side's chain, the reads, and
    /// each decal word.
    #[test]
    fn the_lines_are_one_json_object() {
        let mut record = vec![0u8; RECORD];
        record[2064..2068].copy_from_slice(&60_031u32.to_le_bytes());
        record[2080..2084].copy_from_slice(&101_992u32.to_le_bytes());
        let s = Setup {
            seq: 5,
            base: 7680,
            table: Some(1020),
            first: 300,
            record_view: true,
            delta: 0,
            map: Some((131_072, 9)),
            limit: 999,
            tables: Some([31, 1089, 30, 1082, 1024]),
        };
        // Title memory's chain: J = 7; entry 7 names textures at +0 and
        // +8; entry 8 is off.
        let mut entries = [0u8; 200];
        entries[0..4].copy_from_slice(&0x0001_2345u32.to_le_bytes());
        entries[8..12].copy_from_slice(&101_992u32.to_le_bytes());
        let chain = form::Chain { inst: 3, e_word: 2, x: 5, j: 7, entries: Some(entries) };
        let decals = form::decal_words(&chain).map(|w| w.index);
        assert_eq!(decals, [0x0001_2345, 0, 101_992, 0, 0, 0]);
        let k = constants(&s, &record, &decals);
        let entry = |label: &'static str, addr: u64| (form::Entry { label, kind: "buffer", addr, len: 0x1000, ..form::Entry::default() }, None);
        let ask = Ask {
            seq: 5,
            ring: 0,
            frame: 2300,
            presented: 2299,
            key: "0x1000+7680".into(),
            ps: "94d281151ca58b4f".into(),
            base: 7680,
            view: View::NullConstant,
            view_addr: 0x1000,
            view_len: 0x10000,
            addr: 0x1000 + 7680,
            in_view: RECORD,
            heap: 0x5000,
            host_id: 1,
            first: 300,
            stage: Some(1),
            table_value: Some(1000 * 32),
            k,
            title_words: [7; 16],
            chain_tables: vec![entry("s1+8", 0x2000), entry("s0+712", 0x3000), entry("s1+0", 0x4000), entry("s0+656", 0x5000), entry("s0+192", 0x6000)],
            title_chain: Some(Ok(chain)),
            chain_note: "",
        };
        let words = probe_words()
            .iter()
            .enumerate()
            .map(|(w, &(at, role))| WordFacts {
                at,
                role,
                index: k[K_INDEX + w],
                seen: None,
                host_slot: (k[K_INDEX + w] != 0).then_some(k[K_INDEX + w]),
                entries: None,
                shown: 0x77,
                own: 0x77,
                view: Ok(ProbeView { dimension: 3, format: 72, width: 256, height: 256, depth: 1, levels: 7, view: Some((72, 0, u32::MAX, 0.0)) }),
            })
            .collect();
        let decal = DecalFacts {
            title: Some(Ok(chain)),
            host: Some(Ok(chain)),
            copies: [None; TABLES],
            spots: spots(&chain)
                .into_iter()
                .map(|(table, at, len)| Spot { table, at, len, read: if len == 4 { SpotRead::Host } else { SpotRead::Not("no host copy") } })
                .collect(),
        };
        let done = Done {
            ask,
            submitted: 2300,
            record: RecordFacts { copy: None, view: Ok((7680, RECORD as u64)), host_words: [Some(7); 16] },
            words,
            decal,
        };
        let mut o = Output {
            magic: MAGIC,
            seq: 5,
            record_slot: 1020,
            record_a: [7; 16],
            record_b: [7; 16],
            chain: [3, 2, 5, u32::MAX],
            chain_slots: [31, 1089, 30, 1082, 1024],
            entries: [0; 200],
            words: vec![WordOut::default(); WORDS],
        };
        let side = Side { dims: [256, 256, 7], texels: [[[0x3f00_0000; 4]; COORDS]; 2] };
        o.words[4] = WordOut { slot: 60_031, entry: 0, a: side, b: side };
        let mut other = side;
        other.texels[0][0][0] = 0x3f80_0000;
        o.words[5] = WordOut { slot: 101_992, entry: 0, a: side, b: other };
        o.words[RECORD_TEX] = WordOut { slot: 0x0001_2345, entry: 0, a: side, b: side };
        let line = finish(&done, Some(&o), 2304, "read at the present of frame 2304");
        assert!(form::tests::one_json_line(&line), "{line}");
        assert!(line.starts_with("{\"t\":\"gpu_probe\""), "{line}");
        assert!(line.contains("\"ran\":true"), "{line}");
        assert!(line.contains("\"v\":\"same\",\"dwords\""), "the record: {line}");
        assert!(line.contains("{\"at\":4,\"index\":0,\"v\":\"none\"}"), "{line}");
        assert!(line.contains("\"at\":2064,\"index\":60031,\"v\":\"same\""), "{line}");
        assert!(line.contains("\"at\":2080,\"index\":101992,\"v\":\"differ\",\"why\":\"level 0\""), "{line}");
        assert!(line.contains("{\"at\":0,\"decal\":0,\"index\":74565,\"v\":\"same\""), "{line}");
        assert_eq!(line.matches("\"b\":[[[").count(), 1, "(b)'s values where it differs only: {line}");
        assert!(line.contains("\"levels\":\"all\""), "{line}");
        let card = vec![
            Some(3u32.to_le_bytes().to_vec()),
            Some(2u32.to_le_bytes().to_vec()),
            Some(5u32.to_le_bytes().to_vec()),
            Some(7u32.to_le_bytes().to_vec()),
            None,
            None,
        ];
        let line = finish_decal(&done, Some(&o), &card, 2304);
        assert!(form::tests::one_json_line(&line), "{line}");
        assert!(line.starts_with("{\"t\":\"decal\""), "{line}");
        assert!(line.contains("\"ran\":true,\"probed\":true"), "{line}");
        assert!(line.contains("\"title_draw_title\":true,\"title_host\":true,\"host_gpu\":false,\"title_gpu\":false"), "{line}");
        assert!(line.contains("\"gpu\":{\"inst\":3,\"e_word\":\"0x2\",\"e\":2,\"x\":5,\"j\":-1}"), "{line}");
        assert!(
            line.contains("{\"table\":\"s0+656\",\"kind\":\"buffer\",\"addr\":\"0x5000\",\"len\":4096,\"host_copy\":null,\"slot\":1082,\"gpu_slot\":1082}"),
            "{line}"
        );
        assert!(
            line.contains(
                "{\"read\":\"inst\",\"table\":\"s1+8\",\"at\":20,\"len\":4,\"title_draw\":\"03000000\",\"title\":\"03000000\",\"host\":\"03000000\",\"card\":\"03000000\",\"card_note\":\"not carded: the card reads the host copy\",\"gpu\":\"03000000\"}"
            ),
            "{line}"
        );
        assert!(line.contains("\"read\":\"j\",\"table\":\"s0+656\",\"at\":532,"), "{line}");
        assert!(line.contains("\"card_note\":\"no host copy\",\"gpu\":null}"), "the entries; the card's J is -1: {line}");
        assert!(line.contains("\"probed\":74565,\"v\":\"same\",\"why\":\"\",\"place\":\"below the window\""), "{line}");
        assert!(line.contains("\"probed\":0,\"v\":\"none\",\"why\":\"no index: the shader takes none here\""), "{line}");
        assert!(line.contains("\"use\":\"entry off (+0 and +8 are 0)\""), "{line}");
        assert!(line.contains("\"gpu\":{\"word\":\"0x0\",\"use\":\"no entry (J < 0)\",\"index\":0}"), "{line}");
    }

    /// The source carries the layout's numbers and compiles with the
    /// system's compiler (no device needed).
    #[test]
    fn the_probe_compiles() {
        let s = source();
        assert!(s.contains(&format!("#define K_INDEX {K_INDEX}\n")));
        assert!(s.contains(&format!("#define WORD_DWORDS {WORD_DWORDS}\n")));
        assert!(s.contains("#define REC_OFFS 0u,4u,8u,12u,2064u,"));
        let code = compile().expect("the probe compiles");
        assert!(code.starts_with(b"DXBC"));
    }

    /// The probe on the software adapter, with a heap laid out as the
    /// runtime's: two textures, the record in a raw buffer, a heap map past
    /// a window of 16 slots, a guard slot. (a) reads the slot the index
    /// names (mapped and clamped as translated shaders do), (b) the fresh
    /// views; the record through its table slot and through a view of its
    /// own starting 4 bytes early. The decal chain through five raw views
    /// (inst 3, e 2, x 5, J 7; the entries' view ends inside entry 8, whose
    /// last bytes read zero), and a second probe whose map gives J = -1.
    #[test]
    fn warp_the_probe_reads_the_slots_the_shader_reads() {
        let Some(mut warp) = warp::Warp::new() else {
            eprintln!("gpu probe test: skipped, no software adapter");
            return;
        };
        let probe = make_for(&warp.device).expect("the probe on the software adapter");
        let (t1, t2) = (warp.texture(10), warp.texture(20));
        const BASE: u32 = 260;
        let mut record = vec![0u8; 8192];
        for (i, &at) in RECORD_WORDS.iter().enumerate() {
            let at = (BASE + at) as usize;
            record[at..at + 4].copy_from_slice(&(0xa000 + i as u32).to_le_bytes());
        }
        let r = warp.upload(&record);
        // Title slots from 16 on are mapped: 20 to host slot 2, 21 to none.
        let mut map = vec![0u8; 64];
        map[16..20].copy_from_slice(&(!2u32).to_le_bytes());
        let m = warp.upload(&map);
        // The decal chain's tables.
        let dword_at = |len: usize, puts: &[(usize, u32)]| {
            let mut b = vec![0u8; len];
            for &(at, v) in puts {
                b[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
            b
        };
        let inst = warp.upload(&dword_at(64, &[(20, 3)]));
        let instances = warp.upload(&dword_at(256, &[(148, 0xabcd_0002)]));
        let x = warp.upload(&dword_at(128, &[(72, 5)]));
        let j_map = warp.upload(&dword_at(1024, &[(532, 7)]));
        let no_j = warp.upload(&dword_at(1024, &[(532, u32::MAX)]));
        let entry_bytes: Vec<(usize, u32)> = (0..256).map(|d| (d * 4, 0x1000_0000 + d as u32 * 4)).collect();
        let decals = warp.upload(&dword_at(1024, &entry_bytes));
        let heap = warp.heap(64);
        warp.texture_view(&heap, 1, Some(&t1));
        warp.texture_view(&heap, 2, Some(&t2));
        warp.raw_view(&heap, 3, &r, 0, 8192);
        warp.raw_view(&heap, 4, &m, 0, 64);
        warp.raw_view(&heap, 5, &inst, 0, 64);
        warp.raw_view(&heap, 6, &instances, 0, 256);
        warp.raw_view(&heap, 7, &x, 0, 128);
        warp.raw_view(&heap, 8, &j_map, 0, 1024);
        // The entries' view: 848 bytes, so entry 8 (800-899) ends early.
        warp.raw_view(&heap, 9, &decals, 0, 848);
        warp.raw_view(&heap, 30, &no_j, 0, 1024);
        // The record's fresh view, then word w's at 11 + w.
        warp.raw_view(&heap, 10, &r, 256, 8192 - 256);
        warp.texture_view(&heap, 11, Some(&t1));
        warp.texture_view(&heap, 12, Some(&t2));
        warp.texture_view(&heap, 13, Some(&t2));
        warp.texture_view(&heap, 14, None);
        warp.texture_view(&heap, scratch_slot(10, RECORD_TEX + 2), Some(&t2));
        warp.texture_view(&heap, 63, None);
        let out = uav_buffer(&warp.device, 2 * SLOT_BYTES).expect("an output buffer");
        let mut k = [0u32; K_COUNT];
        k[K_SEQ] = 77;
        k[K_BASE] = BASE;
        k[K_REC_TABLE] = 3;
        k[K_REC_SCRATCH] = 10;
        k[K_REC_DELTA] = 4;
        (k[K_WINDOW], k[K_MAP_SLOT], k[K_MAP_ON], k[K_LIMIT], k[K_WORDS], k[K_FIRST]) = (16, 4, 1, 63, WORDS as u32, 10);
        k[K_DECAL_ON] = 1;
        k[K_TABLES..K_TABLES + TABLES].copy_from_slice(&[5, 6, 7, 8, 9]);
        // Words 0-3 (two of slot 1, one mapped, one past the map), and the
        // decal word d0+8 naming slot 2.
        for (w, index) in [(0, 1), (1, 1), (2, 20), (3, 21), (RECORD_TEX + 2, 2)] {
            k[K_INDEX + w] = index;
        }
        // The second probe: J = -1 through another map, no texture word.
        let mut none = k;
        none[K_SEQ] = 78;
        none[K_TABLES + form::Table::Map as usize] = 30;
        none[K_INDEX..K_INDEX + WORDS].fill(0);
        // SAFETY: our open list with our heap bound; the two regions of our
        // output buffer, in the common state.
        unsafe {
            warp.list.SetDescriptorHeaps(&[Some(heap.clone())]);
            let gpu = out.GetGPUVirtualAddress();
            record_probe(&warp.list, &probe, &k, gpu + SLOT_BYTES, heap.GetGPUDescriptorHandleForHeapStart());
            record_probe(&warp.list, &probe, &none, gpu, heap.GetGPUDescriptorHandleForHeapStart());
        }
        // As in the runtime: the probe's list, then a list of ours that
        // copies the output back.
        warp.run();
        let bytes = warp.read(&out, 2 * SLOT_BYTES);
        let o = parse(&bytes[SLOT_BYTES as usize..]).expect("a region");
        assert!(ran(&o, 77), "the probe ran");
        let expected: [u32; 16] = std::array::from_fn(|i| 0xa000 + i as u32);
        assert_eq!(o.record_slot, 3);
        assert_eq!(o.record_a, expected, "through the table slot");
        assert_eq!(o.record_b, expected, "through a view of its own");
        // Word 0: slot 1 through both.
        assert_eq!(o.words[0].slot, 1);
        assert_eq!(o.words[0].a.dims, [8, 8, 2]);
        assert_eq!(verdict(true, 1, true, &o.words[0]), (V::Same, ""));
        let unorm = |v: u32| (v as f32 / 255.0).to_bits();
        let (px, py) = coords(8, 8)[5];
        assert_eq!(o.words[0].a.texels[0][5], [unorm(px * 16), unorm(py * 16), unorm(10), unorm(255)], "level 0, point 5");
        let (px, py) = coords(4, 4)[5];
        assert_eq!(o.words[0].a.texels[1][5], [unorm(px * 16 + 1), unorm(py * 16), unorm(10), unorm(255)], "the last level");
        // Word 1: the bookkeeping's view shows another texture.
        assert_eq!(verdict(true, 1, true, &o.words[1]), (V::Differ, "level 0"));
        // Word 2: past the window, mapped to slot 2.
        assert_eq!((o.words[2].slot, o.words[2].entry), (2, !2));
        assert_eq!(verdict(true, 20, true, &o.words[2]).0, V::Same);
        // Word 3: past the window with no entry: the guard slot, a null view.
        assert_eq!(o.words[3].slot, 63);
        assert_eq!(o.words[3].a.dims[2], 0, "a null view has no levels");
        assert_eq!(verdict(true, 21, false, &o.words[3]).0, V::NoB);
        // The decal word: slot 2 through both.
        assert_eq!(o.words[RECORD_TEX + 2].slot, 2);
        assert_eq!(verdict(true, 2, true, &o.words[RECORD_TEX + 2]), (V::Same, ""));
        // The chain, as the CPU reads the same tables.
        let c = o.gpu_chain();
        assert_eq!(c.values(), (3, 0xabcd_0002, 5, 7));
        assert_eq!(o.chain_slots, [5, 6, 7, 8, 9]);
        let entries = c.entries.expect("J >= 0: the entries");
        for d in 0..2 * ENTRY_DWORDS {
            let at = 700 + 4 * d as u32;
            let want = if at + 4 <= 848 { 0x1000_0000 + at } else { 0 };
            assert_eq!(form::word(&entries, 4 * d as u32), Some(want), "entry dword {d} (byte {at})");
        }
        let mut tables = form::tests::Tables::default();
        tables.0 = [dword_at(64, &[(20, 3)]), dword_at(256, &[(148, 0xabcd_0002)]), dword_at(128, &[(72, 5)]), dword_at(1024, &[(532, 7)]), {
            let mut b = dword_at(1024, &entry_bytes);
            b.truncate(848);
            b
        }];
        assert_eq!(form::chain(|t, at, out| tables.read(t, at, out)), Ok(c), "the CPU's chain is the card's");
        // The second probe: J = -1, no entry.
        let n = parse(&bytes[..SLOT_BYTES as usize]).expect("a region");
        assert!(ran(&n, 78));
        assert_eq!(n.gpu_chain().values(), (3, 0xabcd_0002, 5, -1));
        assert_eq!(n.gpu_chain().entries, None);
        assert!(n.entries.iter().all(|&b| b == 0), "J < 0: zeros written");
        assert_eq!(n.chain_slots[form::Table::Map as usize], 30);
    }

    /// A device of the software adapter and the little the test needs.
    mod warp {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::Interface;

        pub(super) struct Warp {
            pub(super) device: ID3D12Device,
            queue: ID3D12CommandQueue,
            allocator: ID3D12CommandAllocator,
            pub(super) list: ID3D12GraphicsCommandList,
            fence: ID3D12Fence,
            done: u64,
            event: HANDLE,
            /// Upload buffers kept until the list ran.
            kept: Vec<ID3D12Resource>,
            /// One test on the software adapter at a time (`crate::test_warp`).
            _warp: crate::test_warp::Hold,
        }

        fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, bytes: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut b: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut b) }.expect("a buffer");
            b.expect("a buffer")
        }

        impl Warp {
            pub(super) fn new() -> Option<Self> {
                let hold = crate::test_warp::hold();
                // SAFETY: plain DXGI and D3D12 creation calls.
                unsafe {
                    let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                    let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                    let mut device: Option<ID3D12Device> = None;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                    let device = device?;
                    let queue: ID3D12CommandQueue =
                        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).ok()?;
                    let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                    let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                    let event = CreateEventW(None, false, false, None).ok()?;
                    Some(Warp { device, queue, allocator, list, fence, done: 0, event, kept: Vec::new(), _warp: hold })
                }
            }

            /// An upload buffer holding `bytes`.
            pub(super) fn upload(&mut self, bytes: &[u8]) -> ID3D12Resource {
                let b = buffer(&self.device, D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, D3D12_RESOURCE_STATE_GENERIC_READ);
                let mut data = std::ptr::null_mut();
                // SAFETY: the mapping holds the buffer's bytes until unmapped.
                unsafe {
                    b.Map(0, None, Some(&mut data)).expect("mapped");
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
                    b.Unmap(0, None);
                }
                b
            }

            /// An 8 by 8 RGBA8 texture of two levels: texel (x, y) of level
            /// m is (16x + m, 16y, `seed`, 255).
            pub(super) fn texture(&mut self, seed: u8) -> ID3D12Resource {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 8,
                    Height: 8,
                    DepthOrArraySize: 1,
                    MipLevels: 2,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let mut t: Option<ID3D12Resource> = None;
                let mut fps = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
                let mut total = 0u64;
                // SAFETY: plain creation and a footprint query for 2 levels.
                unsafe {
                    self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut t).expect("a texture");
                    self.device.GetCopyableFootprints(&desc, 0, 2, 0, Some(fps.as_mut_ptr()), None, None, Some(&mut total));
                }
                let t = t.expect("a texture");
                let mut bytes = vec![0u8; total as usize];
                for (m, fp) in fps.iter().enumerate() {
                    let side = 8 >> m;
                    for y in 0..side {
                        for x in 0..side {
                            let at = fp.Offset as usize + y * fp.Footprint.RowPitch as usize + x * 4;
                            bytes[at..at + 4].copy_from_slice(&[(16 * x + m) as u8, (16 * y) as u8, seed, 255]);
                        }
                    }
                }
                let up = self.upload(&bytes);
                // SAFETY: our open list; live resources laid out by the
                // footprints; the texture moved to the shader read states.
                unsafe {
                    for (m, fp) in fps.iter().enumerate() {
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&t),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: m as u32 },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&up),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp },
                        };
                        self.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                    let read = D3D12_RESOURCE_STATES(0x40 | 0x80);
                    self.list.ResourceBarrier(&[crate::host::transition(&t, D3D12_RESOURCE_STATE_COPY_DEST, read)]);
                }
                self.kept.push(up);
                t
            }

            pub(super) fn heap(&self, n: u32) -> ID3D12DescriptorHeap {
                let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: n,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                };
                // SAFETY: plain creation.
                unsafe { self.device.CreateDescriptorHeap(&desc) }.expect("a view heap")
            }

            fn cpu(&self, heap: &ID3D12DescriptorHeap, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
                // SAFETY: plain queries of a live heap.
                unsafe {
                    let step = self.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + (slot * step) as usize }
                }
            }

            /// Slot `slot`: a view of all of `t` (none: a null 2D view).
            pub(super) fn texture_view(&self, heap: &ID3D12DescriptorHeap, slot: u32, t: Option<&ID3D12Resource>) {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: u32::MAX, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
                    },
                };
                // SAFETY: a slot of our heap; a live texture or none.
                unsafe { self.device.CreateShaderResourceView(t, Some(&desc), self.cpu(heap, slot)) };
            }

            /// Slot `slot`: a raw view of `len` bytes of `b` from `offset`.
            pub(super) fn raw_view(&self, heap: &ID3D12DescriptorHeap, slot: u32, b: &ID3D12Resource, offset: u64, len: u64) {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV { FirstElement: offset / 4, NumElements: (len / 4) as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                    },
                };
                // SAFETY: a slot of our heap; the range lies in the buffer.
                unsafe { self.device.CreateShaderResourceView(b, Some(&desc), self.cpu(heap, slot)) };
            }

            /// Runs the list and waits, then opens it again.
            pub(super) fn run(&mut self) {
                self.done += 1;
                // SAFETY: our list, queue, fence and event.
                unsafe {
                    self.list.Close().expect("closed");
                    self.queue.ExecuteCommandLists(&[Some(self.list.cast().expect("a list"))]);
                    self.queue.Signal(&self.fence, self.done).expect("signalled");
                    self.fence.SetEventOnCompletion(self.done, self.event).expect("an event");
                    WaitForSingleObject(self.event, INFINITE);
                    self.allocator.Reset().expect("reset");
                    self.list.Reset(&self.allocator, None).expect("reset");
                }
                self.kept.clear();
            }

            /// `bytes` of `b` (in the common state) after what the list
            /// recorded has run.
            pub(super) fn read(&mut self, b: &ID3D12Resource, bytes: u64) -> Vec<u8> {
                let back = buffer(&self.device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
                // SAFETY: our open list; two live buffers of `bytes` bytes.
                unsafe { self.list.CopyBufferRegion(&back, 0, b, 0, bytes) };
                self.run();
                let mut data = std::ptr::null_mut();
                // SAFETY: the mapping holds `bytes` bytes until unmapped.
                unsafe {
                    back.Map(0, None, Some(&mut data)).expect("mapped");
                    let v = std::slice::from_raw_parts(data.cast::<u8>(), bytes as usize).to_vec();
                    back.Unmap(0, None);
                    v
                }
            }
        }

        impl Drop for Warp {
            fn drop(&mut self) {
                // SAFETY: our event handle.
                unsafe {
                    let _ = windows::Win32::Foundation::CloseHandle(self.event);
                }
            }
        }
    }
}
