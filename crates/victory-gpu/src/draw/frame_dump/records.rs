//! VIcky (`VICTORY_FRAME_DUMP_VS`, `VICTORY_DUMP_RECORD`; both off by
//! default): the material records the draws of some vertex shaders read,
//! over windows of presented frames, as lines of
//! `records-<tag>.jsonl`, with no picture and (unless
//! `VICTORY_DUMP_RECORD=card`) no texture read back.
//!
//! A character's printed shirt comes out with the right print and the wrong
//! colourway, or as a mosaic, and the colours differ from run to run.
//! Fable's reading of its pixel shaders :
//! the colours come from a 3,840-byte material record at byte BASE (the
//! per-draw constant word `s1+56+0x1c`) of the raw buffer view at table
//! entry `s0+160`; a layer index k (0 to 7) picks colour vectors and texture
//! words from it, and k comes from a selector texture the record's word +0
//! names (or from a mesh attribute, as the flags word +3600 says against a
//! word of `s1+8`). Textures a record names are picked by computed index,
//! named by no table. The question: is the selector (or another texture a
//! record names) unmade, partly streamed, clamped or stale in the runs that
//! break?
//!
//! - **Switches** (none in the translation's fingerprint):
//!   `VICTORY_FRAME_DUMP_VS=<hash>[,...]` names the vertex shaders (hex
//!   prefixes); with it `VICTORY_FRAME_DUMP` is the window of presented
//!   frames, `<from>-<to>` (or single frames, comma-separated), and no frame
//!   is dumped as `super` dumps one (no pixel needed: cutscene timing moves
//!   by tens of frames from run to run, so a window catches the shot where
//!   a fixed frame misses it). `VICTORY_DUMP_RECORD=1` reads the records.
//!   `VICTORY_FRAME_DUMP_TAG` names the file, `VICTORY_FRAME_DUMP_MB` caps
//!   the bytes read back from the card.
//! - **Draw lines.** Every draw of those shaders in a window (one line per
//!   draw and frame), at its submission (the heap sync and the refreshes
//!   done: what the card will find): its pixel shader, list, counts, BASE,
//!   and the table entries `s0+160`, `s1+56`, `s1+16` and `s1+8` (address,
//!   length, the host copy of a buffer, and the first 32 words of the last
//!   three); with the records, the record's hashes and its selector, the
//!   decal chain's own entries `s0+192`, `s0+656`, `s0+712` and `s1+0` (its
//!   first 32 words), and the chain from title memory and the host copies.
//! - **Decals** (`form::chain`):
//!   the clothing pixel shader blends two decal layers over the albedo,
//!   named by a chain of table reads, not by the record: `inst` = `s1+8`
//!   byte 20, `e` = `s0+712` byte `inst * 48 + 4` (low 16 bits), `x` =
//!   `s1+0` byte 72, J = `s0+656` byte `(e << 8) + (x << 2)` (signed, -1:
//!   none), entries J and J + 1 of `s0+192` (100 bytes each). Their words
//!   +0/+4/+8 are texture indices where the shader takes them so
//!   (`form::decal_words`): they join the record's texture words in the
//!   record lines, the card reads and the GPU probes.
//! - **Records** (`VICTORY_DUMP_RECORD=1`): the 3,840 bytes at the view's
//!   address + BASE in title memory and in the host copy's CPU side, and in
//!   the card's copy for a copy in the card's memory (read back at a later
//!   present, after the submission ran: [`card_reads`]); the copy's number,
//!   whether it is in the card's memory or in place, and whether shaders
//!   may be writing it. The texture words (`form::texture_words`) are
//!   decoded as title heap indices and each texture is looked at
//!   ([`probe`]): the slot audit's kind, its title address, format, size and
//!   levels, the levels the title's view reaches against those the title
//!   holds (`crate::miplevels::judged_now`), where the clamps or levels on
//!   demand start the host view, a cheap hash per level of title memory now
//!   against the one its last upload took ([`detiled`], from the start), and
//!   its place in the queue of textures picked by index. A record's line is
//!   written when it is first seen and again for each change (its bytes, its
//!   card copy, its textures: a phase); each version's bytes once.
//! - **Card reads** (`VICTORY_DUMP_RECORD=card`, [`card`]): for the draws of
//!   chosen records (`VICTORY_DUMP_RECORD_BASE=<n>[,...]`, else those whose
//!   flags have bit 0 set), the host textures their head and print words'
//!   slots show, read back whole and hashed per level against the title's
//!   memory detiled and the last upload (DDS files of the levels that
//!   differ), with the resource's identity and what overlaps it; the mesh
//!   shader's geometry root view in title memory, host copy and card copy;
//!   the host samplers the sampler words name.
//! - **GPU probes** (`VICTORY_DUMP_RECORD=gpu`, [`gpu`]): everything `card`
//!   does, and for the draws of the chosen records (every
//!   [`gpu::EVERY`] frames per record) a compute dispatch of ours right
//!   after the draw in the same list, with the same view heap: texels of
//!   the head and print words' textures through the heap slot the shader
//!   reads (the translator's heap map and clamp applied) against the same
//!   through a fresh view of the host resource the bookkeeping says the
//!   slot shows, and 16 words of the record through the table entry
//!   `s0+160` against a fresh raw view of its host copy; read back at a
//!   later present.
//! - **Index 0** names no texture: its state is `none` (not `unmade`).
//! - **Cost.** Off: one flag a draw. On: draws outside the windows cost the
//!   same flag and a frame check; each upload hashes its levels (cheap
//!   hash); in the windows the record is hashed a draw, the selector looked
//!   at a frame, the other textures every [`PROBE_FRAMES`] frames, a level's
//!   memory hashed whole only when its sampled ends changed (or every
//!   [`FULL_FRAMES`] frames), and the card read for a record when it
//!   changes or every [`CARD_FRAMES`] frames, in batches. Tables are bounded;
//!   lines go to a thread of their own.
//!
//! shortcut: the card copy is read at a later present, after other
//! submissions may have changed it; the record is read for draws the host
//! drew only.

use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Instant;

use victory_shader::{ResourceType, RootType};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::descriptor::View;
use crate::descriptor::host::HostHeap;
use crate::draw::{Root, State, bake_sources, bake_uploads};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

mod card;
mod form;
mod gpu;

use form::{Level, RECORD, State as TexState, Tex, Verdict, ZEROED};

/// The table entries a draw line carries: name, root parameter, dwords into
/// the table, and words read from it. The last four, with `s1+8`, are the
/// decal chain's tables (`form::Table`).
const N_ENTRIES: usize = 8;
const ENTRIES: [(&str, u32, u32, usize); N_ENTRIES] = [
    ("s0+160", 0, 160, 0),
    ("s1+56", 1, 56, 32),
    ("s1+16", 1, 16, 32),
    ("s1+8", 1, 8, 32),
    ("s0+192", 0, 192, 0),
    ("s0+656", 0, 656, 0),
    ("s0+712", 0, 712, 0),
    ("s1+0", 1, 0, 32),
];
const RECORD_ENTRY: usize = 0;
const CONSTANTS_ENTRY: usize = 1;
const FLAGS_ENTRY: usize = 3;
/// The first entry only the records read (`VICTORY_DUMP_RECORD`): the decal
/// chain's own.
const DECAL_ENTRIES: usize = 4;
/// The word of `s1+56` that holds BASE (byte 0x1c).
const BASE_WORD: usize = 7;
/// Presented frames before a record's textures are looked at again (the
/// selector: every frame).
const PROBE_FRAMES: u64 = 8;
/// Presented frames before a record's card copy is read again.
const CARD_FRAMES: u64 = 60;
/// Presented frames before a level is hashed whole again although its
/// sampled ends did not change; bytes sampled at each end of a level.
const FULL_FRAMES: u64 = 64;
const SAMPLE: u64 = 4096;
/// Presents a draw waits for its list's submission before it is written
/// as not submitted.
const WAIT_PRESENTS: u64 = 16;
/// Card reads: at most this many a present, in batches of this many or
/// once the oldest has waited this many presents.
const CARD_PER_PRESENT: usize = 64;
const CARD_BATCH: usize = 8;
const CARD_WAIT: u64 = 4;
/// Table bounds.
const KEYS_MOST: usize = 4096;
const PROBES_MOST: usize = 8192;
const TOOK_MOST: usize = 1 << 16;
const TITLE_MOST: usize = 8192;
const PENDING_MOST: usize = 1 << 16;
const CARDS_MOST: usize = 1024;
const WRITTEN_MOST: usize = 1 << 16;
const LINES_QUEUE: usize = 8192;

/// What the switches ask.
struct Asked {
    vs: Vec<String>,
    windows: Vec<(u64, u64)>,
    record: bool,
    /// `VICTORY_DUMP_RECORD=card` (or `gpu`), `VICTORY_DUMP_RECORD=gpu`, and
    /// `VICTORY_DUMP_RECORD_BASE`.
    card: bool,
    gpu: bool,
    bases: Vec<u32>,
    file: PathBuf,
    /// The most bytes read back from the card over the run.
    cap: u64,
}

fn shaders() -> &'static Vec<String> {
    static VS: OnceLock<Vec<String>> = OnceLock::new();
    VS.get_or_init(|| form::parse_shaders(std::env::var("VICTORY_FRAME_DUMP_VS").ok().as_deref()))
}

/// Whether `VICTORY_FRAME_DUMP_VS` names a shader (`VICTORY_FRAME_DUMP` is
/// then this module's window, `super` dumps no frame).
pub(crate) fn vs_set() -> bool {
    !shaders().is_empty()
}

fn asked() -> &'static Asked {
    static ASKED: OnceLock<Asked> = OnceLock::new();
    ASKED.get_or_init(|| {
        let vs = shaders().clone();
        let windows =
            if vs.is_empty() { Vec::new() } else { form::parse_windows(std::env::var("VICTORY_FRAME_DUMP").ok().as_deref()) };
        let (record, card, gpu) = form::parse_record(std::env::var("VICTORY_DUMP_RECORD").ok().as_deref());
        let bases = form::parse_bases(std::env::var("VICTORY_DUMP_RECORD_BASE").ok().as_deref());
        let dump = super::asked();
        let file = dump.root.join(format!("records-{}.jsonl", dump.tag));
        if !vs.is_empty() {
            tracing::info!(
                vs = ?vs,
                windows = ?windows,
                record,
                card,
                gpu,
                bases = ?bases,
                file = %file.display(),
                "material records: the draws of these vertex shaders in these windows of presented frames, a line each \
                 (VICTORY_FRAME_DUMP_VS, VICTORY_FRAME_DUMP as windows; no frame dumped); with VICTORY_DUMP_RECORD=1 their \
                 3,840-byte records at s0+160 + s1+56+0x1c in title memory, the host copy and the card copy, and the textures \
                 the records name; a 'material records:' line every 5 s. With VICTORY_DUMP_RECORD=card, for the draws of the \
                 records VICTORY_DUMP_RECORD_BASE names (else those whose flags have bit 0 set): the host textures of their \
                 head and print words read back per level, the geometry root view and the samplers (a 'material records \
                 card:' line every 5 s). With VICTORY_DUMP_RECORD=gpu, also a probe of ours after those draws in their \
                 list: the textures through the heap slots the shader reads against fresh views of what the bookkeeping \
                 says the slots show, and the record through s0+160 against its host copy (a 'material records gpu:' line \
                 every 5 s)"
            );
            if windows.is_empty() {
                tracing::warn!("material records: VICTORY_FRAME_DUMP_VS without a window in VICTORY_FRAME_DUMP (<from>-<to>): nothing recorded");
            }
        }
        Asked { vs, windows, record, card, gpu, bases, file, cap: dump.budget }
    })
}

/// Whether the draws are recorded: shaders and a window.
pub(crate) fn on() -> bool {
    let a = asked();
    !a.vs.is_empty() && !a.windows.is_empty()
}

/// Whether the records are read (`VICTORY_DUMP_RECORD=1`).
fn reading() -> bool {
    on() && asked().record
}

/// Whether a draw's bind notes the table offsets it gives its shaders, for
/// the GPU probe after it (`VICTORY_DUMP_RECORD=gpu`, in a window).
pub(crate) fn gpu_noting() -> bool {
    gpu::noting()
}

/// The frame of a draw recorded now (`presented + 1`), if in a window.
fn window_frame() -> Option<u64> {
    let frame = crate::queue::presented() + 1;
    form::in_windows(&asked().windows, frame).then_some(frame)
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The counts of the `material records:` line, since the start.
#[derive(Clone, Copy)]
enum C {
    Draws,
    Dropped,
    Reset,
    Late,
    Reads,
    NotRead,
    TitleHost,
    PastView,
    CardReads,
    CardFailed,
    CardSkipped,
    HostCard,
    TitleCard,
    RecordLines,
    Lines,
    LinesLost,
    Overflow,
    ProbeUs,
    Probes,
}

static COUNTS: [AtomicU64; 19] = [const { AtomicU64::new(0) }; 19];
/// Draws by their selector's state, and the texture words of the record
/// lines written by theirs (in `form::State::ALL`'s order; index 0 words
/// count as `none`, not as unmade).
static SELECTOR: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static WORDS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn count(c: C, by: u64) {
    COUNTS[c as usize].fetch_add(by, Relaxed);
}

fn counted(c: C) -> u64 {
    COUNTS[c as usize].load(Relaxed)
}

/// A draw waiting for its list's submission.
struct Pending {
    draw: form::Draw,
    /// The views of its entries ([`ENTRIES`]), as recorded.
    views: [Option<View>; N_ENTRIES],
    /// The view heap bound (title object; 0: none).
    heap: usize,
    /// With the card reads: the sampler heap bound (title object; 0: none)
    /// and the title address of the geometry root view
    /// (`card::GEOMETRY_ROOT`).
    samplers: usize,
    geometry: Option<u64>,
    /// The presented frame it was recorded at.
    presented: u64,
}

static PENDING: LazyLock<Mutex<HashMap<usize, Vec<Pending>>>> = LazyLock::new(Mutex::default);
static ANY_PENDING: AtomicBool = AtomicBool::new(false);
static SEQ: AtomicU64 = AtomicU64::new(0);

impl State {
    /// `VICTORY_FRAME_DUMP_VS`: a draw (`drawn`: recorded on the host) of
    /// `kind` with `counts` in `list`; if its vertex shader is asked for and
    /// its frame is in a window, its entries, kept for its submission.
    pub(super) fn record_draw(&self, list: &HostList, kind: &'static str, counts: [u32; 3], drawn: bool) {
        let Some(frame) = window_frame() else {
            return;
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute {
            return;
        }
        let (vs, ps, _) = super::shaders(p);
        if !asked().vs.iter().any(|v| vs.starts_with(v.as_str())) {
            return;
        }
        let mut views: [Option<View>; N_ENTRIES] = Default::default();
        let mut entries = Vec::with_capacity(ENTRIES.len());
        // The decal chain's own entries with the records only.
        let n = if asked().record { N_ENTRIES } else { DECAL_ENTRIES };
        for (i, &(label, slot, offset, words)) in ENTRIES[..n].iter().enumerate() {
            let (entry, view) = self.record_entry(p, label, (slot, offset), words);
            entries.push(entry);
            views[i] = view;
        }
        let base = entries[CONSTANTS_ENTRY].words.get(BASE_WORD).copied();
        count(C::Draws, 1);
        if !drawn {
            count(C::Dropped, 1);
        }
        let heap = self.heaps.iter().copied().find(|&h| h != 0 && !crate::descriptor::heap(h as This).samplers()).unwrap_or(0);
        let (samplers, geometry) = if card::on() {
            let samplers = self.heaps.iter().copied().find(|&h| h != 0 && crate::descriptor::heap(h as This).samplers()).unwrap_or(0);
            (samplers, self.geometry_view(p))
        } else {
            (0, None)
        };
        let draw = form::Draw {
            frame,
            seq: SEQ.fetch_add(1, Relaxed),
            kind,
            drawn,
            submitted: "yes",
            vs,
            ps,
            list: bake_uploads::list_key(list),
            counts,
            base,
            entries,
            rec: None,
            selector: None,
        };
        let key = draw.list;
        let mut pending = lock(&PENDING);
        if pending.values().map(Vec::len).sum::<usize>() >= PENDING_MOST {
            count(C::Overflow, 1);
            return;
        }
        pending.entry(key).or_default().push(Pending { draw, views, heap, samplers, geometry, presented: crate::queue::presented() });
        ANY_PENDING.store(true, Relaxed);
    }

    /// The title address of the root view the first stage of `p` reads as
    /// `t3` in space 1 (title root parameter `card::GEOMETRY_ROOT`), if it
    /// reads one and the title set it.
    fn geometry_view(&self, p: &HostPipeline) -> Option<u64> {
        let reads = p.stages.first().is_some_and(|s| s.root_srvs.iter().any(|&(slot, _)| slot == card::GEOMETRY_ROOT));
        match self.roots_ref(false).get(usize::from(card::GEOMETRY_ROOT)) {
            Some(&Root::View(address)) if reads => Some(address),
            _ => None,
        }
    }

    /// Table entry `slot`+`offset` of `p` (named `label`), with the first
    /// `words` words of a constant or buffer view: what a draw line says of
    /// it, and its view.
    fn record_entry(&self, p: &HostPipeline, label: &'static str, (slot, offset): (u32, u32), words: usize) -> (form::Entry, Option<View>) {
        let mut e = form::Entry { label, kind: "unused", ..form::Entry::default() };
        let used = p.stages.iter().any(|s| {
            s.translated().used.iter().any(|u| {
                u.root == RootType::Table && u.kind != ResourceType::Sampler && u32::from(u.slot) == slot && u.table_offset_dwords == offset
            })
        });
        if !used {
            return (e, None);
        }
        let Some(Root::Table(table)) = self.roots_ref(false).get(slot as usize) else {
            e.kind = "no table";
            return (e, None);
        };
        let Some(view) = crate::descriptor::view(table + u64::from(offset) * 4) else {
            e.kind = "no view";
            return (e, None);
        };
        let range = match &view {
            View::Constant(address, size) => {
                e.kind = "constant";
                Some((*address, u64::from(*size)))
            }
            other => {
                let range = crate::descriptor::host::buffer_range(other);
                e.kind = match range {
                    Some(_) => "buffer",
                    None if crate::descriptor::host::is_texture_view(other) => "texture",
                    None => "other",
                };
                range
            }
        };
        if let Some((addr, len)) = range {
            (e.addr, e.len) = (addr, len);
            if words > 0
                && let Some(w) = bake_sources::words_at(addr, len.min(words as u64 * 4))
            {
                e.words = w;
            }
        }
        (e, Some(view))
    }
}

/// The draws of `key`'s lists (all of them: `None`), or of lists recorded
/// `WAIT_PRESENTS` presents before `late_at`: taken.
fn take_pending(keys: Option<&[usize]>, late_at: Option<u64>) -> Vec<Pending> {
    if !ANY_PENDING.load(Relaxed) {
        return Vec::new();
    }
    let mut pending = lock(&PENDING);
    let mut out = Vec::new();
    match (keys, late_at) {
        (Some(keys), _) => {
            for k in keys {
                out.extend(pending.remove(k).unwrap_or_default());
            }
        }
        (None, Some(now)) => {
            for v in pending.values_mut() {
                let (late, keep): (Vec<Pending>, Vec<Pending>) =
                    std::mem::take(v).into_iter().partition(|p| p.presented + WAIT_PRESENTS < now);
                *v = keep;
                out.extend(late);
            }
            pending.retain(|_, v| !v.is_empty());
        }
        (None, None) => {}
    }
    ANY_PENDING.store(!pending.is_empty(), Relaxed);
    out
}

/// After the heap sync of a submission and its lists' refreshes
/// (`super::submitted`): the draws of its lists, read and written.
pub(crate) fn submitted(runs: &[&HostList]) {
    gpu::submitted(runs);
    if !ANY_PENDING.load(Relaxed) || !on() {
        return;
    }
    let keys: Vec<usize> = runs.iter().map(|l| bake_uploads::list_key(l)).collect();
    for p in take_pending(Some(keys.as_slice()), None) {
        finish(p, "yes");
    }
}

/// At the reset of `list` (`super::reset`): its draws were never submitted.
pub(crate) fn reset(list: &HostList) {
    gpu::reset(list);
    if !ANY_PENDING.load(Relaxed) {
        return;
    }
    for p in take_pending(Some(&[bake_uploads::list_key(list)][..]), None) {
        finish(p, "reset");
    }
}

/// At the present of presented frame `frame` (`super::presented`): draws
/// whose list was not submitted in time written; the card reads due; the
/// line every 5 s.
pub(crate) fn presented(frame: u64) {
    if !on() {
        return;
    }
    for p in take_pending(None, Some(frame)) {
        finish(p, "late");
    }
    card_reads(frame);
    card::reads(frame);
    gpu::reads(frame);
    status();
}

/// A host copy's state, over `[address, address + len)`.
fn copy_state(s: &crate::shadow::Shadow, address: u64, len: u64) -> form::HostCopy {
    form::HostCopy {
        id: s.id(),
        carded: s.carded(),
        in_place: s.in_place(),
        pending: s.writes_pending(),
        pending_over: s.writes_pending_over(address, len),
    }
}

/// The entry of [`ENTRIES`] that a table of the decal chain is.
fn table_entry(t: form::Table) -> usize {
    match t {
        form::Table::Inst => FLAGS_ENTRY,
        form::Table::Entries => DECAL_ENTRIES,
        form::Table::Map => DECAL_ENTRIES + 1,
        form::Table::Instances => DECAL_ENTRIES + 2,
        form::Table::X => DECAL_ENTRIES + 3,
    }
}

/// A draw's tables of the decal chain, in `form::TABLES`' order: its entry
/// and view of each, as `State::record_entry` gives them.
type Tables<'a> = [(&'a form::Entry, Option<&'a View>); 5];

/// A pending draw's tables of the decal chain.
fn draw_tables(p: &Pending) -> Tables<'_> {
    form::TABLES.map(|t| (&p.draw.entries[table_entry(t)], p.views[table_entry(t)].as_ref()))
}

/// The decal chain's tables as a draw found them (`form::TABLES`' order):
/// each view's title address and bytes, and with the host side its host
/// copy.
struct ChainTables {
    views: [(u64, u64); 5],
    copies: [Option<Arc<crate::shadow::Shadow>>; 5],
}

/// The chain's tables of a draw: none when no stage of it reads any of
/// them (its shaders have no decals). Else each must be a buffer or
/// constant view, and for the `host` side have a host copy.
fn chain_tables(tables: &Tables<'_>, host: bool) -> Option<Result<ChainTables, &'static str>> {
    if tables.iter().all(|(e, _)| e.kind == "unused") {
        return None;
    }
    let mut out = ChainTables { views: [(0, 0); 5], copies: Default::default() };
    for (i, (e, view)) in tables.iter().enumerate() {
        match e.kind {
            "buffer" | "constant" => {}
            "unused" => return Some(Err("a decal table is not read by the draw's shaders")),
            _ => return Some(Err("a decal table is no buffer view")),
        }
        out.views[i] = (e.addr, e.len);
        if host {
            let copy = match (e.kind, view) {
                ("buffer", Some(v)) => crate::descriptor::host::buffer_copy(v).map(|c| c.0),
                ("constant", _) => crate::shadow::find(e.addr, e.len),
                _ => None,
            };
            match copy {
                Some(c) => out.copies[i] = Some(c),
                None => return Some(Err("a decal table has no host copy")),
            }
        }
    }
    Some(Ok(out))
}

/// The chain read from title memory, or (`host`) from the host copies' CPU
/// side; or why it could not be. Past a view's end the shader reads zeros,
/// and so does this.
fn read_chain(t: &ChainTables, host: bool) -> Result<form::Chain, &'static str> {
    form::chain(|table, at, out| {
        let i = table as usize;
        out.fill(0);
        let (addr, len) = t.views[i];
        let n = form::in_view(len, at, out.len());
        if n == 0 {
            return true;
        }
        let address = addr + u64::from(at);
        if host {
            t.copies[i].as_ref().is_some_and(|s| s.host_bytes(address, &mut out[..n]))
        } else {
            crate::host::read_into(address as *const u8, &mut out[..n])
        }
    })
    .map_err(form::Table::not_read)
}

/// One side of a draw's decal chain now (title memory, or `host`: its host
/// copies); none when its shaders read no decal table.
fn chain_side(tables: &Tables<'_>, host: bool) -> Option<Result<form::Chain, &'static str>> {
    Some(chain_tables(tables, host)?.and_then(|t| read_chain(&t, host)))
}

/// A draw's decal chain from title memory and from its host copies, now;
/// none when its shaders read no decal table.
fn chains(tables: &Tables<'_>) -> Option<form::Chains> {
    Some(form::Chains { title: chain_side(tables, false)?, host: chain_side(tables, true)? })
}

/// A draw done with (`submitted`: `yes`, `reset` or `late`): its host
/// copies and record read (submitted draws the host drew), and its line.
fn finish(mut p: Pending, submitted: &'static str) {
    p.draw.submitted = submitted;
    match submitted {
        "reset" => count(C::Reset, 1),
        "late" => count(C::Late, 1),
        _ => {}
    }
    // (A draw the host did not draw made no host copy: none is asked for.)
    if submitted == "yes" && p.draw.drawn {
        for (e, view) in p.draw.entries.iter_mut().zip(&p.views) {
            if e.kind == "buffer"
                && let Some(view) = view
                && let Some((shadow, ..)) = crate::descriptor::host::buffer_copy(view)
            {
                e.copy = Some(copy_state(&shadow, e.addr, e.len));
            }
        }
        if reading() {
            read_record(&mut p);
        }
    }
    send(Job::Line(form::draw_line(&p.draw)));
}

/// What is kept of a record (view address, BASE) between its draws.
#[derive(Default)]
struct Key {
    /// Its lines so far, the last line's number, and what that line said.
    lines: u32,
    phase: u32,
    title: Option<u64>,
    host: Option<u64>,
    card: Option<u64>,
    /// The signature of its textures, and the frames they were last looked
    /// at and its card copy last asked for.
    sig: u64,
    probed: u64,
    card_at: u64,
}

static KEYS: LazyLock<Mutex<HashMap<(u64, u32), Key>>> = LazyLock::new(Mutex::default);
static BASES: LazyLock<Mutex<HashSet<u32>>> = LazyLock::new(Mutex::default);

fn h64(bytes: &[u8]) -> u64 {
    crate::texexact::h64(&blake3::hash(bytes))
}

/// `VICTORY_DUMP_RECORD=1`: the record of a submitted draw, read in title
/// memory and in its host copy, its selector looked at, and its line
/// written when due (or left for a card read).
fn read_record(p: &mut Pending) {
    let not_read = |p: &mut Pending, why: &'static str| {
        count(C::NotRead, 1);
        p.draw.rec = Some(form::Rec { not_read: Some(why), ..form::Rec::default() });
    };
    let Some(base) = p.draw.base else {
        return not_read(p, "no BASE (s1+56 not read)");
    };
    let entry = &p.draw.entries[RECORD_ENTRY];
    let (view_addr, view_len) = (entry.addr, entry.len);
    if entry.kind != "buffer" {
        return not_read(p, "s0+160 is no buffer view");
    }
    let Some((shadow, ..)) = p.views[RECORD_ENTRY].as_ref().and_then(crate::descriptor::host::buffer_copy) else {
        return not_read(p, "s0+160 has no host copy");
    };
    let frame = p.draw.frame;
    let addr = view_addr + u64::from(base);
    // The shaders read zeros past the view's end.
    let in_view = view_len.saturating_sub(u64::from(base)).min(RECORD as u64) as usize;
    let (mut title, mut host) = (vec![0u8; RECORD], vec![0u8; RECORD]);
    let title_ok = in_view == 0 || crate::host::read_into(addr as *const u8, &mut title[..in_view]);
    let host_ok = in_view == 0 || shadow.host_bytes(addr, &mut host[..in_view]);
    let (title_hash, host_hash) = (title_ok.then(|| h64(&title)), host_ok.then(|| h64(&host)));
    let copy = copy_state(&shadow, addr, RECORD as u64);
    count(C::Reads, 1);
    if title_hash != host_hash {
        count(C::TitleHost, 1);
    }
    if in_view < RECORD {
        count(C::PastView, 1);
    }
    {
        let mut bases = lock(&BASES);
        if bases.len() < KEYS_MOST {
            bases.insert(base);
        }
    }
    // What the card reads: the host copy (the title's bytes if it could not
    // be read).
    let bytes: &[u8] = if host_ok { &host } else { &title };
    let mut decoded = form::decode(bytes);
    // The decal chain now, title and host; its words as the card reads them
    // (the host's, or the title's if the host's could not be read), after
    // the record's.
    let chains = chains(&draw_tables(p));
    let side = |title: bool| {
        chains.as_ref().and_then(|c| if title { c.title.as_ref().ok() } else { c.host.as_ref().ok().or(c.title.as_ref().ok()) })
    };
    let decals = side(false).map(form::decal_words);
    let title_decals = side(true).map(form::decal_words);
    if let Some(c) = side(false) {
        decoded.extend(form::decode_decals(c));
    }
    let decal_of = |w: &Option<[form::DecalWord; 6]>, n: &form::Named| {
        let d = n.role.decal()?;
        w.as_ref()?.iter().find(|w| w.n == d && w.at == n.at).copied()
    };
    let heap = (p.heap != 0).then(|| crate::descriptor::heap(p.heap as This));
    let hosted = heap.and_then(|h| h.host().map(|hh| (h, hh)));
    let look = |index: u32, age: u64| match hosted {
        Some((h, hh)) => probe(h, hh, index, frame, age),
        None => Arc::new(Tex::none("no view heap")),
    };
    let selector = decoded[0].index;
    let sel = look(selector, 1);
    if let Some(i) = TexState::ALL.iter().position(|&s| s == sel.state) {
        SELECTOR[i].fetch_add(1, Relaxed);
    }
    let key_name = format!("{view_addr:#x}+{base}");
    if card::on() && form::base_chosen(&asked().bases, base, form::word(bytes, form::FLAGS)) {
        card::draw(&card::Draw {
            key: &key_name,
            base,
            frame,
            ps: &p.draw.ps,
            decoded: &decoded,
            record: bytes,
            heap: hosted,
            samplers: p.samplers,
            geometry: p.geometry,
        });
    }
    let mut rec = form::Rec {
        key: key_name.clone(),
        title: title_hash,
        host: host_hash,
        in_view: in_view as u32,
        flags: form::word(bytes, form::FLAGS),
        copy,
        decal: chains.clone(),
        ..form::Rec::default()
    };
    p.draw.selector = Some((selector, (*sel).clone()));
    // Whether the record's line is due, its textures to be looked at, its
    // card copy to be read.
    let key = (view_addr, base);
    let (first, changed, probe_due, card_due, old_sig) = {
        let mut keys = lock(&KEYS);
        if !keys.contains_key(&key) && keys.len() >= KEYS_MOST {
            count(C::Overflow, 1);
            p.draw.rec = Some(rec);
            return;
        }
        let k = keys.entry(key).or_default();
        let first = k.lines == 0;
        let changed = !first && (k.title, k.host) != (title_hash, host_hash);
        let probe_due = first || changed || frame >= k.probed + PROBE_FRAMES;
        if probe_due {
            k.probed = frame;
        }
        let card_due = copy.carded && in_view > 0 && (first || changed || frame >= k.card_at + CARD_FRAMES);
        if card_due {
            k.card_at = frame;
        }
        (first, changed, probe_due, card_due, k.sig)
    };
    let words: Vec<form::Word> = if probe_due || card_due {
        decoded
            .iter()
            .map(|n| form::Word {
                named: *n,
                title_index: match n.role.decal() {
                    None => (title_ok && host_ok).then(|| form::word(&title, n.at)).flatten(),
                    Some(_) => decal_of(&title_decals, n).map(|w| w.index),
                }
                .filter(|&t| t != n.index),
                tex: if n.role == form::Role::Selector { sel.clone() } else { look(n.index, PROBE_FRAMES) },
                decal: decal_of(&decals, n),
            })
            .collect()
    } else {
        Vec::new()
    };
    let sig = {
        let mut text = String::new();
        for w in &words {
            text.push_str(&format!("{}:{:x};", w.named.index, w.tex.sig()));
        }
        form::quick(text.as_bytes())
    };
    let textures_changed = probe_due && !first && !changed && sig != old_sig;
    let line_due = first || changed || textures_changed;
    let (phase, card) = {
        let mut keys = lock(&KEYS);
        let k = keys.entry(key).or_default();
        if line_due {
            k.phase += 1;
            k.lines += 1;
            (k.title, k.host) = (title_hash, host_hash);
        }
        if probe_due {
            k.sig = sig;
        }
        (k.phase, k.card)
    };
    rec.phase = phase;
    p.draw.rec = Some(rec);
    if line_due {
        for (n, c) in WORDS.iter().zip(form::tally(words.iter().map(|w| w.tex.state))) {
            n.fetch_add(c, Relaxed);
        }
    }
    if !line_due && !card_due {
        return;
    }
    let mut versions = Vec::new();
    if let Some(h) = title_hash {
        versions.push((h, title.clone()));
    }
    if let Some(h) = host_hash.filter(|&h| Some(h) != title_hash) {
        versions.push((h, host.clone()));
    }
    let line = form::RecordLine {
        key: key_name,
        phase,
        frame,
        why: if first {
            "first"
        } else if changed {
            "bytes changed"
        } else if textures_changed {
            "textures changed"
        } else {
            "card read"
        },
        ps: p.draw.ps.clone(),
        view: (view_addr, view_len),
        copy,
        base,
        addr,
        in_view: in_view as u32,
        title: title_hash,
        host: host_hash,
        card,
        card_note: if !copy.carded {
            "not carded: the card reads the host copy".into()
        } else if card.is_some() {
            format!("as last read (every {CARD_FRAMES} frames or when the record changes)")
        } else {
            "not read yet".into()
        },
        host_differs: if title_ok && host_ok { form::differing(&title, &host, 32) } else { (Vec::new(), 0) },
        card_differs: (Vec::new(), 0),
        bytes: versions,
        flags: form::word(bytes, form::FLAGS),
        s1_8: p.draw.entries[FLAGS_ENTRY].words.clone(),
        colours: form::colours(bytes),
        samplers: form::samplers(bytes),
        words,
        decal: chains,
    };
    if card_due && shadow.offset_in(addr).is_some() && shadow.left(addr) >= in_view as u64 {
        let ask = CardAsk {
            key,
            emit: line_due,
            line,
            against: if host_ok { host } else { title },
            shadow,
            address: addr,
            len: in_view,
            asked: crate::queue::presented(),
        };
        let mut cards = lock(&CARDS);
        if cards.len() >= CARDS_MOST {
            count(C::CardSkipped, 1);
            let gone = cards.remove(0);
            if gone.emit {
                let mut l = gone.line;
                l.card_note = "not read: too many card reads waiting".into();
                send(Job::Record(Box::new(l)));
            }
        }
        cards.push(ask);
    } else if line_due {
        send(Job::Record(Box::new(line)));
    }
}

/// Looks at texture slots, by (view heap, title slot): the presented frame
/// and what was found.
static PROBES: LazyLock<Mutex<HashMap<(usize, u32), (u64, Arc<Tex>)>>> = LazyLock::new(Mutex::default);

/// Title slot `index` of `heap` (host heap `host`), as looked at in the
/// last `age` presented frames, else now.
fn probe(heap: &crate::descriptor::Heap, host: &HostHeap, index: u32, frame: u64, age: u64) -> Arc<Tex> {
    // Index 0 names no texture (the record's placeholder words), whatever
    // slot 0 holds.
    if index == 0 {
        return Arc::new(Tex::index_zero());
    }
    let key = (std::ptr::from_ref(heap) as usize, index);
    {
        let probes = lock(&PROBES);
        if let Some((at, t)) = probes.get(&key)
            && frame >= *at
            && frame < at + age
        {
            return t.clone();
        }
    }
    let began = Instant::now();
    let t = Arc::new(probe_now(heap, host, index));
    count(C::ProbeUs, began.elapsed().as_micros() as u64);
    count(C::Probes, 1);
    let mut probes = lock(&PROBES);
    if probes.len() >= PROBES_MOST {
        probes.clear();
    }
    probes.insert(key, (frame, t.clone()));
    t
}

/// Title slot `index` of `heap` now: the texture it names and how it
/// stands (`form::Tex`).
fn probe_now(heap: &crate::descriptor::Heap, host: &HostHeap, index: u32) -> Tex {
    let Some(handle) = heap.handle(index) else {
        return Tex::none("past the heap");
    };
    let Some(view) = crate::descriptor::view(handle) else {
        return Tex::none("no view");
    };
    if !crate::descriptor::host::is_texture_view(&view) {
        return Tex::none("not a texture view");
    }
    let Some(seen) = host.slot_audit(&[(index, handle)]).first().copied() else {
        return Tex::none("no view");
    };
    let mut t = Tex::none("texture");
    t.kind = Some(seen.kind.name());
    (t.addr, t.format, t.w, t.h) = (seen.address, seen.format, seen.width, seen.height);
    t.format_name = crate::texexact::audit::format_name(seen.format);
    t.view = match &view {
        View::Placed(_, _, desc) => form::view_range(&desc[..10]),
        View::Shader(_, Some(desc)) => form::view_range(desc),
        View::Shader(_, None) => Some((0, u32::MAX, 0.0)),
        _ => None,
    };
    t.queue = form::queue_text(host.queue_entry(index), crate::frame::current());
    let (mut told, mut held) = (false, u32::MAX);
    let resource = seen.resource;
    if resource != 0 {
        let this = resource as This;
        t.mips = crate::resource::audit_texture(this).map_or(0, |a| (a.0[7] >> 16).max(1));
        t.first_on_demand = crate::resource::first_shown(this);
        t.staging_newer = crate::texture::staging_newer(resource);
        if let Some(j) = crate::miplevels::judged_now(this) {
            let levels = j.layout.mips.len() as u32;
            if let Some((most, count, clamp)) = t.view {
                t.shown = crate::miplevels::reached(most, count, clamp, levels);
            }
            told = j.held.told;
            if told {
                held = j.held.held();
                t.held = Some((held, j.held.mapped, j.held.own, j.held.next));
            }
            t.first_clamp = j.first;
            t.reached = j.reached;
            let spans = crate::miplevels::level_spans(&j.layout).unwrap_or_else(|| vec![(0, j.layout.size)]);
            let title = title_levels(j.memory, &spans);
            let took = took_levels(resource, j.memory, spans.len());
            t.detiled = took.as_ref().map(|k| (k.frame, k.staged));
            t.levels = (0..spans.len())
                .map(|l| Level { title: title[l], host: took.as_ref().and_then(|k| k.levels.get(l).copied().flatten()) })
                .collect();
        }
    }
    let view_first = t.view.map_or(0, |(most, _, clamp)| most.max(if clamp > 0.0 { clamp as u32 } else { 0 }));
    t.state = form::state(&form::Facts {
        texture: true,
        kind: seen.kind,
        told,
        shown: t.shown,
        held,
        view_first,
        first_clamp: t.first_clamp,
        first_on_demand: t.first_on_demand,
        verdicts: t.levels.iter().map(|l| form::verdict(l.title, l.host)).collect::<Vec<Verdict>>(),
    });
    t
}

/// What a detiling took of a texture ([`detiled`]).
#[derive(Clone)]
struct Took {
    memory: u64,
    /// The presented frame, the levels taken as the title's (the others
    /// zeros), and per level its cheap hash ([`ZEROED`]: zeros; none: not
    /// read).
    frame: u64,
    staged: u32,
    levels: Vec<Option<u64>>,
}

/// By title texture object: its last detiling. Textures the records looked
/// at ([`NAMED`]) are kept when the table is full.
static TOOK: LazyLock<Mutex<HashMap<usize, Took>>> = LazyLock::new(Mutex::default);
static NAMED: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(Mutex::default);

/// VIcky (`VICTORY_DUMP_RECORD`): a detiling of title texture `resource` at
/// `memory` (layout `layout`) took `tiled`, the levels of `held` as the
/// title's (`crate::texture`): a cheap hash a level, kept. From the start,
/// so that textures uploaded before a window are known.
pub(crate) fn detiled(resource: usize, memory: u64, layout: &victory_formats::texture::Layout, tiled: &[u8], held: u32) {
    if !reading() {
        return;
    }
    let spans = crate::miplevels::level_spans(layout).unwrap_or_else(|| vec![(0, layout.size)]);
    let mut done: Vec<((u64, u64), Option<u64>)> = Vec::new();
    let levels = spans
        .iter()
        .enumerate()
        .map(|(l, &span)| {
            if l < 32 && held & (1 << l) == 0 {
                return Some(ZEROED);
            }
            if let Some(&(_, h)) = done.iter().find(|d| d.0 == span) {
                return h;
            }
            let h = tiled.get(span.0 as usize..span.1 as usize).map(form::quick);
            done.push((span, h));
            h
        })
        .collect();
    let took = Took { memory, frame: crate::queue::presented(), staged: held, levels };
    let full = {
        let map = lock(&TOOK);
        map.len() >= TOOK_MOST && !map.contains_key(&resource)
    };
    if full {
        let named = lock(&NAMED).clone();
        let mut map = lock(&TOOK);
        map.retain(|r, _| named.contains(r));
        if map.len() >= TOOK_MOST / 2 {
            map.clear();
        }
    }
    lock(&TOOK).insert(resource, took);
    card::detiled(resource, memory, layout, tiled, held);
}

/// The last detiling of title texture `resource` at `memory` with `levels`
/// levels, if kept; the texture is kept from then on.
fn took_levels(resource: usize, memory: u64, levels: usize) -> Option<Took> {
    {
        let mut named = lock(&NAMED);
        if named.len() < TOOK_MOST / 4 {
            named.insert(resource);
        }
    }
    lock(&TOOK).get(&resource).filter(|t| t.memory == memory && t.levels.len() == levels).cloned()
}

/// What is kept of a texture's title memory: per level its span, the hash
/// of its sampled ends, its hash whole and the presented frame of that.
struct TitleLevels {
    spans: Vec<(u64, u64)>,
    samples: Vec<u64>,
    full: Vec<(u64, u64)>,
}

static TITLE: LazyLock<Mutex<HashMap<u64, TitleLevels>>> = LazyLock::new(Mutex::default);

thread_local! {
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The cheap hash of title memory `[at, at + len)` (pages not there as
/// zeros, as a detiling takes them).
fn memory_quick(at: u64, len: u64) -> u64 {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        let len = len as usize;
        read.clear();
        read.resize(len, 0);
        crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, len, false);
        form::quick(&read)
    })
}

/// The hash of the sampled ends of `[at, at + len)`.
fn ends_quick(at: u64, len: u64) -> u64 {
    if len <= 2 * SAMPLE {
        return memory_quick(at, len);
    }
    memory_quick(at, SAMPLE) ^ memory_quick(at + len - SAMPLE, SAMPLE).rotate_left(1)
}

/// Per level of the texture at `memory` (`spans`, offsets from it): the
/// cheap hash of its title memory now. A level whose sampled ends did not
/// change keeps its last hash for [`FULL_FRAMES`] frames; the others are
/// hashed whole.
fn title_levels(memory: u64, spans: &[(u64, u64)]) -> Vec<Option<u64>> {
    let now = crate::queue::presented();
    let kept: Option<(Vec<u64>, Vec<(u64, u64)>)> =
        lock(&TITLE).get(&memory).filter(|k| k.spans == spans).map(|k| (k.samples.clone(), k.full.clone()));
    let mut samples = Vec::with_capacity(spans.len());
    let mut full = Vec::with_capacity(spans.len());
    for (l, &(from, to)) in spans.iter().enumerate() {
        if let Some(same) = spans[..l].iter().position(|&s| s == (from, to)) {
            samples.push(samples[same]);
            full.push(full[same]);
            continue;
        }
        let len = to.saturating_sub(from);
        let sample = ends_quick(memory + from, len);
        let reuse = kept.as_ref().and_then(|(s, f)| {
            (s.get(l) == Some(&sample)).then(|| f.get(l).copied()).flatten().filter(|&(_, at)| now < at + FULL_FRAMES)
        });
        samples.push(sample);
        full.push(reuse.unwrap_or_else(|| (memory_quick(memory + from, len), now)));
    }
    let hashes = full.iter().map(|&(h, _)| Some(h)).collect();
    let mut title = lock(&TITLE);
    if title.len() >= TITLE_MOST && !title.contains_key(&memory) {
        title.clear();
    }
    title.insert(memory, TitleLevels { spans: spans.to_vec(), samples, full });
    hashes
}

/// A card copy to read ([`card_reads`]): the record's key, its line (to
/// write if `emit`, or if the card copy changed), the bytes the card copy
/// is compared with, and where to read.
struct CardAsk {
    key: (u64, u32),
    emit: bool,
    line: form::RecordLine,
    against: Vec<u8>,
    shadow: Arc<crate::shadow::Shadow>,
    address: u64,
    len: usize,
    asked: u64,
}

static CARDS: Mutex<Vec<CardAsk>> = Mutex::new(Vec::new());
static CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// At a present: the card copies asked for (their submissions have been
/// sent), read back in a list of ours, waited for, in a batch once there
/// are [`CARD_BATCH`] or the oldest waited [`CARD_WAIT`] presents; their
/// bytes hashed and their lines written on the lines' thread. Nothing over
/// `VICTORY_FRAME_DUMP_MB` over the run, or under 2 GB left to commit.
fn card_reads(presented: u64) {
    let ready: Vec<CardAsk> = {
        let mut cards = lock(&CARDS);
        let Some(oldest) = cards.iter().map(|a| a.asked).min() else {
            return;
        };
        if cards.len() < CARD_BATCH && oldest + CARD_WAIT > presented {
            return;
        }
        let n = cards.len().min(CARD_PER_PRESENT);
        cards.drain(..n).collect()
    };
    let total: u64 = ready.iter().map(|a| a.len as u64).sum();
    let over = CARD_BYTES.load(Relaxed) + total > asked().cap;
    if over || super::commit_free() < super::COMMIT_FLOOR {
        count(C::CardSkipped, ready.len() as u64);
        let why = if over { "not read: over the VICTORY_FRAME_DUMP_MB cap" } else { "not read: under 2 GB left to commit" };
        send(Job::Cards(None, ready, why.into()));
        return;
    }
    let read = (|| {
        let host = crate::host::host()?;
        let buffer = super::readback_buffer(&host.device, total)?;
        let list = host.new_list().ok()?;
        let mut at = 0u64;
        for a in &ready {
            // SAFETY: an open list of ours; the copy's buffer on the card
            // (held by the ask; a buffer is promoted to a copy source from
            // the common state every list leaves it in) holds the range,
            // and our buffer `total` bytes.
            unsafe { list.list.CopyBufferRegion(&buffer, at, &a.shadow.buffer, a.shadow.offset(a.address), a.len as u64) };
            at += a.len as u64;
        }
        list.close();
        host.execute(&[&list]);
        Some(buffer)
    })();
    CARD_BYTES.fetch_add(total, Relaxed);
    let note = format!("read at the present of frame {presented}, after the draw's submission ran");
    send(Job::Cards(read, ready, note));
}

/// On the lines' thread: the card copies read into `buffer` (none: not
/// read, `note` says why) compared, and the record lines due.
fn finish_cards(buffer: Option<ID3D12Resource>, asks: Vec<CardAsk>, note: &str) -> Vec<form::RecordLine> {
    let total: usize = asks.iter().map(|a| a.len).sum();
    let read = buffer.as_ref().and_then(|b| {
        let mut data = std::ptr::null_mut();
        // SAFETY: our readback buffer of `total` bytes, its list waited for.
        unsafe { b.Map(0, None, Some(&mut data)).ok()? };
        if data.is_null() {
            return None;
        }
        // SAFETY: mapped above; unmapped right after the copy.
        let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), total) }.to_vec();
        // SAFETY: mapped above.
        unsafe { b.Unmap(0, None) };
        Some(bytes)
    });
    if buffer.is_some() && read.is_none() {
        count(C::CardFailed, asks.len() as u64);
    }
    let mut out = Vec::new();
    let mut at = 0;
    for a in asks {
        let mut line = a.line;
        let card = read.as_ref().and_then(|r| r.get(at..at + a.len)).map(|c| {
            let mut v = vec![0u8; RECORD];
            v[..a.len].copy_from_slice(c);
            v
        });
        at += a.len;
        let Some(card) = card else {
            line.card_note = if buffer.is_some() { "the read failed".into() } else { note.into() };
            if a.emit {
                out.push(line);
            }
            continue;
        };
        count(C::CardReads, 1);
        let hash = h64(&card);
        if line.host != Some(hash) {
            count(C::HostCard, 1);
        }
        if line.title != Some(hash) {
            count(C::TitleCard, 1);
        }
        line.card = Some(hash);
        line.card_note = note.into();
        line.card_differs = form::differing(&a.against, &card, 32);
        line.bytes.push((hash, card));
        let mut keys = lock(&KEYS);
        let changed = match keys.get_mut(&a.key) {
            Some(k) => {
                let changed = k.card.is_some_and(|c| c != hash);
                k.card = Some(hash);
                if changed && !a.emit {
                    k.phase += 1;
                    k.lines += 1;
                    line.phase = k.phase;
                    line.why = "card copy changed";
                }
                changed
            }
            None => false,
        };
        if a.emit || changed {
            out.push(line);
        }
    }
    out
}

/// What the lines' thread is given.
enum Job {
    Line(String),
    Record(Box<form::RecordLine>),
    /// Card reads: the buffer read into (none: not read), the asks in
    /// order, and the note for their lines.
    Cards(Option<ID3D12Resource>, Vec<CardAsk>, String),
    /// `card`'s reads, compared on the lines' thread: their lines.
    Card(Box<dyn FnOnce() -> Vec<String> + Send>),
}

/// The lines' thread's queue, started on first use.
fn sender() -> Option<&'static SyncSender<Job>> {
    static TX: OnceLock<Option<SyncSender<Job>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = sync_channel(LINES_QUEUE);
        let path = asked().file.clone();
        match std::thread::Builder::new().name("victory-material-records".into()).spawn(move || writer(path, rx)) {
            Ok(_) => Some(tx),
            Err(e) => {
                tracing::warn!(error = %e, "material records: no thread to write the lines");
                None
            }
        }
    })
    .as_ref()
}

fn send(job: Job) {
    if sender().is_none_or(|tx| tx.try_send(job).is_err()) {
        count(C::LinesLost, 1);
    }
}

/// The file's first line: what the switches asked and the record's layout.
fn start_line() -> String {
    let a = asked();
    let nums = |v: &[u32]| form::array(v.iter().map(u32::to_string));
    form::Obj::new()
        .str("t", "start")
        .raw("version", 1)
        .raw("vs", form::array(a.vs.iter().map(|v| form::quoted(v))))
        .raw("windows", form::array(a.windows.iter().map(|(f, t)| format!("[{f},{t}]"))))
        .raw("record", a.record)
        .raw("card", a.card)
        .raw("gpu", a.gpu)
        .raw("bases", nums(&a.bases))
        .str("frames", "presented frames: a draw belongs to frame presented + 1, as VICTORY_FRAME_DUMP counts them")
        .str("view", "s0+160")
        .str("base", "s1+56+0x1c")
        .raw(
            "layout",
            form::Obj::new()
                .raw("bytes", RECORD)
                .raw("selector", 0)
                .raw("head", nums(&form::HEAD))
                .raw("layer_textures", nums(&form::LAYER_TEXTURES))
                .raw("layer_colours", nums(&form::LAYER_COLOURS))
                .raw("step", form::STEP)
                .raw("layers", form::LAYERS)
                .raw("flags", form::FLAGS)
                .raw("samplers", nums(&[form::SAMPLERS.0, form::SAMPLERS.1]))
                .done(),
        )
        .done()
}

/// The lines' thread: each job's lines appended to the file, flushed when
/// the queue is empty; each version's bytes written once (by hash).
fn writer(path: PathBuf, rx: Receiver<Job>) {
    let file = match std::fs::File::create(&path) {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!(error = %e, file = %path.display(), "material records: file not made");
            while rx.recv().is_ok() {
                count(C::LinesLost, 1);
            }
            return;
        }
    };
    let mut out = std::io::BufWriter::new(file);
    let mut written: HashSet<u64> = HashSet::new();
    let line = |out: &mut std::io::BufWriter<std::fs::File>, s: &str| {
        if out.write_all(s.as_bytes()).and_then(|()| out.write_all(b"\n")).is_ok() {
            count(C::Lines, 1);
        } else {
            count(C::LinesLost, 1);
        }
    };
    let mut record = |out: &mut std::io::BufWriter<std::fs::File>, mut r: form::RecordLine| {
        if written.len() >= WRITTEN_MOST {
            written.clear();
        }
        r.bytes.retain(|(h, _)| written.insert(*h));
        count(C::RecordLines, 1);
        line(out, &form::record_line(&r));
    };
    line(&mut out, &start_line());
    while let Ok(first) = rx.recv() {
        let mut job = Some(first);
        while let Some(j) = job.take().or_else(|| rx.try_recv().ok()) {
            match j {
                Job::Line(s) => line(&mut out, &s),
                Job::Record(r) => record(&mut out, *r),
                Job::Cards(buffer, asks, note) => {
                    for r in finish_cards(buffer, asks, &note) {
                        record(&mut out, r);
                    }
                }
                Job::Card(lines) => {
                    for s in lines() {
                        line(&mut out, &s);
                    }
                }
            }
        }
        let _ = out.flush();
    }
    let _ = out.flush();
}

/// The `material records:` line, every 5 s while draws were recorded.
fn status() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    {
        let mut last = lock(&LAST);
        if last.is_some_and(|t| t.elapsed().as_secs() < 5) {
            return;
        }
        *last = Some(Instant::now());
    }
    let draws = counted(C::Draws);
    if draws == 0 {
        return;
    }
    let sel: Vec<String> = TexState::ALL
        .iter()
        .zip(&SELECTOR)
        .map(|(s, n)| format!("{} {}", s.name(), n.load(Relaxed)))
        .collect();
    let probes = counted(C::Probes).max(1);
    tracing::info!(
        "material records: {draws} draws seen ({} not drawn by the host, {} of lists reset before their submission, {} not \
         submitted in time), {} distinct BASE values in {} records (view, BASE); selector by draw: {}; record copies: {} \
         reads, title differs from host in {} ({} reads past the view's end), card read {} times ({} failed, {} skipped): \
         host differs from card {}, title from card {}; {} record lines, {} lines to {} ({} lost, {} over the tables' \
         bounds); {} texture looks, {:.0} us each",
        counted(C::Dropped),
        counted(C::Reset),
        counted(C::Late),
        lock(&BASES).len(),
        lock(&KEYS).len(),
        sel.join(", "),
        counted(C::Reads),
        counted(C::TitleHost),
        counted(C::PastView),
        counted(C::CardReads),
        counted(C::CardFailed),
        counted(C::CardSkipped),
        counted(C::HostCard),
        counted(C::TitleCard),
        counted(C::RecordLines),
        counted(C::Lines),
        asked().file.display(),
        counted(C::LinesLost),
        counted(C::Overflow),
        counted(C::Probes),
        counted(C::ProbeUs) as f64 / probes as f64,
    );
    if reading() && counted(C::NotRead) > 0 {
        tracing::info!("material records: {} draws' records not read (see the draw lines' rec.not_read)", counted(C::NotRead));
    }
    if reading() {
        let words: Vec<String> = TexState::ALL
            .iter()
            .zip(&WORDS)
            .map(|(s, n)| format!("{} {}", s.name(), n.load(Relaxed)))
            .collect();
        tracing::info!("material records: texture words of the record lines by state: {} (index 0 is none)", words.join(", "));
    }
    card::status();
    gpu::status();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each table of the decal chain is the draw entry of its name, root
    /// parameter and dwords; the first four entries are as before.
    #[test]
    fn the_entries_hold_the_decal_tables() {
        for t in form::TABLES {
            let (label, root, dwords, _) = ENTRIES[table_entry(t)];
            let (r, d) = t.entry();
            assert_eq!((label, root, dwords), (t.label(), u32::from(r), d), "{t:?}");
        }
        let first: Vec<&str> = ENTRIES[..4].iter().map(|e| e.0).collect();
        assert_eq!(first, ["s0+160", "s1+56", "s1+16", "s1+8"]);
        assert_eq!((ENTRIES[FLAGS_ENTRY].0, ENTRIES[FLAGS_ENTRY].3), ("s1+8", 32), "inst is word 5 of the words read");
        assert_eq!(ENTRIES[table_entry(form::Table::X)].3, 32, "x is word 18 of the words read");
    }
}
