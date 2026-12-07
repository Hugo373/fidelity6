//! VIcky (`VICTORY_DUMP_RECORD=card`; off by default): for the draws of
//! chosen material records, what the card itself holds of what they read.
//!
//! Three runs drew the printed shirt three ways (a mosaic, green with
//! mosaic patches, a pale floral) from byte-identical record bytes and
//! byte-identical title memory of every texture the record names, equal to
//! what was uploaded ("Record dump
//! analysis"). Left: what the card holds in those host textures (another
//! texture's bytes: aliasing, a recycled or wrong resource), the vertex
//! streams' copies (k and the UVs), and the sampler. For each draw of a
//! chosen record (`VICTORY_DUMP_RECORD_BASE=<n>[,...]`, else every record
//! whose flags word +3600 has bit 0 set):
//!
//! - **Textures** ([`textures`]): the slots its head words +0/4/8/12 and
//!   print words +2064+16k name, and its decal words (+0/+4/+8 of decal
//!   entries J and J + 1, through the chain: `form::chain`) where the
//!   shader takes them as texture indices (index 0 names none). The host resource the
//!   slot shows (the texture's own copy, or the copy of the texture it
//!   belongs to) is read back whole at a later present, with the record
//!   reads (`super::card_reads`), and each level of slice 0 is hashed
//!   against the title's memory detiled now (as the upload detiles it) and
//!   against what the last upload took: its own hash of the detiled level
//!   when one was kept ([`detiled`], textures named here before), else the
//!   title's hash when title memory is what that upload took. A level
//!   whose card bytes are not the title's is written as DDS
//!   (`records-<tag>-tex/<index>-<level>-{card,title}.dds`). With the
//!   resource: its number and presented frame of making, committed or the
//!   pool's tiles, the live title textures whose memory overlaps the
//!   texture's, other copies sharing its tiles, and whether a target lies
//!   in its memory ([`identity`]). Every [`super::CARD_FRAMES`] frames per
//!   slot, or when the slot shows another resource.
//! - **Geometry** ([`geometry`]): the mesh shader's root view t3 space 1
//!   (title root parameter [`GEOMETRY_ROOT`]): its 128-byte header and the
//!   streams its nine descriptor words name (bytes 0-16, 44, 48, 56 and 60:
//!   [`DESCRIPTOR_AT`]; format, stride, offset: [`Stream::of`]), in title
//!   memory and the host copy at the submission
//!   and in the card's copy at a later present; the k stream (the
//!   descriptor at byte 4) for its first [`FIRST_VERTICES`] vertices and as
//!   counts of k over the bytes read ([`k_of`]).
//! - **Sampler** ([`sampler`]): the host description of the sampler heap
//!   slots the words +2192+16k name.
//!
//! Lines `t: card_texture`, `t: geometry`, `t: sampler` in
//! `records-<tag>.jsonl`; a `material records card:` line every 5 s.
//!
//! shortcut: the card copies are read at a later present (other
//! submissions may have changed them since); a texture's state for the
//! read is its host copy's as last recorded, as for the frame dump; the
//! geometry ranges are bounded ([`STREAM_MOST`] bytes a stream), not the
//! vertices the draw's indices reach.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex};

use victory_formats::texture::Layout;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::form::{self, Named, Obj, Role, ZEROED};
use super::{CARD_BATCH, CARD_FRAMES, CARD_PER_PRESENT, CARD_WAIT, Job, lock, send};
use crate::descriptor::host::HostHeap;
use crate::descriptor::host::slot_audit::Seen;
use crate::descriptor::{Heap, View};
use crate::object::This;
use crate::resource::{CopyFacts, HostTexture, Neighbour};

/// The title root parameter the mesh shader reads its vertex streams
/// from: `t3` in space 1.
pub(super) const GEOMETRY_ROOT: u8 = 3;
/// The print's words: +2064 + 16k.
const PRINT: u32 = 2064;
/// The sampler words: +2192 + 16k; the shaders clamp the slot to 2047.
const SAMPLER: u32 = 2192;
const SAMPLER_LAST: u32 = 2047;
/// The geometry header's bytes (the shader reads words 0 to 124), the bytes
/// of its stream descriptor words (the mesh shader decodes each as
/// [`Stream::of`] does: TEXCOORD18 is the one at 56, TEXCOORD2's has a
/// per-instance transform), and the place in them of the one whose second
/// component is k (byte 4).
const HEADER: usize = 128;
pub(super) const DESCRIPTOR_AT: [u32; 9] = [0, 4, 8, 12, 16, 44, 48, 56, 60];
const K_STREAM: usize = 1;
/// The format code of four 8-bit unorm components (others: 32-bit floats).
const UNORM8: u32 = 6;
/// Bytes of one stream read at most; vertices a stream can have (16-bit
/// indices); vertices logged.
const STREAM_MOST: u64 = 64 << 10;
const VERTICES_MOST: u64 = 1 << 16;
const FIRST_VERTICES: usize = 8;
/// Card reads waiting at most; DDS files at most; tables' bounds.
const ASKS_MOST: usize = 256;
const FILES_MOST: u64 = 512;
const KEYS_MOST: usize = 4096;
const WATCH_MOST: usize = 1024;
/// A title texture beginning this far before another's start can still
/// overlap it (larger than any title texture).
const WIDEST: u64 = 256 << 20;
/// Overlapping textures a line names at most.
const OVERLAPS_MOST: usize = 16;

/// The counts of the `material records card:` line, since the start.
#[derive(Clone, Copy)]
enum C {
    Draws,
    TexAsks,
    TexRead,
    TexNotRead,
    LevelsSame,
    LevelsDiffer,
    LevelsSize,
    LevelsUnknown,
    UploadSame,
    UploadDiffer,
    OtherShown,
    Overlaps,
    TitleOverlaps,
    TileOverlaps,
    Targets,
    GeoAsks,
    GeoRead,
    GeoAgree,
    GeoTitleHost,
    GeoHostCard,
    GeoNotCarded,
    Samplers,
    Files,
    Skipped,
}

static COUNTS: [AtomicU64; 24] = [const { AtomicU64::new(0) }; 24];

fn count(c: C, by: u64) {
    COUNTS[c as usize].fetch_add(by, Relaxed);
}

fn counted(c: C) -> u64 {
    COUNTS[c as usize].load(Relaxed)
}

/// Whether `VICTORY_DUMP_RECORD=card` asks for these reads.
pub(super) fn on() -> bool {
    super::reading() && super::asked().card
}

/// A draw of a chosen record, as `super::read_record` read it.
pub(super) struct Draw<'a> {
    /// The record's key (view address `+` BASE), BASE, and the draw's frame.
    pub(super) key: &'a str,
    pub(super) base: u32,
    pub(super) frame: u64,
    pub(super) ps: &'a str,
    pub(super) decoded: &'a [Named],
    /// The record's bytes as the card reads them.
    pub(super) record: &'a [u8],
    /// The view heap bound and its host heap; the sampler heap bound
    /// (title object, 0: none); the geometry root view's title address.
    pub(super) heap: Option<(&'a Heap, &'a HostHeap)>,
    pub(super) samplers: usize,
    pub(super) geometry: Option<u64>,
}

/// The card reads of a draw of a chosen record, as they are due.
pub(super) fn draw(d: &Draw) {
    count(C::Draws, 1);
    textures(d);
    geometry(d);
    sampler(d);
}

// ---------------------------------------------------------------------
// Pure parts.

/// A texture slot the card reads cover, and the words that name it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CardIndex {
    pub(super) index: u32,
    /// The record's offsets that name it.
    pub(super) ats: Vec<u32>,
    /// The decal words that name it: entry (0: J, 1: J + 1) and byte.
    pub(super) decals: Vec<(u8, u32)>,
}

/// The texture words the card reads cover: the head words +0/4/8/12, the
/// print words +2064+16k and the decal words, by index in the words'
/// order. Index 0 names no texture (and a decal word the shader does not
/// take as an index holds 0 here): left out. Pure, for testing.
pub(super) fn card_indices(decoded: &[Named]) -> Vec<CardIndex> {
    let mut out: Vec<CardIndex> = Vec::new();
    for n in decoded {
        let wanted = match n.role {
            Role::Selector | Role::Head | Role::Decal(_) => true,
            Role::Layer(k) => n.at == PRINT + form::STEP * u32::from(k),
        };
        if !wanted || n.index == 0 {
            continue;
        }
        let at = match out.iter().position(|c| c.index == n.index) {
            Some(at) => at,
            None => {
                out.push(CardIndex { index: n.index, ats: Vec::new(), decals: Vec::new() });
                out.len() - 1
            }
        };
        match n.role.decal() {
            Some(d) => out[at].decals.push((d, n.at)),
            None => out[at].ats.push(n.at),
        }
    }
    out
}

/// The streams the descriptor words of geometry header `header` name, in
/// [`DESCRIPTOR_AT`]'s order (0 for a word past its end). Pure, for
/// testing.
pub(super) fn streams_of(header: &[u8]) -> Vec<Stream> {
    DESCRIPTOR_AT.iter().map(|&at| Stream::of(form::word(header, at).unwrap_or(0))).collect()
}

/// Of `others` (an id and `[start, end)`), the ids whose range shares a
/// byte with `mine` (half-open; an empty range shares none). Pure, for
/// testing.
pub(super) fn overlapping(mine: (u64, u64), others: &[(usize, u64, u64)]) -> Vec<usize> {
    if mine.0 >= mine.1 {
        return Vec::new();
    }
    others.iter().filter(|&&(_, s, e)| s < e && s < mine.1 && mine.0 < e).map(|&(id, ..)| id).collect()
}

/// Whether two lists of tile runs (heap place, first tile, tiles) share a
/// tile of one heap. Pure, for testing.
pub(super) fn runs_overlap(a: &[(usize, u32, u32)], b: &[(usize, u32, u32)]) -> bool {
    a.iter().any(|&(h, s, n)| {
        b.iter().any(|&(h2, s2, n2)| h == h2 && n > 0 && n2 > 0 && s < s2.saturating_add(n2) && s2 < s.saturating_add(n))
    })
}

/// A stream descriptor word of the geometry header, as the mesh shader
/// (`ef5409053e14aa82`) decodes it: the format in bits 0-3 ([`UNORM8`]:
/// four 8-bit unorm components; else 32-bit floats), the stride in bytes
/// (`(w >> 3) & 60`) and the stream's byte offset from the view
/// (`(w >> 7) & 0x1ff_fffc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stream {
    pub(super) word: u32,
    pub(super) format: u32,
    pub(super) stride: u32,
    pub(super) offset: u32,
}

impl Stream {
    /// Pure, for testing.
    pub(super) fn of(word: u32) -> Stream {
        Stream { word, format: word & 15, stride: (word >> 3) & 60, offset: (word >> 7) & 0x1ff_fffc }
    }

    /// Its bytes from the view's start (offset, length) within `left`
    /// bytes of the view: up to [`VERTICES_MOST`] vertices and `most` bytes;
    /// none without a stride. Pure, for testing.
    pub(super) fn span(&self, left: u64, most: u64) -> Option<(u64, u64)> {
        if self.stride == 0 {
            return None;
        }
        let offset = u64::from(self.offset);
        let len = (u64::from(self.stride) * VERTICES_MOST).min(left.checked_sub(offset)?).min(most);
        (len > 0).then_some((offset, len))
    }
}

/// The k a vertex gives, from the first two words of its element in the k
/// stream: its second component (the second byte of `w0` for
/// [`UNORM8`], else the float `w1`) times 63, truncated, at most 7, as the
/// mesh shader writes COLOR0. Pure, for testing.
pub(super) fn k_of(format: u32, w0: u32, w1: u32) -> u32 {
    let v = if format == UNORM8 { f32::from((w0 >> 8) as u8) / 255.0 } else { f32::from_bits(w1) };
    let x = 63.0 * v;
    if x.is_nan() || x <= 0.0 { 0 } else { (x as u32).min(7) }
}

/// The first two words of vertex `i`'s element in `bytes` (the stream from
/// its start), if they lie in it.
fn element(bytes: &[u8], s: &Stream, i: usize) -> Option<(u32, u32)> {
    let at = (i * s.stride as usize) as u32;
    let w0 = form::word(bytes, at)?;
    let w1 = if s.format == UNORM8 { 0 } else { form::word(bytes, at + 4)? };
    Some((w0, w1))
}

/// Per k (0 to 7), the vertices of `bytes` (a stream from its start) that
/// give it. Pure, for testing.
pub(super) fn k_counts(bytes: &[u8], s: &Stream) -> [u32; 8] {
    let mut out = [0u32; 8];
    if s.stride == 0 {
        return out;
    }
    let mut i = 0;
    while let Some((w0, w1)) = element(bytes, s, i) {
        out[k_of(s.format, w0, w1) as usize] += 1;
        i += 1;
    }
    out
}

/// A level's verdict, card bytes against title bytes (by length and hash).
/// Pure, for testing.
pub(super) fn level_verdict(card: Option<(usize, u64)>, title: Option<(usize, u64)>) -> &'static str {
    match (card, title) {
        (Some((cl, _)), Some((tl, _))) if cl != tl => "size",
        (Some((_, c)), Some((_, t))) if c == t => "same",
        (Some(_), Some(_)) => "differ",
        _ => "unknown",
    }
}

/// The DDS file of a level: `<index>-<level>-<side>.dds`, or with the
/// bytes' hash added when that name holds other bytes already. Pure, for
/// testing.
pub(super) fn dds_name(index: u32, level: u32, side: &str, hash: u64, first: bool) -> String {
    if first { format!("{index}-{level}-{side}.dds") } else { format!("{index}-{level}-{side}-{hash:016x}.dds") }
}

// ---------------------------------------------------------------------
// Textures.

/// What a card read of a texture slot is asked with: the slot, what it
/// shows, the copy to read, and the title side to compare with.
struct TexAsk {
    record: String,
    base: u32,
    frame: u64,
    index: u32,
    ats: Vec<u32>,
    decals: Vec<(u8, u32)>,
    seen: Seen,
    /// The title texture the slot names (0: none), the host resource it
    /// shows and the texture's own copy (interface pointers; 0: none).
    this: usize,
    shown: usize,
    own: usize,
    /// The copy read: its title texture and itself, with what it is.
    read: Option<(usize, Arc<HostTexture>)>,
    identity: Option<Identity>,
    /// The slot's texture's layout and memory, per level the cheap hash
    /// of its title memory now and of what the last upload took (both of
    /// the tiled bytes), and the last upload's own hashes of the levels
    /// detiled, if kept.
    title: Option<(Layout, u64)>,
    tiled: Vec<(Option<u64>, Option<u64>)>,
    linear: Option<Linear>,
}

/// What a host copy is (`crate::resource::CopyFacts`) and where its title
/// texture lies among the others.
struct Identity {
    owner: usize,
    copy: CopyFacts,
    memory: (u64, u64),
    placed: bool,
    overlaps: Vec<(Neighbour, Option<CopyFacts>)>,
    tile_overlaps: Vec<usize>,
    alias: Option<usize>,
    card_writes: bool,
    host_wrote: bool,
    gpu_written: bool,
}

impl Identity {
    fn overlapped(&self) -> bool {
        !self.overlaps.is_empty() || !self.tile_overlaps.is_empty() || self.alias.is_some() || self.card_writes
    }
}

/// An upload's hashes of its levels detiled ([`detiled`]).
#[derive(Clone)]
struct Linear {
    memory: u64,
    frame: u64,
    levels: Vec<Option<u64>>,
}

/// By (view heap, slot): the frame its card read was asked at and the
/// resource it showed then.
static TEX_KEYS: LazyLock<Mutex<HashMap<(usize, u32), (u64, usize)>>> = LazyLock::new(Mutex::default);
/// Title textures whose uploads keep their levels' hashes detiled, and
/// those hashes.
static WATCH: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(Mutex::default);
static LINEAR: LazyLock<Mutex<HashMap<usize, Linear>>> = LazyLock::new(Mutex::default);
/// Card reads waiting, with the presented frame they were asked at.
static TEX: Mutex<Vec<(u64, TexAsk)>> = Mutex::new(Vec::new());
static GEO: Mutex<Vec<(u64, GeoAsk)>> = Mutex::new(Vec::new());

fn push<T>(q: &Mutex<Vec<(u64, T)>>, ask: T) {
    let mut q = lock(q);
    if q.len() >= ASKS_MOST {
        count(C::Skipped, 1);
        return;
    }
    q.push((crate::queue::presented(), ask));
}

/// The slots of the head, print and decal words, read back when due.
fn textures(d: &Draw) {
    let Some((heap, host)) = d.heap else {
        return;
    };
    let heap_key = std::ptr::from_ref(heap) as usize;
    for CardIndex { index, ats, decals } in card_indices(d.decoded) {
        let Some(handle) = heap.handle(index) else {
            continue;
        };
        let shown = host.slot_shown(index);
        let shown_raw = shown.as_ref().map_or(0, |s| s.as_raw() as usize);
        let due = {
            let mut keys = lock(&TEX_KEYS);
            let due = match keys.get(&(heap_key, index)) {
                None => keys.len() < KEYS_MOST,
                Some(&(at, raw)) => raw != shown_raw || d.frame >= at + CARD_FRAMES,
            };
            if due {
                keys.insert((heap_key, index), (d.frame, shown_raw));
            }
            due
        };
        if !due {
            continue;
        }
        let Some(seen) = host.slot_audit(&[(index, handle)]).first().copied() else {
            continue;
        };
        push(&TEX, tex_ask(d, CardIndex { index, ats, decals }, seen, shown));
    }
}

fn tex_ask(d: &Draw, named: CardIndex, seen: Seen, shown: Option<ID3D12Resource>) -> TexAsk {
    let CardIndex { index, ats, decals } = named;
    count(C::TexAsks, 1);
    let this = seen.resource;
    let own = crate::resource::host_copy_now(this as This);
    // What the card samples through the slot: the resource it shows (a
    // copy of another texture when it is not this one's); with none shown,
    // this texture's own copy.
    let read = match (&shown, &own) {
        (Some(s), Some(o)) if &o.texture == s => Some((this, o.clone())),
        (Some(s), _) => crate::resource::owner_of(s),
        (None, Some(o)) => Some((this, o.clone())),
        (None, None) => None,
    };
    if this != 0 {
        let mut watch = lock(&WATCH);
        if watch.len() < WATCH_MOST {
            watch.insert(this);
        }
    }
    let identity = read.as_ref().map(|(owner, copy)| identity(*owner, copy));
    let judged = (this != 0).then(|| crate::miplevels::judged_now(this as This)).flatten();
    let (title, tiled) = match judged {
        Some(j) => {
            let spans = crate::miplevels::level_spans(&j.layout).unwrap_or_else(|| vec![(0, j.layout.size)]);
            let now = super::title_levels(j.memory, &spans);
            let took = super::took_levels(this, j.memory, spans.len());
            let tiled = (0..spans.len())
                .map(|l| (now.get(l).copied().flatten(), took.as_ref().and_then(|t| t.levels.get(l).copied().flatten())))
                .collect();
            (Some((j.layout, j.memory)), tiled)
        }
        None => (None, Vec::new()),
    };
    let linear = lock(&LINEAR).get(&this).filter(|l| title.as_ref().is_some_and(|t| t.1 == l.memory)).cloned();
    TexAsk {
        record: d.key.to_owned(),
        base: d.base,
        frame: d.frame,
        index,
        ats,
        decals,
        seen,
        this,
        shown: shown.as_ref().map_or(0, |s| s.as_raw() as usize),
        own: own.as_ref().map_or(0, |o| o.texture.as_raw() as usize),
        read,
        identity,
        title,
        tiled,
        linear,
    }
}

/// What host copy `copy` of title texture `owner` is, and what lies in or
/// over its memory.
fn identity(owner: usize, copy: &HostTexture) -> Identity {
    let facts = copy.facts();
    let (memory, placed, near) = crate::resource::title_neighbours(owner as This, WIDEST).unwrap_or(((0, 0), false, Vec::new()));
    let ranges: Vec<(usize, u64, u64)> = near.iter().map(|n| (n.this, n.start, n.end)).collect();
    let hit = overlapping(memory, &ranges);
    let hit: Vec<Neighbour> = near.into_iter().filter(|n| hit.contains(&n.this)).take(OVERLAPS_MOST).collect();
    let copies = crate::resource::copies_of(&hit.iter().map(|n| n.this).collect::<Vec<_>>());
    let tile_overlaps = match &facts.runs {
        Some(mine) => crate::resource::tiled_copies(owner)
            .into_iter()
            .filter(|(_, runs)| runs_overlap(mine, runs))
            .map(|(at, _)| at)
            .collect(),
        None => Vec::new(),
    };
    Identity {
        owner,
        copy: facts,
        memory,
        placed,
        overlaps: hit.into_iter().zip(copies).collect(),
        tile_overlaps,
        alias: crate::resource::alias_of(owner as This).map(|a| a as usize),
        card_writes: crate::resource::card_writes_memory(owner as This),
        host_wrote: crate::texture::host_wrote(owner),
        gpu_written: crate::draw::bake_fresh::gpu_written(owner),
    }
}

/// Per level of slice 0 of the texture of `layout` in `tiled` (its title
/// memory), the level detiled with rows tight, as the upload detiles it;
/// levels not in `held` as the zeros the upload leaves.
fn detile_levels(layout: &Layout, tiled: &[u8], held: u32) -> Vec<Option<Vec<u8>>> {
    let n = layout.desc.element_bytes as usize;
    layout
        .mips
        .iter()
        .enumerate()
        .map(|(l, m)| {
            let row = m.width as usize * n;
            let mut out = vec![0u8; row * m.height as usize * m.depth.max(1) as usize];
            if l < 32 && held & (1 << l) == 0 {
                return Some(out);
            }
            layout.detile(tiled, l as u32, 0, &mut out, row, row * m.height as usize).ok().map(|()| out)
        })
        .collect()
}

/// VIcky (`VICTORY_DUMP_RECORD=card`): an upload of title texture
/// `resource` detiled `tiled` with levels `held` (`super::detiled`): for a
/// texture a card read named, a hash of each level detiled, kept.
pub(super) fn detiled(resource: usize, memory: u64, layout: &Layout, tiled: &[u8], held: u32) {
    if !on() || !lock(&WATCH).contains(&resource) {
        return;
    }
    let levels = detile_levels(layout, tiled, held).iter().map(|l| l.as_deref().map(form::quick)).collect();
    let mut map = lock(&LINEAR);
    if map.len() >= WATCH_MOST && !map.contains_key(&resource) {
        map.clear();
    }
    map.insert(resource, Linear { memory, frame: crate::queue::presented(), levels });
}

/// One subresource in a readback: where it begins, its row pitch, rows,
/// bytes of a row without padding, slices.
struct Sub {
    offset: u64,
    pitch: u64,
    rows: u32,
    row: u64,
    depth: u32,
}

/// A texture slot read (or not: `note` says why), on its way to the lines'
/// thread.
struct TexRead {
    ask: TexAsk,
    buffer: Option<ID3D12Resource>,
    subs: Vec<Sub>,
    format: u32,
    size: (u64, u32),
    read_at: u64,
    note: String,
}

/// Records the read of `ask`'s copy (every level of slice 0) into `list`:
/// the readback, or why there is none. `budget`: the bytes left to read.
fn record_tex(host: &crate::host::Host, list: &crate::host::HostList, ask: TexAsk, budget: &mut u64, presented: u64) -> TexRead {
    let mut r = TexRead { ask, buffer: None, subs: Vec::new(), format: 0, size: (0, 0), read_at: presented, note: String::new() };
    let Some((_, copy)) = r.ask.read.clone() else {
        r.note = "nothing to read: the slot shows no resource and its texture has no host copy".into();
        return r;
    };
    let texture = &copy.texture;
    // SAFETY: a live resource (held by the ask).
    let d = unsafe { texture.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count > 1 {
        r.note = "not read: not a plain 2D texture".into();
        return r;
    }
    let mips = u32::from(d.MipLevels.max(1));
    let n = mips as usize;
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut sizes = vec![0u64; n];
    let mut total = 0u64;
    // SAFETY: a description of a live texture; outputs for `n` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            0,
            n as u32,
            0,
            Some(fps.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            Some(sizes.as_mut_ptr()),
            Some(&mut total),
        );
    }
    if total == 0 || total == u64::MAX || total > *budget {
        r.note = "not read: over the VICTORY_FRAME_DUMP_MB cap".into();
        return r;
    }
    let Some(buffer) = super::super::readback_buffer(&host.device, total) else {
        r.note = "not read: no readback buffer".into();
        return r;
    };
    *budget -= total;
    super::CARD_BYTES.fetch_add(total, Relaxed);
    let state = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, copy.state.load(Relaxed)) as i32);
    let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: an open list of ours, a live texture moved to the copy source
    // state and back, and our buffer laid out by the footprints.
    unsafe {
        if state != source {
            list.list.ResourceBarrier(&[crate::host::transition(texture, state, source)]);
        }
        for (i, fp) in fps.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
            };
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        if state != source {
            list.list.ResourceBarrier(&[crate::host::transition(texture, source, state)]);
        }
    }
    r.subs = fps
        .iter()
        .zip(&rows)
        .zip(&sizes)
        .map(|((fp, &rows), &row)| Sub {
            offset: fp.Offset,
            pitch: u64::from(fp.Footprint.RowPitch),
            rows,
            row,
            depth: fp.Footprint.Depth.max(1),
        })
        .collect();
    r.format = fps[0].Footprint.Format.0 as u32;
    r.size = (d.Width, d.Height);
    r.buffer = Some(buffer);
    r.note = format!("read at the present of frame {presented}");
    r
}

/// The bytes of each subresource of a readback, rows tight; none if it
/// cannot be mapped.
fn tight(buffer: &ID3D12Resource, subs: &[Sub]) -> Option<Vec<Vec<u8>>> {
    let len = subs.iter().map(|s| s.offset + s.pitch * (u64::from(s.rows) * u64::from(s.depth)).saturating_sub(1) + s.row).max()? as usize;
    let mut data = std::ptr::null_mut();
    // SAFETY: our readback buffer, its list waited for; the mapping spans
    // the subresources' footprints.
    unsafe { buffer.Map(0, None, Some(&mut data)).ok()? };
    if data.is_null() {
        return None;
    }
    // SAFETY: mapped above; unmapped below, after the copies out.
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), len) };
    let out = subs
        .iter()
        .map(|s| {
            let mut v = Vec::with_capacity((s.row * u64::from(s.rows) * u64::from(s.depth)) as usize);
            for i in 0..u64::from(s.rows) * u64::from(s.depth) {
                let at = (s.offset + i * s.pitch) as usize;
                if let Some(row) = bytes.get(at..at + s.row as usize) {
                    v.extend_from_slice(row);
                }
            }
            v
        })
        .collect();
    // SAFETY: mapped above.
    unsafe { buffer.Unmap(0, None) };
    Some(out)
}

/// The DDS files written so far: the first names taken (index, level,
/// side), and by (index, level, side, hash) the file's name.
static NAMES: LazyLock<Mutex<HashSet<(u32, u32, u8)>>> = LazyLock::new(Mutex::default);
static WRITTEN: LazyLock<Mutex<HashMap<(u32, u32, u8, u64), String>>> = LazyLock::new(Mutex::default);

/// `records-<tag>-tex`, beside the records' file.
fn dds_dir() -> std::path::PathBuf {
    let dump = super::super::asked();
    dump.root.join(format!("records-{}-tex", dump.tag))
}

/// Level `level` of slot `index` (`bytes`, `hash`; `side` 0 card, 1
/// title) as a DDS file of one level of `format`, `w` by `h` texels: its
/// name, if written now or before.
#[allow(clippy::too_many_arguments)]
fn save_dds(index: u32, level: u32, side: u8, hash: u64, format: u32, (w, h): (u32, u32), row: u32, bytes: &[u8]) -> Option<String> {
    let key = (index, level, side, hash);
    if let Some(name) = lock(&WRITTEN).get(&key) {
        return Some(name.clone());
    }
    if counted(C::Files) >= FILES_MOST {
        return None;
    }
    let first = lock(&NAMES).insert((index, level, side));
    let name = dds_name(index, level, if side == 0 { "card" } else { "title" }, hash, first);
    lock(&WRITTEN).insert(key, name.clone());
    let dir = dds_dir();
    let mut dds = super::super::write::dds_header(format, w, h, 1, row).to_vec();
    dds.extend_from_slice(bytes);
    let written = std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(dir.join(&name), dds));
    match written {
        Ok(()) => {
            count(C::Files, 1);
            Some(name)
        }
        Err(e) => {
            tracing::warn!(error = %e, file = %dir.join(&name).display(), "material records card: DDS not written");
            None
        }
    }
}

/// On the lines' thread: a texture slot's read compared, level by level;
/// its line.
fn finish_tex(r: TexRead) -> String {
    let a = &r.ask;
    let card = r.buffer.as_ref().and_then(|b| tight(b, &r.subs));
    count(if card.is_some() { C::TexRead } else { C::TexNotRead }, 1);
    let note = if r.buffer.is_some() && card.is_none() { "the read failed (not mapped)" } else { r.note.as_str() };
    let title: Option<Vec<Option<Vec<u8>>>> = a.title.as_ref().map(|(layout, memory)| {
        let mut tiled = vec![0u8; layout.size as usize];
        crate::host::copy_mapped(tiled.as_mut_ptr(), *memory as *const u8, tiled.len(), false);
        detile_levels(layout, &tiled, u32::MAX)
    });
    let other = a.read.as_ref().is_some_and(|(owner, _)| *owner != a.this);
    if other {
        count(C::OtherShown, 1);
    }
    if let Some(i) = &a.identity
        && i.overlapped()
    {
        count(C::Overlaps, 1);
        count(C::TitleOverlaps, u64::from(!i.overlaps.is_empty()));
        count(C::TileOverlaps, u64::from(!i.tile_overlaps.is_empty()));
        count(C::Targets, u64::from(i.alias.is_some() || i.card_writes));
    }
    let levels = r.subs.len().max(title.as_ref().map_or(0, Vec::len));
    let mut out = Vec::with_capacity(levels);
    for l in 0..levels {
        let c = card.as_ref().and_then(|c| c.get(l));
        let t = title.as_ref().and_then(|t| t.get(l)).and_then(Option::as_ref);
        let ch = c.map(|c| (c.len(), form::quick(c)));
        let th = t.map(|t| (t.len(), form::quick(t)));
        let v = level_verdict(ch, th);
        if card.is_some() {
            count(
                match v {
                    "same" => C::LevelsSame,
                    "differ" => C::LevelsDiffer,
                    "size" => C::LevelsSize,
                    _ => C::LevelsUnknown,
                },
                1,
            );
        }
        // What the last upload took, detiled: its own hash if kept, else
        // the title's when title memory is what it took (zeros for a
        // level it left as zeros).
        let (upload, upload_from) = match (a.linear.as_ref().and_then(|k| k.levels.get(l).copied().flatten()), a.tiled.get(l)) {
            (Some(h), _) => (Some(h), "kept at the upload"),
            (None, Some(&(_, Some(ZEROED)))) => (t.map(|t| form::quick(&vec![0u8; t.len()])), "zeros: the upload left the level so"),
            (None, Some(&(Some(now), Some(took)))) if now == took => (th.map(|x| x.1), "the title's: title memory is what the upload took"),
            (None, Some(&(Some(_), Some(_)))) => (None, "unknown: title memory changed since the upload"),
            _ => (None, "unknown: no upload hash for this level"),
        };
        match (ch, upload) {
            (Some((_, c)), Some(u)) if c == u => count(C::UploadSame, 1),
            (Some(_), Some(_)) => count(C::UploadDiffer, 1),
            _ => {}
        }
        let (w, h) = ((r.size.0 >> l).max(1) as u32, (r.size.1 >> l).max(1));
        let row = r.subs.get(l).map_or(0, |s| s.row as u32);
        let mut files = Vec::new();
        if v == "differ" || v == "size" {
            if let (Some(c), Some((_, hash))) = (c, ch) {
                files.extend(save_dds(a.index, l as u32, 0, hash, r.format, (w, h), row, c));
            }
            if let (Some(t), Some((_, hash))) = (t, th) {
                files.extend(save_dds(a.index, l as u32, 1, hash, r.format, (w, h), row, t));
            }
        }
        out.push(
            Obj::new()
                .raw("l", l)
                .raw("w", w)
                .raw("h", h)
                .opt("bytes", ch.map(|x| x.0))
                .opt_hash("card", ch.map(|x| x.1))
                .opt("title_bytes", th.map(|x| x.0))
                .opt_hash("title", th.map(|x| x.1))
                .str("v", v)
                .opt_hash("upload", upload)
                .str("upload_from", upload_from)
                .raw("files", form::array(files.iter().map(|f| form::quoted(f))))
                .done(),
        );
    }
    let s = &a.seen;
    let mut o = Obj::new()
        .str("t", "card_texture")
        .str("key", &a.record)
        .raw("base", a.base)
        .raw("frame", a.frame)
        .raw("read_at", r.read_at)
        .raw("index", a.index)
        .raw("at", form::array(a.ats.iter().map(u32::to_string)))
        .raw("decal", form::array(a.decals.iter().map(|(n, at)| format!("[{n},{at}]"))))
        .str("kind", s.kind.name())
        .addr("title_addr", s.address)
        .raw("title_format", s.format)
        .raw("title_w", s.width)
        .raw("title_h", s.height)
        .addr("texture", a.this as u64)
        .addr("shown", a.shown as u64)
        .addr("own_copy", a.own as u64)
        .str(
            "read",
            match (&a.read, other) {
                (None, _) => "nothing",
                (Some(_), false) => "the texture's own copy",
                (Some(_), true) => "another texture's copy (the one the slot shows)",
            },
        )
        .raw("format", r.format)
        .raw("w", r.size.0)
        .raw("h", r.size.1)
        .str("note", note);
    o = match &a.identity {
        Some(i) => o.raw("identity", identity_json(i)),
        None => o.raw("identity", "null"),
    };
    o = o.opt("linear_frame", a.linear.as_ref().map(|k| k.frame));
    o.raw("levels", form::array(out)).done()
}

fn identity_json(i: &Identity) -> String {
    let c = &i.copy;
    let mut o = Obj::new()
        .addr("owner", i.owner as u64)
        .addr("resource", c.raw as u64)
        .raw("serial", c.serial)
        .raw("made_frame", c.made_frame)
        .raw("bytes", c.bytes);
    o = match &c.runs {
        None => o.str("memory", "committed: the driver's own memory, shared with no other resource"),
        Some(runs) => o
            .str("memory", "reserved: tiles of the pool's 64 MiB heaps (heap place, first tile, tiles; a tile 64 KiB)")
            .raw("tiles", form::array(runs.iter().map(|&(h, s, n)| format!("[{h},{s},{n}]")))),
    };
    let overlaps = form::array(i.overlaps.iter().map(|(n, copy)| {
        let o = Obj::new()
            .addr("texture", n.this as u64)
            .addr("start", n.start)
            .addr("end", n.end)
            .raw("format", n.format)
            .raw("w", n.width)
            .raw("h", n.height)
            .raw("mips", n.mips)
            .raw("title_fills", n.fills);
        match copy {
            Some(c) => o.raw("copy", Obj::new().addr("resource", c.raw as u64).raw("serial", c.serial).raw("made_frame", c.made_frame).done()),
            None => o.raw("copy", "null"),
        }
        .done()
    }));
    o.raw("title_memory", Obj::new().addr("start", i.memory.0).addr("end", i.memory.1).done())
        .raw("placed_view", i.placed)
        .raw("title_overlaps", overlaps)
        .raw("tile_overlaps", form::array(i.tile_overlaps.iter().map(|&t| form::quoted(&format!("{t:#x}")))))
        .opt("alias_target", i.alias.map(|a| form::quoted(&format!("{a:#x}"))))
        .raw("target_in_memory", i.card_writes)
        .raw("host_wrote", i.host_wrote)
        .raw("gpu_written", i.gpu_written)
        .done()
}

// ---------------------------------------------------------------------
// Geometry.

/// A geometry read: the root view's ranges (offset from its address,
/// length; the header first), their bytes in title memory and the host
/// copy at the submission, and the copy to read the card's from.
struct GeoAsk {
    record: String,
    base: u32,
    frame: u64,
    address: u64,
    copy: form::HostCopy,
    streams: Vec<Stream>,
    /// Per range: (offset, length, the stream it is: none for the header).
    ranges: Vec<(u64, u64, Option<usize>)>,
    title: Vec<Vec<u8>>,
    host: Option<Vec<Vec<u8>>>,
    shadow: Option<Arc<crate::shadow::Shadow>>,
    note: String,
}

/// By root view address: the frame it was last read at and its header's
/// hash then.
static GEO_KEYS: LazyLock<Mutex<HashMap<u64, (u64, u64)>>> = LazyLock::new(Mutex::default);

/// The geometry root view of a draw, read when due (first, every
/// [`CARD_FRAMES`] frames, or when its header changed).
fn geometry(d: &Draw) {
    let Some(address) = d.geometry else {
        return;
    };
    let mut header = [0u8; HEADER];
    crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, HEADER, false);
    let head = form::quick(&header);
    let due = {
        let mut keys = lock(&GEO_KEYS);
        let due = match keys.get(&address) {
            None => keys.len() < KEYS_MOST,
            Some(&(at, h)) => h != head || d.frame >= at + CARD_FRAMES,
        };
        if due {
            keys.insert(address, (d.frame, head));
        }
        due
    };
    if !due {
        return;
    }
    count(C::GeoAsks, 1);
    let streams = streams_of(&header);
    let Some(shadow) = crate::shadow::find(address, 1) else {
        let ask = GeoAsk {
            record: d.key.to_owned(),
            base: d.base,
            frame: d.frame,
            address,
            copy: form::HostCopy::default(),
            streams,
            ranges: vec![(0, HEADER as u64, None)],
            title: vec![header.to_vec()],
            host: None,
            shadow: None,
            note: "no host copy".into(),
        };
        send(Job::Card(Box::new(move || vec![finish_geo(ask, None)])));
        return;
    };
    let left = shadow.left(address);
    let mut ranges = vec![(0, (HEADER as u64).min(left), None)];
    for (i, s) in streams.iter().enumerate() {
        if let Some((offset, len)) = s.span(left, STREAM_MOST) {
            ranges.push((offset, len, Some(i)));
        }
    }
    let title: Vec<Vec<u8>> = ranges
        .iter()
        .map(|&(offset, len, _)| {
            let mut v = vec![0u8; len as usize];
            crate::host::copy_mapped(v.as_mut_ptr(), (address + offset) as *const u8, v.len(), false);
            v
        })
        .collect();
    let host: Option<Vec<Vec<u8>>> = ranges
        .iter()
        .map(|&(offset, len, _)| {
            let mut v = vec![0u8; len as usize];
            shadow.host_bytes(address + offset, &mut v).then_some(v)
        })
        .collect();
    let copy = super::copy_state(&shadow, address, ranges.iter().map(|r| r.0 + r.1).max().unwrap_or(0));
    let carded = copy.carded && shadow.offset_in(address).is_some();
    let ask = GeoAsk {
        record: d.key.to_owned(),
        base: d.base,
        frame: d.frame,
        address,
        copy,
        streams,
        ranges,
        title,
        host,
        shadow: carded.then_some(shadow),
        note: if carded { String::new() } else { "not carded: the card reads the host copy".into() },
    };
    if carded {
        push(&GEO, ask);
    } else {
        send(Job::Card(Box::new(move || vec![finish_geo(ask, None)])));
    }
}

/// On the lines' thread: a geometry read compared (`card`: the card's
/// bytes per range, if read); its line.
fn finish_geo(a: GeoAsk, card: Option<Vec<Vec<u8>>>) -> String {
    // A copy that is not in the card's memory is what the card reads.
    let not_carded = a.shadow.is_none() && a.host.is_some() && a.note.starts_with("not carded");
    let card = card.or_else(|| not_carded.then(|| a.host.clone()).flatten());
    if not_carded {
        count(C::GeoNotCarded, 1);
    }
    fn at(v: &Option<Vec<Vec<u8>>>, i: usize) -> Option<&[u8]> {
        v.as_ref().and_then(|v| v.get(i)).map(Vec::as_slice)
    }
    let mut title_host = true;
    let mut host_card = true;
    let ranges = form::array(a.ranges.iter().enumerate().map(|(i, &(offset, len, stream))| {
        let (t, h, c) = (a.title.get(i).map(Vec::as_slice), at(&a.host, i), at(&card, i));
        let (th, hh, ch) = (t.map(form::quick), h.map(form::quick), c.map(form::quick));
        title_host &= th == hh;
        host_card &= hh.is_some() && hh == ch;
        let differ = |x: Option<&[u8]>, y: Option<&[u8]>| x.zip(y).map(|(x, y)| form::differing(x, y, 8).1);
        let o = Obj::new().raw("offset", offset).raw("len", len);
        let o = match stream.and_then(|s| a.streams.get(s).map(|x| (s, x))) {
            Some((s, x)) => o.raw("stream", s).raw("at", DESCRIPTOR_AT[s]).raw("format", x.format).raw("stride", x.stride),
            None => o.str("stream", "header"),
        };
        o.opt_hash("title", th)
            .opt_hash("host", hh)
            .opt_hash("card", ch)
            .opt("title_host_words_differ", differ(t, h))
            .opt("host_card_words_differ", differ(h, c))
            .done()
    }));
    let agree = title_host && host_card && card.is_some();
    if card.is_some() {
        count(C::GeoRead, 1);
        count(C::GeoAgree, u64::from(agree));
        count(C::GeoHostCard, u64::from(!host_card));
    }
    count(C::GeoTitleHost, u64::from(!title_host));
    // The k stream: the range of the descriptor at byte 4.
    let k_range = a.ranges.iter().position(|r| r.2 == Some(K_STREAM));
    let ks = a.streams.get(K_STREAM).copied();
    let (kt, kh, kc) = match k_range {
        Some(i) => (a.title.get(i).map(Vec::as_slice), at(&a.host, i), at(&card, i)),
        None => (None, None, None),
    };
    let first = form::array((0..FIRST_VERTICES).map(|i| {
        let one = |b: Option<&[u8]>| {
            let e = b.zip(ks).and_then(|(b, s)| element(b, &s, i).map(|(w0, w1)| (w0, w1, k_of(s.format, w0, w1))));
            e.map_or("null".to_string(), |(w0, w1, k)| format!("[\"{w0:#010x}\",\"{w1:#010x}\",{k}]"))
        };
        Obj::new().raw("i", i).raw("title", one(kt)).raw("host", one(kh)).raw("card", one(kc)).done()
    }));
    let counts = |b: Option<&[u8]>| match b.zip(ks) {
        Some((b, s)) => form::array(k_counts(b, &s).iter().map(u32::to_string)),
        None => "null".into(),
    };
    let streams = form::array(a.streams.iter().zip(DESCRIPTOR_AT).map(|(s, at)| {
        Obj::new()
            .raw("at", at)
            .raw("word", format_args!("\"{:#010x}\"", s.word))
            .raw("format", s.format)
            .raw("stride", s.stride)
            .raw("offset", s.offset)
            .done()
    }));
    let host_header = a.host.as_ref().and_then(|v| v.first()).map(|h| {
        form::array(DESCRIPTOR_AT.iter().map(|&at| format!("\"{:#010x}\"", form::word(h, at).unwrap_or(0))))
    });
    Obj::new()
        .str("t", "geometry")
        .str("key", &a.record)
        .raw("base", a.base)
        .raw("frame", a.frame)
        .addr("address", a.address)
        .raw(
            "host_copy",
            Obj::new()
                .raw("copy", a.copy.id)
                .raw("carded", a.copy.carded)
                .raw("in_place", a.copy.in_place)
                .raw("pending", a.copy.pending)
                .raw("pending_over", a.copy.pending_over)
                .done(),
        )
        .str("note", &a.note)
        .raw("streams", streams)
        .opt("host_descriptors", host_header)
        .raw("ranges", ranges)
        .raw("title_host", title_host)
        .raw("host_card", if card.is_some() { host_card.to_string() } else { "null".into() })
        .raw("agree", agree)
        .raw("k_stream", K_STREAM)
        .raw("first_vertices", first)
        .raw("k_counts", Obj::new().raw("title", counts(kt)).raw("host", counts(kh)).raw("card", counts(kc)).done())
        .done()
}

// ---------------------------------------------------------------------
// Sampler.

/// By record key: the signature of its last sampler line.
static SAMPLER_KEYS: LazyLock<Mutex<HashMap<String, u64>>> = LazyLock::new(Mutex::default);

/// The host sampler descriptions of the slots the sampler words name: a
/// line when first seen or changed.
fn sampler(d: &Draw) {
    let words: Vec<u32> = (0..form::LAYERS).filter_map(|k| form::word(d.record, SAMPLER + form::STEP * k)).collect();
    let mut slots: Vec<u32> = words.iter().map(|&w| w.min(SAMPLER_LAST)).collect();
    slots.sort_unstable();
    slots.dedup();
    let heap = (d.samplers != 0).then(|| crate::descriptor::heap(d.samplers as This));
    let described: Vec<String> = slots.iter().map(|&i| sampler_json(heap, i)).collect();
    let line = Obj::new()
        .str("t", "sampler")
        .str("key", d.key)
        .raw("base", d.base)
        .raw("frame", d.frame)
        .str("ps", d.ps)
        .raw("words", form::array(words.iter().map(u32::to_string)))
        .addr("sampler_heap", d.samplers as u64)
        .raw("slots", form::array(described.iter().cloned()));
    let sig = form::quick(form::array(described).as_bytes()) ^ form::quick(format!("{words:?}{}", d.samplers).as_bytes());
    let due = {
        let mut keys = lock(&SAMPLER_KEYS);
        let due = keys.get(d.key) != Some(&sig) && (keys.contains_key(d.key) || keys.len() < KEYS_MOST);
        if due {
            keys.insert(d.key.to_owned(), sig);
        }
        due
    };
    if due {
        count(C::Samplers, 1);
        send(Job::Line(line.done()));
    }
}

/// Sampler heap slot `index`: what the title's slot holds, the host
/// description made from it, and whether the host slot was made from the
/// record the slot holds now.
fn sampler_json(heap: Option<&Heap>, index: u32) -> String {
    let o = Obj::new().raw("index", index);
    let Some(heap) = heap else {
        return o.str("view", "no sampler heap bound").done();
    };
    let Some(handle) = heap.handle(index) else {
        return o.str("view", "past the heap").done();
    };
    let (kind, desc) = match crate::descriptor::view(handle) {
        // SAFETY: 13 words in the host's layout (`descriptor/host.rs` makes
        // the slot from them so).
        Some(View::Sampler(w)) => ("sampler", Some(unsafe { std::ptr::from_ref(&w).cast::<D3D12_SAMPLER_DESC>().read_unaligned() })),
        Some(View::ConsoleSampler(w)) => ("console sampler", Some(crate::sampler::console(&w))),
        Some(_) => ("not a sampler", None),
        None => ("no view: the host slot holds a point sampler", None),
    };
    let mut o = o.str("view", kind);
    if let Some(host) = heap.host() {
        let (has, key, record) = host.slot_keys(index, handle);
        o = o.raw("host_slot", has).raw("made_from_its_record", has && key != 0 && key == record);
    }
    match desc {
        Some(s) => {
            let f = |v: f32| if v.is_finite() { format!("{v}") } else { "null".into() };
            o.raw("filter", format_args!("\"{:#x}\"", s.Filter.0))
                .raw("address", format_args!("[{},{},{}]", s.AddressU.0, s.AddressV.0, s.AddressW.0))
                .raw("mip_lod_bias", f(s.MipLODBias))
                .raw("max_anisotropy", s.MaxAnisotropy)
                .raw("comparison", s.ComparisonFunc.0)
                .raw("border", form::array(s.BorderColor.iter().map(|&b| f(b))))
                .raw("min_lod", f(s.MinLOD))
                .raw("max_lod", f(s.MaxLOD))
                .done()
        }
        None => o.done(),
    }
}

// ---------------------------------------------------------------------
// The reads at a present, and the line.

/// The asks of `q` ready at the present of frame `presented`: in a batch
/// once there are [`CARD_BATCH`] or the oldest waited [`CARD_WAIT`]
/// presents, at most [`CARD_PER_PRESENT`].
fn ready<T>(q: &Mutex<Vec<(u64, T)>>, presented: u64) -> Vec<T> {
    let mut q = lock(q);
    let Some(oldest) = q.iter().map(|a| a.0).min() else {
        return Vec::new();
    };
    if q.len() < CARD_BATCH && oldest + CARD_WAIT > presented {
        return Vec::new();
    }
    let n = q.len().min(CARD_PER_PRESENT);
    q.drain(..n).map(|a| a.1).collect()
}

/// At the present of frame `presented` (`super::presented`): the texture
/// and geometry reads due, recorded in a list of ours and waited for (the
/// draws' submissions were sent before); compared on the lines' thread.
/// Nothing over `VICTORY_FRAME_DUMP_MB` over the run (with the record
/// reads), or under 2 GB left to commit.
pub(super) fn reads(presented: u64) {
    if !on() {
        return;
    }
    let tex = ready(&TEX, presented);
    let geo = ready(&GEO, presented);
    if tex.is_empty() && geo.is_empty() {
        return;
    }
    let host = crate::host::host();
    let short = super::super::commit_free() < super::super::COMMIT_FLOOR;
    let list = host.filter(|_| !short).and_then(|h| h.new_list().ok());
    let (Some(host), Some(list)) = (host, list) else {
        let why = if short { "not read: under 2 GB left to commit" } else { "not read: no list" };
        count(C::Skipped, (tex.len() + geo.len()) as u64);
        let tex: Vec<TexRead> = tex
            .into_iter()
            .map(|ask| TexRead { ask, buffer: None, subs: Vec::new(), format: 0, size: (0, 0), read_at: presented, note: why.into() })
            .collect();
        let geo: Vec<GeoAsk> = geo
            .into_iter()
            .map(|mut a| {
                a.note = why.into();
                a
            })
            .collect();
        send(Job::Card(Box::new(move || {
            tex.into_iter().map(finish_tex).chain(geo.into_iter().map(|a| finish_geo(a, None))).collect()
        })));
        return;
    };
    let mut budget = super::asked().cap.saturating_sub(super::CARD_BYTES.load(Relaxed));
    let tex: Vec<TexRead> = tex.into_iter().map(|ask| record_tex(host, &list, ask, &mut budget, presented)).collect();
    // The geometry: every range of every ask into one buffer.
    let total: u64 = geo.iter().flat_map(|a| a.ranges.iter().map(|r| r.1)).sum();
    let geo_buffer = if total > 0 && total <= budget { super::super::readback_buffer(&host.device, total) } else { None };
    if let Some(buffer) = &geo_buffer {
        super::CARD_BYTES.fetch_add(total, Relaxed);
        let mut at = 0u64;
        for a in &geo {
            let Some(s) = &a.shadow else { continue };
            for &(offset, len, _) in &a.ranges {
                // SAFETY: an open list of ours; the copy's buffer on the
                // card (held by the ask; promoted to a copy source from the
                // common state every list leaves it in) holds the range,
                // and our buffer `total` bytes.
                unsafe { list.list.CopyBufferRegion(buffer, at, &s.buffer, s.offset(a.address + offset), len) };
                at += len;
            }
        }
    }
    list.close();
    host.execute(&[&list]);
    let geo_note = if geo_buffer.is_none() && total > 0 { "card not read: over the VICTORY_FRAME_DUMP_MB cap".to_string() } else { String::new() };
    send(Job::Card(Box::new(move || {
        let mut lines: Vec<String> = tex.into_iter().map(finish_tex).collect();
        let bytes = geo_buffer.as_ref().and_then(|b| {
            let mut data = std::ptr::null_mut();
            // SAFETY: our readback buffer of `total` bytes, its list waited for.
            unsafe { b.Map(0, None, Some(&mut data)).ok()? };
            if data.is_null() {
                return None;
            }
            // SAFETY: mapped above; unmapped right after the copy.
            let v = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), total as usize) }.to_vec();
            // SAFETY: mapped above.
            unsafe { b.Unmap(0, None) };
            Some(v)
        });
        let mut at = 0usize;
        for mut a in geo {
            let card: Option<Vec<Vec<u8>>> = bytes.as_ref().map(|b| {
                a.ranges
                    .iter()
                    .map(|&(_, len, _)| {
                        let v = b.get(at..at + len as usize).map(<[u8]>::to_vec).unwrap_or_default();
                        at += len as usize;
                        v
                    })
                    .collect()
            });
            if card.is_none() {
                a.note = if geo_note.is_empty() { "card not read: the read failed".into() } else { geo_note.clone() };
            } else {
                a.note = format!("card read at the present of frame {presented}");
            }
            lines.push(finish_geo(a, card));
        }
        lines
    })));
}

/// The `material records card:` line (`super::status`, every 5 s).
pub(super) fn status() {
    if !on() || counted(C::Draws) == 0 {
        return;
    }
    tracing::info!(
        "material records card: {} draws of chosen records; textures: {} reads asked, {} read, {} not read; levels card = title {}, \
         card != title {} ({} of another size), {} unknown; card against the last upload: same {}, differ {}; slots showing \
         another texture's copy {}; overlap detections {} (title memory {}, shared tiles {}, a target in its memory {}); \
         geometry: {} reads asked, {} compared with the card, title = host = card {}, title != host {}, host != card {} ({} \
         not carded: the card reads the host copy); sampler lines {}; DDS files {} in {}; {} reads skipped",
        counted(C::Draws),
        counted(C::TexAsks),
        counted(C::TexRead),
        counted(C::TexNotRead),
        counted(C::LevelsSame),
        counted(C::LevelsDiffer),
        counted(C::LevelsSize),
        counted(C::LevelsUnknown),
        counted(C::UploadSame),
        counted(C::UploadDiffer),
        counted(C::OtherShown),
        counted(C::Overlaps),
        counted(C::TitleOverlaps),
        counted(C::TileOverlaps),
        counted(C::Targets),
        counted(C::GeoAsks),
        counted(C::GeoRead),
        counted(C::GeoAgree),
        counted(C::GeoTitleHost),
        counted(C::GeoHostCard),
        counted(C::GeoNotCarded),
        counted(C::Samplers),
        counted(C::Files),
        dds_dir().display(),
        counted(C::Skipped),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The card reads cover the head words and the print words +2064+16k,
    /// once per index with every word that names it; index 0 is none.
    #[test]
    fn the_card_reads_cover_the_head_and_print_words() {
        let mut b = vec![0u8; form::RECORD];
        let mut put = |at: u32, v: u32| b[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
        put(0, 35_922);
        put(8, 70_003);
        for k in 0..8u32 {
            put(PRINT + 16 * k, if k == 2 || k == 4 { 101_992 } else { 60_031 });
            put(1936 + 16 * k, 5_000 + k);
        }
        let got: Vec<(u32, Vec<u32>)> = card_indices(&form::decode(&b)).into_iter().map(|c| (c.index, c.ats)).collect();
        assert_eq!(got[0], (35_922, vec![0]));
        assert_eq!(got[1], (70_003, vec![8]));
        assert_eq!(got[2], (60_031, vec![2064, 2080, 2112, 2144, 2160, 2176]));
        assert_eq!(got[3], (101_992, vec![2096, 2128]));
        assert_eq!(got.len(), 4, "words +4/+12 hold 0 and +1936+16k are not the print");
    }

    /// The decal words join the card reads: a new index gets a read of its
    /// own, an index a record word names too is read once with both; words
    /// the shader does not take as an index (0 here) are left out.
    #[test]
    fn the_card_reads_cover_the_decal_words() {
        let mut b = vec![0u8; form::RECORD];
        b[2064..2068].copy_from_slice(&60_031u32.to_le_bytes());
        let mut decoded = form::decode(&b);
        let decal = |n: u8, at: u32, index: u32| Named { at, role: Role::Decal(n), index };
        decoded.extend([decal(0, 0, 0), decal(0, 4, 0), decal(0, 8, 101_992), decal(1, 0, 60_031), decal(1, 4, 0), decal(1, 8, 101_992)]);
        let got = card_indices(&decoded);
        assert_eq!(
            got,
            [
                CardIndex { index: 60_031, ats: vec![2064], decals: vec![(1, 0)] },
                CardIndex { index: 101_992, ats: vec![], decals: vec![(0, 8), (1, 8)] },
            ]
        );
    }

    /// The header's nine stream descriptors, at bytes 0-16, 44, 48, 56 and
    /// 60, in that order; the k stream is the one at byte 4.
    #[test]
    fn the_header_names_nine_streams() {
        let mut header = [0u8; HEADER];
        for (i, &at) in DESCRIPTOR_AT.iter().enumerate() {
            let w = ((0x100 * (i as u32 + 1)) << 7) | (8 << 3) | i as u32;
            header[at as usize..at as usize + 4].copy_from_slice(&w.to_le_bytes());
        }
        // Words the shader does not decode as descriptors.
        header[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        header[52..56].copy_from_slice(&u32::MAX.to_le_bytes());
        let s = streams_of(&header);
        assert_eq!(s.len(), 9);
        for (i, x) in s.iter().enumerate() {
            assert_eq!((x.format, x.stride, x.offset), (i as u32, 8, 0x100 * (i as u32 + 1)), "descriptor {i}");
        }
        assert_eq!(DESCRIPTOR_AT[K_STREAM], 4);
        assert!(DESCRIPTOR_AT.iter().all(|&at| at as usize + 4 <= HEADER && at % 4 == 0));
        assert_eq!(streams_of(&header[..10]).len(), 9, "a short header: zero words");
        assert_eq!(streams_of(&header[..10])[5].stride, 0);
    }

    /// Ranges overlap when they share a byte: touching ends do not, an
    /// empty range shares nothing, a range inside or around does.
    #[test]
    fn the_overlap_check_takes_half_open_ranges() {
        let mine = (0x1000, 0x2000);
        let others = [
            (1, 0x0000, 0x1000), // ends where mine begins
            (2, 0x2000, 0x3000), // begins where mine ends
            (3, 0x0800, 0x1001), // one byte in
            (4, 0x1800, 0x1800), // empty
            (5, 0x1100, 0x1200), // inside
            (6, 0x0000, 0x9000), // around
            (7, 0x1fff, 0x2400), // last byte
        ];
        assert_eq!(overlapping(mine, &others), [3, 5, 6, 7]);
        assert!(overlapping((0x1000, 0x1000), &others).is_empty(), "an empty texture overlaps nothing");
        // Tiles: the same heap and a shared tile.
        assert!(runs_overlap(&[(0, 10, 4)], &[(0, 13, 2)]));
        assert!(!runs_overlap(&[(0, 10, 4)], &[(0, 14, 2)]), "touching runs");
        assert!(!runs_overlap(&[(0, 10, 4)], &[(1, 10, 4)]), "another heap");
        assert!(!runs_overlap(&[(0, 10, 0)], &[(0, 10, 4)]), "no tiles");
        assert!(runs_overlap(&[(2, 0, 1), (0, 100, 50)], &[(0, 120, 1)]));
    }

    /// The stream descriptor as the mesh shader decodes it, its span within
    /// the view, and k from both formats.
    #[test]
    fn the_stream_descriptor_and_k_decode() {
        // Format 6, stride 4, offset 0x1000: (0x1000 << 7) | (4 << 3) | 6.
        let w = (0x1000 << 7) | (4 << 3) | 6;
        let s = Stream::of(w);
        assert_eq!((s.format, s.stride, s.offset), (6, 4, 0x1000));
        assert_eq!(s.span(0x10_0000, STREAM_MOST), Some((0x1000, STREAM_MOST)));
        assert_eq!(s.span(0x1100, STREAM_MOST), Some((0x1000, 0x100)), "cut at the view's end");
        assert_eq!(s.span(0x1000, STREAM_MOST), None, "nothing left");
        assert_eq!(Stream::of(0).span(1 << 20, STREAM_MOST), None, "no stride");
        // The stride keeps bits 2-5 only; the offset is on 4 bytes.
        let odd = Stream::of(0xffff_ffff);
        assert_eq!((odd.stride, odd.offset, odd.format), (60, 0x1ff_fffc, 15));
        // k: the second byte of an 8-bit unorm element, or the second float.
        assert_eq!(k_of(UNORM8, 0x0000_0000, 0), 0);
        assert_eq!(k_of(UNORM8, 0x0000_ff00, 0), 7, "63 clamps to 7");
        assert_eq!(k_of(UNORM8, 0x0000_0900, 0), 2, "9/255 * 63 = 2.2");
        assert_eq!(k_of(UNORM8, 0xffff_00ff, 0), 0, "the other bytes do not count");
        assert_eq!(k_of(0, 0, (3.5f32 / 63.0).to_bits()), 3);
        assert_eq!(k_of(0, 0, (-1.0f32).to_bits()), 0);
        assert_eq!(k_of(0, 0, f32::NAN.to_bits()), 0);
        // Counts over a stream of four unorm vertices.
        let bytes: Vec<u8> = [0x0000_0000u32, 0x0000_ff00, 0x0000_0900, 0x0000_0900].iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(k_counts(&bytes, &Stream::of((4 << 3) | 6)), [1, 0, 2, 0, 0, 0, 0, 1]);
        // Floats with a stride of 12: three vertices, the second float each.
        let f: Vec<u8> = [0.0f32, 1.0 / 63.0, 0.0, 0.0, 6.5 / 63.0, 0.0, 0.0, 0.0, 0.0]
            .iter()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect();
        assert_eq!(k_counts(&f, &Stream::of(12 << 3)), [1, 1, 0, 0, 0, 0, 1, 0]);
    }

    /// A level is the title's when its bytes hash alike at the same length;
    /// the DDS names follow the spec, with the hash for a second version.
    #[test]
    fn levels_compare_and_files_are_named() {
        assert_eq!(level_verdict(Some((64, 5)), Some((64, 5))), "same");
        assert_eq!(level_verdict(Some((64, 5)), Some((64, 6))), "differ");
        assert_eq!(level_verdict(Some((64, 5)), Some((32, 5))), "size");
        assert_eq!(level_verdict(None, Some((64, 5))), "unknown");
        assert_eq!(dds_name(60_031, 0, "card", 0xab, true), "60031-0-card.dds");
        assert_eq!(dds_name(101_992, 3, "title", 0xab, false), "101992-3-title-00000000000000ab.dds");
    }
}
