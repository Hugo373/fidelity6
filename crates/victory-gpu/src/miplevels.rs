//! VIcky: mip levels the title does not hold (`VICTORY_MIP_WARN`,
//! `VICTORY_PACKED_LEVELS`, `VICTORY_PARTIAL_MIP_CLAMP`; all off by
//! default).
//!
//! The title places a streamed texture's whole chain of levels and holds
//! only the smallest ones (`crate::tiles`): the memory of the larger ones
//! is either not mapped (it reads zeros: black) or belongs to the next
//! texture, which the title packs where they would be (its bytes: another
//! print, or a mosaic). Without levels on demand (`VICTORY_LEVELS_ON_DEMAND`,
//! off by default) the whole chain is uploaded and a view from level 0
//! samples those levels. Frame dump FD2: a 1024x1024 BC1 shirt whose level 0
//! was 95 % zero blocks and level 1 noise, its levels of 128 texels and less
//! right.
//!
//! Which levels the title holds is said by one rule, the one levels on
//! demand use (`texture::Staging::held_levels`, here [`held_in`]): a level
//! is held if all of its bytes are mapped and end before the next texture
//! placed in its span starts (`descriptor::host::next_start`); the smallest
//! levels, which share the texture's first block, are held together. A
//! texture is judged so ([`Held`]) when a view of it is first made, and
//! again each time its staging buffer is filled (its memory was written,
//! mapped, or found changed: `texture.rs` `detile`). The judgement is kept
//! by the texture's address and size (a table of 64 locked parts).
//!
//! - `VICTORY_MIP_WARN=1` (diagnostic): a view whose range reaches a level
//!   that is not held is counted, and the first such view of each texture
//!   (with some level held) gets a line: address, format, size, levels, the
//!   view's range, the levels held, mapped and its own. A view reaches the
//!   levels from `MostDetailedMip` (or from the floor of
//!   `ResourceMinLODClamp`, a level of the resource, if that is higher)
//!   through the end of its `MipLevels`. A `mip levels:` line every 5 s.
//! - `VICTORY_PACKED_LEVELS=1`: the levels whose bytes lie
//!   past the start of the next texture are zeros in the staging buffer,
//!   and views start at the first level from which every level is the
//!   texture's own. The texture is detiled anew when such a neighbour comes
//!   or goes, and its look after an upload reads its own bytes alone.
//! - `VICTORY_PARTIAL_MIP_CLAMP=1` (port of Marvisak/VIctory #3647,
//!   TG0000): views start at the first level from which every level is
//!   mapped (the others read zeros until their pages arrive).
//!
//! Both clamps go through one helper: [`Held::first_shown`] gives the
//! first level from which every level is held by the switches on, and
//! [`start_view`] moves the view's `MostDetailedMip` there (its
//! `MipLevels` keep its last level). A view that reaches no level before it
//! already, by `MostDetailedMip` or by its `ResourceMinLODClamp`, is left as
//! the title made it: that clamp is the title's own word on which levels
//! are ready, and it is never lowered. `ResourceMinLODClamp` counts from the
//! resource's level 0 (as #3647 notes; a WARP readback in its thread: a view
//! moved to level 2 that kept its clamp of 3 sampled level 3), so where a
//! view is moved it is below the new first level and stays as it was.
//!
//! When the first level shown changes at a filling of the staging buffer
//! (more levels arrived, a level went, a neighbour came), the slots of the
//! texture are made again from it at the next texture pass, as levels on
//! demand has them made (`descriptor::host::levels_changed`,
//! `HostHeap::texture_views_remade`). The filling itself follows whatever
//! made the slot due again (its memory written, mapped or unmapped:
//! `descriptor::host::remapped`), or the next draw that samples it.
//!
//! Textures with levels on demand are left to it: they are judged and
//! warned of, never clamped here (`crate::tiles::show_from` clamps them).
//!
//! shortcut: only the slots in the spans of placed textures (the ones
//! shaders pick by index) are made again on a change; a slot a table reads
//! keeps its view until the title writes it again. Only 2D textures of one
//! slice and 2 to 32 levels are judged (the rule cannot tell the levels of
//! others).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_formats::texture::Layout;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::object::This;

/// A switch's value: off (unset, or anything else), `1`, or `all`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Off,
    On,
    All,
}

fn switch(name: &str) -> Value {
    let value = match std::env::var(name).as_deref().map(str::trim) {
        Ok("1") => Value::On,
        Ok(v) if v.eq_ignore_ascii_case("all") => Value::All,
        _ => Value::Off,
    };
    if value != Value::Off {
        let said = if value == Value::All { "all" } else { "1" };
        tracing::info!("{name}={said}: mip levels the title does not hold (crate::miplevels)");
    }
    value
}

fn warn_value() -> Value {
    static ON: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_MIP_WARN"))
}

fn packed_value() -> Value {
    static ON: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_PACKED_LEVELS"))
}

/// `VICTORY_MIP_WARN=1` (or `all`): views that reach levels the title does
/// not hold are counted and said once a texture.
pub(crate) fn warn() -> bool {
    warn_value() != Value::Off
}

/// `VICTORY_PACKED_LEVELS=1` (or `all`): views start at the first level
/// from which every level is the texture's own, and the next texture's
/// levels are zeros in its staging buffer.
pub(crate) fn packed() -> bool {
    packed_value() != Value::Off
}

/// `VICTORY_PACKED_LEVELS=all` or `VICTORY_MIP_WARN=all`: the next texture
/// is looked for among the placed textures in use too (their host copy
/// asked for in the last [`IN_USE_MS`]: those read only through tables,
/// which the spans of slots shaders pick by index leave out), not only in
/// those spans ([`next_texture`]).
fn wide() -> bool {
    warn_value() == Value::All || packed_value() == Value::All
}

/// How recently a placed texture's host copy must have been asked for to
/// count as the next texture ([`wide`]): the table of placed textures keeps
/// every texture for the run, also those whose memory is another's now.
const IN_USE_MS: u64 = 2000;

/// `VICTORY_PARTIAL_MIP_CLAMP=1`: views start at the first level from which
/// every level is mapped.
pub(crate) fn partial() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_PARTIAL_MIP_CLAMP") != Value::Off)
}

/// Whether any of the three is on (textures are judged).
pub(crate) fn any() -> bool {
    warn() || packed() || partial()
}

/// The levels of a texture of layout `layout` that are held, a bit a level
/// (level 0 the lowest). A level is held if it is `first` or above, its
/// bytes end at `limit` (bytes from the texture's start) or before, and
/// `mapped` (offsets from the start: from, to) says all of them are there.
/// The smallest levels share the texture's first block and are held
/// together. (The console layout: that block first, then the other levels
/// from the smallest up, level 0 last: `victory_formats::texture::Layout`.)
/// A texture this cannot tell the levels of (more than one slice, no
/// levels, more than 32) holds them all: `u32::MAX`.
pub(crate) fn held_in(layout: &Layout, first: u64, limit: u64, mapped: impl Fn(u64, u64) -> bool) -> u32 {
    let mips = &layout.mips;
    if !told(layout) {
        return u32::MAX;
    }
    let tail = (layout.first_tail_mip as usize).min(mips.len());
    let there = |from: u64, to: u64| to > from && to <= limit && mapped(from, to);
    let mut held = 0u32;
    for (level, m) in mips.iter().enumerate().take(tail) {
        let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
        if level as u64 >= first && there(m.offset, end) {
            held |= 1 << level;
        }
    }
    if tail < mips.len() && there(0, layout.alignment.min(layout.slice_size)) {
        for level in tail..mips.len() {
            if level as u64 >= first {
                held |= 1 << level;
            }
        }
    }
    held
}

/// Whether [`held_in`] can tell the levels of a texture of layout `layout`.
fn told(layout: &Layout) -> bool {
    layout.slices == 1 && (1..=32).contains(&layout.mips.len())
}

/// The first level from which on every level of a texture of `levels`
/// levels is held (`held`, a bit a level); `None` if not even the smallest
/// is.
pub(crate) fn first_valid(held: u32, levels: u32) -> Option<u32> {
    let levels = levels.min(32);
    let has = |level: u32| held & (1u32 << level) != 0;
    if levels == 0 || !has(levels - 1) {
        return None;
    }
    let mut first = levels - 1;
    while first > 0 && has(first - 1) {
        first -= 1;
    }
    Some(first)
}

/// A bit for each of the levels `[from, end)`.
fn bits(from: u32, end: u32) -> u32 {
    (from..end.min(32)).fold(0, |m, level| m | 1 << level)
}

/// What a texture holds of its levels, as [`held_in`] judges it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Held {
    /// Whether the rule tells its levels (else it holds them all).
    pub(crate) told: bool,
    /// The levels whose bytes are all mapped (all of them if that was
    /// not asked: neither `VICTORY_MIP_WARN` nor `VICTORY_PARTIAL_MIP_CLAMP`).
    pub(crate) mapped: u32,
    /// The levels whose bytes end before the next texture starts.
    pub(crate) own: u32,
    /// Its levels.
    pub(crate) levels: u32,
    /// Where the next texture placed in its span starts, in bytes from its
    /// start (`u64::MAX`: none does).
    pub(crate) next: u64,
}

impl Held {
    /// A texture of layout `layout`, the next texture `next` bytes into it
    /// (`u64::MAX`: none), whose memory `mapped` says is there (offsets
    /// from its start: from, to).
    pub(crate) fn judge(layout: &Layout, next: u64, mapped: impl Fn(u64, u64) -> bool) -> Held {
        let levels = layout.mips.len() as u32;
        if !told(layout) {
            return Held::untold(levels);
        }
        Held {
            told: true,
            mapped: held_in(layout, 0, u64::MAX, mapped),
            own: held_in(layout, 0, next, |_, _| true),
            levels,
            next,
        }
    }

    /// A texture the rule cannot tell the levels of: it holds them all.
    pub(crate) fn untold(levels: u32) -> Held {
        Held { told: false, mapped: u32::MAX, own: u32::MAX, levels, next: u64::MAX }
    }

    /// A bit for each of its levels.
    fn every(&self) -> u32 {
        bits(0, self.levels)
    }

    /// The levels it holds: mapped, and its own.
    pub(crate) fn held(&self) -> u32 {
        self.mapped & self.own & self.every()
    }

    /// The first level its views may show with the clamps `packed` (levels
    /// that are its own) and `partial` (levels that are mapped) on: the
    /// first from which every such level is held. `None`: as the title's
    /// views say (no clamp on, every level held, the rule cannot tell, or
    /// not even the smallest level held: nothing better to show).
    pub(crate) fn first_shown(&self, packed: bool, partial: bool) -> Option<u32> {
        if !self.told || !(packed || partial) {
            return None;
        }
        let mut held = self.every();
        if packed {
            held &= self.own;
        }
        if partial {
            held &= self.mapped;
        }
        first_valid(held, self.levels).filter(|&first| first > 0)
    }

    /// The levels its staging buffer takes as the title's (the others are
    /// zeros): with `packed`, the levels that are its own, if any is (a
    /// texture the next one starts in the first block of is left as it
    /// was: no level of it could be shown); every level otherwise.
    pub(crate) fn staged(&self, packed: bool) -> u32 {
        let own = self.own & self.every();
        if packed && self.told && own != 0 && own != self.every() { own } else { u32::MAX }
    }
}

/// The levels a shader view of a texture of `levels` levels reaches: from
/// its first level `most` (or the floor of `min_lod`, its
/// `ResourceMinLODClamp`, if that is higher) through the end of its
/// `count` levels (`u32::MAX`: all the rest), a bit a level.
pub(crate) fn reached(most: u32, count: u32, min_lod: f32, levels: u32) -> u32 {
    let end = if count == u32::MAX { levels } else { most.saturating_add(count).min(levels) };
    bits(most.max(clamp_level(min_lod)), end)
}

/// The level `ResourceMinLODClamp` keeps a view's samples at or above (the
/// floor of it: a fraction blends that level in).
fn clamp_level(min_lod: f32) -> u32 {
    if min_lod > 0.0 { min_lod as u32 } else { 0 }
}

/// A shader view's first level `most`, its level count `count`
/// (`u32::MAX`: all the rest) and its `ResourceMinLODClamp` `min_lod`,
/// moved so that it reaches no level before `first` of a texture of
/// `levels` levels: the new first level and count. `None` if it reaches
/// none already (it starts there or past it, or its clamp keeps it there)
/// or `first` is no level of the texture. The count keeps the view's last
/// level, and is at least one: a view whose range ends before `first` gets
/// that one level, which the title's view left out (a view cannot be
/// empty). `ResourceMinLODClamp` is a level of the resource, below `first`
/// where the view moves: it stays as it was, and clamps nothing more.
pub(crate) fn start_view(most: u32, count: u32, min_lod: f32, first: u32, levels: u32) -> Option<(u32, u32)> {
    if first == 0 || first >= levels || most.max(clamp_level(min_lod)) >= first {
        return None;
    }
    let count = if count == u32::MAX {
        count
    } else {
        count.saturating_sub(first - most).clamp(1, levels - first)
    };
    Some((first, count))
}

/// [`start_view`] on a 2D or 2D array shader view of a texture of
/// `levels` levels: whether it moved. A view of another dimension stays.
pub(crate) fn clamp_view(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, first: u32, levels: u32) -> bool {
    let fields = match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the member `ViewDimension` names.
            let view = unsafe { &mut desc.Anonymous.Texture2D };
            (&mut view.MostDetailedMip, &mut view.MipLevels, view.ResourceMinLODClamp)
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the member `ViewDimension` names.
            let view = unsafe { &mut desc.Anonymous.Texture2DArray };
            (&mut view.MostDetailedMip, &mut view.MipLevels, view.ResourceMinLODClamp)
        }
        _ => return false,
    };
    let (most, count, min_lod) = fields;
    match start_view(*most, *count, min_lod, first, levels) {
        Some((to, levels)) => {
            (*most, *count) = (to, levels);
            true
        }
        None => false,
    }
}

/// A shader view's first level, level count and `ResourceMinLODClamp`
/// (`None` description: the texture's own view, all of it); `None` for a
/// view of another dimension than 2D or 2D array.
fn range(desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Option<(u32, u32, f32)> {
    let Some(desc) = desc else {
        return Some((0, u32::MAX, 0.0));
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the member `ViewDimension` names.
            let v = unsafe { desc.Anonymous.Texture2D };
            Some((v.MostDetailedMip, v.MipLevels, v.ResourceMinLODClamp))
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the member `ViewDimension` names.
            let v = unsafe { desc.Anonymous.Texture2DArray };
            Some((v.MostDetailedMip, v.MipLevels, v.ResourceMinLODClamp))
        }
        _ => None,
    }
}

/// The texture's own view (the title gave none): all of it, 2D.
fn whole(format: DXGI_FORMAT) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: 5768,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: u32::MAX, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
        },
    }
}

/// What a view of a texture judged so comes to ([`verdict`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Verdict {
    /// The levels the title's view reaches.
    shown: u32,
    /// Of them, the levels not mapped, and those of the next texture.
    unmapped: u32,
    foreign: u32,
    /// The level the host view starts at instead, if the clamps move it.
    first: Option<u32>,
}

/// A view of range `(most, count, min_lod)` ([`range`]) of a texture judged
/// `held`, with the clamps `packed` and `partial`.
fn verdict(held: &Held, (most, count, min_lod): (u32, u32, f32), packed: bool, partial: bool) -> Verdict {
    let shown = reached(most, count, min_lod, held.levels);
    if !held.told {
        return Verdict { shown, ..Verdict::default() };
    }
    let first = held
        .first_shown(packed, partial)
        .filter(|&first| start_view(most, count, min_lod, first, held.levels).is_some());
    Verdict { shown, unmapped: shown & !held.mapped, foreign: shown & !held.own, first }
}

/// A texture's size and levels, which a judgement kept by its address
/// must match.
fn shape(width: u64, height: u32, levels: u32) -> u64 {
    (width & 0xff_ffff) | (u64::from(height) & 0xff_ffff) << 24 | u64::from(levels & 0xff) << 48
}

/// What is kept of a texture, by its address.
struct Entry {
    shape: u64,
    held: Held,
    /// The levels its views reached so far, a bit a level.
    shown: u32,
    /// Its line was written (`VICTORY_MIP_WARN`).
    said: bool,
    /// The host slots its views were made in by the heap's own making
    /// ([`Making::slot`]: tables read in place, slots draws make, the sync,
    /// the passes): host heap and host slot, the latest [`MOST_SLOTS`].
    /// Made again when the first level shown changes ([`slots_due`]).
    slots: Vec<(usize, u32)>,
}

impl Entry {
    fn new(shape: u64, held: Held) -> Entry {
        Entry { shape, held, shown: 0, said: false, slots: Vec::new() }
    }

    /// Host slot `slot` (heap, slot) holds a view of it now.
    fn remember(&mut self, slot: (usize, u32)) {
        if self.slots.contains(&slot) {
            return;
        }
        if self.slots.len() >= MOST_SLOTS {
            self.slots.remove(0);
        }
        self.slots.push(slot);
        count(N::Remembered);
    }
}

/// Host slots kept of one texture at most ([`Entry::slots`]).
const MOST_SLOTS: usize = 32;

/// What makes the view [`view`] judges: the heap's own making of host slot
/// `host` of the host heap at `heap` (kind [`SLOT`]: a table read in place,
/// a slot a draw makes, the sync, the passes), a table a draw makes afresh
/// in dynamic slots ([`FRESH`]: made again for every list), or anything
/// else (0). Set by [`Making`] for the making on this thread.
#[derive(Clone, Copy)]
struct Maker {
    kind: u8,
    heap: usize,
    host: u32,
}

const SLOT: u8 = 1;
const FRESH: u8 = 2;

thread_local! {
    static MAKING: std::cell::Cell<Maker> = const { std::cell::Cell::new(Maker { kind: 0, heap: 0, host: 0 }) };
}

/// VIcky (`crate::miplevels`): while alive, the views this thread makes are
/// for the slot it names ([`Maker`]). Nothing unless a switch is on.
pub(crate) struct Making(Option<Maker>);

impl Making {
    /// Host slot `host` of the host heap at `heap`, made by the heap's own
    /// making (`descriptor::host` `make_slot`, and the remaking of
    /// [`slots_due`]).
    pub(crate) fn slot(heap: usize, host: u32) -> Making {
        Making::enter(Maker { kind: SLOT, heap, host })
    }

    /// A slot of a table a draw makes afresh (`descriptor::host` `make_at`).
    pub(crate) fn fresh() -> Making {
        Making::enter(Maker { kind: FRESH, heap: 0, host: 0 })
    }

    fn enter(maker: Maker) -> Making {
        if !any() {
            return Making(None);
        }
        Making(Some(MAKING.replace(maker)))
    }
}

impl Drop for Making {
    fn drop(&mut self) {
        if let Some(before) = self.0 {
            MAKING.set(before);
        }
    }
}

/// Host slots to make again, with the texture they showed: host heap, host
/// slot, the texture's address ([`slots_due`]).
static DUE: Mutex<Vec<(usize, u32, u64)>> = Mutex::new(Vec::new());

/// Slots [`DUE`] holds at most; past that the oldest are dropped.
const MOST_DUE: usize = 1 << 16;

/// The slots `slots` of the texture at `start` are made again at the next
/// texture pass of their heap.
fn remake_later(start: u64, slots: Vec<(usize, u32)>) {
    if slots.is_empty() {
        return;
    }
    let mut due = DUE.lock().unwrap_or_else(|e| e.into_inner());
    if due.len() + slots.len() > MOST_DUE {
        let drop = (due.len() + slots.len() - MOST_DUE).min(due.len());
        due.drain(..drop);
        COUNTS[N::DueDropped as usize].fetch_add(drop as u64, Relaxed);
    }
    due.extend(slots.into_iter().map(|(heap, host)| (heap, host, start)));
}

/// VIcky: the host slots of the host heap at `heap` to make again (the first
/// level their texture may show changed), each with the address of the
/// texture it showed: taken. The caller makes each again if it still shows
/// that texture ([`shows`]), and says how many with [`remade`].
pub(crate) fn slots_due(heap: usize) -> Vec<(u32, u64)> {
    let mut due = DUE.lock().unwrap_or_else(|e| e.into_inner());
    if due.is_empty() {
        return Vec::new();
    }
    let mut mine = Vec::new();
    due.retain(|&(h, host, start)| {
        if h == heap {
            mine.push((host, start));
        }
        h != heap
    });
    mine.sort_unstable();
    mine.dedup();
    mine
}

/// VIcky: whether `view` is a shader view of the texture whose memory
/// starts at `start` (a view of placed memory, or of a texture object).
pub(crate) fn shows(view: &crate::descriptor::View, start: u64) -> bool {
    use crate::descriptor::View;
    match view {
        View::Placed(false, resource, desc) => resource[0] != 1 && (u64::from(desc[10]) | u64::from(desc[11]) << 32) == start,
        View::Shader(resource, _) => {
            crate::resource::texture_memory(*resource as This).is_some_and(|(memory, _)| memory as u64 == start)
        }
        _ => false,
    }
}

/// VIcky: of the slots [`slots_due`] gave, `made` were made again and
/// `other` showed something else by then.
pub(crate) fn remade(made: u64, other: u64) {
    COUNTS[N::Remade as usize].fetch_add(made, Relaxed);
    COUNTS[N::RemadeOther as usize].fetch_add(other, Relaxed);
}

const PARTS: usize = 64;
/// Entries a part keeps at most; past that it starts again empty.
const MOST_KEPT: usize = 1 << 14;
static KEPT: [Mutex<Option<HashMap<u64, Entry>>>; PARTS] = [const { Mutex::new(None) }; PARTS];

fn part(start: u64) -> std::sync::MutexGuard<'static, Option<HashMap<u64, Entry>>> {
    let at = ((start >> 12) ^ (start >> 22)) as usize % PARTS;
    KEPT[at].lock().unwrap_or_else(|e| e.into_inner())
}

/// The part's table, room made for `start`.
fn table(part: &mut Option<HashMap<u64, Entry>>, start: u64) -> &mut HashMap<u64, Entry> {
    let map = part.get_or_insert_with(HashMap::new);
    if map.len() >= MOST_KEPT && !map.contains_key(&start) {
        map.clear();
    }
    map
}

/// Whether a line is due for a texture judged `held` whose views reached
/// `shown`: some of those levels are not held, and some level is (a texture
/// with none is not streamed in yet: counted only).
fn says(held: &Held, shown: u32) -> bool {
    held.told && held.held() != 0 && shown & !held.held() != 0
}

/// A view of the texture at `start` (shape `shape`) that reaches `shown`,
/// made in host slot `slot` by the heap's own making if `Some` (remembered):
/// what is kept of the texture, judged now by `judge` if nothing is (or
/// something of another shape), with `shown` added. With it, whether its
/// line is to be written now (`warn`: the first time a view reaches a
/// level that is not held).
fn with_view(
    start: u64,
    shape: u64,
    shown: u32,
    warn: bool,
    slot: Option<(usize, u32)>,
    judge: impl FnOnce() -> Held,
) -> (Held, bool) {
    let found = part(start).as_ref().and_then(|m| m.get(&start)).filter(|e| e.shape == shape).map(|e| e.held);
    // Judged without the lock: it asks the spans and the kernel.
    let held = found.unwrap_or_else(|| {
        count(N::Textures);
        judge()
    });
    let mut part = part(start);
    let map = table(&mut part, start);
    let entry = map.entry(start).or_insert_with(|| Entry::new(shape, held));
    if entry.shape != shape {
        *entry = Entry::new(shape, held);
    }
    entry.shown |= shown;
    if let Some(slot) = slot {
        entry.remember(slot);
    }
    let say = warn && !entry.said && says(&entry.held, entry.shown);
    entry.said |= say;
    (entry.held, say)
}

/// The texture at `start` (shape `shape`) judged anew at a filling of its
/// staging buffer, `held`: kept. If the first level its views may show with
/// the clamps `packed` and `partial` changed, `reshow` is called with
/// `start` and the host slots its views were made in (they are made again).
/// With it, whether its line is to be written now (`warn`), and the levels
/// its views reached so far.
fn rejudged(
    start: u64,
    shape: u64,
    held: Held,
    (packed, partial, warn): (bool, bool, bool),
    reshow: impl FnOnce(u64, Vec<(usize, u32)>),
) -> (bool, u32) {
    let (changed, say, shown) = {
        let mut part = part(start);
        let map = table(&mut part, start);
        match map.get_mut(&start) {
            Some(entry) if entry.shape == shape => {
                let before = std::mem::replace(&mut entry.held, held);
                let say = warn && !entry.said && says(&held, entry.shown);
                entry.said |= say;
                let changed = before.first_shown(packed, partial) != held.first_shown(packed, partial);
                (changed.then(|| entry.slots.clone()), say, entry.shown)
            }
            _ => {
                map.insert(start, Entry::new(shape, held));
                (None, false, 0)
            }
        }
    };
    if let Some(slots) = changed {
        count(N::Reshown);
        reshow(start, slots);
    }
    (say, shown)
}

/// Where the next texture placed in the span `[start, end)` starts, in bytes
/// from `start` (`u64::MAX`: none): from the spans of slots shaders pick by
/// index (`descriptor::host::next_start`), and with [`wide`] from the
/// placed textures in use (`resource::placed_next`), whichever is first.
/// With `counted`, counted by where it was found.
fn next_texture(start: u64, end: u64, counted: bool) -> u64 {
    let spans = crate::descriptor::host::next_start(start, end);
    let placed = if wide() { crate::resource::placed_next(start, end, 4096, IN_USE_MS) } else { None };
    if counted {
        match (spans, placed) {
            (Some(s), Some(p)) if p < s => count(N::NextPlaced),
            (None, Some(_)) => count(N::NextPlaced),
            (Some(_), _) => count(N::NextSpans),
            (None, None) => {}
        }
    }
    spans.into_iter().chain(placed).min().map_or(u64::MAX, |at| at - start)
}

/// The texture of layout `layout` at `memory`, judged now.
fn judge_now(memory: *const u8, layout: &Layout) -> Held {
    let start = memory as u64;
    let next = next_texture(start, start.saturating_add(layout.size), true);
    // The mapping is asked only for the switches that use it.
    let ask = warn() || partial();
    Held::judge(layout, next, |from, to| {
        !ask || crate::texture::committed(memory.wrapping_add(from as usize), (to - from) as usize)
    })
}

/// VIcky: a shader view of title texture `resource` (host copy `texture`)
/// is made from `desc` (`None`: the texture's own view). Judged against
/// what the title holds, counted and said (`VICTORY_MIP_WARN`), and moved
/// off the levels it does not hold (`VICTORY_PACKED_LEVELS`,
/// `VICTORY_PARTIAL_MIP_CLAMP`), unless the texture has levels on demand.
/// Nothing unless one of the three is on.
pub(crate) fn view(resource: This, texture: &ID3D12Resource, desc: &mut Option<D3D12_SHADER_RESOURCE_VIEW_DESC>) {
    if !any() || resource.is_null() {
        return;
    }
    // Only textures whose contents are title memory.
    if !crate::texture::title_written(texture) || crate::texture::host_wrote(resource as usize) {
        return;
    }
    let Some((memory, title)) = crate::resource::texture_memory(resource) else {
        return;
    };
    // SAFETY: a live resource.
    let own = unsafe { texture.GetDesc() };
    let levels = u32::from(own.MipLevels);
    if memory.is_null()
        || !(2..=32).contains(&levels)
        || own.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || own.DepthOrArraySize != 1
    {
        return;
    }
    let Some(viewed) = range(desc.as_ref()) else {
        return;
    };
    let start = memory as u64;
    let shown = reached(viewed.0, viewed.1, viewed.2, levels);
    let on_demand = crate::resource::host_tiled(resource).is_some();
    // What makes the view: a slot of the heap's own making is remembered,
    // to be made again when the first level shown changes (with a clamp
    // on; a texture with levels on demand has its own).
    let maker = MAKING.get();
    let slot = (maker.kind == SLOT && (packed() || partial()) && !on_demand).then_some((maker.heap, maker.host));
    let (held, say) = with_view(start, shape(own.Width, own.Height, levels), shown, warn(), slot, || {
        // As the staging buffer reads it: plane 0, no XOR mode.
        let layout = crate::resource::texture_layout(&title).and_then(|t| t.planes.into_iter().next()).map(|p| p.layout);
        match layout {
            Some(layout) if !layout.desc.swizzle.xor() && layout.mips.len() as u32 == levels => judge_now(memory, &layout),
            _ => Held::untold(levels),
        }
    });
    if !held.told {
        return;
    }
    let v = verdict(&held, viewed, packed(), partial());
    count(N::Views);
    match maker.kind {
        SLOT => count(N::SlotViews),
        FRESH => count(N::FreshViews),
        _ => {}
    }
    if v.shown & !held.held() != 0 {
        count(N::Unheld);
        if v.unmapped != 0 {
            count(N::Unmapped);
        }
        if v.foreign != 0 {
            count(N::Foreign);
        }
        if held.held() == 0 {
            count(N::NoneHeld);
        }
    }
    let mut moved = None;
    if on_demand {
        count(N::OnDemand);
    } else if let Some(first) = v.first
        && clamp_view(desc.get_or_insert_with(|| whole(own.Format)), first, levels)
    {
        count(N::Moved);
        match maker.kind {
            SLOT => count(N::SlotMoved),
            FRESH => count(N::FreshMoved),
            _ => {}
        }
        moved = Some(first);
    }
    if say {
        let shown_from = match (moved, on_demand) {
            (_, true) => "left to levels on demand".to_string(),
            (Some(first), _) => format!("level {first} (the clamps)"),
            (None, _) if packed() || partial() => "as the title's view (no clamp moves it)".to_string(),
            (None, _) => "as the title's view (no clamp on)".to_string(),
        };
        line(start, own.Format.0, (own.Width, own.Height), &held, shown, Some(viewed), &shown_from);
    }
}

/// VIcky: the staging buffer of the texture of layout `layout` at `memory`
/// (host format `format`, size `extent`, `levels` levels) is filled anew:
/// it is judged again (its slots are made again if the first level its
/// views may show changed). Returns the levels the staging buffer takes as
/// the title's, the others zeros: with `VICTORY_PACKED_LEVELS=1` not the
/// levels where the next texture starts; every level otherwise.
pub(crate) fn detiled(memory: *const u8, layout: &Layout, format: u32, extent: (u32, u32), levels: u32) -> u32 {
    if !any() || memory.is_null() || !told(layout) {
        return u32::MAX;
    }
    let start = memory as u64;
    let held = judge_now(memory, layout);
    count(N::Detiled);
    let switches = (packed(), partial(), warn());
    let (say, shown) = rejudged(start, shape(u64::from(extent.0), extent.1, levels), held, switches, |start, slots| {
        // The slots in the spans of placed textures, and the others its
        // views were made in (tables read in place, slots draws make).
        crate::descriptor::host::levels_changed(start);
        remake_later(start, slots);
    });
    if say {
        let shown_from = match held.first_shown(switches.0, switches.1) {
            Some(first) => format!("level {first} (the clamps; its slots are made again)"),
            None => "as the title's views".to_string(),
        };
        line(start, format as i32, (u64::from(extent.0), extent.1), &held, shown, None, &shown_from);
    }
    let staged = held.staged(switches.0);
    if staged & held.every() != held.every() {
        count(N::Zeroed);
    }
    staged
}

/// VIcky (`VICTORY_PACKED_LEVELS=1`): whether the next texture placed in
/// the span of the texture at `memory` (`size` bytes, host size `extent`,
/// `levels` levels) starts elsewhere than when it was last judged (a
/// neighbour came or went, no byte of its memory changed): the caller has
/// it detiled anew.
pub(crate) fn neighbour_moved(memory: *const u8, size: u64, extent: (u32, u32), levels: u32) -> bool {
    if !packed() || memory.is_null() {
        return false;
    }
    let start = memory as u64;
    let shape = shape(u64::from(extent.0), extent.1, levels);
    let Some(before) = part(start).as_ref().and_then(|m| m.get(&start)).filter(|e| e.shape == shape).map(|e| e.held.next) else {
        return false;
    };
    let next = next_texture(start, start.saturating_add(size), false);
    let moved = next != before;
    if moved {
        count(N::Neighbour);
    }
    moved
}

/// VIcky (`VICTORY_PACKED_LEVELS=1`): of the texture at `at` (`len` bytes),
/// the bytes that are its own: up to where the next texture starts inside
/// it. `len` without the switch.
pub(crate) fn own_len(at: u64, len: u64) -> u64 {
    if !packed() {
        return len;
    }
    next_texture(at, at.saturating_add(len), false).min(len)
}

/// VIcky (`VICTORY_DUMP_RECORD`, `crate::draw::frame_dump::records`): the
/// bytes of each level of a texture of layout `layout`, as offsets from its
/// start (from, to), by the rule [`held_in`] judges by: level 0 from its
/// first block to the slice's end, a larger level up to the next smaller
/// one, the smallest levels (the tail) together in the first block. `None`
/// for a texture the rule cannot tell the levels of.
pub(crate) fn level_spans(layout: &Layout) -> Option<Vec<(u64, u64)>> {
    if !told(layout) {
        return None;
    }
    let mips = &layout.mips;
    let tail = (layout.first_tail_mip as usize).min(mips.len());
    let block = layout.alignment.min(layout.slice_size);
    Some(
        (0..mips.len())
            .map(|level| match level {
                l if l >= tail => (0, block),
                0 => (mips[0].offset, layout.slice_size),
                l => (mips[l].offset, mips[l - 1].offset),
            })
            .collect(),
    )
}

/// What [`judged_now`] says of a texture.
pub(crate) struct Judged {
    /// What it holds, the mapping asked whatever the switches say.
    pub(crate) held: Held,
    /// The first level its views may show with the clamps that are on
    /// ([`Held::first_shown`]).
    pub(crate) first: Option<u32>,
    /// The levels its views reached so far, as kept while a switch is on
    /// (0 otherwise, or when nothing is kept of it).
    pub(crate) reached: u32,
    /// Its layout (plane 0) and memory.
    pub(crate) layout: Layout,
    pub(crate) memory: u64,
}

/// VIcky (`VICTORY_DUMP_RECORD`, `crate::draw::frame_dump::records`): title
/// texture `resource` judged now by the rule levels on demand and the clamps
/// use, whatever the switches say (its levels held, mapped and its own,
/// [`Held::judge`]). A texture the rule cannot tell the levels of (or in an
/// XOR mode) holds them all ([`Held::untold`]). `None` without memory or a
/// layout.
pub(crate) fn judged_now(resource: This) -> Option<Judged> {
    let (memory, title) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&title)?.planes.into_iter().next()?.layout;
    if memory.is_null() {
        return None;
    }
    let start = memory as u64;
    let levels = layout.mips.len() as u32;
    let held = if told(&layout) && !layout.desc.swizzle.xor() {
        let next = next_texture(start, start.saturating_add(layout.size), false);
        Held::judge(&layout, next, |from, to| {
            crate::texture::committed(memory.wrapping_add(from as usize), (to - from) as usize)
        })
    } else {
        Held::untold(levels)
    };
    let reached = part(start).as_ref().and_then(|m| m.get(&start)).map_or(0, |e| e.shown);
    Some(Judged { held, first: held.first_shown(packed(), partial()), reached, layout, memory: start })
}

/// Levels as a list of runs: "0-8", "1, 3-8", "none".
pub(crate) fn levels_text(held: u32, levels: u32) -> String {
    let levels = levels.min(32);
    let has = |level: u32| held & (1u32 << level) != 0;
    let mut out = String::new();
    let mut level = 0;
    while level < levels {
        if !has(level) {
            level += 1;
            continue;
        }
        let from = level;
        while level + 1 < levels && has(level + 1) {
            level += 1;
        }
        if !out.is_empty() {
            out.push_str(", ");
        }
        let _ = if from == level { write!(out, "{from}") } else { write!(out, "{from}-{level}") };
        level += 1;
    }
    if out.is_empty() { "none".to_string() } else { out }
}

/// Lines written at most.
const MOST_LINES: u64 = 512;

/// The line of a texture at `start` whose views reach levels it does not
/// hold (`VICTORY_MIP_WARN`).
fn line(start: u64, format: i32, size: (u64, u32), held: &Held, shown: u32, range: Option<(u32, u32, f32)>, shown_from: &str) {
    if COUNTS[N::Lines as usize].fetch_add(1, Relaxed) >= MOST_LINES {
        return;
    }
    let reach = levels_text(shown, held.levels);
    let view = match range {
        Some((most, count, min_lod)) => {
            let count = if count == u32::MAX { "all".to_string() } else { count.to_string() };
            format!("MostDetailedMip {most}, MipLevels {count}, ResourceMinLODClamp {min_lod}: levels {reach}")
        }
        None => format!("levels {reach} (its views so far)"),
    };
    let next = if held.next == u64::MAX { "none".to_string() } else { format!("+{:#x}", held.next) };
    tracing::warn!(
        address = format_args!("{start:#x}"),
        format,
        size = format_args!("{}x{}", size.0, size.1),
        mips = held.levels,
        view = %view,
        held = %levels_text(held.held(), held.levels),
        mapped = %levels_text(held.mapped, held.levels),
        own = %levels_text(held.own, held.levels),
        next_texture = %next,
        shown_from,
        "a view reaches mip levels the title does not hold (VICTORY_MIP_WARN=1)"
    );
}

/// The counts of the `mip levels:` line, since the start.
#[derive(Clone, Copy)]
enum N {
    /// Textures judged at a view's making.
    Textures,
    /// Views judged; of them, those that reach a level not held, a level
    /// not mapped, a level of the next texture, of a texture with no level
    /// held.
    Views,
    Unheld,
    Unmapped,
    Foreign,
    NoneHeld,
    /// Views moved by the clamps; views of textures with levels on demand.
    Moved,
    OnDemand,
    /// Judgements at fillings of a staging buffer; changes of the first
    /// level shown (slots made again); fillings with levels as zeros.
    Detiled,
    Reshown,
    Zeroed,
    /// Uploads detiled anew for a neighbour that came or went.
    Neighbour,
    /// Lines asked for (written up to [`MOST_LINES`]).
    Lines,
    /// Of the views judged, those made in a slot by the heap's own making
    /// (tables read in place, slots draws make, the sync, the passes) and
    /// in a table a draw makes afresh; of the views moved, the same.
    SlotViews,
    FreshViews,
    SlotMoved,
    FreshMoved,
    /// Host slots remembered for a texture; made again on a change of its
    /// first level shown, and found showing something else by then; left
    /// out for room.
    Remembered,
    Remade,
    RemadeOther,
    DueDropped,
    /// Judgements whose next texture was found in the spans, and only
    /// among the placed textures in use (`=all`).
    NextSpans,
    NextPlaced,
}

static COUNTS: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];

fn count(n: N) {
    COUNTS[n as usize].fetch_add(1, Relaxed);
}

/// The 5 s line (with the others of `crate::host`).
pub(crate) fn status() {
    if !any() {
        return;
    }
    let n = |n: N| COUNTS[n as usize].load(Relaxed);
    if n(N::Views) + n(N::Detiled) == 0 {
        return;
    }
    let on = |on: bool| if on { "on" } else { "off" };
    tracing::info!(
        "mip levels: since the start {} textures judged at a view, {} views judged, {} of them reach levels the title does \
         not hold ({} levels not mapped, {} the next texture's, {} of textures with no level held), {} moved to the first \
         held level (VICTORY_PACKED_LEVELS {}, VICTORY_PARTIAL_MIP_CLAMP {}), {} left to levels on demand; {} judgements \
         at a staging buffer's filling, {} changes of the first level shown (slots made again), {} fillings with the next \
         texture's levels as zeros, {} detiled anew for a neighbour that came or went; {} textures said (VICTORY_MIP_WARN {})",
        n(N::Textures),
        n(N::Views),
        n(N::Unheld),
        n(N::Unmapped),
        n(N::Foreign),
        n(N::NoneHeld),
        n(N::Moved),
        on(packed()),
        on(partial()),
        n(N::OnDemand),
        n(N::Detiled),
        n(N::Reshown),
        n(N::Zeroed),
        n(N::Neighbour),
        n(N::Lines).min(MOST_LINES),
        on(warn()),
    );
    tracing::info!(
        "mip levels: by path, views judged in slots of the heap's own making (tables read in place, slots draws make, the \
         sync, the passes) {} ({} moved), in tables draws make afresh {} ({} moved); {} host slots remembered, {} made again \
         on a change of their texture's first level shown, {} showing something else by then, {} left out for room; next \
         texture found in the spans {} times, only among the placed textures in use {} times (wide: {})",
        n(N::SlotViews),
        n(N::SlotMoved),
        n(N::FreshViews),
        n(N::FreshMoved),
        n(N::Remembered),
        n(N::Remade),
        n(N::RemadeOther),
        n(N::DueDropped),
        n(N::NextSpans),
        n(N::NextPlaced),
        on(wide()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Dimension, Swizzle};

    /// A BC1 1024x1024 texture of 9 levels (1024 to 4 texels), as FD2's
    /// shirt.
    fn shirt() -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 1024,
            height: 1024,
            depth: 1,
            mips: 9,
            element_bytes: 8,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .expect("layout")
    }

    const ALL: fn(u64, u64) -> bool = |_, _| true;

    #[test]
    fn the_first_valid_level_is_where_every_coarser_one_is_held() {
        assert_eq!(first_valid(0x1ff, 9), Some(0), "all");
        assert_eq!(first_valid(0x1fc, 9), Some(2), "all but 0 and 1");
        assert_eq!(first_valid(0x1fb, 9), Some(3), "a hole at level 2");
        assert_eq!(first_valid(0x0ff, 9), None, "not the smallest: nothing better to show");
        assert_eq!(first_valid(0, 9), None);
        assert_eq!(first_valid(u32::MAX, 32), Some(0));
        assert_eq!(first_valid(1, 0), None);
    }

    #[test]
    fn a_packed_neighbour_and_unmapped_levels_set_the_first_level_shown() {
        let l = shirt();
        let tail = l.first_tail_mip;
        assert!((3..9).contains(&tail), "tail {tail}");
        // Every level mapped, no neighbour: shown from level 0, no clamp.
        let whole = Held::judge(&l, u64::MAX, ALL);
        assert_eq!(whole.held(), 0x1ff);
        assert_eq!(first_valid(whole.held(), 9), Some(0));
        assert_eq!(whole.first_shown(true, true), None, "level 0 is no clamp");
        assert_eq!(whole.staged(true), u32::MAX);

        // The next texture starts where level 1 does: levels 0 and 1 are its.
        let next = l.mips[1].offset;
        let packed = Held::judge(&l, next, ALL);
        assert_eq!(packed.own, 0x1fc);
        assert_eq!(packed.first_shown(true, false), Some(2));
        assert_eq!(packed.first_shown(false, true), None, "all mapped");
        assert_eq!(packed.first_shown(false, false), None, "no clamp on");
        assert_eq!(packed.staged(true), 0x1fc, "the neighbour's levels are zeros");
        assert_eq!(packed.staged(false), u32::MAX);

        // Level 0 not mapped (a streamed texture's last page).
        let streaming = Held::judge(&l, u64::MAX, |_, to| to <= l.mips[0].offset);
        assert_eq!(streaming.mapped, 0x1fe);
        assert_eq!(streaming.first_shown(false, true), Some(1));
        assert_eq!(streaming.first_shown(true, false), None, "its own: all");
        // Both: the later of the two.
        let both = Held::judge(&l, next, |_, to| to <= l.mips[0].offset);
        assert_eq!(both.held(), 0x1fc);
        assert_eq!(both.first_shown(true, true), Some(2));

        // A hole at level 2: from level 3 on.
        let hole = Held::judge(&l, u64::MAX, |from, _| from != l.mips[2].offset);
        assert_eq!(hole.first_shown(false, true), Some(3));

        // The tail alone (the first block).
        let tail_only = Held::judge(&l, u64::MAX, |_, to| to <= l.alignment);
        assert_eq!(tail_only.first_shown(false, true), Some(tail));

        // Nothing mapped: as the title's views.
        let none = Held::judge(&l, u64::MAX, |_, _| false);
        assert_eq!(none.held(), 0);
        assert_eq!(none.first_shown(true, true), None);

        // A neighbour inside the first block: no level is its own; left as it was.
        let inside = Held::judge(&l, l.alignment / 2, ALL);
        assert_eq!(inside.own, 0);
        assert_eq!(inside.first_shown(true, false), None);
        assert_eq!(inside.staged(true), u32::MAX);

        // Arrays are not told.
        let array = Layout::new(&Desc { depth: 4, ..l.desc }).expect("layout");
        let untold = Held::judge(&array, 0x1000, |_, _| false);
        assert!(!untold.told);
        assert_eq!(untold.first_shown(true, true), None);
    }

    #[test]
    fn held_in_keeps_the_levels_on_demand_rule() {
        let l = shirt();
        // The lowest level a view shows (levels on demand's first word).
        assert_eq!(held_in(&l, 3, u64::MAX, ALL), 0x1f8);
        assert_eq!(held_in(&l, 0, l.mips[1].offset, ALL), 0x1fc);
        assert_eq!(held_in(&l, 0, u64::MAX, |_, _| false), 0);
    }

    #[test]
    fn a_view_reaches_from_its_first_level_or_its_clamp() {
        assert_eq!(reached(0, u32::MAX, 0.0, 9), 0x1ff);
        assert_eq!(reached(0, u32::MAX, 3.0, 9), 0x1f8, "the clamp is a level of the resource");
        assert_eq!(reached(0, u32::MAX, 2.5, 9), 0x1fc, "a fraction blends the level below in");
        assert_eq!(reached(2, 3, 0.0, 9), 0x1c);
        assert_eq!(reached(0, 20, 0.0, 9), 0x1ff);
        assert_eq!(reached(0, 2, 5.0, 9), 0, "a clamp past its last level: none");
    }

    #[test]
    fn a_view_moves_to_the_first_held_level_and_keeps_its_last() {
        assert_eq!(start_view(0, 9, 0.0, 3, 9), Some((3, 6)));
        assert_eq!(start_view(0, u32::MAX, 0.0, 3, 9), Some((3, u32::MAX)));
        assert_eq!(start_view(1, 4, 0.0, 3, 9), Some((3, 2)));
        assert_eq!(start_view(0, 1, 0.0, 3, 9), Some((3, 1)), "at least one level");
        assert_eq!(start_view(0, 12, 0.0, 3, 9), Some((3, 6)), "no more than the texture has");
        assert_eq!(start_view(5, 2, 0.0, 3, 9), None, "past it already");
        assert_eq!(start_view(0, 9, 3.0, 3, 9), None, "its clamp keeps it there: the title's word");
        assert_eq!(start_view(0, 9, 2.5, 3, 9), Some((3, 6)), "a clamp of 2.5 reaches level 2");
        assert_eq!(start_view(0, 9, 0.0, 0, 9), None);
        assert_eq!(start_view(0, 4, 0.0, 9, 9), None, "no such level");
    }

    #[test]
    fn the_view_clamp_moves_2d_and_2d_array_views_and_keeps_their_clamp() {
        let mut flat = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: u32::MAX, PlaneSlice: 0, ResourceMinLODClamp: 1.5 },
            },
            ..whole(DXGI_FORMAT(72))
        };
        assert!(clamp_view(&mut flat, 3, 9));
        // SAFETY: as above.
        let v = unsafe { flat.Anonymous.Texture2D };
        assert_eq!((v.MostDetailedMip, v.MipLevels, v.ResourceMinLODClamp), (3, u32::MAX, 1.5));
        assert!(!clamp_view(&mut flat, 3, 9), "once");

        let mut array = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT(72),
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 9,
                    FirstArraySlice: 0,
                    ArraySize: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        assert!(clamp_view(&mut array, 2, 9));
        // SAFETY: a 2D array view.
        let v = unsafe { array.Anonymous.Texture2DArray };
        assert_eq!((v.MostDetailedMip, v.MipLevels), (2, 7));

        let mut cube = whole(DXGI_FORMAT(72));
        cube.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        assert!(!clamp_view(&mut cube, 3, 9), "other dimensions stay");
        assert_eq!(range(Some(&cube)), None);
        assert_eq!(range(None), Some((0, u32::MAX, 0.0)));
    }

    #[test]
    fn a_verdict_says_what_a_view_reaches_and_where_it_starts() {
        let l = shirt();
        let both = Held::judge(&l, l.mips[1].offset, |_, to| to <= l.mips[0].offset);
        let v = verdict(&both, (0, u32::MAX, 0.0), true, true);
        assert_eq!((v.shown, v.unmapped, v.foreign, v.first), (0x1ff, 0x1, 0x3, Some(2)));
        assert_eq!(verdict(&both, (0, u32::MAX, 0.0), false, false).first, None, "warn alone moves nothing");
        assert_eq!(verdict(&both, (0, u32::MAX, 2.0), true, true).first, None, "the title's clamp does it");
        assert_eq!(verdict(&both, (0, u32::MAX, 2.0), true, true).unmapped, 0);
        assert!(says(&both, v.shown));
        assert!(!says(&both, 0x1fc), "a view of held levels");
        assert!(!says(&Held::judge(&l, u64::MAX, |_, _| false), 0x1ff), "nothing held yet: counted only");
    }

    #[test]
    fn arriving_levels_reclamp_the_views() {
        let l = shirt();
        let start = 0x7_1234_5000;
        let shape = shape(1024, 1024, 9);
        let clamps = (false, true, true);
        // Two slots of a table read in place, in a heap at 0xa000.
        let (a, b) = ((0xa000, 7), (0xa000, 9));
        let tail_only = Held::judge(&l, u64::MAX, |_, to| to <= l.alignment);
        // The first view: judged now, from the tail; it reaches every level.
        let (held, say) = with_view(start, shape, 0x1ff, true, Some(a), || tail_only);
        assert_eq!(held.first_shown(false, true), Some(l.first_tail_mip));
        assert!(say, "said the first time");
        assert!(!with_view(start, shape, 0x1ff, true, Some(b), || panic!("judged again")).1, "once");
        // A table a draw makes afresh is not remembered (made for each list).
        with_view(start, shape, 0x1ff, true, None, || panic!("judged again"));
        // The same slot again: remembered once.
        with_view(start, shape, 0x1ff, true, Some(a), || panic!("judged again"));

        // Levels 2 and up arrive: the slots are made again, both of them.
        let more = Held::judge(&l, u64::MAX, |_, to| to <= l.mips[1].offset);
        let mut reshown = Vec::new();
        let (said, shown) = rejudged(start, shape, more, clamps, |at, slots| reshown.push((at, slots)));
        assert_eq!(reshown, vec![(start, vec![a, b])]);
        assert!(!said);
        assert_eq!(shown, 0x1ff);
        // A view made after it starts at level 2.
        let (held, _) = with_view(start, shape, 0x1ff, true, Some(a), || panic!("judged again"));
        let mut desc = whole(DXGI_FORMAT(72));
        assert!(clamp_view(&mut desc, held.first_shown(false, true).expect("clamped"), 9));
        // SAFETY: a 2D view.
        assert_eq!(unsafe { desc.Anonymous.Texture2D }.MostDetailedMip, 2);

        // The same again: nothing to make again.
        rejudged(start, shape, more, clamps, |at, slots| reshown.push((at, slots)));
        assert_eq!(reshown.len(), 1);
        // All there: made again, from level 0.
        let all = Held::judge(&l, u64::MAX, ALL);
        rejudged(start, shape, all, clamps, |at, slots| reshown.push((at, slots)));
        assert_eq!(reshown.len(), 2);
        assert_eq!(with_view(start, shape, 0, true, None, || panic!("judged again")).0.first_shown(false, true), None);

        // Without a clamp on, a change makes nothing again.
        rejudged(start, shape, tail_only, (false, false, true), |at, slots| reshown.push((at, slots)));
        assert_eq!(reshown.len(), 2);
        // Another texture at the same address: judged anew, nothing made
        // again, and the slots of the one before forgotten.
        let (held, _) = with_view(start, shape + 1, 0x1ff, false, None, || all);
        assert_eq!(held, all);
        rejudged(start, shape + 1, more, clamps, |at, slots| reshown.push((at, slots)));
        assert_eq!(reshown.last(), Some(&(start, vec![])));
        rejudged(0x7_1234_6000, shape, all, clamps, |at, slots| reshown.push((at, slots)));
        assert_eq!(reshown.len(), 3, "a texture judged first at its filling");
    }

    #[test]
    fn the_slots_to_make_again_go_to_their_heap_once() {
        let (heap, other) = (0x5eed_0000, 0x5eed_1000);
        remake_later(0x9_0000_0000, vec![(heap, 3), (heap, 4), (other, 3)]);
        remake_later(0x9_0001_0000, vec![(heap, 3)]);
        remake_later(0x9_0000_0000, vec![(heap, 3)]);
        assert_eq!(slots_due(heap), vec![(3, 0x9_0000_0000), (3, 0x9_0001_0000), (4, 0x9_0000_0000)]);
        assert_eq!(slots_due(heap), vec![], "taken");
        assert_eq!(slots_due(other), vec![(3, 0x9_0000_0000)]);
        remake_later(0x9_0000_0000, vec![]);
        assert_eq!(slots_due(heap), vec![]);
    }

    #[test]
    fn a_slot_shows_a_placed_texture_by_its_address() {
        use crate::descriptor::View;
        let at = 0xb_708d_c000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let mut texture = [0u32; 14];
        texture[0] = 3;
        assert!(shows(&View::Placed(false, texture, desc), at));
        assert!(!shows(&View::Placed(false, texture, desc), at + 0x1000), "another texture");
        assert!(!shows(&View::Placed(true, texture, desc), at), "unordered access");
        texture[0] = 1;
        assert!(!shows(&View::Placed(false, texture, desc), at), "a buffer");
        assert!(!shows(&View::NullConstant, at));
    }

    #[test]
    fn a_making_names_nothing_without_a_switch() {
        // (The switches are off in the tests.)
        let _making = Making::slot(0xa000, 7);
        assert_eq!(MAKING.get().kind, 0);
    }

    #[test]
    fn levels_are_written_as_runs() {
        assert_eq!(levels_text(0x1ff, 9), "0-8");
        assert_eq!(levels_text(0x1fa, 9), "1, 3-8");
        assert_eq!(levels_text(0x100, 9), "8");
        assert_eq!(levels_text(0, 9), "none");
        assert_eq!(levels_text(u32::MAX, 32), "0-31");
    }

    /// The spans of the levels (`VICTORY_DUMP_RECORD`) follow the rule
    /// `held_in` judges by: level 0 ends with the slice, each larger level
    /// ends where the next smaller one starts, the tail shares the first
    /// block; a limit at level 1's end holds level 1, not level 0.
    #[test]
    fn the_level_spans_follow_the_held_rule() {
        let l = shirt();
        let spans = level_spans(&l).expect("a 2D texture of one slice");
        assert_eq!(spans.len(), 9);
        assert_eq!(spans[0].1, l.slice_size);
        let tail = (l.first_tail_mip as usize).min(9);
        assert!(tail >= 2, "levels 0 and 1 are not in the tail");
        for level in 1..tail {
            assert_eq!(spans[level].1, spans[level - 1].0, "level {level}");
            assert!(spans[level].0 < spans[level].1);
        }
        for s in &spans[tail..] {
            assert_eq!(*s, (0, l.alignment.min(l.slice_size)));
        }
        let held = held_in(&l, 0, spans[1].1, ALL);
        assert_eq!(held & 1, 0);
        assert_ne!(held & 2, 0);
        assert_eq!(held >> 1, 0xff, "level 1 and every smaller one");
    }
}
