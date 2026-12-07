//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use crate::descriptor::left;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

mod bvh_copy;
#[cfg(feature = "diagnostics")]
mod bvh_input;
mod bake_sources;
pub(crate) mod bake_fresh;
pub(crate) mod bake_uploads;
pub(crate) mod frame_dump;
pub(crate) mod heap_pass;
pub(crate) mod slot_audit;
pub(crate) mod texture_chunk;

use texture_chunk::{Look, Phase};

/// XboxBvhBuilder.dll's GetBVHCompactedSize. Its results are read by the
/// CPU to allocate the destination of a later compaction.
pub(crate) const BVH_SIZE_SHADER: &str = "162216b9cfd91aaf";

/// Bytes written at the start of each output UAV by GetBVHCompactedSize.
fn bvh_size_bytes(mode: u32, slot: u8) -> u64 {
    match (mode, slot) {
        (1, 0) => 8,
        (2, 0) => 16,
        (3, 1 | 2) => 4,
        _ => 0,
    }
}

/// Inline root constants (`<= 16` dwords without heap allocation; spills to
/// `overflow` only for wider root constant blocks).
#[derive(Clone, Default)]
pub(crate) struct RootConstants {
    len: u8,
    inline: [u32; 16],
    overflow: Vec<u32>,
}

impl RootConstants {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u32] {
        if !self.overflow.is_empty() {
            &self.overflow
        } else {
            &self.inline[..usize::from(self.len)]
        }
    }

    /// Writes `values` at `offset`, growing with zeros if needed. Returns
    /// `true` iff the logical constant slice changed.
    #[inline]
    pub(crate) fn set(&mut self, values: &[u32], offset: u32) -> bool {
        if values.is_empty() {
            return false;
        }
        let start = offset as usize;
        let end = start + values.len();
        if !self.overflow.is_empty() || end > self.inline.len() {
            let mut changed = false;
            if self.overflow.is_empty() && self.len > 0 {
                self.overflow
                    .extend_from_slice(&self.inline[..usize::from(self.len)]);
                self.len = 0;
            }
            if self.overflow.len() < end {
                self.overflow.resize(end, 0);
                changed = true;
            }
            if self.overflow[start..end] != *values {
                self.overflow[start..end].copy_from_slice(values);
                changed = true;
            }
            return changed;
        }
        let mut changed = false;
        let old_len = usize::from(self.len);
        if old_len < end {
            self.inline[old_len..end].fill(0);
            self.len = end as u8;
            changed = true;
        }
        if self.inline[start..end] != *values {
            self.inline[start..end].copy_from_slice(values);
            changed = true;
        }
        changed
    }
}

impl std::ops::Deref for RootConstants {
    type Target = [u32];
    #[inline]
    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

impl PartialEq for RootConstants {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for RootConstants {}

impl std::fmt::Debug for RootConstants {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(RootConstants),
    /// A root view's GPU address.
    View(u64),
}

/// Precomputed per-root-slot descriptor table layout for a translated shader.
#[derive(Clone, Default)]
pub(crate) struct TableSlotPlan {
    pub(crate) slot: u8,
    pub(crate) max_offset_dwords: u32,
    pub(crate) max_entry: u32,
    pub(crate) entries: Vec<UsedResource>,
    /// `(entry_index_in_table, kind)` for non-CBV statically named entries.
    pub(crate) non_cbv: Vec<(usize, ResourceType)>,
    pub(crate) indexed: Vec<RootIndexedView>,
    pub(crate) half_dwords: Vec<u32>,
    /// Bitmask of `k = at / 8` (`k < 64`) for `O(1)` half-view checks in `0..n`.
    pub(crate) half_mask: u64,
    /// Bitmask of `entry_idx < 64` in `non_cbv` for `O(1)` stage-coverage checks.
    pub(crate) non_cbv_mask: u64,
    /// Bitmask of `entry_idx < 64` in `non_cbv` whose `kind == ResourceType::Uav`.
    pub(crate) uav_mask: u64,
    /// True if any `non_cbv` entry has `entry_idx >= 64`.
    pub(crate) has_high_non_cbv: bool,
}

impl TableSlotPlan {
    #[inline]
    fn has_half_entry(&self, k: u32) -> bool {
        if k < 64 {
            (self.half_mask & (1u64 << k)) != 0
        } else {
            !self.half_dwords.is_empty() && self.half_dwords.contains(&(k * 8))
        }
    }
}

/// Precomputed descriptor-table plan for a translated shader (`Translated::tables`),
/// eliminating four per-draw linear scans of `UsedResource` on every stage bind.
#[derive(Clone, Default)]
pub(crate) struct TablePlan {
    pub(crate) cbv_mask: u64,
    pub(crate) cbv_extra: Vec<u8>,
    pub(crate) slots: Vec<TableSlotPlan>,
    pub(crate) indexed: Vec<RootIndexedView>,
    pub(crate) half: Vec<(u8, u32)>,
}

impl TablePlan {
    pub(crate) fn new(
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        half: &[(u8, u32)],
    ) -> Self {
        let mut cbv_mask = 0u64;
        let mut cbv_extra = Vec::new();
        let mut slot_nums: Vec<u8> = Vec::new();
        for u in used.iter().filter(|u| u.root == RootType::Table) {
            if u.kind == ResourceType::Cbv {
                if u.slot < 64 {
                    cbv_mask |= 1u64 << u.slot;
                } else if !cbv_extra.contains(&u.slot) {
                    cbv_extra.push(u.slot);
                }
            }
            if !slot_nums.contains(&u.slot) {
                slot_nums.push(u.slot);
            }
        }
        for idx in indexed {
            if !slot_nums.contains(&idx.table_slot) {
                slot_nums.push(idx.table_slot);
            }
        }
        for &(s, _) in half {
            if !slot_nums.contains(&s) {
                slot_nums.push(s);
            }
        }
        slot_nums.sort_unstable();
        cbv_extra.sort_unstable();
        let mut slots = Vec::with_capacity(slot_nums.len());
        for slot in slot_nums {
            let mut entries = Vec::new();
            let mut non_cbv = Vec::new();
            let mut non_cbv_mask = 0u64;
            let mut uav_mask = 0u64;
            let mut has_high_non_cbv = false;
            let mut max_offset_dwords = 0u32;
            let mut max_entry = 0u32;
            for u in used
                .iter()
                .filter(|u| u.root == RootType::Table && u.slot == slot)
            {
                max_offset_dwords = max_offset_dwords.max(u.table_offset_dwords);
                let entry_idx = u.table_offset_dwords / 8;
                max_entry = max_entry.max(entry_idx);
                if u.kind != ResourceType::Cbv {
                    non_cbv.push((entry_idx as usize, u.kind));
                    if entry_idx < 64 {
                        let bit = 1u64 << entry_idx;
                        non_cbv_mask |= bit;
                        if u.kind == ResourceType::Uav {
                            uav_mask |= bit;
                        }
                    } else {
                        has_high_non_cbv = true;
                    }
                }
                entries.push(u.clone());
            }
            let slot_indexed: Vec<RootIndexedView> = indexed
                .iter()
                .filter(|i| i.table_slot == slot)
                .cloned()
                .collect();
            let half_dwords: Vec<u32> = half
                .iter()
                .filter(|&&(s, _)| s == slot)
                .map(|&(_, at)| at)
                .collect();
            let mut half_mask = 0u64;
            for &at in &half_dwords {
                if at % 8 == 0 && (at / 8) < 64 {
                    half_mask |= 1u64 << (at / 8);
                }
            }
            slots.push(TableSlotPlan {
                slot,
                max_offset_dwords,
                max_entry,
                entries,
                non_cbv,
                indexed: slot_indexed,
                half_dwords,
                half_mask,
                non_cbv_mask,
                uav_mask,
                has_high_non_cbv,
            });
        }
        Self {
            cbv_mask,
            cbv_extra,
            slots,
            indexed: indexed.to_vec(),
            half: half.to_vec(),
        }
    }
}

const MAX_CACHED_ROOT_PARAMS: usize = 32;

#[derive(Clone)]
struct StageUserCache {
    param: u32,
    len: u8,
    values: [u32; 64],
    shader_ptr: usize,
    dirty_roots: u64,
    memory_base: Option<u32>,
    pixel_mask: Option<u32>,
    dispatch_threads: [u32; 3],
    made_len: u8,
    made: [(u8, u32); 16],
}

impl Default for StageUserCache {
    fn default() -> Self {
        Self {
            param: u32::MAX,
            len: 0,
            values: [0; 64],
            shader_ptr: 0,
            dirty_roots: u64::MAX,
            memory_base: None,
            pixel_mask: None,
            dispatch_threads: [0; 3],
            made_len: 0,
            made: [(0, 0); 16],
        }
    }
}

impl StageUserCache {
    #[inline]
    fn clear(&mut self) {
        self.param = u32::MAX;
        self.len = 0;
        self.shader_ptr = 0;
        self.dirty_roots = u64::MAX;
        self.made_len = 0;
    }
}

#[derive(Clone, Default)]
struct PipeBindCache {
    stages: [StageUserCache; 2],
    params: [(u8, u64); MAX_CACHED_ROOT_PARAMS],
}

impl PipeBindCache {
    #[inline]
    fn clear(&mut self) {
        for s in &mut self.stages {
            s.clear();
        }
        self.params = [(0, 0); MAX_CACHED_ROOT_PARAMS];
    }

    #[inline]
    fn mark_dirty_root(&mut self, bit: u64) {
        self.stages[0].dirty_roots |= bit;
        self.stages[1].dirty_roots |= bit;
    }

    #[inline]
    fn invalidate_param(&mut self, param: u32) {
        for s in &mut self.stages {
            if s.param == param {
                s.clear();
            }
        }
        if let Some(slot) = self.params.get_mut(param as usize) {
            *slot = (0, 0);
        }
    }

    #[inline]
    fn bind_param(&mut self, param: u32, kind: u8, val: u64) -> bool {
        if !fast_bind() {
            return true;
        }
        if let Some(slot) = self.params.get_mut(param as usize) {
            if *slot == (kind, val) {
                return false;
            }
            *slot = (kind, val);
        }
        true
    }
}

const ROOT_KIND_CBV: u8 = 1;
const ROOT_KIND_SRV: u8 = 2;
const ROOT_KIND_UAV: u8 = 3;
const ROOT_KIND_TABLE: u8 = 4;

fn fast_bind() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os("VICTORY_FAST_BIND").is_none_or(|v| v != "0")
    });
    *ON
}

/// Lightweight detached ownership transferred out of [`State`] on submission
/// (`crate::list::Detached`), allowing [`State`]'s `Vec` and `HashMap` buffers
/// to remain warm across command-list resets while releasing dynamic descriptor
/// slots and root-view `Shadow` references after the submission lands.
#[derive(Default)]
pub(crate) struct DetachedState {
    dynamic: Vec<(usize, u64, u32, u32)>,
    _shadows: Vec<std::sync::Arc<crate::shadow::Shadow>>,
}

impl DetachedState {
    pub(crate) fn tables_held(&self) -> u64 {
        self.dynamic.iter().map(|&(_, _, _, n)| u64::from(n)).sum()
    }

    pub(crate) fn tables_taken(&mut self) -> Vec<(usize, u64, u32, u32)> {
        std::mem::take(&mut self.dynamic)
    }
}

impl Drop for DetachedState {
    fn drop(&mut self) {
        crate::descriptor::release_dynamic_many(&self.dynamic);
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
    /// VIcky (`VICTORY_BAKE_VERIFY`, `crate::texbake`): while the pass runs as
    /// the drain before a bake draw: every queued slot in rounds, no time
    /// span and no 4,096 cap (its bytes cap stays), no holds for writes.
    static BAKE_DRAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 16), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 4] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
];

/// Whether a `Dispatch` / `DispatchX` must close prelude argument gathering:
/// always when `may_store` is true (so a subsequent `ExecuteIndirect` in the
/// same list is not hoisted into `HostList::prelude` ahead of the dispatch
/// that writes its indirect argument buffer!), or unconditionally when
/// `VICTORY_DISPATCH_GATHER_CLOSE=1`.
const fn dispatch_should_close_gather(close_all: bool, may_store: bool) -> bool {
    close_all || may_store
}

/// Whether an `ExecuteIndirect` must close prelude argument gathering:
/// always when its own shaders `stores` (may overwrite indirect arguments),
/// or on non-windowable dispatches when `VICTORY_INDIRECT_GATHER_CLOSE=1`.
const fn indirect_should_close_gather(close_all: bool, could_window: bool, stores: bool) -> bool {
    stores || (close_all && !could_window)
}
/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static SETTLED_TEXTURES_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
///
/// Off for the rest of the run from the first error the card's driver
/// reports to the system (`crate::drvwatch`): every loss of the card in a
/// run with windows was announced that way seconds ahead.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1")) && !crate::drvwatch::tripped()
}

/// Whether a record that is not on the window's walk opens a window of its
/// own at once, with the step the title was last seen to walk that
/// argument buffer by (`VICTORY_WINDOW_JUMP=1`; `alt`: twenty seconds
/// with, twenty without, in turn, each change said in the log). Off by
/// default. Needs [`windows`].
///
/// Run 243 counted, per frame, 2,370 indirect commands read from a window
/// and 2,370 clamped by a pass of ours; 960 of those passes were for
/// records "off the window's walk": the title draws a few records one
/// after the other and then jumps to another place in the same argument
/// buffer, some 480 times a frame. The record after a jump was clamped
/// alone (its step is not known from one record), and the one after it
/// opened a window of sixteen: two passes a jump, each one a trip of the
/// card from drawing to compute and back (9 microseconds in the game).
///
/// With the switch the step of the last window that draws did read from
/// is remembered with its argument buffer, kind and stride, and a record
/// that would be clamped alone on that buffer opens sixteen records at
/// that step instead: what the next record would have opened anyway, one
/// record earlier, so no more of the list's budget is spent than before.
/// If no draw reads from a window opened that way before the next pass,
/// the step is forgotten until a walk shows it again: a title that draws
/// lone records all over a buffer gets what it had.
fn jump_windows() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_WINDOW_JUMP").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "a record off the window's walk opens a window at the remembered step from now (VICTORY_WINDOW_JUMP=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// Whether a single record that misses its window is gathered: given a
/// slot that the list's prelude fills in one pass with the list's other
/// such records, in place of a pass of ours in front of its draw
/// (`crate::indirect::gather`; `VICTORY_INDIRECT_GATHER=1`; `alt`: twenty
/// seconds with, twenty without, in turn, each change said in the log).
/// Off by default. Needs [`windows`].
fn gathers() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_INDIRECT_GATHER").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "single indirect records are gathered for their list's prelude from now (VICTORY_INDIRECT_GATHER=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// The records of a window opened at a remembered step ([`jump_windows`]):
/// what the record after a lone one opens.
const WINDOW_JUMP: u32 = 16;

/// What a record that would be clamped alone opens instead, if the step
/// its argument buffer is walked by is remembered: that step and how many
/// records (never past the buffer, of which `left` bytes are left from
/// the record on). None if nothing is remembered for this buffer, kind
/// and stride, or no second record fits.
fn jump_window(remembered: Option<(u64, u32, u32, u32)>, (copy, kind, stride): (u64, u32, u32), left: u64) -> Option<(u32, u32)> {
    let (c, k, s, step) = remembered?;
    if (c, k, s) != (copy, kind, stride) || step == 0 {
        return None;
    }
    let fit = (left / u64::from(step)).min(u64::from(WINDOW_JUMP)) as u32;
    (fit > 1).then_some((step, fit))
}

/// Diagnostics of [`windows`]: indirect commands since the last line, by
/// what became of their clamp. In order: read from a window (no pass of
/// ours); then clamped by a pass of ours because: it is a dispatch; it
/// asks for more than one record; it has a count buffer; its shaders can
/// store to buffers; it is the list's first; there was no window on its
/// argument buffer (another buffer, kind or stride, or the window was
/// ended); its record does not continue the window's walk; it is past the
/// window's end (the next window: as meant). And the records those passes
/// clamped in all; the passes that opened a window at a remembered step
/// ([`jump_windows`]), and those of them no draw read from; the commands
/// that read a gathered record ([`gathers`]: no pass of ours either), and
/// those that asked for one and got none (the list no longer gathers, or
/// its set is full).
#[cfg(feature = "diagnostics")]
pub(crate) static WINDOW_WHY: [std::sync::atomic::AtomicU64; 14] = [const { std::sync::atomic::AtomicU64::new(0) }; 14];

/// Of the draws that miss their window ([`WINDOW_WHY`] 6 to 8), one in how
/// many gets a line of its own: one in 65,536; `VICTORY_WINDOW_MISS_LOG=1`,
/// one in 256 as before. At one in 256 the world said 28 such lines a
/// second, which cost the recording threads some 27 ms a frame, half of it
/// waiting for the log's lock (profile PF3); the counts stay on the line of
/// [`window_line`].
#[cfg(feature = "diagnostics")]
fn window_miss_every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        if std::env::var_os("VICTORY_WINDOW_MISS_LOG").is_some_and(|v| v == "1") {
            tracing::info!("draws that miss their window are said one in 256 (VICTORY_WINDOW_MISS_LOG=1)");
            256
        } else {
            65_536
        }
    })
}

#[cfg(feature = "diagnostics")]
static SCOPED_INDIRECT_WRITERS: AtomicU64 = AtomicU64::new(0);

/// The line of [`WINDOW_WHY`], per frame over `frames` frames.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_line(frames: f64) {
    let n: Vec<f64> = WINDOW_WHY.iter().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1.0)).collect();
    let g: Vec<f64> = crate::indirect::GATHER_NONE.iter().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1.0)).collect();
    let lb: [f64; 2] = crate::indirect::LIVE_GATHER_STATS
        .each_ref()
        .map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1.0));
    tracing::info!(
        "indirect commands per frame by their clamp: {:.0} read from a window (no pass of ours); a pass of ours for {:.0}: {:.0} dispatches, {:.0} of more than one record, {:.0} with a count \
         buffer, {:.0} whose shaders can store to buffers, {:.0} first on their list, {:.0} with no window on their argument buffer, {:.0} off the window's walk, {:.0} past the window's end; \
         {:.0} records clamped by those passes; {:.0} of the passes opened a window at a remembered step (VICTORY_WINDOW_JUMP=1), {:.0} of those windows were read by no draw; \
         {:.0} read a record gathered for their list's prelude (VICTORY_INDIRECT_GATHER=1), {:.0} batched post-dispatch in {:.0} live passes (VICTORY_INDIRECT_BATCH), \
         {:.0} asked for prelude gather and got none (no fit {:.0}, stopped gathering {:.0}, too many buffers {:.0}, set full {:.0}, no buffer {:.0})",
        n[0],
        n[1..9].iter().sum::<f64>(),
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6],
        n[7],
        n[8],
        n[9],
        n[10],
        n[11],
        n[12],
        lb[1],
        lb[0],
        n[13],
        g[0],
        g[1],
        g[2],
        g[3],
        g[4],
    );
    let scoped = SCOPED_INDIRECT_WRITERS.swap(0, Ordering::Relaxed);
    if scoped != 0 {
        tracing::info!("indirect gather retained across {:.1} bounded compute writers/frame", scoped as f64 / frames.max(1.0));
    }
}

/// Whether an indirect execution whose arguments or count lie in title
/// memory the card reads in place (`crate::inplace`: the constants heap
/// with `VICTORY_INPLACE_CONSTANTS=1`, or `VICTORY_INPLACE`) is clamped
/// alone, right before it runs: never read from a window ([`windows`]),
/// never gathered for its list's prelude ([`gathers`]), and it opens no
/// window. On by default, so it comes with the memory in place;
/// `VICTORY_INPLACE_CONSTANTS_ORDER=0`: as any other execution. (Port of
/// avatarmanz/VIctory-7900XTX 631400f598, 3e04ca0afa and 15c3d0ea7e,
/// `VICTORY_PORT_CONSTANTS_ORDER`, GPL-3.0.)
///
/// A window or a gathered record is clamped ahead: in the pass recorded
/// where the window was opened, or in the list's prelude, before the
/// commands between it and the execution that reads the record. For a host
/// copy the bytes are the title's of the submission. Where the card reads
/// the title's memory in place, the records the title's culling passes
/// write between the two can be read before they are written: the
/// execution draws the records of an earlier frame, or none. In avatarmanz'
/// runs with the constants heap in place, palms and trees were missing for
/// runs of frames while the camera moved (pop-5, pop-11 to pop-13) and eyes
/// were drawn wrong; clamped alone they stayed (pop-14). A batch opened
/// after the last shader that may write buffers (their
/// `VICTORY_PORT_CONSTANTS_ORDER_ALONE=0`, which is what our windows and
/// gathering already keep to) was not enough (pop-15), so only the alone
/// form is here. What it costs: one clamp pass of ours per such execution.
fn in_place_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_INPLACE_CONSTANTS_ORDER").is_none_or(|v| v != "0");
        if on {
            tracing::info!(
                "indirect executions whose arguments or count the card reads in place are clamped alone, right before they run, not in \
                 windows or gathered (VICTORY_INPLACE_CONSTANTS_ORDER; =0: as any other)"
            );
        } else {
            tracing::warn!(
                "indirect executions whose arguments or count the card reads in place are clamped in windows and gathered as any other \
                 (VICTORY_INPLACE_CONSTANTS_ORDER=0): their records may be read before the title's passes write them"
            );
        }
        on
    })
}

/// Diagnostics of [`in_place_order`] since the last line: indirect
/// executions with arguments or count in place, those clamped alone for
/// it; and by 1 MiB of their arguments' addresses, the draws (and indexed
/// draws), dispatches and mesh draws.
#[cfg(feature = "diagnostics")]
static IN_PLACE_INDIRECT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
#[cfg(feature = "diagnostics")]
static IN_PLACE_RANGES: std::sync::Mutex<std::collections::BTreeMap<u64, [u64; 3]>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// An indirect execution of `kind` with its arguments at `arguments`, or
/// its count, in place; `alone` if clamped alone for it.
#[cfg(feature = "diagnostics")]
fn in_place_indirect(arguments: u64, kind: u32, alone: bool) {
    IN_PLACE_INDIRECT[0].fetch_add(1, Ordering::Relaxed);
    IN_PLACE_INDIRECT[1].fetch_add(u64::from(alone), Ordering::Relaxed);
    // The kinds as `State::execute_indirect` numbers them: 2 dispatch, 10
    // mesh.
    let slot = match kind {
        2 => 1,
        10 => 2,
        _ => 0,
    };
    let mut ranges = IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    ranges.entry(arguments >> 20).or_default()[slot] += 1;
}

/// The line of [`in_place_order`], per frame over `frames` frames (with
/// [`window_line`]); nothing if no such execution was seen since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn in_place_indirect_line(frames: f64) {
    let frames = frames.max(1.0);
    let [all, alone] = [0, 1].map(|i| IN_PLACE_INDIRECT[i].swap(0, Ordering::Relaxed));
    let ranges = std::mem::take(&mut *IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner()));
    if all == 0 {
        return;
    }
    let mut by: Vec<(u64, [u64; 3])> = ranges.into_iter().collect();
    by.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
    let top: Vec<String> = by
        .iter()
        .take(6)
        .map(|(mb, n)| {
            format!(
                "{:#x}+1MiB: {:.0} draws {:.0} dispatches {:.0} mesh",
                mb << 20,
                n[0] as f64 / frames,
                n[1] as f64 / frames,
                n[2] as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "  indirect executions with arguments or count in place per frame: {:.0}, of them {:.0} clamped alone right before they ran \
         (VICTORY_INPLACE_CONSTANTS_ORDER); from {} ranges of 1 MiB, the busiest: {}",
        all as f64 / frames,
        alone as f64 / frames,
        by.len(),
        top.join("; ")
    );
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// `OMSetSampleMaskX`'s mask when it leaves samples out (`None`: all).
    sample_mask: Option<u64>,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// In-list post-dispatch clamp batch (`crate::indirect::LiveGather`).
    live_gather: Option<crate::indirect::LiveGather>,
    tracking_live_writes: bool,
    /// With [`jump_windows`]: the argument buffer (its copy's number), kind
    /// and stride of the last window of several records that a draw read
    /// from, and that window's step.
    walk_step: Option<(u64, u32, u32, u32)>,
    /// Whether [`State::window`] was opened at the remembered step, and
    /// whether a draw has read from it since.
    window_jumped: bool,
    window_read: bool,
    /// Diagnostics: the argument buffer and the offset of the indirect
    /// command before this one on the list.
    #[cfg(feature = "diagnostics")]
    last_indirect: (u64, u64),
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    /// Identity of the `HostList` currently bound by `host_*` and `pipe_cache`.
    bound_list_id: u64,
    bound_vbs: [D3D12_VERTEX_BUFFER_VIEW; 32],
    bound_vb_count: usize,
    bound_ib: Option<(u64, u32, i32)>,
    pipe_cache: [PipeBindCache; 2],
    cached_pipeline: Option<(usize, &'static HostPipeline)>,
    /// Tables made afresh in this list: `(table, slot_count, hash) -> FreshTableEntry`.
    fresh_tables: crate::host::FxHashMap<(u64, u32, u64), FreshTableEntry>,
    /// Scratch output for [`State::tables_planned`], avoiding per-stage `Vec` allocations.
    made_scratch: Vec<(u8, u32)>,
    /// The dynamic slots the list holds: title heap, host heap identity
    /// (`HostHeap::id`), first, count; given back when the list has run, is
    /// reset or released, to that host heap only.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Split-aligned per-list bump slabs `(heap_ptr, host_id, next_slot, remaining)`:
    /// lane 0 = `16`-slot small slab (`<= SMALL_MOST` bottom side) for `n <= 8`;
    /// lane 1 = `64`-slot medium slab (`> SMALL_MOST` top side) for `9 <= n <= 32`.
    dynamic_slabs: [Option<(usize, u64, u32, u32)>; 2],
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: crate::host::FxHashMap<(usize, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: crate::host::FxHashMap<(usize, u64), RootSlot>,
    /// The entries the bind being prepared added to the three maps above
    /// ([`State::bind`]): a rejected bind takes them out again.
    bind_made: Vec<BindMade>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// Raw thread counts `[x, y, z]` for a partial `DispatchX` call with
    /// `USE_THREAD_DIMENSIONS` (`0` along an axis means full groups / no cap).
    dispatch_threads: [u32; 3],
    /// VIcky (`VICTORY_DUMP_RECORD=gpu`, `frame_dump::records`): the user-data
    /// values the last bind gave the tables its shaders read (stage, title
    /// root parameter, byte offset), for the probe after the draw. Noted
    /// only while a probe may be due.
    probe_tables: Vec<(u8, u8, u32)>,
    /// Reusable scratch buffers for [`State::tables`] to avoid per-table heap
    /// allocations and duplicate descriptor reads across ~24k tables/frame.
    table_words: Vec<[u32; 3]>,
    table_views: Vec<Option<View>>,
    table_lookups: crate::descriptor::host::Lookups,
    table_entry_map: Vec<Option<usize>>,
    table_kept: Vec<Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>>,
    table_evicted: Vec<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    table_cbv_reqs: Vec<(u32, u64, u32)>,
    table_cbv_gpus: Vec<(u32, u64, u32)>,
}

#[derive(Clone, Copy)]
struct FreshTableEntry {
    first: u32,
    last_ref_ep: u64,
    refreshed_mask: u64,
    uav_mask: u64,
}

/// An entry a bind added to one of [`State`]'s per-list slot maps.
enum BindMade {
    Table((u64, u32, u64)),
    RootSrv((usize, u64)),
    RootUav((usize, u64)),
}

impl Drop for State {
    fn drop(&mut self) {
        self.flush_dynamic_slab();
        crate::descriptor::release_dynamic_many(&self.dynamic);
    }
}

impl State {
    /// Clears logical list state while preserving allocated `Vec` and `HashMap`
    /// capacities across command-list submissions and resets.
    const SMALL_SLAB_SIZE: u32 = 16;
    const SMALL_SLAB_MAX_REQ: u32 = 8;
    const SMALL_SLAB_MIN_FREE: u32 = 32_768;
    const MED_SLAB_SIZE: u32 = 64;
    const MED_SLAB_MAX_REQ: u32 = 32;
    const MED_SLAB_MIN_FREE: u32 = 65_536;

    #[inline]
    fn flush_slab_lane(&mut self, lane: usize) {
        if let Some((heap_ptr, host_id, next_slot, rem)) = self.dynamic_slabs[lane].take()
            && rem > 0
        {
            crate::descriptor::release_dynamic(heap_ptr, host_id, next_slot, rem);
        }
    }

    #[inline]
    fn flush_dynamic_slab(&mut self) {
        self.flush_slab_lane(0);
        self.flush_slab_lane(1);
    }

    #[inline]
    fn record_dynamic_used(&mut self, heap_ptr: usize, host_id: u64, first: u32, n: u32) {
        if let Some((last_hp, last_id, last_first, last_n)) = self.dynamic.last_mut()
            && *last_hp == heap_ptr
            && *last_id == host_id
            && *last_first + *last_n == first
        {
            *last_n += n;
            return;
        }
        self.dynamic.push((heap_ptr, host_id, first, n));
    }

    /// Allocates `n` dynamic slots from Split-preserving per-list bump slabs
    /// via non-blocking `HostHeap::dynamic_try_slab`, falling back to exact
    /// `HostHeap::dynamic_for_draw(n)` without ever settling for speculative slabs.
    pub(crate) fn alloc_dynamic(
        &mut self,
        heap_ptr: usize,
        host: &crate::descriptor::host::HostHeap,
        n: u32,
    ) -> Option<u32> {
        if n == 0 {
            return None;
        }
        let host_id = host.id();
        let slab_cfg = if n <= Self::SMALL_SLAB_MAX_REQ {
            Some((0usize, Self::SMALL_SLAB_SIZE, Self::SMALL_SLAB_MIN_FREE))
        } else if n <= Self::MED_SLAB_MAX_REQ {
            Some((1usize, Self::MED_SLAB_SIZE, Self::MED_SLAB_MIN_FREE))
        } else {
            None
        };
        if let Some((lane, slab_size, min_free)) = slab_cfg {
            if let Some((hp, hid, next_slot, rem)) = self.dynamic_slabs[lane] {
                if hp == heap_ptr && hid == host_id && rem >= n {
                    let rest = rem - n;
                    self.dynamic_slabs[lane] = (rest > 0).then_some((hp, hid, next_slot + n, rest));
                    self.record_dynamic_used(heap_ptr, host_id, next_slot, n);
                    return Some(next_slot);
                }
                self.flush_slab_lane(lane);
            }
            if let Some(slab_first) = host.dynamic_try_slab(slab_size, min_free) {
                let rest = slab_size - n;
                self.dynamic_slabs[lane] = (rest > 0).then_some((heap_ptr, host_id, slab_first + n, rest));
                self.record_dynamic_used(heap_ptr, host_id, slab_first, n);
                return Some(slab_first);
            }
        }
        let first = host.dynamic_for_draw(n)?;
        self.record_dynamic_used(heap_ptr, host_id, first, n);
        Some(first)
    }

    fn clear_preserving_capacity(&mut self) {
        self.pipeline = 0;
        self.sample_mask = None;
        self.heaps = [0; 2];
        self.graphics.clear();
        self.compute.clear();
        self.vertex = [VertexView::default(); 32];
        self.index = IndexView::default();
        self.targets.clear();
        self.depth = 0;
        self.depth_state = 0;
        self.topology = 0;
        self.topology_set = false;
        self.target_handles.clear();
        self.depth_handle = 0;
        self.targets_set = false;
        self.viewports.clear();
        self.scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.window = None;
        self.live_gather = None;
        self.tracking_live_writes = false;
        self.walk_step = None;
        self.window_jumped = false;
        self.window_read = false;
        #[cfg(feature = "diagnostics")]
        {
            self.last_indirect = (0, 0);
        }
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.bound_list_id = 0;
        self.bound_vb_count = 0;
        self.bound_ib = None;
        for c in &mut self.pipe_cache {
            c.clear();
        }
        self.cached_pipeline = None;
        self.fresh_tables.clear();
        self.made_scratch.clear();
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.bind_made.clear();
        self.tables_gone = false;
        self.dispatch_threads = [0; 3];
        self.probe_tables.clear();
        self.table_words.clear();
        self.table_views.clear();
        self.table_lookups.clear();
        self.table_entry_map.clear();
        self.table_kept.clear();
        self.table_evicted.clear();
        self.table_cbv_reqs.clear();
        self.table_cbv_gpus.clear();
    }

    /// Detaches dynamic descriptor reservations and root-view `Shadow`s for an
    /// executing submission while keeping `State`'s heap buffers warm in place.
    pub(crate) fn detach(&mut self) -> DetachedState {
        self.flush_dynamic_slab();
        let dynamic = std::mem::take(&mut self.dynamic);
        let shadow_cap = self.root_srv_slots.len() + self.root_uav_slots.len();
        let mut shadows = Vec::new();
        if shadow_cap > 0 {
            shadows.reserve(shadow_cap);
            for (_, (_, s)) in self.root_srv_slots.drain() {
                if let Some(s) = s {
                    shadows.push(s);
                }
            }
            for (_, (_, s)) in self.root_uav_slots.drain() {
                if let Some(s) = s {
                    shadows.push(s);
                }
            }
        }
        self.clear_preserving_capacity();
        DetachedState {
            dynamic,
            _shadows: shadows,
        }
    }

    #[inline]
    fn unmasked_pipeline(&self) -> Option<&'static HostPipeline> {
        if let Some((ptr, p)) = self.cached_pipeline
            && ptr == self.pipeline
        {
            return Some(p);
        }
        crate::pipeline::host_pipeline(self.pipeline as This)
    }

    #[inline]
    fn resolve_unmasked_pipeline(&mut self) -> Option<&'static HostPipeline> {
        if let Some((ptr, p)) = self.cached_pipeline
            && ptr == self.pipeline
        {
            return Some(p);
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This);
        if let Some(found) = p {
            self.cached_pipeline = Some((self.pipeline, found));
        }
        p
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list.
    pub(crate) fn tables_done(&mut self) {
        self.flush_dynamic_slab();
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        crate::descriptor::release_dynamic_many(&self.dynamic);
        self.dynamic.clear();
        self.fresh_tables.clear();
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }

    /// VIcky (`crate::descriptor::host::dynamic`): the dynamic slots the
    /// list holds.
    pub(crate) fn tables_held(&self) -> u64 {
        self.dynamic.iter().map(|&(_, _, _, n)| u64::from(n)).sum()
    }

    /// VIcky (`crate::descriptor::host::dynamic`): the dynamic slots of a
    /// detached list that has run (`crate::list::Detached`, recorded into
    /// no more), taken out for the caller to give back.
    #[allow(dead_code)]
    pub(crate) fn tables_taken(&mut self) -> Vec<(usize, u64, u32, u32)> {
        self.flush_dynamic_slab();
        self.tables_gone = true;
        std::mem::take(&mut self.dynamic)
    }

    /// Tests: the list holds `n` dynamic slots from `first` of host heap
    /// `id` behind title heap `heap`, as a table made afresh would.
    #[cfg(test)]
    pub(crate) fn hold_dynamic_for_test(&mut self, heap: usize, id: u64, first: u32, n: u32) {
        self.dynamic.push((heap, id, first, n));
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. When interior geometry was missing
/// in some runs while the player model and exterior were clipped to a single
/// window-sized rectangle, running with this on distinguishes geometry culled by
/// a bad scissor rectangle from geometry
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws (`0`) and dispatches (`1`) recorded on the host GPU, kept per thread
/// on 128-byte aligned blocks to avoid 5-P-core cache-line bouncing.
static DRAW_COUNTS: crate::perthread::Counters<2> = crate::perthread::Counters::new();
static DROPPED_COUNTS: crate::perthread::Counters<1> = crate::perthread::Counters::new();

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAW_COUNTS.total(0)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED_COUNTS.take()[0]
}

/// Draws and dispatches dropped so far, read without taking (the panel).
pub(crate) fn dropped_total() -> u64 {
    DROPPED_COUNTS.total(0)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of [`HEAP_BUFFER_MICROS`], the microseconds of the pass over textures
/// picked by index that runs inside it (`heap_textures`), and the buffer
/// slots the pass over buffer views looked at; since the last frame line.
pub(crate) static HEAP_PASS_PARTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// VIcky (`VICTORY_HEAP_SYNC_CACHE`): slots of the pass over buffer views
/// whose making and copy shared their lookups, and the lookups of host
/// copies they made (`descriptor::host::Lookups`); since the last sync
/// line. Kept per thread ([`crate::perthread`]): added for every slot.
pub(crate) static HEAP_PASS_FAST: crate::perthread::Counters<2> = crate::perthread::Counters::new();

/// `found`, the copy and range the pass over buffer views brings up to date
/// for `view` with lookups shared, as it is; with `VICTORY_HEAP_SYNC_CHECK`
/// one in so many is also looked up anew (`buffer_copy`), and where the two
/// differ the one looked up anew is taken.
fn shared_copy_checked(
    view: &crate::descriptor::View,
    found: (std::sync::Arc<crate::shadow::Shadow>, u64, u64),
) -> (std::sync::Arc<crate::shadow::Shadow>, u64, u64) {
    use crate::descriptor::host::{Check, buffer_copy, check_now, checked};
    if !check_now() {
        return found;
    }
    let anew = buffer_copy(view);
    let same = anew
        .as_ref()
        .is_some_and(|(s, a, l)| s.id() == found.0.id() && (*a, *l) == (found.1, found.2));
    checked(Check::Lookups, same, || {
        format!(
            "copy {} {:#x}+{:#x} with lookups shared, {:?} looked up anew",
            found.0.id(),
            found.1,
            found.2,
            anew.as_ref().map(|(s, a, l)| (s.id(), *a, *l))
        )
    });
    match anew {
        Some(anew) if !same => anew,
        _ => found,
    }
}
/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Frames between looks at an uploaded texture picked by index once
/// [`RECHECK_FRAMES`] is through (`VICTORY_HEAP_RECHECK_EVERY=<frames>`; unset
/// or 0: it is not looked at again, as before). The title streams a
/// texture's memory in and rewrites it long after its view was written: what
/// changes after the schedule's last look stays as it was on the card for the
/// rest of the run (for example, character materials turning black or red).
/// Such a slot stays in the queue for as long
/// as the slot shows the texture, so the fps line's "waiting" counts it too.
fn recheck_every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let every = std::env::var("VICTORY_HEAP_RECHECK_EVERY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        if every > 0 {
            tracing::info!("uploaded textures picked by index are looked at again every {every} frames (VICTORY_HEAP_RECHECK_EVERY)");
        }
        every
    })
}

/// The look count [`recheck_every`]'s looks carry: past [`RECHECK_FRAMES`],
/// so the schedule stays over, and told apart from the schedule's own.
const RECHECK_EVERY_LOOK: u8 = u8::MAX;

/// With [`recheck_every`], since the start: its looks that found the memory
/// as it was, and that found it changed (uploaded again).
pub(crate) static HEAP_TEXTURES_RECHECKED_EVERY: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// For the frame line: what [`HEAP_TEXTURES_RECHECKED_EVERY`] counted, or
/// nothing with the switch off (the line reads as before).
pub(crate) fn recheck_every_summary() -> String {
    let every = recheck_every();
    if every == 0 {
        return String::new();
    }
    format!(
        " (looked at again every {every} frames after the schedule: {} the same, {} changed)",
        HEAP_TEXTURES_RECHECKED_EVERY[0].load(Ordering::Relaxed),
        HEAP_TEXTURES_RECHECKED_EVERY[1].load(Ordering::Relaxed)
    )
}

/// The next look at a slot whose look at frame `frame` found its uploaded
/// texture as it was, after `looks` looks: the frame and its look count,
/// or `None` to look no more. Pure, for testing.
fn next_recheck(looks: u8, frame: u64, every: u64) -> Option<(u64, u8)> {
    if looks != RECHECK_EVERY_LOOK
        && let Some(wait) = RECHECK_FRAMES.get(usize::from(looks) + 1)
    {
        return Some((frame + wait, looks + 1));
    }
    (every > 0).then_some((frame + every, RECHECK_EVERY_LOOK))
}

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

pub(crate) fn dispatched() -> u64 {
    DRAW_COUNTS.total(1)
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    crate::shadow::refresh_root_view_gpu(list, address, srv, *LIMIT)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) -> bool {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    if roots[slot] == root {
        return false;
    }
    roots[slot] = root;
    true
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.flush_dynamic_slab();
        crate::descriptor::release_dynamic_many(&self.dynamic);
        self.dynamic.clear();
        self.clear_preserving_capacity();
        self.pipeline = pipeline as usize;
        self.cached_pipeline =
            crate::pipeline::host_pipeline(pipeline).map(|p| (self.pipeline, p));
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        let next = pipeline as usize;
        if self.pipeline != next {
            self.pipeline = next;
            self.cached_pipeline =
                crate::pipeline::host_pipeline(pipeline).map(|p| (next, p));
        }
    }

    /// `OMSetSampleMaskX(mask)`: the mask later draws are made under
    /// ([`State::pixel_mask`]).
    pub(crate) fn set_sample_mask(&mut self, mask: u64) {
        self.sample_mask = (mask != u64::MAX).then_some(mask);
    }

    /// The pixels of each 2x2 quad the sample mask keeps, as the masked
    /// pixel shaders read them (`victory_shader::emit::USER_PIXEL_MASK`):
    /// bit `i` is sample 0 of pixel `i` (16 mask bits a pixel). `None` when
    /// it keeps all four.
    fn pixel_mask(&self) -> Option<u32> {
        let mask = self.sample_mask?;
        let pixels = (0..4).fold(0, |m, i| m | (((mask >> (16 * i)) & 1) as u32) << i);
        (pixels != 0xf).then_some(pixels)
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut next = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                next[usize::from(samplers)] = h as usize;
            }
        }
        if self.heaps != next {
            self.heaps = next;
            for c in &mut self.pipe_cache {
                c.clear();
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    #[inline]
    fn mark_dirty_root(&mut self, compute: bool, slot: u32) {
        let bit = 1u64 << slot.min(63);
        self.pipe_cache[usize::from(compute)].mark_dirty_root(bit);
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        if set(self.roots(compute), slot, Root::Table(handle)) {
            self.mark_dirty_root(compute, slot);
        }
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        if set(self.roots(compute), slot, Root::View(address)) {
            self.mark_dirty_root(compute, slot);
        }
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let s = slot as usize;
        let changed = {
            let roots = self.roots(compute);
            if roots.len() <= s {
                roots.resize(s + 1, Root::None);
            }
            match &mut roots[s] {
                Root::Constants(c) => c.set(values, offset),
                entry => {
                    let mut c = RootConstants::default();
                    c.set(values, offset);
                    *entry = Root::Constants(c);
                    true
                }
            }
        };
        if changed {
            self.mark_dirty_root(compute, slot);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut rtvs_stack = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
        let mut rtvs_len = 0usize;
        let mut rtvs_overflow: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::new();
        let mut push_rtv = |h: D3D12_CPU_DESCRIPTOR_HANDLE| {
            if rtvs_overflow.is_empty() && rtvs_len < rtvs_stack.len() {
                rtvs_stack[rtvs_len] = h;
                rtvs_len += 1;
            } else {
                if rtvs_overflow.is_empty() {
                    rtvs_overflow.extend_from_slice(&rtvs_stack[..rtvs_len]);
                }
                rtvs_overflow.push(h);
            }
        };
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    push_rtv(host.rtv(None, Some(&desc)));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            push_rtv(host.rtv(Some(texture), record.desc().as_ref()));
        }
        let rtvs: &[D3D12_CPU_DESCRIPTOR_HANDLE] = if rtvs_overflow.is_empty() {
            &rtvs_stack[..rtvs_len]
        } else {
            &rtvs_overflow
        };
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(host.dsv(texture, record.depth_desc().as_ref()))
        });
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.bound_list_id = 0;
        self.bound_vb_count = 0;
        self.bound_ib = None;
        for c in &mut self.pipe_cache {
            c.clear();
        }
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{
            USER_DISPATCH_THREADS, USER_GROUP_BASE, USER_MEMORY_BASE, USER_PIXEL_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
        };
        // A dispatch runs whole; between the parts of a larger one the
        // host sets it (`crate::indirect::record_parts`, `bound_split`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_PIXEL_MASK {
            return self.pixel_mask().unwrap_or(0xf);
        }
        if kind == USER_DISPATCH_THREADS {
            return self.dispatch_threads.get(dword as usize).copied().unwrap_or(0);
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        // The **title** address of the buffer view at that dword of the table.
        //
        // The contract is the emitter's own doc (`emit/lower.rs:2840-2843`):
        // "The title address (low dword, bits from 32 up) of the buffer view
        // whose descriptor the scalar load at `site` reads from the start of a
        // table entry, as the host tells it when it binds". The shader uses this
        // value **directly** -- it is not looked up in the title's page directory,
        // which is why `memory` is irrelevant here: measured, the shaders that ask
        // for it do NOT bind `SLOT_MEMORY`, so an earlier attempt to scope this on
        // `memory.is_some()` lost every resolvable address and did not remove the
        // drop class it was meant to remove.
        //
        // So the answer must always be a title address. `buffer_range` answers with
        // `buffer_bytes(..).0` for a view of a buffer object, which is
        // `Resource::data()` -- a HOST pointer for a committed or placed buffer.
        // Handed to this shader it is not in the title's address space: the code
        // that takes the address masks and adds to it and descends a structure at
        // a garbage node, and a zero node is **not** a clean miss -- `bvh::boxes`
        // (`bvh.rs:222-244`) accepts an all-zero box as a hit at distance 0, so the
        // traversal runs into node 0 until the title's wave bound stops it
        // (`pipeline.rs:322-330` names that a hang hazard).
        //
        // `title_buffer_range` therefore resolves what it can -- a view of memory
        // the title placed, and a buffer the title created at a title address
        // (`Backing::Address`, `create_at_address`) -- and REFUSES the rest, so the
        // shader reads 0: a clean miss, never a host pointer.
        let (address, placed) = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| {
                    // Phase 2 G1 / Phase 3: which kind of view answered, and was the
                    // value a real title address? `title_buffer_range` refuses a
                    // view whose backing has no title address, so anything it
                    // returns IS one. `note_address_source` records whether the view
                    // was a placed view or a buffer object created at a title
                    // address (`Backing::Address`).
                    let placed = matches!(
                        view,
                        crate::descriptor::View::Placed(false, resource, _)
                            if resource.first().is_some_and(|&kind| kind == 1)
                    );
                    let range = crate::descriptor::host::title_buffer_range(&view)?;
                    // (Gated: `crate::capture` is a diagnostics module. The ungated calls here
                    // broke the non-diagnostics build that bench-loop's Gate 1 runs.)
                    #[cfg(feature = "diagnostics")]
                    crate::capture::note_address_source(placed, range.0 != 0);
                    Some((range.0, placed))
                })
                .unwrap_or((0, false)),
            _ => (0, false),
        };
        if address == 0 {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_refused_address();
            once!(slot, dword, "a shader takes the address of a buffer view whose title address this build cannot give: it reads 0");
        }
        let _ = placed;
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(
        &self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        crate::memory::ready(list, heap, &addresses, &constants, writes)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let masked = self
            .pixel_mask()
            .and_then(|_| crate::pipeline::host_pipeline_masked(self.pipeline as This));
        let Some(p) = masked.or_else(|| self.resolve_unmasked_pipeline()) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads: iterate only active set bits of `p.slots`.
        if p.slots != 0 {
            let count = (32 - p.slots.leading_zeros()) as usize;
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut mask = p.slots;
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let v = self.vertex[slot];
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(gpu) = crate::shadow::refresh_any_gpu(list, v.address, u64::from(v.size))
                else {
                    continue;
                };
                views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: gpu,
                    SizeInBytes: v.size,
                    StrideInBytes: v.stride,
                };
            }
            let already_bound = fast_bind()
                && self.bound_vb_count >= count
                && self.bound_vbs[..count]
                    .iter()
                    .zip(&views[..count])
                    .all(|(a, b)| {
                        a.BufferLocation == b.BufferLocation
                            && a.SizeInBytes == b.SizeInBytes
                            && a.StrideInBytes == b.StrideInBytes
                    });
            if !already_bound {
                // SAFETY: an open list; the views name live host buffers.
                unsafe { l.IASetVertexBuffers(0, Some(&views[..count])) };
                self.bound_vbs[..count].copy_from_slice(&views[..count]);
                if self.bound_vb_count < count {
                    self.bound_vb_count = count;
                }
            }
        }
        if indexed {
            let v = self.index;
            let Some(gpu) = crate::shadow::refresh_any_gpu(list, v.address, u64::from(v.size))
            else {
                return false;
            };
            let key = (gpu, v.size, v.format as i32);
            if !fast_bind() || self.bound_ib != Some(key) {
                let view = D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: gpu,
                    SizeInBytes: v.size,
                    Format: DXGI_FORMAT(v.format as i32),
                };
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { l.IASetIndexBuffer(Some(&view)) };
                self.bound_ib = Some(key);
            }
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            crate::list::ensure_state(list, self.depth as This, state);
        }
        true
    }

    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        list.note_op(|| "bind (work recorded while binding the next command)".to_owned());
        let reserved = self.dynamic.len();
        let reserved_last_n = self.dynamic.last().map_or(0, |e| e.3);
        self.bind_made.clear();
        let bound = self.bind_attempt(list, p, compute);
        if !bound {
            self.release_rejected(reserved, reserved_last_n);
        }
        self.bind_made.clear();
        bound
    }

    /// Release the descriptors reserved for an operation that will never be
    /// recorded. Earlier draws can still reference reservations before the mark.
    fn release_rejected(&mut self, reserved: usize, reserved_last_n: u32) {
        self.flush_dynamic_slab();
        for made in self.bind_made.drain(..) {
            match made {
                BindMade::Table(key) => {
                    self.fresh_tables.remove(&key);
                }
                BindMade::RootSrv(key) => {
                    self.root_srv_slots.remove(&key);
                }
                BindMade::RootUav(key) => {
                    self.root_uav_slots.remove(&key);
                }
            }
        }
        if reserved > 0
            && let Some(&(heap, id, first, cur_n)) = self.dynamic.get(reserved - 1)
            && cur_n > reserved_last_n
        {
            crate::descriptor::release_dynamic(heap, id, first + reserved_last_n, cur_n - reserved_last_n);
            self.dynamic[reserved - 1].3 = reserved_last_n;
        }
        for (heap, id, first, n) in self.dynamic.drain(reserved..) {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
        for c in &mut self.pipe_cache {
            c.clear();
        }
    }

    /// [`State::bind`] before a rejection's slots are given back.
    fn bind_attempt(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let _caller = crate::descriptor::host::made_read::As::enter(
            crate::descriptor::host::made_read::Caller::Draw,
        );
        let l = &list.list;
        let list_id = list.recording_id();
        if self.bound_list_id != list_id {
            self.bound_list_id = list_id;
            self.host_heaps = [0; 2];
            self.host_roots = [0; 2];
            self.host_pipeline = 0;
            self.bound_vb_count = 0;
            self.bound_ib = None;
            for c in &mut self.pipe_cache {
                c.clear();
            }
        }
        let noting = !compute && frame_dump::records::gpu_noting();
        if noting {
            self.probe_tables.clear();
        }
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut heaps_len = 0usize;
            for &h in &self.heaps {
                if h != 0
                    && let Some(host_heap) = crate::descriptor::heap(h as This).host()
                {
                    list.keep(&host_heap.heap);
                    heaps[heaps_len] = Some(host_heap.heap.clone());
                    heaps_len += 1;
                }
            }
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps[..heaps_len]) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
            for c in &mut self.pipe_cache {
                c.clear();
            }
        }
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let c = usize::from(compute);
        let root = p.root.as_raw() as usize;
        if self.host_roots[c] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[c] = root;
            self.pipe_cache[c].clear();
        }
        let pso_raw = p.pso.as_raw() as usize;
        if self.host_pipeline != pso_raw {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = pso_raw;
            list.bind_pipeline(pso_raw, &p.name, &p.pso, &p.root);
        }
        let fast = fast_bind();
        let cur_pixel_mask = if compute { None } else { self.pixel_mask() };
        let cur_dispatch_threads = if compute { self.dispatch_threads } else { [0; 3] };
        let mut bvh_sizes = false;
        for (stage_index, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            if t.tables.slots.is_empty() {
                self.made_scratch.clear();
            } else {
                STORES.set(t.stores);
                self.tables_planned(list, &t.tables, compute);
                STORES.set(true);
                if self.made_scratch.iter().any(|m| m.1 == u32::MAX) {
                    once!("a draw whose descriptor table found no free slots is dropped");
                    crate::descriptor::host::dynamic::dropped();
                    return false;
                }
            }
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            let size_mode = (compute && stage.is_bvh_size).then(|| {
                match self.roots_ref(true).get(3) {
                    Some(Root::Constants(words)) => words.get(2).copied().unwrap_or(0),
                    _ => 0,
                }
            });
            bvh_sizes |= writes && size_mode.is_some_and(|mode| (1..=3).contains(&mode));
            let memory = if stage.needs_memory {
                let Some(ready) = self.memory_ready(list, compute, writes && size_mode.is_none()) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                let len = dwords as usize;
                let shader_ptr = std::sync::Arc::as_ptr(&stage.shader) as usize;
                let mem_base = memory.as_ref().map(|m| m.base);
                let can_skip_eval = fast
                    && !noting
                    && stage_index < 2
                    && len <= 64
                    && self.made_scratch.len() <= 16
                    && !stage.has_view_address
                    && stage.biased_srvs_extra.is_empty()
                    && {
                        let sc = &self.pipe_cache[c].stages[stage_index];
                        sc.param == param
                            && usize::from(sc.len) == len
                            && sc.shader_ptr == shader_ptr
                            && (sc.dirty_roots & (stage.user_data_root_mask | stage.biased_srvs)) == 0
                            && sc.memory_base == mem_base
                            && sc.pixel_mask == cur_pixel_mask
                            && sc.dispatch_threads == cur_dispatch_threads
                            && usize::from(sc.made_len) == self.made_scratch.len()
                            && sc.made[..self.made_scratch.len()] == *self.made_scratch.as_slice()
                    };
                if !can_skip_eval {
                    let mut stack_values = [0u32; 64];
                    let mut heap_values = Vec::new();
                    let values: &mut [u32] = if len <= stack_values.len() {
                        &mut stack_values[..len]
                    } else {
                        heap_values.resize(len, 0);
                        &mut heap_values
                    };
                    for u in &t.host.user_data {
                        if let RootType::Other(kind) = u.root {
                            values[u.index as usize] =
                                self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                            continue;
                        }
                        let fresh = (u.root == RootType::Table).then(|| {
                            self.made_scratch
                                .iter()
                                .find(|m| m.0 == u.slot)
                                .map(|m| m.1)
                        }).flatten();
                        values[u.index as usize] = match fresh {
                            Some(offset) => offset,
                            None => self.user_value(compute, u.slot, u.root, u.dword),
                        };
                        if noting && u.root == RootType::Table {
                            self.probe_tables
                                .push((stage_index as u8, u.slot, values[u.index as usize]));
                        }
                    }
                    let mut emit_call = true;
                    if stage_index < 2 && len <= 64 {
                        let sc = &mut self.pipe_cache[c].stages[stage_index];
                        if fast
                            && sc.param == param
                            && usize::from(sc.len) == len
                            && sc.values[..len] == *values
                        {
                            emit_call = false;
                        } else {
                            sc.param = param;
                            sc.len = len as u8;
                            sc.values[..len].copy_from_slice(values);
                        }
                        sc.shader_ptr = shader_ptr;
                        sc.dirty_roots = 0;
                        sc.memory_base = mem_base;
                        sc.pixel_mask = cur_pixel_mask;
                        sc.dispatch_threads = cur_dispatch_threads;
                        if self.made_scratch.len() <= 16 {
                            sc.made_len = self.made_scratch.len() as u8;
                            sc.made[..self.made_scratch.len()]
                                .copy_from_slice(&self.made_scratch);
                        } else {
                            sc.made_len = u8::MAX;
                        }
                    }
                    if emit_call {
                        // SAFETY: an open list; `values` covers the parameter.
                        unsafe {
                            if compute {
                                l.SetComputeRoot32BitConstants(
                                    param,
                                    dwords,
                                    values.as_ptr().cast(),
                                    0,
                                );
                            } else {
                                l.SetGraphicsRoot32BitConstants(
                                    param,
                                    dwords,
                                    values.as_ptr().cast(),
                                    0,
                                );
                            }
                        }
                    }
                }
            }
            let tabled_srvs = crate::pipeline::host::bounded_root_srvs();
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        if let Some(m) = &memory
                            && self.pipe_cache[c].bind_param(param, ROOT_KIND_SRV, m.directory)
                        {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        match self.heap_buffers(list) {
                            Some(gpu) => {
                                if self.pipe_cache[c].bind_param(param, ROOT_KIND_SRV, gpu) {
                                    // SAFETY: an open list; the table lives as long
                                    // as the heap the list holds.
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && tabled_srvs;
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        if tabled
                            && !self.root_srv_table(
                                list,
                                None,
                                param,
                                compute,
                                false,
                                #[cfg(feature = "diagnostics")]
                                slot,
                            )
                        {
                            return false;
                        }
                        continue;
                    };
                    let biased = srv && stage.is_srv_biased(slot);
                    if tabled {
                        if !self.root_srv_table(
                            list,
                            Some(address),
                            param,
                            compute,
                            biased,
                            #[cfg(feature = "diagnostics")]
                            slot,
                        ) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    let kind_tag = if srv { ROOT_KIND_SRV } else { ROOT_KIND_CBV };
                    if self.pipe_cache[c].bind_param(param, kind_tag, gpu) {
                        // SAFETY: an open list; the address is in live memory.
                        unsafe {
                            match (compute, srv) {
                                (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                                (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                                (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                                (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                            }
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    if let Some(m) = &memory
                        && self.pipe_cache[c].bind_param(param, ROOT_KIND_UAV, m.faults)
                    {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                let bytes = size_mode.map(|mode| bvh_size_bytes(mode, slot));
                if !self.root_uav(
                    list,
                    address,
                    param,
                    compute,
                    writes,
                    bytes,
                    #[cfg(feature = "diagnostics")]
                    slot,
                ) {
                    return false;
                }
            }
        }
        if bvh_sizes {
            list.note_bvh_sizes();
        }
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without writable memory), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1`. With `writes`, what the shader stored
    /// is copied back into title memory when the list has run. False if
    /// the draw must be dropped.
    /// Without an exact byte count the range is inferred from the buffer
    /// size (`VICTORY_ROOT_UAV_MB` can cap it).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
        bytes: Option<u64>,
        #[cfg(feature = "diagnostics")] _slot: u8,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::asking(crate::shadow::Asker::RootUav, || crate::shadow::find(a, 1))?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let fits = |a: u64, s: &crate::shadow::Shadow| bytes.is_none_or(|len| s.left(a) >= len);
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = bytes.unwrap_or_else(|| s.left(a).min(limit));
            if len == 0 {
                return;
            }
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                s.declared_by(crate::shadow::DECLARED_ROOT);
                s.shader_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            if !fits(a, &s) {
                return false;
            }
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            if self.pipe_cache[usize::from(compute)].bind_param(param, ROOT_KIND_UAV, gpu) {
                // SAFETY: an open list; the address is in a live buffer.
                unsafe {
                    if compute {
                        list.list.SetComputeRootUnorderedAccessView(param, gpu);
                    } else {
                        list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                    }
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = self.alloc_dynamic(key.0, host, 1) else {
                    crate::descriptor::host::dynamic::dropped();
                    return false;
                };
                self.bind_made.push(BindMade::RootUav(key));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if bytes.is_some_and(|len| len != 0)
            && !shadow.as_ref().is_some_and(|(a, s)| fits(*a, s))
        {
            once!("a BVH size result has no writable title range");
            return false;
        }
        if let Some((a, s)) = &shadow {
            ready(*a, s);
            if self.tracking_live_writes && let Some(batch) = self.live_gather.as_mut() {
                let gpu = s.gpu(*a);
                let first = gpu & !15;
                let last = (gpu + s.left(*a).min(limit)).next_multiple_of(4).max(first + 4);
                // In-place mappings may alias at a different GPU address.
                if s.in_place() || !batch.note_write(first..last) {
                    self.live_gather = None;
                }
            }
        }
        let handle = host.gpu_handle(index);
        if self.pipe_cache[usize::from(compute)].bind_param(param, ROOT_KIND_TABLE, handle.ptr) {
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
        #[cfg(feature = "diagnostics")] _slot: u8,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow =
                    address.and_then(|a| crate::shadow::asking(crate::shadow::Asker::RootSrv, || crate::shadow::find_stream(a)).map(|s| (a, s)));
                let Some(index) = self.alloc_dynamic(key.0, host, 1) else {
                    crate::descriptor::host::dynamic::dropped();
                    return false;
                };
                self.bind_made.push(BindMade::RootSrv(key));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        if self.pipe_cache[usize::from(compute)].bind_param(param, ROOT_KIND_TABLE, handle.ptr) {
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        if !list.take_heap_buffers_once() {
            return Some(gpu);
        }
        // VIcky (`VICTORY_COPY_DEST_KEEP`, `crate::copykeep`): the levels kept
        // of textures an upload landed over after the title's copy are copied
        // back by this list (off: nothing).
        if crate::copykeep::on() {
            crate::copykeep::restore_due(list);
        }
        // VIcky (`VICTORY_TABLES_LEFT=check`): the list's shaders pick buffers
        // from the whole heap (counted at its submission with the slots the
        // switch would have left stale then).
        if left::checking() {
            list.note_left_picks();
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        // VIcky (`VICTORY_HEAP_PASS_BESIDE=1`): the pass over buffer views
        // runs on a thread of ours (`heap_pass` says how the order is
        // kept). This thread takes its slots, leaves a step in the list
        // where its refreshes go, and goes on to the pass over textures;
        // the frame's other lists that ask wait for it at their submission.
        if heap_pass::beside() {
            let run = match heap_pass::turn(frame) {
                heap_pass::Turn::Wait(pass) => {
                    list.after_heap_pass(&pass);
                    return Some(gpu);
                }
                heap_pass::Turn::Run(run) => run,
            };
            let started = std::time::Instant::now();
            // VIcky (`VICTORY_MIRROR_TRY`): slots copied while the heap's
            // lock was held are noted before the pass takes its slots, as
            // when they were made at the call.
            host.drain_deferred(false);
            heap_pass::start(list, heap, host, frame, run, false);
            if !Self::settled_world_textures_done(frame) {
                let textures_began = std::time::Instant::now();
                self.heap_textures(list, heap, host);
                HEAP_PASS_PARTS[0].fetch_add(textures_began.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
            HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            return Some(gpu);
        }
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        if FRAME.load(Ordering::Relaxed) == frame || FRAME.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        // (As above.)
        host.drain_deferred(false);
        let made = heap_pass::in_place(list, heap, host, frame);
        if !Self::settled_world_textures_done(frame) {
            let textures_began = std::time::Instant::now();
            self.heap_textures(list, heap, host);
            HEAP_PASS_PARTS[0].fetch_add(textures_began.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        heap_pass::said(made, started);
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    /// VIcky (`VICTORY_SLOT_AUDIT`, `VICTORY_BAKE_SYNC`, `VICTORY_POOL_RETRY`,
    /// [`slot_audit`]): with one of them, around that pass at the bake draws
    /// and in the audit's frame windows.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        if !compute && slot_audit::wanted() {
            self.audited_draw(list, p, || self.early_textures_pass(list, p, compute));
        } else {
            self.early_textures_pass(list, p, compute);
        }
    }

    /// [`State::early_textures`]' pass itself.
    fn early_textures_pass(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        // VIcky (`VICTORY_BAKE_VERIFY`, `VICTORY_BAKE_SOURCES`, `crate::texbake`):
        // the bake draws are found for them too.
        let (verify, sources) = (crate::texbake::verify_on(), crate::texbake::sources_on());
        if compute || (early_ms == 0 && bake_ms == 0 && !verify && !sources) {
            return;
        }
        let bake = (bake_ms > 0 || verify || sources) && p.is_bake_ps;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        static AT_ONCE_RUNS: AtomicU64 = AtomicU64::new(0);
        static AT_ONCE_MAX: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
            std::env::var("VICTORY_TEXTURES_AT_ONCE_MAX")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(2)
        });
        let at_once_max = *AT_ONCE_MAX;
        let frame = crate::frame::current();
        let first = FRAME.load(Ordering::Relaxed) != frame && FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
            AT_ONCE_RUNS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        // (With the verify, every bake draw: its drain has no time span.)
        let budget = if bake && (left > 0 || verify) {
            // What a bake may read must be there now: up to 2 GiB.
            (left.max(1), 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else if early_ms > 0
            && (frame < 240
                || HEAP_TEXTURES_QUEUE[1].load(Ordering::Relaxed) >= 4096
                || HEAP_TEXTURES_WAITING.load(Ordering::Relaxed) > 0)
            && crate::descriptor::textures_at_once()
            && AT_ONCE_RUNS.load(Ordering::Relaxed) < at_once_max
            && crate::descriptor::take_textures_at_once()
        {
            AT_ONCE_RUNS.fetch_add(1, Ordering::Relaxed);
            (early_ms.min(4).max(1), 32 << 20)
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && (left > 0 || verify);
        let budget = if !bake && first && frame >= 240 && HEAP_TEXTURES_WAITING.load(Ordering::Relaxed) == 0 {
            (budget.0.min(Self::world_texture_ms()), budget.1)
        } else {
            budget
        };
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        // (VIcky, `VICTORY_SLOT_AUDIT`: the pass's bake draw number, for its line.)
        if bake {
            slot_audit::numbered(n);
        }
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        // VIcky (`crate::texbake`): the bake draw's candidate sources
        // (`VICTORY_BAKE_SOURCES`), and the settle and verify before its
        // pass (`VICTORY_BAKE_VERIFY`), whose pass is then the drain.
        let check = if bake && (verify || sources) {
            let candidates = if sources { self.bake_sources(p, heap) } else { Vec::new() };
            crate::texbake::before_pass(heap, host, frame, n, candidates)
        } else {
            None
        };
        PASS_BUDGET.set(Some(budget));
        BAKE_DRAIN.set(bake && verify);
        if bake {
            crate::resource::with_bake_fallback(|| self.heap_textures(list, heap, host));
        } else {
            self.heap_textures(list, heap, host);
        }
        BAKE_DRAIN.set(false);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            if let Some(check) = check {
                crate::texbake::after_pass(check, host, list, frame);
            }
            // VIcky (`VICTORY_TEXTURE_AUDIT`): the queue as this bake draw
            // finds it, and the first ones walk the textures' memory.
            crate::texexact::audit::bake(heap, host, frame, n);
        } else if first
            && frame >= 240
            && HEAP_TEXTURES_QUEUE[1].load(Ordering::Relaxed) < 4096
            && HEAP_TEXTURES_WAITING.load(Ordering::Relaxed) == 0
        {
            SETTLED_TEXTURES_FRAME.store(frame, Ordering::Relaxed);
        }
    }

    fn world_texture_ms() -> u64 {
        static SETTLED_SPAN_MS: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
            std::env::var("VICTORY_WORLD_TEXTURE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8)
        });
        *SETTLED_SPAN_MS
    }

    /// Settled-world frame number in which `early_textures_pass` already ran
    /// a non-bake pass with no cold-load backlog, so `heap_buffers` does not
    /// milliseconds later on a critical-path recording thread.
    fn settled_world_textures_done(frame: u64) -> bool {
        SETTLED_TEXTURES_FRAME.load(Ordering::Relaxed) == frame
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        crate::descriptor::clear_textures_at_once();
        // VIcky (`VICTORY_MIRROR_TRY`): slots copied while the heap's lock
        // was held are queued before the pass takes its due slots, as when
        // they were made at the call.
        host.drain_deferred(false);
        // VIcky ([`crate::descriptor::host::view_fixes`]): the heap map's pool
        // for the five-second line, once a second.
        host.pool_seen();
        /// Bytes of texture memory staged per frame.
        // `VICTORY_TEXTURE_STAGE_MB` raises it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let per_frame: u64 = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(192)
        }) << 20;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        static FRAME_TEX_US: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first_in_frame = FRAME.load(Ordering::Relaxed) != frame && FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first_in_frame {
            SPENT.store(0, Ordering::Relaxed);
            FRAME_TEX_US.store(0, Ordering::Relaxed);
        }
        // VIcky (`texture_chunk::Phase`): the pass's phases, on the queue's
        // five-second line.
        texture_chunk::passed();
        let prelude = std::time::Instant::now();
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room();
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        // Whether a texture may be made in the PC's memory instead of refused
        // ([`crate::resource::pc_room`]).
        let mut pc_left = if room {
            0
        } else {
            crate::resource::pc_room_bytes(crate::host::host().and_then(|h| h.video_memory()))
        };
        let bake_fallback = crate::resource::bake_allow_committed();
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        let drain = BAKE_DRAIN.get();
        if !room && !drain {
            SETTLED_TEXTURES_FRAME.store(frame, Ordering::Relaxed);
        }
        if first_in_frame || drain {
            // Room again: the slots held back while the card was full are due
            // now (`full_card_pass`).
            if room {
                host.texture_slots_room(frame);
            }
            // VIcky (`VICTORY_TEXTURE_EXACT`, `VICTORY_TEXTURE_AUDIT`,
            // `crate::texexact`): the prints of the last submissions' uploads go
            // to their slots' checked entries (part B), and the turn of parts D
            // and E and of the audit.
            host.texture_slots_exact(frame);
            crate::texexact::tick(heap, host, frame);
            // Slots whose texture's memory the runtime mapped, unmapped or
            // wrote since the last pass are due again.
            host.texture_slots_remapped(frame);
            // VIcky (`VICTORY_STALE_SLOTS`): some uploaded slots looked at
            // against their memory, once a frame.
            crate::texstale::sweep(heap, host, frame);
            // Levels on demand: the slots of textures whose first level with
            // memory changed since the last pass are made again from it.
            host.texture_views_remade();
            // And with room, the textures whose upload left a held level
            // without the card's memory are uploaded again.
            if room {
                host.texture_slots_waiting(frame);
            }
        }
        texture_chunk::phase(Phase::Prelude, prelude.elapsed().as_micros() as u64, 1);
        let mut seen: std::collections::HashSet<(u32, u64)> = std::collections::HashSet::new();
        let (due, census) = texture_chunk::timed(Phase::Snapshot, || {
            let (due, census) = host.texture_slots_due(frame, if drain { 0 } else { 4096 });
            (if drain { Self::drain_due(heap, host, frame, &mut seen) } else { due }, census)
        });
        HEAP_TEXTURES_WAITING.store(host.texture_slots_held_len(), Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        // (`VICTORY_RELOOK_MS`: target relook cycle in milliseconds.)
        let most = crate::descriptor::host::fair_due::most(took);
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let catchup_active = catchup
            && ((frame < 240 && due.len() >= 1024)
                || due.len() >= 4096
                || HEAP_TEXTURES_WAITING.load(Ordering::Relaxed) >= 256);
        let (per_frame, span) = if catchup_active { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let settled_world = !drain && !catchup_active && (!room || frame >= 240);
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None if settled_world => {
                let cap_us = Self::world_texture_ms().saturating_mul(1000);
                let rem_us = cap_us.saturating_sub(FRAME_TEX_US.load(Ordering::Relaxed));
                (std::time::Duration::from_micros(rem_us), per_frame)
            }
            None => (span, per_frame),
        };
        let began = std::time::Instant::now();
        // VIcky (`VICTORY_TEXTURE_PASS_CHUNK`, [`texture_chunk`]): the due
        // slots a chunk at a time, those to be made made under one lock of
        // the heap's slot state; without it one slot at a time, as before.
        let chunked = texture_chunk::on();
        let take = if chunked { texture_chunk::CHUNK } else { 1 };
        // The slots to be made (title slot, write, mapped in part, handle),
        // and their views once made.
        let mut ready: Vec<(u32, u64, Option<u64>, Option<u64>)> = Vec::with_capacity(take);
        let mut views: Vec<Option<View>> = Vec::with_capacity(take);
        // VIcky (`VICTORY_BAKE_VERIFY`): the drain's rounds, until one uploads
        // nothing; without it one round, as before.
        let (uploads_before, bytes_before) =
            (HEAP_TEXTURES.load(Ordering::Relaxed), HEAP_TEXTURE_BYTES.load(Ordering::Relaxed));
        let (mut rounds, mut stopped, mut next) = (0u32, false, due);
        let mut capped_out = false;
        loop {
            rounds += 1;
            let round_bytes = HEAP_TEXTURE_BYTES.load(Ordering::Relaxed);
            let mut due = std::mem::take(&mut next).into_iter();
            let mut pre_batch: Vec<(u32, u64)> = Vec::new();
            loop {
                if SPENT.load(Ordering::Relaxed) >= bytes_at_most || (!drain && began.elapsed() >= span) {
                    capped_out = true;
                    break;
                }
                let can_pc = pc_left > 0 || bake_fallback;
                if chunked && !drain {
                    pre_batch.clear();
                    pre_batch.extend(due.by_ref().take(take * 8));
                    if pre_batch.is_empty() {
                        break;
                    }
                    let looking = std::time::Instant::now();
                    type ChunkLook = (Vec<(u32, u64, Option<u64>, Option<u64>)>, u32, usize, bool);
                    let chunk_outs: Vec<ChunkLook> = if pre_batch.len() >= take * 2 {
                        let heap_addr = std::ptr::from_ref(heap) as usize;
                        let host_addr = std::ptr::from_ref(host) as usize;
                        let slots_out: std::sync::Arc<Vec<std::sync::Mutex<Option<ChunkLook>>>> =
                            std::sync::Arc::new(
                                pre_batch
                                    .chunks(take)
                                    .map(|_| std::sync::Mutex::new(None))
                                    .collect(),
                            );
                        let jobs: Vec<Box<dyn FnOnce() + Send>> = pre_batch
                            .chunks(take)
                            .enumerate()
                            .map(|(ci, slice)| {
                                let items: Vec<(u32, u64)> = slice.to_vec();
                                let slots_out = slots_out.clone();
                                Box::new(move || {
                                    // SAFETY: `wide_run` synchronously joins all jobs before
                                    // returning while `heap` and `host` remain live in frame.
                                    let heap_ref = unsafe { &*(heap_addr as *const crate::descriptor::Heap) };
                                    // SAFETY: `wide_run` joins all worker jobs before returning, so `host` outlives `host_addr`.
                                    let host_ref = unsafe { &*(host_addr as *const crate::descriptor::host::HostHeap) };
                                    let mut local_ready = Vec::with_capacity(items.len());
                                    let (mut local_refused, mut local_looked, mut local_stop) = (0u32, 0usize, false);
                                    for (index, write) in items {
                                        local_looked += 1;
                                        match Self::texture_look(
                                            heap_ref,
                                            host_ref,
                                            (index, write),
                                            (frame, most, room, can_pc),
                                            &mut local_refused,
                                        ) {
                                            Look::Skip => {}
                                            Look::Stop => {
                                                local_stop = true;
                                                break;
                                            }
                                            Look::Go(partly) => {
                                                local_ready.push((index, write, partly, heap_ref.handle(index)));
                                            }
                                        }
                                    }
                                    *slots_out[ci].lock().unwrap_or_else(|e| e.into_inner()) =
                                        Some((local_ready, local_refused, local_looked, local_stop));
                                }) as Box<dyn FnOnce() + Send>
                            })
                            .collect();
                        crate::shadow::wide_run(jobs);
                        slots_out
                            .iter()
                            .filter_map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take())
                            .collect()
                    } else {
                        let mut local_ready = Vec::with_capacity(pre_batch.len());
                        let (mut local_refused, mut local_looked, mut local_stop) = (0u32, 0usize, false);
                        for &(index, write) in &pre_batch {
                            local_looked += 1;
                            match Self::texture_look(
                                heap,
                                host,
                                (index, write),
                                (frame, most, room, can_pc),
                                &mut local_refused,
                            ) {
                                Look::Skip => {}
                                Look::Stop => {
                                    local_stop = true;
                                    break;
                                }
                                Look::Go(partly) => local_ready.push((index, write, partly, heap.handle(index))),
                            }
                        }
                        vec![(local_ready, local_refused, local_looked, local_stop)]
                    };
                    let total_looked: u64 = chunk_outs.iter().map(|c| c.2 as u64).sum();
                    texture_chunk::phase(Phase::Look, looking.elapsed().as_micros() as u64, total_looked);
                    let mut batch_stop = false;
                    let batch_short = pre_batch.len() < take * 8;
                    for (chunk_ready, chunk_refused, _, chunk_stop) in chunk_outs {
                        if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() >= span {
                            capped_out = true;
                            break;
                        }
                        refused = u32::saturating_add(refused, chunk_refused);
                        ready.clear();
                        ready.extend(chunk_ready);
                        if !ready.is_empty() {
                            let _in_pc = (!room && (pc_left > 0 || bake_fallback)).then(crate::resource::InPc::new);
                            let making = std::time::Instant::now();
                            let _ = crate::descriptor::host::view_fixes::take_refused();
                            let slots: Vec<(u32, u64)> =
                                ready.iter().filter_map(|&(index, _, _, handle)| Some((index, handle?))).collect();
                            let mut made = if slots.is_empty() {
                                Vec::new()
                            } else {
                                let mut lookups: Vec<crate::descriptor::host::Lookups> =
                                    slots.iter().map(|_| crate::descriptor::host::Lookups::each()).collect();
                                host.mirror_chunk_pass(&slots, &mut lookups, true)
                            }
                            .into_iter();
                            texture_chunk::made(slots.len(), true);
                            views.clear();
                            views.extend(ready.iter().map(|&(.., handle)| handle.and_then(|_| made.next().flatten())));
                            texture_chunk::phase(Phase::Mirror, making.elapsed().as_micros() as u64, ready.len() as u64);
                            let no_pool = crate::descriptor::host::view_fixes::take_refused();
                            let applying = std::time::Instant::now();
                            let uploads = ready.len() as u64;
                            for ((index, write, partly, _), view) in ready.drain(..).zip(views.drain(..)) {
                                if no_pool.contains(&index) {
                                    host.texture_slot_retry(
                                        index,
                                        write,
                                        crate::descriptor::host::view_fixes::retry_due(frame),
                                    );
                                    continue;
                                }
                                let spending = (&SPENT, &mut since_asked, &mut room, &mut pc_left);
                                if !Self::texture_upload(list, host, (index, write, partly), view, frame, spending) {
                                    return;
                                }
                            }
                            texture_chunk::phase(Phase::Apply, applying.elapsed().as_micros() as u64, uploads);
                        }
                        if chunk_stop || refused > 1024 {
                            batch_stop = true;
                            break;
                        }
                    }
                    if batch_stop {
                        stopped = true;
                        crate::texbake::stopped(refused, drain, frame);
                    }
                    if capped_out || batch_stop || batch_short {
                        break;
                    }
                    continue;
                }
                let (mut looked, mut stop) = (0, false);
                let looking = std::time::Instant::now();
                for (index, write) in due.by_ref().take(take) {
                    looked += 1;
                    match Self::texture_look(heap, host, (index, write), (frame, most, room, can_pc), &mut refused) {
                        Look::Skip => {}
                        Look::Stop => {
                            stop = true;
                            break;
                        }
                        Look::Go(partly) => ready.push((index, write, partly, heap.handle(index))),
                    }
                }
                texture_chunk::phase(Phase::Look, looking.elapsed().as_micros() as u64, looked as u64);
                let _in_pc = (!room && (pc_left > 0 || bake_fallback)).then(crate::resource::InPc::new);
                let making = std::time::Instant::now();
                let _ = crate::descriptor::host::view_fixes::take_refused();
                if chunked {
                    let slots: Vec<(u32, u64)> =
                        ready.iter().filter_map(|&(index, _, _, handle)| Some((index, handle?))).collect();
                    let mut made = if slots.is_empty() {
                        Vec::new()
                    } else {
                        let mut lookups: Vec<crate::descriptor::host::Lookups> =
                            slots.iter().map(|_| crate::descriptor::host::Lookups::each()).collect();
                        host.mirror_chunk_pass(&slots, &mut lookups, true)
                    }
                    .into_iter();
                    texture_chunk::made(slots.len(), true);
                    views.extend(ready.iter().map(|&(.., handle)| handle.and_then(|_| made.next().flatten())));
                } else {
                    texture_chunk::made(ready.len(), false);
                    views.extend(
                        ready
                            .iter()
                            .map(|&(index, _, _, handle)| handle.and_then(|handle| host.mirror(index, handle, true))),
                    );
                }
                texture_chunk::phase(Phase::Mirror, making.elapsed().as_micros() as u64, ready.len() as u64);
                let no_pool = crate::descriptor::host::view_fixes::take_refused();
                let applying = std::time::Instant::now();
                let uploads = ready.len() as u64;
                for ((index, write, partly, _), view) in ready.drain(..).zip(views.drain(..)) {
                    if no_pool.contains(&index) {
                        host.texture_slot_retry(index, write, crate::descriptor::host::view_fixes::retry_due(frame));
                        continue;
                    }
                    let spending = (&SPENT, &mut since_asked, &mut room, &mut pc_left);
                    if !Self::texture_upload(list, host, (index, write, partly), view, frame, spending) {
                        return;
                    }
                }
                texture_chunk::phase(Phase::Apply, applying.elapsed().as_micros() as u64, uploads);
                if stop {
                    stopped = true;
                    crate::texbake::stopped(refused, drain, frame);
                }
                if stop || looked < take {
                    break;
                }
            }
            if !drain {
                break;
            }
            let cap = SPENT.load(Ordering::Relaxed) >= bytes_at_most;
            let round = HEAP_TEXTURE_BYTES.load(Ordering::Relaxed).saturating_sub(round_bytes);
            if round == 0 || cap || stopped || rounds >= crate::texbake::DRAIN_ROUNDS {
                let uploads = HEAP_TEXTURES.load(Ordering::Relaxed).saturating_sub(uploads_before);
                let bytes = HEAP_TEXTURE_BYTES.load(Ordering::Relaxed).saturating_sub(bytes_before);
                crate::texbake::drained(crate::texbake::Drained { rounds, uploads, bytes, cap, stopped });
                break;
            }
            // What the round's time let in (slots copied under the heap's
            // lock, memory mapped or written meanwhile): the next round.
            host.drain_deferred(false);
            host.texture_slots_remapped(frame);
            next = Self::drain_due(heap, host, frame, &mut seen);
        }
        let pass_us = began.elapsed().as_micros() as u64;
        FRAME_TEX_US.fetch_add(pass_us, Ordering::Relaxed);
        if !drain && !stopped && !capped_out {
            SETTLED_TEXTURES_FRAME.store(frame, Ordering::Relaxed);
        }
        texture_chunk::pass(pass_us);
    }

    /// VIcky (`VICTORY_BAKE_VERIFY`): the drain's next slots: every queued
    /// slot (`HostHeap::texture_slots_due_all`) not handed out by this drain
    /// already as that write (`seen`), and whose memory is mapped if it is a
    /// placed texture (one whose memory is not mapped would only be put off
    /// further).
    fn drain_due(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        seen: &mut std::collections::HashSet<(u32, u64)>,
    ) -> Vec<(u32, u64)> {
        let mut due = host.texture_slots_due_all(frame, true);
        // (VIcky, `VICTORY_POOL_PIN`: the bake's wait drains its own slots alone.)
        bake_uploads::only(&mut due);
        due.retain(|&(index, write)| {
            !seen.contains(&(index, write))
                && match heap.handle(index).and_then(crate::descriptor::view) {
                    Some(View::Placed(false, resource, desc)) => {
                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        let len = crate::resource::placed_bytes(&resource).unwrap_or(1);
                        crate::texture::mapped_bytes(address as *const u8, len as usize) > 0
                    }
                    _ => true,
                }
        });
        seen.extend(due.iter().copied());
        due
    }

    /// For [`State::heap_textures`]: the looks at due title slot `index`
    /// (as handed out with `write`) before its view is made, which settle
    /// a slot with nothing to upload now. `Go` with the bytes of a placed
    /// texture mapped in part (`None`: all of it, or not a placed texture);
    /// `Stop`: the card has no room and the pass has refused enough.
    fn texture_look(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        (index, write): (u32, u64),
        (frame, most, room, pc_room): (u64, u64, bool, bool),
        refused: &mut u32,
    ) -> Look {
        // A placed texture whose memory is not mapped (not streamed in
        // yet, or streamed out again: the heap keeps tens of thousands
        // of such views) gets no host texture; looked at again soon (a
        // title writes a texture's view before its pages are mapped,
        // and the pass runs early in a frame). One of which some is
        // mapped (a texture streaming in: its smaller mips lie at the
        // start of its memory and arrive first) is uploaded with what
        // is there, and again when more is. (It was uploaded again
        // every 120 frames, changed or not; and asked by its first
        // page alone, one whose first page is the one missing counted
        // as not there.)
        // A slot uploaded whole is looked at again a few times
        // (`RECHECK_FRAMES`): the title writes a texture's view, and
        // may fill the texture's memory itself only afterwards, with
        // no descriptor write and nothing from the runtime to tell of
        // it. The host copy then kept what the memory held at the
        // first look for the rest of the run. The look reads 48 KiB
        // (and with `VICTORY_HEAP_RECHECK_MIPS=1` the start of every mip,
        // `texture::fingerprint`); only a changed texture is uploaded again.
        // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
        // VIcky (`VICTORY_RECHECK_PARTLY=1`): a slot uploaded in part is
        // asked its fingerprint too (within a budget a frame); changed, it
        // is uploaded although no more of it is mapped.
        let handle_opt = heap.handle(index);
        let view_opt = handle_opt.and_then(crate::descriptor::view);
        let tabled_resource = match &view_opt {
            Some(View::Shader(object, _)) => Some(*object as This),
            Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                crate::resource::placed_known(address, resource)
            }
            _ => None,
        };
        if let Some(res) = tabled_resource
            && crate::texture::is_staged(res)
        {
            if let Some(h) = handle_opt
                && host.slot_made_and_kept_shared(index, h)
            {
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, None);
                crate::texstale::forget(index);
                return Look::Skip;
            }
            return Look::Go(None);
        }
        if let Some(res) = tabled_resource
            && crate::resource::buffer_bytes(res).is_none()
            && !crate::resource::title_fills(res)
        {
            match crate::pickown::look(res, room) {
                Some(crate::pickown::Seen::Serve) => return Look::Go(None),
                Some(crate::pickown::Seen::Hold) => {
                    host.texture_slot_held(index, write, frame + most);
                    return Look::Skip;
                }
                None => {
                    if matches!(view_opt, Some(View::Shader(..)))
                        || handle_opt.is_some_and(|h| host.slot_made_and_kept_shared(index, h))
                    {
                        host.texture_slot_done(index, write, None);
                        return Look::Skip;
                    }
                    return Look::Go(None);
                }
            }
        }
        let mut part_changed = false;
        if let Some(((at, len, print, looks, uploaded), mips, part)) = host.texture_slot_checked(index) {
            let mips_read = mips.as_deref().unwrap_or_default();
            // (Without the switch a slot in part with a fingerprint, one
            // uploaded whole before, is looked at as before. VIcky,
            // `VICTORY_TEXTURE_EXACT` part B: such slots have one too.)
            // (VIcky: timed, `texture_chunk::Phase::Print`.)
            let print_now = || texture_chunk::timed(Phase::Print, || crate::texture::fingerprint(at, len, mips_read));
            if part > 0 && (crate::texstale::recheck_partly() || crate::texexact::part(crate::texexact::Part::B)) {
                if !crate::texstale::partly_budget(frame) {
                    crate::texstale::PARTLY[3].fetch_add(1, Ordering::Relaxed);
                } else if print_now() == print {
                    crate::texstale::PARTLY[1].fetch_add(1, Ordering::Relaxed);
                } else {
                    crate::texstale::PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    part_changed = true;
                }
            } else if print_now() == print {
                HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                if looks == RECHECK_EVERY_LOOK {
                    HEAP_TEXTURES_RECHECKED_EVERY[0].fetch_add(1, Ordering::Relaxed);
                }
                // The schedule's next look; once it is through, every so
                // many frames for as long as the slot shows the texture
                // (`recheck_every`), or never again. VIcky
                // (`VICTORY_ALIAS_RECHECK_EVERY`, after Kitty6 ae3cce8): a
                // texture whose pages the title shows at another address too
                // is looked at again every so many frames for good.
                // VIcky (`VICTORY_PICKED_MAKE_OWN=1`, `crate::pickown`): a
                // texture the host owns that the pass uploads title memory
                // into, every few frames until the card writes it.
                let next = crate::pickown::look_again(heap, index, frame)
                    .or_else(|| next_recheck(looks, frame, recheck_every()))
                    .or_else(|| crate::texalias::recheck_every(at, len).and_then(|every| next_recheck(looks, frame, every)));
                match next {
                    Some((due, looks)) => {
                        host.texture_slot_recheck(index, write, due, (at, len), mips, print, looks, uploaded)
                    }
                    None => host.texture_slot_done(index, write, None),
                }
                return Look::Skip;
            } else {
                if looks == RECHECK_EVERY_LOOK {
                    HEAP_TEXTURES_RECHECKED_EVERY[1].fetch_add(1, Ordering::Relaxed);
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    tracing::warn!(
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
        }
        let mut partly = None;
        // VIcky (`VICTORY_BAKE_VERIFY`): the drain before a bake draw holds
        // nothing for a write (its settle waited for them already).
        let drain = BAKE_DRAIN.get();
        if let Some(View::Placed(false, resource, desc)) = &view_opt {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let len = crate::resource::placed_bytes(resource).unwrap_or(1);
            let mapped =
                texture_chunk::timed(Phase::Mapped, || crate::texture::mapped_bytes(address as *const u8, len as usize));
            if mapped == 0 {
                HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                // Streamed out: what the slot showed is let go.
                host.texture_slot_gone(index);
                host.texture_slot_later(index, write, frame, most);
                return Look::Skip;
            }
            // VIcky (`VICTORY_DS_HOLD=1`): a DirectStorage write is under
            // way into this memory. Uploaded now, the host copy would take
            // what the pages held before it (a recycled block's last
            // texture, or zeros), and nothing would upload it again: held
            // for a frame instead, a bounded number of times
            // (`texstale::DS_HOLD_MOST`), and uploaded once the write is
            // done.
            if !drain
                && crate::texstale::ds_hold()
                && texture_chunk::timed(Phase::Pending, || {
                    crate::texstale::write_pending(address, address.saturating_add(len))
                })
            {
                if host.texture_slot_ds_hold(index, write, frame + 1, crate::texstale::DS_HOLD_MOST) {
                    crate::texstale::HOLD[1].fetch_add(1, Ordering::Relaxed);
                    return Look::Skip;
                }
                crate::texstale::HOLD[2].fetch_add(1, Ordering::Relaxed);
            }
            // VIcky (`VICTORY_TEXTURE_EXACT` part D): memory of it mapped and
            // not written since (a block the title has DirectStorage fill
            // after it maps it), or under a DirectStorage write: uploaded
            // now, the host copy would take the pages' previous bytes. The
            // slot keeps its previous host copy and is looked at next frame,
            // for at most `texexact::HOLD_MS` after the map or the write's
            // start.
            if !drain
                && crate::texexact::part(crate::texexact::Part::D)
                && texture_chunk::timed(Phase::Pending, || {
                    crate::texexact::not_ready(address, address.saturating_add(len))
                })
            {
                host.texture_slot_not_ready(index, write, frame + 1);
                crate::texexact::count(crate::texexact::N::DPass, 1);
                return Look::Skip;
            }
            if mapped < len {
                if mapped <= host.texture_slot_mapped(index) && !part_changed {
                    HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                    host.texture_slot_later(index, write, frame, most);
                    return Look::Skip;
                }
                if !crate::texture::committed(address as *const u8, 1) {
                    HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                }
                partly = Some(mapped);
            }
        }
        // A texture object the host renders to or writes holds the
        // host's own contents: nothing to bring up to date, and this
        // pass is no use of it (its host copy is made when something
        // uses it, and its slots then: `descriptor::make_waiting`).
        // VIcky (`VICTORY_PICKED_MAKE_OWN`, `crate::pickown`): one with no
        // host copy is made here (held while the card has no room), and
        // served by `texture_upload`: zeroed, or given title memory until
        // the card writes it. Shaders that reach it only by index read a
        // null slot otherwise, for the run.
        // From here on a host texture is made: not without room. The
        // slot stays due.
        // Not so a slot already made from this very view: its host
        // texture exists, and uploading it again takes none of the
        // card's memory. It was refused all the same, so a texture the
        // title filled after its first upload kept its empty host copy
        // from the moment the card reached the line, which is the first
        // world frame in eight launches of nine: the same slots were
        // found changed again at every pass and never uploaded (run
        // 179: 33,000 such findings), and the main character's face
        // had its colour only in the launches that entered the world
        // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
        // before.
        if !room {
            let has_its_texture = reupload_when_full()
                && handle_opt.is_some_and(|handle| host.texture_slot_made_from(index, handle));
            // In the PC's memory instead of refused ([`crate::resource::textures_in_pc`]):
            // the card reads it over the bus, slower to sample, not black.
            let in_pc = !has_its_texture && pc_room;
            if !has_its_texture && !in_pc {
                *refused += 1;
                if full_card_pass() {
                    // Held back for the frames of about four seconds
                    // (`most`), or until the card has room; the pass
                    // goes on, within a count that bounds one pass.
                    host.texture_slot_held(index, write, frame + most);
                    if *refused > 1024 {
                        return Look::Stop;
                    }
                } else if *refused > 256 {
                    return Look::Stop;
                }
                return Look::Skip;
            }
            let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_multiple_of(500) {
                tracing::info!(
                    so_far = n,
                    slot = index,
                    "a texture already on the card is brought up to date although the card has no room for new ones"
                );
            }
        }
        Look::Go(partly)
    }

    /// For [`State::heap_textures`]: due title slot `index` (as handed out
    /// with `write`), its view made (`view`), uploaded into `list` if it is
    /// a texture the title fills; `partly` as [`State::texture_look`]
    /// gave. `spending`: the pass's bytes so far, its bytes since the card
    /// was last asked for room, and whether it has room. False if the host
    /// device went: the pass ends.
    fn texture_upload(
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        (index, write, partly): (u32, u64, Option<u64>),
        view: Option<View>,
        frame: u64,
        (spent, since_asked, room, pc_left): (&AtomicU64, &mut u64, &mut bool, &mut u64),
    ) -> bool {
        let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
        let resource = match placed.as_ref().or(view.as_ref()) {
            Some(&View::Shader(resource, _)) => resource as This,
            _ => {
                host.texture_slot_done(index, write, None);
                return true;
            }
        };
        let title_fills = crate::resource::host_resource(resource).is_some_and(crate::texture::title_written);
        if !title_fills {
            // a render target, a depth or unordered access texture: the host's own
            // (VIcky, `VICTORY_PICKED_MAKE_OWN`: zeroed or uploaded into if the
            // pass made it, `crate::pickown::serve`, which settles the slot)
            if !crate::pickown::serve(list, host, (index, write), resource, frame) {
                host.texture_slot_done(index, write, None);
            }
            return true;
        }
        // A texture that has a staging buffer now is one draws read
        // through a table: they upload it, and check it at every
        // submission that samples it.
        if crate::texture::is_staged(resource) {
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it and check it at every submission
            // that samples it. Remove from `TextureQueue` instead of passing
            // `partly` (`frame + 1`) so partly-mapped tabled slots do not spin
            // through `heap_textures` every frame.
            HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
            host.texture_slot_done(index, write, None);
            crate::texstale::forget(index);
            return true;
        }
        // (Read as a table entry of a texture a shader samples. VIcky: the
        // pass's own, which `texture_look` held already under a
        // DirectStorage write, `crate::texture::PassUpload`.)
        if let Some(view) = &view {
            let _pass = crate::texture::PassUpload::enter();
            // (VIcky: timed, `texture_chunk::Phase::Copy`.)
            texture_chunk::timed(Phase::Copy, || readable(list, ResourceType::Srv, view));
        }
        // A texture view the host refuses removes the device: name it.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !GONE.load(Ordering::Relaxed)
            && let Some(why) = crate::descriptor::host::device_removed()
        {
            GONE.store(true, Ordering::Relaxed);
            let text: String = format!("{view:?}").chars().take(300).collect();
            tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
            crate::host::log_removal_context();
            return false;
        }
        let (bytes, whole) = crate::texture::staged(resource).unwrap_or((0, true));
        let again = match partly {
            Some(mapped) => Some((frame + 1, mapped)),
            None => (!whole).then_some((frame + 120, 0)),
        };
        if again.is_some() {
            HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
        }
        // Uploaded: the list holds the staging buffer until it has run;
        // a table read, or the next look at a texture not all mapped
        // yet, makes it anew. (Kept for those until now: every partly
        // streamed texture of the heap held a staging buffer of its full
        // size for good.)
        // VIcky: a placed texture uploaded in part is looked at again with
        // its fingerprint too (`VICTORY_RECHECK_PARTLY=1`, every mip read);
        // and `VICTORY_STALE_SLOTS` watches what each upload took.
        // VIcky (`VICTORY_TEXTURE_EXACT` part B): every upload notes its
        // fingerprint, with every mip read, and its staging's detiling at
        // submission puts the print of the bytes it took in their place
        // (`crate::texture::pass_slot`, `HostHeap::texture_slots_exact`).
        let exact = crate::texexact::part(crate::texexact::Part::B);
        let partly_recheck = partly.is_some() && (crate::texstale::recheck_partly() || exact);
        let recheck = heap_recheck() && (again.is_none() || partly_recheck);
        let watch = crate::texstale::stale_slots() > 0;
        let memory = if recheck || watch {
            crate::texture::staged_memory(resource, partly_recheck || exact, watch)
        } else {
            None
        };
        if exact && recheck {
            crate::texture::pass_slot(resource, index, write);
        }
        crate::texture::unstage(resource);
        spent.fetch_add(bytes, Ordering::Relaxed);
        if !*room {
            *pc_left = pc_left.saturating_sub(bytes);
        }
        *since_asked += bytes;
        if *since_asked >= 32 << 20 {
            *since_asked = 0;
            *room = crate::resource::room();
            *pc_left = if *room {
                0
            } else {
                crate::resource::pc_room_bytes(crate::host::host().and_then(|h| h.video_memory()))
            };
        }
        HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
        HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
        if watch && let Some(m) = &memory {
            crate::texstale::uploaded(index, m.at, m.len, &m.spans, frame);
        }
        match (memory.filter(|_| recheck), again) {
            // Whole and uploaded: looked at again (see above).
            (Some(m), None) => {
                // VIcky (`VICTORY_PACKED_LEVELS=1`, `crate::miplevels`): of
                // its own bytes only, up to where the
                // next texture starts inside it. (Not with part B, whose
                // print of the detiled bytes is of the whole texture.)
                let len = if exact { m.len } else { crate::miplevels::own_len(m.at, m.len) };
                let print = crate::texture::fingerprint(m.at, len, m.mips.as_deref().unwrap_or_default());
                host.texture_slot_recheck(index, write, frame + RECHECK_FRAMES[0], (m.at, len), m.mips, print, 0, frame);
            }
            // In part, with `VICTORY_RECHECK_PARTLY` (see above).
            (Some(m), Some((due, mapped))) => {
                crate::texstale::PARTLY[0].fetch_add(1, Ordering::Relaxed);
                let print = crate::texture::fingerprint(m.at, m.len, m.mips.as_deref().unwrap_or_default());
                host.texture_slot_recheck_partly(index, write, due, (m.at, m.len), m.mips, print, frame, mapped);
            }
            (None, again) => host.texture_slot_done(index, write, again),
        }
        true
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Whether the shaders of the pipeline bound now can store to buffers
    /// (or the pipeline is not known): a draw with them may write the
    /// arguments of draws after it, which ends a list's gathering
    /// (`crate::indirect::gather`). The same test keeps such a draw out of
    /// a window ([`windows`]).
    fn may_store(&self) -> bool {
        self.unmasked_pipeline().is_none_or(|p| p.may_store)
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        self.dispatch_inner(list, x, y, z, 0);
    }

    /// Runs a console `DispatchX(x, y, z, flags)` on the host.
    ///
    /// Bit 5 (`0x20`) of `COMPUTE_DISPATCH_INITIATOR` is
    /// `USE_THREAD_DIMENSIONS`: `(x, y, z)` are raw thread counts rather than
    /// thread-group counts, and trailing lanes of partial tail groups are
    /// masked off in initial hardware `EXEC`.
    pub(crate) fn dispatch_x(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        self.dispatch_inner(list, x, y, z, flags);
    }

    /// Whether an indirect execution closes a list's gathering even when its
    /// shaders cannot store (`VICTORY_INDIRECT_GATHER_CLOSE=1`: as before).
    /// The default closes only when the pipeline's shaders can store.
    fn indirect_closes_gather() -> bool {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            let on = std::env::var_os("VICTORY_INDIRECT_GATHER_CLOSE").is_some_and(|v| v == "1");
            tracing::info!(
                on,
                "an indirect execution closes a list's gathering only when its shaders can store \
                 (VICTORY_INDIRECT_GATHER_CLOSE=1: every indirect dispatch closes it, as before)"
            );
            on
        });
        *ON
    }

    /// Whether a dispatch closes a list's gathering even when its shaders
    /// cannot store (`VICTORY_DISPATCH_GATHER_CLOSE=1`: as before, on every
    /// dispatch; the default closes only when the dispatch's shaders can
    /// store, as `draw`, `draw_indexed` and `dispatch_mesh` do).
    ///
    /// Default is the narrower rule. See `State::dispatch_inner` for why the
    /// slots are out of reach of a later dispatch: they are clamped in the
    /// list's prelude, which runs ahead of the list.
    fn dispatch_closes_gather() -> bool {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            let on = std::env::var_os("VICTORY_DISPATCH_GATHER_CLOSE").is_some_and(|v| v == "1");
            tracing::info!(
                on,
                "a dispatch closes a list's gathering only when its shaders can store, as the draw paths do \
                 (VICTORY_DISPATCH_GATHER_CLOSE=1: every dispatch closes it, as before)"
            );
            on
        });
        *ON
    }

    fn dispatch_inner(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // Skip / held / builder-off dispatches emit nothing on the GPU list, so
        // check them before invalidating `window`, `live_gather`, or prelude
        // gathering (matching `execute_indirect`).
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED_COUNTS.add(0, 1);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // A program that walks ray-tracing structures nothing has built.
        if crate::pipeline::walk_held(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_walk_held();
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED_COUNTS.add(0, 1);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_builder_off();
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        // It may write the arguments a window holds clamped.
        self.window = None;
        // Gathering is closed here only when this dispatch's shaders can
        // store, as `draw`, `draw_indexed` and `dispatch_mesh` already do.
        //
        // `VICTORY_DISPATCH_GATHER_CLOSE=1` closes on every dispatch, as
        // before.
        if dispatch_should_close_gather(Self::dispatch_closes_gather(), self.may_store()) {
            self.live_gather = None;
            list.gather_close();
        }
        let Some(p) = self.resolve_unmasked_pipeline() else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED_COUNTS.add(0, 1);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        let t = p.stages[0].translated();
        let Some(([gx, gy, gz], partial)) = dispatch_dimensions([x, y, z], t.threads, flags) else {
            return;
        };
        if partial != [0; 3] && !p.has_partial_masking {
            once!(
                pipeline = %p.name,
                threads = ?[x, y, z],
                group = ?t.threads,
                "partial DispatchX(USE_THREAD_DIMENSIONS) on a compute shader without thread-count masking"
            );
        }
        // The structure builder's copy: onto itself it changes nothing and
        // is not recorded; otherwise by a pass of ours recorded before the
        // program is bound (`VICTORY_BVH_COPY`, [`bvh_copy`]).
        if self.bvh_copy_skips(p, partial) {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| "structure copy onto itself, not recorded (VICTORY_BVH_COPY)".to_owned());
            return;
        }
        let ours = self.bvh_copy_before(list, p, [gx, gy, gz], partial);
        self.dispatch_threads = partial;
        let bound = self.bind(list, p, true);
        self.dispatch_threads = [0; 3];
        if !bound {
            if let Some(ours) = &ours {
                self.bvh_copy_dropped(list, ours);
            }
            DROPPED_COUNTS.add(0, 1);
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_off("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        crate::pipeline::note_ran(self.pipeline as This);
        // The builder's rehydration programs' input against title memory
        // (`VICTORY_BVH_INPUT_CHECK=1`).
        #[cfg(feature = "diagnostics")]
        self.bvh_input_check(list, p, [gx, gy, gz]);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let parts = if gx > crate::indirect::PART && crate::indirect::parts_on() {
                format!(" in {} parts", crate::indirect::parts_of(gx))
            } else {
                String::new()
            };
            self.op_text(format!("dispatch {gx}x{gy}x{gz}{parts}"), true)
        });
        // VIcky (`VICTORY_FRAME_DUMP`, `frame_dump`): its place in the frame.
        self.dump_dispatch(list, "dispatch", [gx, gy, gz]);
        match &ours {
            Some(ours) => self.bvh_copy_after(list, ours, [gx, gy, gz]),
            // More groups in x than the host runs: in parts
            // (`crate::indirect::record_parts`).
            None => {
                let base = p.group_base;
                if gx > crate::indirect::PART
                    && crate::indirect::parts_on()
                    && let Some((param, _)) = base
                {
                    self.pipe_cache[1].invalidate_param(param);
                }
                crate::indirect::dispatch_parts(&list.list, base, [gx, gy, gz]);
            }
        }
        DRAW_COUNTS.add(1, 1);
    }


    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        // (VIcky: the words, and which name texture views, as the bake's
        // candidate sources read them: `bake_sources`.)
        let Some(words) = bake_sources::words_at(address, len.min(512) as u64) else {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        };
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        let names = |index: u32| {
            heap.handle(index).and_then(crate::descriptor::view).as_ref().is_some_and(crate::descriptor::host::is_texture_view)
        };
        for (i, index) in bake_sources::slot_candidates(&words, names) {
            text.push_str(&Self::slot_line(heap, label, i * 4, index));
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        // (Last, after the fields older readers know: with
        // `VICTORY_STALE_SLOTS`, its last upload against its memory now.)
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}] stale=[{}]",
            view_state(title.as_ref()),
            crate::texstale::describe(index)
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        if self.may_store() {
            self.live_gather = None;
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list6() {
                Some(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    // VIcky (`VICTORY_FRAME_DUMP`, `frame_dump`).
                    self.dump_draw(list, "mesh", [x, 0, 0], |_| {
                        // SAFETY: an open list with everything set.
                        unsafe { l6.DispatchMesh(x, 1, 1) }
                    });
                    self.mesh_scissor(list, true);
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x, 1, 1) };
                    self.mesh_scissor(list, false);
                    DRAW_COUNTS.add(0, 1);
                    true
                }
                None => false,
            };
        if ran {
            // VIcky (`VICTORY_DUMP_RECORD=gpu`): the probe of its record.
            self.gpu_probe(list);
        }
        if !ran {
            DROPPED_COUNTS.add(0, 1);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            self.dump_dropped(list, "mesh", [x, 0, 0]);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// An entry of a table read in place (`tally`: VIcky, the counts of
    /// `crate::descriptor::left`'s line).
    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool, tally: &mut left::Tally) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if let Some(view) = host.mirror(index, handle, true) {
            let copy = readable(list, u.kind, &view);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
                tally.add(left::C::MarkedTextures, 1);
                tally.add(left::C::MarkedTexturesRead, 1);
            }
            // VIcky (`VICTORY_TABLE_BOUND`, `crate::descriptor::left`): the
            // slot's buffer mark, whatever it views (stage 1: only counted;
            // stage 2, `VICTORY_TABLES_LEFT`: its buffer or constant views
            // are left to the draws, and the slot holds the copy read).
            if left::set() {
                host.slot_tabled(index);
                tally.add(left::C::MarkedInPlace, 1);
                if let Some(copy) = copy {
                    host.hold_copy(index, handle, &copy);
                }
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    ///
    /// `half`: the table descriptors the shader moves sixteen bits a
    /// channel as unsigned integers (`HostShader::half_views`, only with
    /// `VICTORY_FACE_D16=1`; port of fork pull request #927). A table with a
    /// 16-bit float or signed buffer view at one of them is made afresh as
    /// well, with that view in the unsigned format of the same layout
    /// (`descriptor::host::half_view`): the title's own slot keeps the
    /// title's format for the shaders that read it as floats.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        half: &[(u8, u32)],
        compute: bool,
    ) -> Vec<(u8, u32)> {
        let plan = TablePlan::new(used, indexed, half);
        self.tables_planned(list, &plan, compute);
        self.made_scratch.clone()
    }

    /// Fast-path descriptor-table preparation using [`TablePlan`] (precomputed
    /// once per shader translation) and [`TableStaging`] (thread-local CPU-only
    /// descriptor staging + single `CopyDescriptorsSimple` burst into `HostHeap`).
    /// Results are written into `self.made_scratch`.
    fn tables_planned(&mut self, list: &HostList, plan: &TablePlan, compute: bool) {
        self.made_scratch.clear();
        if plan.slots.is_empty() {
            return;
        }
        let mut fresh_mask = plan.cbv_mask;
        let mut fresh_extra: [u8; 16] = [0; 16];
        let mut fresh_extra_len = 0usize;
        let mut fresh_extra_overflow: Vec<u8> = Vec::new();
        fn mark_fresh(
            fresh_mask: &mut u64,
            fresh_extra: &mut [u8; 16],
            fresh_extra_len: &mut usize,
            fresh_extra_overflow: &mut Vec<u8>,
            slot: u8,
        ) {
            if slot < 64 {
                *fresh_mask |= 1u64 << slot;
            } else if fresh_extra_overflow.is_empty() {
                if !fresh_extra[..*fresh_extra_len].contains(&slot) {
                    if *fresh_extra_len < fresh_extra.len() {
                        fresh_extra[*fresh_extra_len] = slot;
                        *fresh_extra_len += 1;
                    } else {
                        fresh_extra_overflow.extend_from_slice(fresh_extra);
                        fresh_extra_overflow.push(slot);
                    }
                }
            } else if !fresh_extra_overflow.contains(&slot) {
                fresh_extra_overflow.push(slot);
            }
        }
        for &s in &plan.cbv_extra {
            mark_fresh(
                &mut fresh_mask,
                &mut fresh_extra,
                &mut fresh_extra_len,
                &mut fresh_extra_overflow,
                s,
            );
        }
        let has_half = !plan.half.is_empty();
        if has_half {
            for &(slot, at) in &plan.half {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot))
                else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(at) * 4) else {
                    continue;
                };
                if crate::descriptor::host::half_view(&view).is_some() {
                    mark_fresh(
                        &mut fresh_mask,
                        &mut fresh_extra,
                        &mut fresh_extra_len,
                        &mut fresh_extra_overflow,
                        slot,
                    );
                    static SHOWN: std::sync::Once = std::sync::Once::new();
                    SHOWN.call_once(|| {
                        tracing::info!(slot, at, "VICTORY_FACE_D16: a table made afresh to show a shader a 16-bit float or signed buffer view as its unsigned twin (first time)");
                    });
                } else if let Some(format) = crate::descriptor::host::half_inexact(&view) {
                    once!(
                        format,
                        "a shader moves a buffer's 16-bit channels as integers through a view whose values the console converts: they are read and written unconverted"
                    );
                }
            }
        }
        let is_fresh_now = |mask: u64, extra_arr: &[u8], extra_vec: &[u8], slot: u8| -> bool {
            if slot < 64 {
                mask & (1u64 << slot) != 0
            } else if extra_vec.is_empty() {
                extra_arr.contains(&slot)
            } else {
                extra_vec.contains(&slot)
            }
        };
        // Check max table offset once per distinct table slot rather than once per entry.
        for sp in &plan.slots {
            if sp.entries.is_empty()
                || is_fresh_now(
                    fresh_mask,
                    &fresh_extra[..fresh_extra_len],
                    &fresh_extra_overflow,
                    sp.slot,
                )
            {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(sp.slot))
            else {
                continue;
            };
            let end = table + u64::from(sp.max_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            if index >= host.count() {
                mark_fresh(
                    &mut fresh_mask,
                    &mut fresh_extra,
                    &mut fresh_extra_len,
                    &mut fresh_extra_overflow,
                    sp.slot,
                );
            }
        }
        if !fresh_extra_overflow.is_empty() {
            fresh_extra_overflow.sort_unstable();
        } else if fresh_extra_len > 1 {
            fresh_extra[..fresh_extra_len].sort_unstable();
        }
        let extra_slice: &[u8] = if fresh_extra_overflow.is_empty() {
            &fresh_extra[..fresh_extra_len]
        } else {
            &fresh_extra_overflow
        };
        let is_fresh = |slot: u8| -> bool {
            if slot < 64 {
                fresh_mask & (1u64 << slot) != 0
            } else {
                extra_slice.contains(&slot)
            }
        };
        let mut tally = left::Tally::default();
        let left_on = left::set();
        for sp in &plan.slots {
            if sp.entries.is_empty() || is_fresh(sp.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(sp.slot))
            else {
                continue;
            };
            if let Some(heap) = self.heap_of(table)
                && let Some(host) = heap.host()
            {
                for u in &sp.entries {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    let Some(index) = heap.index(handle) else {
                        continue;
                    };
                    self.table_lookups.clear();
                    if let Some(view) = host.mirror_with(index, handle, &mut self.table_lookups, true) {
                        let copy = readable_with(list, u.kind, &view, &mut self.table_lookups);
                        if crate::descriptor::host::is_texture_view(&view) {
                            host.texture_slot_tabled(index, true);
                            tally.add(left::C::MarkedTextures, 1);
                            tally.add(left::C::MarkedTexturesRead, 1);
                        }
                        if left_on {
                            host.slot_tabled(index);
                            tally.add(left::C::MarkedInPlace, 1);
                            if let Some(copy) = copy {
                                host.hold_copy(index, handle, &copy);
                            }
                        }
                    }
                }
            } else {
                for u in &sp.entries {
                    self.table_entry(list, u, compute, &mut tally);
                }
            }
        }
        if left::checking() {
            let mut fresh_vec = Vec::new();
            let mut m = fresh_mask;
            while m != 0 {
                let s = m.trailing_zeros() as u8;
                m &= m - 1;
                fresh_vec.push(s);
            }
            fresh_vec.extend_from_slice(extra_slice);
            self.left_indexed(list, &plan.indexed, &fresh_vec, compute);
        }
        let fresh_count = fresh_mask.count_ones() as usize + extra_slice.len();
        if fresh_count == 0 {
            return;
        }
        self.made_scratch.reserve(fresh_count);
        for sp in &plan.slots {
            let slot = sp.slot;
            if !is_fresh(slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected_stack = [0u32; 16];
            let mut selected_len = 0usize;
            let mut selected_overflow: Vec<u32> = Vec::new();
            let mut push_selected = |val: u32| {
                if selected_overflow.is_empty() && selected_len < selected_stack.len() {
                    selected_stack[selected_len] = val;
                    selected_len += 1;
                } else {
                    if selected_overflow.is_empty() {
                        selected_overflow.extend_from_slice(&selected_stack[..selected_len]);
                    }
                    selected_overflow.push(val);
                }
            };
            if !sp.indexed.is_empty() || !sp.half_dwords.is_empty() {
                for index in &sp.indexed {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    push_selected(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                for &at in &sp.half_dwords {
                    push_selected(at / 8);
                }
                if !selected_overflow.is_empty() {
                    selected_overflow.sort_unstable();
                    selected_overflow.dedup();
                } else if selected_len > 1 {
                    selected_stack[..selected_len].sort_unstable();
                    let mut write = 1usize;
                    for read in 1..selected_len {
                        if selected_stack[read] != selected_stack[write - 1] {
                            selected_stack[write] = selected_stack[read];
                            write += 1;
                        }
                    }
                    selected_len = write;
                }
            }
            let selected: &[u32] = if selected_overflow.is_empty() {
                &selected_stack[..selected_len]
            } else {
                &selected_overflow
            };
            let n = if sp.entries.is_empty() {
                selected.last().copied().map_or(1, |s| s + 1)
            } else {
                sp.max_entry.max(selected.last().copied().unwrap_or(0)) + 1
            };
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            self.table_words.clear();
            self.table_words.reserve(n as usize);
            const FX_K: u64 = 0x517c_c1b7_2722_0a95;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            for k in 0..n {
                let at = table + u64::from(k) * 32;
                // SAFETY: a descriptor slot in title memory.
                let w = unsafe { (at as *const [u32; 3]).read_unaligned() };
                self.table_words.push(w);
                let packed0 = u64::from(w[0]) | (u64::from(w[1]) << 32);
                let has_half_here = sp.has_half_entry(k);
                let packed1 = u64::from(w[2]) | (u64::from(has_half_here) << 32);
                hash = (hash.rotate_left(5) ^ packed0).wrapping_mul(FX_K);
                hash = (hash.rotate_left(5) ^ packed1).wrapping_mul(FX_K);
            }
            let ref_ep = list.refresh_epoch();
            let stores_now = STORES.get();
            let key = (table, n, hash);
            if let Some(entry) = self.fresh_tables.get_mut(&key) {
                let first = entry.first;
                if entry.last_ref_ep != ref_ep {
                    entry.last_ref_ep = ref_ep;
                    entry.refreshed_mask = 0;
                    entry.uav_mask = 0;
                }
                let req_uav = if stores_now { sp.uav_mask } else { 0 };
                if selected.is_empty()
                    && !sp.has_high_non_cbv
                    && (entry.refreshed_mask & sp.non_cbv_mask) == sp.non_cbv_mask
                    && (entry.uav_mask & req_uav) == req_uav
                {
                    self.made_scratch.push((slot, first * 32));
                    continue;
                }
                let mut new_refreshed = entry.refreshed_mask;
                let mut new_uav = entry.uav_mask;
                for &(idx, kind) in &sp.non_cbv {
                    let bit = if idx < 64 { 1u64 << idx } else { 0 };
                    let need_uav = kind == ResourceType::Uav && stores_now && (bit == 0 || (new_uav & bit) == 0);
                    let need_any = bit == 0 || (new_refreshed & bit) == 0 || need_uav;
                    if !need_any {
                        continue;
                    }
                    if let Some(&w) = self.table_words.get(idx)
                        && let Some(view) = crate::descriptor::record_view(w)
                    {
                        self.table_lookups.clear();
                        readable_with(list, kind, &view, &mut self.table_lookups);
                    }
                    if bit != 0 {
                        new_refreshed |= bit;
                        if kind == ResourceType::Uav && stores_now {
                            new_uav |= bit;
                        }
                    }
                }
                if !selected.is_empty() {
                    for &k in selected {
                        if sp.entries.iter().any(|u| u.table_offset_dwords / 8 == k) {
                            continue;
                        }
                        let bit = if k < 64 { 1u64 << k } else { 0 };
                        if let Some(&w) = self.table_words.get(k as usize)
                            && let Some(view) = crate::descriptor::record_view(w)
                            && let Some(kind) = view_kind(&view)
                        {
                            let need_uav = kind == ResourceType::Uav && stores_now && (bit == 0 || (new_uav & bit) == 0);
                            if bit != 0 && (new_refreshed & bit) != 0 && !need_uav {
                                continue;
                            }
                            self.table_lookups.clear();
                            readable_with(list, kind, &view, &mut self.table_lookups);
                            if bit != 0 {
                                new_refreshed |= bit;
                                if kind == ResourceType::Uav && stores_now {
                                    new_uav |= bit;
                                }
                            }
                        }
                    }
                }
                entry.refreshed_mask = new_refreshed;
                entry.uav_mask = new_uav;
                self.made_scratch.push((slot, first * 32));
                continue;
            }
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let Some(first) = self.alloc_dynamic(heap_ptr, host, n) else {
                self.made_scratch.push((slot, u32::MAX));
                break;
            };
            let mut init_refreshed = 0u64;
            let mut init_uav = 0u64;
            self.fresh_tables.insert(
                key,
                FreshTableEntry {
                    first,
                    last_ref_ep: ref_ep,
                    refreshed_mask: 0,
                    uav_mask: 0,
                },
            );
            self.bind_made.push(BindMade::Table(key));
            self.table_entry_map.clear();
            self.table_entry_map.resize(n as usize, None);
            for (idx, u) in sp.entries.iter().enumerate() {
                let k = (u.table_offset_dwords / 8) as usize;
                if k < self.table_entry_map.len() && self.table_entry_map[k].is_none() {
                    self.table_entry_map[k] = Some(idx);
                }
            }
            let title_index = heap.index(table);
            tally.first(title_index, n, host.count(), host.mirrored());
            let title_first = left::title_first(title_index, n, host.count(), host.mirrored());
            let read_marks = title_first.is_some() && left::marks_read_only();
            if left_on
                && !read_marks
                && let Some(title) = title_first
            {
                let map_ref = &self.table_entry_map;
                let named = |k: u32| map_ref.get(k as usize).and_then(|&x| x).is_some();
                let mut marked = 0;
                for k in (0..n).filter(|&k| left::marked(n, k, named)) {
                    host.slot_tabled(title + k);
                    marked += 1;
                }
                tally.add(left::C::MarkedFresh, marked);
            }
            let live = left::live();
            self.table_kept.clear();
            crate::descriptor::views_into_non_cbv(&self.table_words, &mut self.table_views);
            self.table_kept.reserve(n as usize);
            self.table_cbv_reqs.clear();
            for k in 0..n {
                if let Some((address, size)) = crate::descriptor::inline_constant(self.table_words[k as usize]) {
                    self.table_cbv_reqs.push((k, address, size));
                } else if let Some(View::Constant(address, size)) = self.table_views[k as usize] {
                    self.table_cbv_reqs.push((k, address, size));
                }
            }
            list.scratch_cbvs(&self.table_cbv_reqs, &mut self.table_cbv_gpus);
            let mut cbv_cursor = 0usize;
            for k in 0..n {
                let index = first + k;
                let used = self.table_entry_map[k as usize].map(|idx| &sp.entries[idx]);
                let words = self.table_words[k as usize];
                if crate::descriptor::inline_constant(words).is_some() {
                    if read_marks
                        && (used.is_some() || selected.binary_search(&k).is_ok())
                        && let Some(title) = title_first
                    {
                        host.slot_tabled(title + k);
                        tally.add(left::C::MarkedFresh, 1);
                    }
                    self.table_kept.push(None);
                    if let Some(&(_, gpu, size)) = self
                        .table_cbv_gpus
                        .get(cbv_cursor)
                        .filter(|&&(ck, _, _)| ck == k)
                    {
                        cbv_cursor += 1;
                        host.constant_at_unkept(index, gpu, size);
                    } else {
                        host.clear_dynamic_to_null(index);
                    }
                    continue;
                }
                match self.table_views[k as usize].take() {
                    Some(View::Constant(_, _)) => {
                        if read_marks
                            && (used.is_some() || selected.binary_search(&k).is_ok())
                            && let Some(title) = title_first
                        {
                            host.slot_tabled(title + k);
                            tally.add(left::C::MarkedFresh, 1);
                        }
                        self.table_kept.push(None);
                        if let Some(&(_, gpu, size)) = self
                            .table_cbv_gpus
                            .get(cbv_cursor)
                            .filter(|&&(ck, _, _)| ck == k)
                        {
                            cbv_cursor += 1;
                            host.constant_at_unkept(index, gpu, size);
                        } else {
                            host.clear_dynamic_to_null(index);
                        }
                    }
                    Some(view) => {
                        self.table_lookups.clear();
                        host.mark_dynamic_non_null(index);
                        let half_shown = sp
                            .has_half_entry(k)
                            .then(|| crate::descriptor::host::half_view(&view))
                            .flatten();
                        let kept = match half_shown {
                            Some(shown) => host.make_at_words_into(
                                host.slot_cpu(index),
                                words,
                                true,
                                &shown,
                                &mut self.table_lookups,
                            ),
                            None => host.make_at_words_into(
                                host.slot_cpu(index),
                                words,
                                false,
                                &view,
                                &mut self.table_lookups,
                            ),
                        };
                        self.table_kept.push(kept);
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected
                                .binary_search(&k)
                                .ok()
                                .and_then(|_| view_kind(&view))
                        });
                        let copy = kind.and_then(|kind| {
                            readable_with(list, kind, &view, &mut self.table_lookups)
                        });
                        if let Some(kind_val) = kind
                            && k < 64
                        {
                            let bit = 1u64 << k;
                            init_refreshed |= bit;
                            if kind_val == ResourceType::Uav && stores_now {
                                init_uav |= bit;
                            }
                        }
                        if let Some(title) = title_first
                            && left_on
                            && (if read_marks {
                                kind.is_some()
                            } else {
                                left::marked(n, k, |_| used.is_some())
                            })
                        {
                            if read_marks {
                                host.slot_tabled(title + k);
                                tally.add(left::C::MarkedFresh, 1);
                            }
                            if let Some(copy) = &copy {
                                host.hold_copy_words(title + k, words, copy);
                            }
                        }
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            let first_read =
                                host.texture_slot_tabled(title + k, kind.is_some());
                            tally.add(left::C::MarkedTextures, 1);
                            if kind.is_some() {
                                tally.add(left::C::MarkedTexturesRead, 1);
                            }
                            if kind.is_some() && live {
                                host.mirror_table_texture(
                                    title + k,
                                    table + u64::from(k) * 32,
                                );
                                if first_read {
                                    crate::texstale::table_made(title + k, &view);
                                }
                            }
                        }
                    }
                    None => {
                        host.clear_dynamic_to_null(index);
                        self.table_kept.push(None);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            if (init_refreshed | init_uav) != 0
                && let Some(entry) = self.fresh_tables.get_mut(&key)
            {
                entry.refreshed_mask = init_refreshed;
                entry.uav_mask = init_uav;
            }
            host.keep_table_range(first, &mut self.table_kept, &mut self.table_evicted);
            self.made_scratch.push((slot, first * 32));
        }
        if !self.table_evicted.is_empty() {
            crate::host::retire(std::mem::take(&mut self.table_evicted));
        }
    }

    /// VIcky (`VICTORY_TABLES_LEFT=check`, `crate::descriptor::left`): the
    /// entries of the tables read in place (not made afresh: their root
    /// slots are not in `fresh`) that the shader picks by an index it
    /// computes, as the draw reads them: from the title slots' host slots,
    /// which no draw makes. Noted in `list`, whose submission checks them
    /// (`left::check_submission`). (After 7b66261e's `check_indexed`.)
    fn left_indexed(&self, list: &HostList, indexed: &[RootIndexedView], fresh: &[u8], compute: bool) {
        for index in indexed.iter().filter(|index| !fresh.contains(&index.table_slot)) {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(index.table_slot)) else {
                continue;
            };
            let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
            // As for a table made afresh (`tables`).
            let k = index.byte_offset.wrapping_add(constant << index.shift) / 32;
            let handle = table + u64::from(k) * 32;
            let Some(heap) = self.heap_of(handle).filter(|heap| !heap.samplers()) else {
                continue;
            };
            if let Some(title) = heap.index(handle) {
                list.note_left_read(std::ptr::from_ref(heap) as usize, heap.start, title);
            }
        }
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        if self.may_store() {
            self.live_gather = None;
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            // VIcky (`VICTORY_FRAME_DUMP`, `frame_dump`): recorded, and drawn
            // first under the pixel's box if it covers it.
            self.dump_draw(list, "draw", [count, instances, 0], |l| {
                // SAFETY: an open list with everything set.
                unsafe { l.DrawInstanced(count, instances, from, first_instance) }
            });
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            DRAW_COUNTS.add(0, 1);
            // VIcky (`VICTORY_DUMP_RECORD=gpu`): the probe of its record.
            self.gpu_probe(list);
        }
        if !ran {
            DROPPED_COUNTS.add(0, 1);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            self.dump_dropped(list, "draw", [vertices, instances, 0]);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        self.unmasked_pipeline().is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = self.unmasked_pipeline() else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host(move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading();
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
            self.bound_vb_count = 0;
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        if self.may_store() {
            self.live_gather = None;
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // VIcky (`VICTORY_FRAME_DUMP`, `frame_dump`).
            self.dump_draw(list, "indexed", [indices, instances, 0], |l| {
                // SAFETY: an open list with everything set.
                unsafe { l.DrawIndexedInstanced(indices, instances, first, base, first_instance) }
            });
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            DRAW_COUNTS.add(0, 1);
            // VIcky (`VICTORY_DUMP_RECORD=gpu`): the probe of its record.
            self.gpu_probe(list);
        }
        if !ran {
            DROPPED_COUNTS.add(0, 1);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            self.dump_dropped(list, "indexed", [indices, instances, 0]);
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        // A program that walks ray-tracing structures nothing has built:
        // dropped before the argument clamp, like a skipped one.
        if crate::pipeline::walk_held(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_walk_held();
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = self.resolve_unmasked_pipeline() else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::asking(crate::shadow::Asker::Indirect, || crate::shadow::find_any(arguments, len)) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::asking(crate::shadow::Asker::Indirect, || crate::shadow::find_any(at, 4)) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // Arguments (or their count) the card reads in title memory in
        // place: clamped alone, right before the execution, never ahead in
        // a window or the list's prelude ([`in_place_order`]).
        let in_place = args.in_place() || counter.as_ref().is_some_and(|(s, _)| s.in_place());
        let alone = in_place && in_place_order();
        #[cfg(feature = "diagnostics")]
        if in_place {
            in_place_indirect(arguments, kind, alone);
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        // One dispatch record, which may ask for more groups in x than one
        // dispatch runs: clamped into parts and run as one execution of up
        // to `MOST_PARTS` commands whose count the clamp writes, each
        // setting the number of its part's first group if the program
        // reads its x number ([`group_base`]; `crate::indirect::bound_split`).
        // (myokex's fix, ZSlayerHQ/victory-world-runtime 4436f8f, ran two
        // executions, the constant set between them.) By default
        // (`VICTORY_DISPATCH_PARTS` unset or `seen`) only a program seen
        // asking for more (`crate::indirect::program_parts`, by its hash);
        // the others go the plain way, their program numbered for the clamp
        // to note. `VICTORY_DISPATCH_PARTS=all`: every one.
        let base = if kind == DISPATCH { p.group_base } else { None };
        let single = kind == DISPATCH && max == 1;
        let (program, parted) = match crate::indirect::parts_mode() {
            crate::indirect::Parts::All => (0, single),
            crate::indirect::Parts::Seen if single => {
                p.stages.first().map_or((0, false), |stage| crate::indirect::program_parts(&stage.shader.hash))
            }
            _ => (0, false),
        };
        // (`VICTORY_DISPATCH_PLAIN`, not with `all` or `0`) What a single
        // record that is not parted does instead of the plain path of before.
        let plain = match p.stages.first() {
            Some(stage) if single && !parted => crate::indirect::plain_for(&stage.shader.hash),
            _ => crate::indirect::Plain::default(),
        };
        // The parts' command signature, and where it sets the number of
        // each part's first group (none: from the records' second words).
        let split = if parted {
            match base {
                Some(base) => crate::indirect::split_signature(&p.root, base).map(|s| (s, Some(base))),
                None => host_signature(DISPATCH, crate::indirect::PART_STRIDE).map(|s| (s, None)),
            }
        } else if plain.rootsig && base.is_some() {
            // One part, through the signature that sets the base.
            base.and_then(|base| crate::indirect::split_signature(&p.root, base).map(|s| (s, Some(base))))
        } else if plain.split || plain.rootsig {
            host_signature(DISPATCH, crate::indirect::PART_STRIDE).map(|s| (s, None))
        } else {
            None
        };
        let stores = p.may_store;
        let could = windows() && kind != DISPATCH && max == 1 && count.is_none() && !stores;
        // Clamped alone ([`in_place_order`]): the window ends (its clamp
        // goes into the same scratch buffer), the list goes on gathering.
        let windowed = could && !alone;
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        const LIVE_GATHER_USE: usize = usize::MAX - 0x76;
        let first_on_list = list.first_use(WINDOW_USE);
        if list.first_use(LIVE_GATHER_USE) {
            self.live_gather = None;
        }
        if !windowed || first_on_list {
            self.window = None;
        }
        // A storing command can read its own arguments from the current
        // epoch, but no later command may gather before that writer executes.
        let close_all = Self::indirect_closes_gather() && !could;
        if indirect_should_close_gather(close_all, could, stores) {
            list.gather_close();
        }
        if close_all {
            self.live_gather = None;
        }
        // Diagnostics: why this command gets a pass of ours, if it does
        // (one clamped alone for being in place: on its own line).
        #[cfg(feature = "diagnostics")]
        let why_not = if !windows() || alone {
            usize::MAX
        } else if kind == DISPATCH {
            1
        } else if max != 1 {
            2
        } else if count.is_some() {
            3
        } else if !windowed {
            4
        } else if first_on_list {
            5
        } else {
            match &self.window {
                None => 6,
                Some(w) if !(w.copy == args.id() && w.kind == kind && w.stride == stride) => 6,
                Some(w) if offset >= w.base && (offset - w.base) % u64::from(w.step) == 0 => 8,
                Some(_) => 7,
            }
        };
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base, w.step));
        // A record that misses its window: a slot the list's prelude fills,
        // if the list still gathers ([`gathers`]).
        let gathered = if hit.is_none() && windowed && gathers() {
            let slot = crate::indirect::gather(list, (&args.buffer, args.id()), offset, (kind, stride));
            #[cfg(feature = "diagnostics")]
            WINDOW_WHY[if slot.is_some() { 12 } else { 13 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            slot
        } else {
            None
        };
        let scoped_writer = stores && kind == DISPATCH && !close_all && p.scoped_writer;
        let live_gathered = if hit.is_none() && gathered.is_none() && windows()
            && !in_place && max == 1 && count.is_none() && split.is_none() && !close_all
            && crate::indirect::live_batch_on()
        {
            let src = (&args.buffer, args.id());
            let spec = (kind, stride, program);
            let one_dim = crate::indirect::mesh_one_dim_now();
            if let Some((batch, at)) = self.live_gather.as_mut().and_then(|batch| {
                batch.try_place(src, offset, spec, one_dim).map(|at| (batch, at))
            }) {
                args.refresh(list, arguments, len);
                Some((batch.buffer().clone(), at))
            } else if stores && !scoped_writer {
                // An unbounded writer cannot have later readers in its epoch.
                None
            } else {
                self.live_gather = None;
                args.refresh(list, arguments, len);
                crate::indirect::open_live_gather(list, src, offset, spec, one_dim).map(|(batch, at)| {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                    self.window = None;
                    let scratch = batch.buffer().clone();
                    self.live_gather = Some(batch);
                    (scratch, at)
                })
            }
        } else {
            None
        };
        if stores && !scoped_writer {
            self.live_gather = None;
        }
        let (bounded, at) = match (hit, gathered, live_gathered) {
            (Some((scratch, at, step)), _, _) => {
                // Diagnostics of windows: the record clamped again and
                // compared (`crate::indirect::window_check`).
                if crate::indirect::window_check()
                    && crate::indirect::check_hit(
                        list,
                        (&args.buffer, offset),
                        (kind, step),
                        &scratch,
                        at,
                    )
                {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                }
                #[cfg(feature = "diagnostics")]
                WINDOW_WHY[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if !self.window_read {
                    self.window_read = true;
                    if let Some(w) = self.window.as_ref().filter(|w| w.records > 1) {
                        self.walk_step = Some((w.copy, w.kind, w.stride, w.step));
                    }
                }
                (scratch, at)
            }
            (None, Some((scratch, at)), _) => {
                // The record's bytes are up to date when the list is
                // submitted, as for a record clamped in the list.
                args.refresh(list, arguments, len);
                // Diagnostics of windows, for gathered records too: the
                // record clamped again here and compared.
                if crate::indirect::window_check() && crate::indirect::check_hit(list, (&args.buffer, offset), (kind, stride), &scratch, at) {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                }
                (scratch, at)
            }
            (None, None, Some((scratch, at))) => (scratch, at),
            (None, None, None) => {
                self.live_gather = None;
                // A window opened at the remembered step that no draw read
                // from: the title does not walk here by that step.
                if self.window_jumped && !self.window_read {
                    self.walk_step = None;
                    #[cfg(feature = "diagnostics")]
                    WINDOW_WHY[11].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.window_jumped = false;
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                // A record that would be clamped alone, on a buffer whose
                // step is remembered: the window the next record would
                // open, opened here ([`jump_windows`]).
                let (step, records) = match (windowed && records == 1 && jump_windows())
                    .then(|| jump_window(self.walk_step, (args.id(), kind, stride), args.left(arguments)))
                    .flatten()
                {
                    Some(jumped) => {
                        self.window_jumped = true;
                        #[cfg(feature = "diagnostics")]
                        WINDOW_WHY[10].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        jumped
                    }
                    None => (step, records),
                };
                self.window_read = false;
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if split.is_some() && parted {
                    crate::indirect::bound_split(list, (&args.buffer, offset), count_arg, stride)
                } else if split.is_some() {
                    crate::indirect::bound_split_one(list, (&args.buffer, offset), count_arg, stride, program)
                } else if single && program != 0 {
                    crate::indirect::bound_noted(list, (&args.buffer, offset), count_arg, (kind, step, records), program)
                } else if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                #[cfg(feature = "diagnostics")]
                if why_not < WINDOW_WHY.len() {
                    WINDOW_WHY[why_not].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    WINDOW_WHY[9].fetch_add(u64::from(records), std::sync::atomic::Ordering::Relaxed);
                    // One in 65,536 of the draws that miss their window
                    // (`window_miss_every`), said: where the record lies
                    // against the window and against the record drawn
                    // before it.
                    if (6..=8).contains(&why_not) {
                        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        let every = window_miss_every();
                        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(every) {
                            let (last_copy, last_offset) = self.last_indirect;
                            tracing::info!(
                                "a window miss (one in {every}): cause {why_not}, kind {kind}, stride {stride}, buffer {} offset {offset:#x} ({} left); the command before it on the list: buffer {last_copy} offset \
                                 {last_offset:#x} (this one is {} bytes on); the window it missed: {}; clamped now: {records} records at step {step}",
                                args.id(),
                                args.left(arguments),
                                offset as i64 - last_offset as i64,
                                match &self.window {
                                    Some(w) => format!("buffer {} kind {} stride {} base {:#x} step {} records {} (this record is {} bytes from its base)", w.copy, w.kind, w.stride, w.base, w.step, w.records, offset as i64 - w.base as i64),
                                    None => "none".to_string(),
                                }
                            );
                        }
                    }
                }
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        #[cfg(feature = "diagnostics")]
        {
            self.last_indirect = (args.id(), offset);
        }
        self.tracking_live_writes = scoped_writer && self.live_gather.as_mut().is_some_and(|batch| batch.cross_writer());
        if scoped_writer && !self.tracking_live_writes {
            self.live_gather = None;
        }
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if self.tracking_live_writes {
            self.tracking_live_writes = false;
            #[cfg(feature = "diagnostics")]
            if ran && self.live_gather.is_some() {
                SCOPED_INDIRECT_WRITERS.fetch_add(1, Ordering::Relaxed);
            }
        }
        if !ran {
            why("prepare failed");
            if kind == DISPATCH && crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_off("one of its indirect dispatches could not be bound");
            }
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if kind == DISPATCH {
            crate::pipeline::note_ran(self.pipeline as This);
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let parts = match (&split, parted) {
                (Some(_), true) => " in parts",
                (Some(_), false) => " as one part (VICTORY_DISPATCH_PLAIN split or rootsig)",
                (None, _) => "",
            };
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}{parts}"), kind == DISPATCH)
        });
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        if plain.wait {
            // SAFETY: an open list; barriers that name no resource.
            unsafe { list.list.ResourceBarrier(&crate::indirect::full_wait()) };
        }
        // VIcky (`VICTORY_FRAME_DUMP`, `frame_dump`): the kind's name.
        let dump_kind = match kind {
            INDEXED => "indirect indexed",
            MESH => "indirect mesh",
            DISPATCH => "indirect dispatch",
            _ => "indirect draw",
        };
        match &split {
            // The parts' records, then their count.
            Some((parts, sets)) => {
                if kind == DISPATCH {
                    self.dump_dispatch(list, dump_kind, [0; 3]);
                } else {
                    self.dump_unprobed(list, dump_kind, "an indirect draw in parts");
                }
                crate::indirect::execute_parts(&list.list, parts, *sets, &bounded, at);
                if sets.is_some() {
                    // Its root arguments are undefined after an execution
                    // that set one: the next bind sets the root signature
                    // again, and with it every argument.
                    self.host_roots[1] = 0;
                    self.host_pipeline = 0;
                }
            }
            None => {
                let run = |l: &ID3D12GraphicsCommandList| {
                    // SAFETY: an open list with everything set; the scratch
                    // buffer and host copies are kept alive by the list, and
                    // the signature is cached.
                    unsafe {
                        l.ExecuteIndirect(
                            &signature,
                            max,
                            &bounded,
                            at,
                            counter.as_ref().map(|(s, _)| &s.buffer),
                            counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                        )
                    }
                };
                if kind == DISPATCH {
                    self.dump_dispatch(list, dump_kind, [0; 3]);
                } else {
                    // The counts as the card has them, read back.
                    self.dump_draw_args(list, dump_kind, [0; 3], Some((&bounded, at)), run);
                }
                run(&list.list);
            }
        }
        if plain.after {
            // SAFETY: an open list; barriers that name no resource.
            unsafe { list.list.ResourceBarrier(&crate::indirect::full_wait()) };
        }
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind != DISPATCH {
            // VIcky (`VICTORY_DUMP_RECORD=gpu`): the probe of its record
            // (the printed shirt's draws are indirect mesh draws).
            self.gpu_probe(list);
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DRAW_COUNTS.add(1, 1);
            if single {
                crate::indirect::note_path(parted && split.is_some());
            }
        } else {
            DRAW_COUNTS.add(0, 1);
        }
        true
    }
}

/// Where a compute pipeline's program takes the number of its first thread
/// group in x (`victory_shader::emit::USER_GROUP_BASE`).
#[allow(dead_code)]
fn group_base(p: &HostPipeline) -> Option<(u32, u32)> {
    p.group_base
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), cached
/// per thread to avoid locking `MADE` across 5 P-cores on every indirect draw.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    thread_local! {
        static LOCAL: std::cell::RefCell<Vec<((u32, u32), ID3D12CommandSignature)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    if let Some(hit) = LOCAL.with(|cell| {
        cell.borrow()
            .iter()
            .find(|(k, _)| *k == (kind, stride))
            .map(|(_, s)| s.clone())
    }) {
        return Some(hit);
    }
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let sig = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
            s.clone()
        } else {
            let argument = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            };
            let mut signature: Option<ID3D12CommandSignature> = None;
            // SAFETY: a description of one argument; no root arguments.
            let result = unsafe {
                crate::host::host()?.device.CreateCommandSignature(
                    &desc,
                    None::<&ID3D12RootSignature>,
                    &mut signature,
                )
            };
            if let Err(e) = result {
                once!(error = %e, kind, stride, "host command signature refused");
                return None;
            }
            let signature = signature?;
            made.push(((kind, stride), signature.clone()));
            signature
        }
    };
    LOCAL.with(|cell| cell.borrow_mut().push(((kind, stride), sig.clone())));
    Some(sig)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// Makes what a shader reads through `view` (as `kind`) ready in `list`.
/// Returns the host copy a buffer view reads (VIcky, `VICTORY_TABLES_LEFT`:
/// held by the title slot a table left to the draws,
/// `HostHeap::hold_copy`).
#[derive(Clone, Copy)]
struct TlsSrvReady {
    rec_id: u64,
    state_ep: u64,
    tex_ep: u64,
    resource: usize,
}

thread_local! {
    static TLS_SRV_READY: std::cell::Cell<[TlsSrvReady; 256]> =
        const { std::cell::Cell::new([TlsSrvReady {
            rec_id: 0,
            state_ep: 0,
            tex_ep: 0,
            resource: 0,
        }; 256]) };
}

fn readable(list: &HostList, kind: ResourceType, view: &View) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    readable_with(
        list,
        kind,
        view,
        &mut crate::descriptor::host::Lookups::each(),
    )
}

fn readable_with(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    lookups: &mut crate::descriptor::host::Lookups,
) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    let mut copy = None;
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy_with(view, lookups) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            if STORES.get() || !write_skip() {
                #[cfg(feature = "diagnostics")]
                shadow.declared_by(crate::shadow::DECLARED_VIEW);
                shadow.shader_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
        copy = Some(shadow);
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            let res_key = *resource;
            let (tested, _) = TESTED_DEPTH.get();
            let rec_id = list.recording_id();
            let state_ep = list.state_epoch();
            let tex_ep = crate::resource::tex_epoch();
            let idx = (((res_key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize)
                ^ (res_key & 0xff);
            if (tested == 0 || tested != res_key)
                && TLS_SRV_READY.with(|c| {
                    // SAFETY: thread-local `Cell` read non-reentrantly.
                    let e = unsafe { (&*c.as_ptr())[idx] };
                    e.rec_id == rec_id
                        && e.state_ep == state_ep
                        && e.tex_ep == tex_ep
                        && e.resource == res_key
                })
            {
                return copy;
            }
            let alias_src = crate::resource::alias_of(res_key as This);
            let aliased = alias_src
                .is_some_and(|source| crate::texture::alias(list, res_key as This, source));
            let hosted = crate::resource::hosted_srv(res_key as This);
            let mut can_cache = alias_src.is_none() && (tested == 0 || tested != res_key);
            if let Some((ht, twin)) = &hosted {
                let title_fills = ht.d3d_flags & 7 == 0;
                if !aliased && title_fills {
                    if crate::texture::host_wrote(res_key) {
                        can_cache = false;
                    }
                    crate::texture::upload(list, res_key as This, &ht.texture);
                }
                if twin.is_some() {
                    can_cache = false;
                    list.twin_use(res_key as This, false, false);
                }
                let state = if tested != 0 && tested == res_key {
                    TESTED_DEPTH.set((tested, true));
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    SHADER_RESOURCE
                };
                if let Some((texture, before)) =
                    list.transition_copy(res_key as This, ht.clone(), state)
                {
                    let legal = crate::host::legal_state(texture, state);
                    let barrier = crate::host::transition(
                        texture,
                        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES(before as i32),
                        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES(legal as i32),
                    );
                    // SAFETY: an open list and a live texture.
                    unsafe { list.list.ResourceBarrier(&[barrier]) };
                }
                #[cfg(feature = "diagnostics")]
                if title_fills && tracing::enabled!(tracing::Level::DEBUG) {
                    can_cache = false;
                    // SAFETY: a live resource.
                    let d = unsafe { ht.texture.GetDesc() };
                    tracing::debug!(
                        resource = format_args!("{res_key:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
                if can_cache && crate::resource::tex_epoch() == tex_ep {
                    let after_state_ep = list.state_epoch();
                    TLS_SRV_READY.with(|c| {
                        // SAFETY: thread-local `Cell` updated non-reentrantly.
                        unsafe {
                            (&mut *c.as_ptr())[idx] = TlsSrvReady {
                                rec_id,
                                state_ep: after_state_ep,
                                tex_ep,
                                resource: res_key,
                            };
                        }
                    });
                }
            } else {
                list.twin_use(res_key as This, false, false);
                let state = if tested != 0 && tested == res_key {
                    TESTED_DEPTH.set((tested, true));
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    SHADER_RESOURCE
                };
                crate::list::ensure_state(list, res_key as This, state);
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
    copy
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same constant value), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        // (with the title's view description: a typed view's DXGI format first, then
        // dimension, first element, element count, stride, counter offset, flags)
        Some(v @ View::Unordered(r, _, desc)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t} view {desc:?}"),
            None => format!(
                "uav resource {r:#x} buffer {:?} view {desc:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// AMD GFX10 / console `COMPUTE_DISPATCH_INITIATOR` bit 5:
/// `USE_THREAD_DIMENSIONS` (`DispatchX` arguments are raw thread counts rather
/// than thread-group counts, with trailing lanes masked off in initial `EXEC`).
const DISPATCH_USE_THREAD_DIMENSIONS: u32 = 0x20;

/// Converts console `Dispatch` / `DispatchX(x, y, z, flags)` dimensions to
/// `(host_groups, partial_thread_limits)`. Returns `None` when a
/// thread-dimension dispatch has zero threads along any axis.
fn dispatch_dimensions(
    dims: [u32; 3],
    group: [u32; 3],
    flags: u32,
) -> Option<([u32; 3], [u32; 3])> {
    if flags & DISPATCH_USE_THREAD_DIMENSIONS == 0 {
        return Some((dims, [0; 3]));
    }
    if dims.contains(&0) {
        return None;
    }
    let mut groups = [0; 3];
    let mut partial = [0; 3];
    for i in 0..3 {
        let g = group[i].max(1);
        groups[i] = dims[i].div_ceil(g);
        if g > 1 && !dims[i].is_multiple_of(g) {
            partial[i] = dims[i];
        }
    }
    Some((groups, partial))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// After a whole upload a slot is looked at on the schedule
    /// (`RECHECK_FRAMES`); after its last look, never again without
    /// `VICTORY_HEAP_RECHECK_EVERY`, and with it every so many frames for
    /// good, its looks told apart from the schedule's.
    #[test]
    fn uploaded_textures_are_looked_at_again_every_so_often_only_when_asked() {
        // The schedule, the same with or without the switch.
        let mut at = (0u64, 0u8);
        for (n, wait) in RECHECK_FRAMES.iter().enumerate().skip(1) {
            for every in [0, 300] {
                assert_eq!(next_recheck(at.1, at.0, every), Some((at.0 + wait, n as u8)));
            }
            at = (at.0 + wait, n as u8);
        }
        // Through: no more looks, or one every 300 frames.
        assert_eq!(next_recheck(at.1, at.0, 0), None);
        let first = next_recheck(at.1, at.0, 300).unwrap();
        assert_eq!(first, (at.0 + 300, RECHECK_EVERY_LOOK));
        assert_eq!(next_recheck(first.1, first.0, 300), Some((first.0 + 300, RECHECK_EVERY_LOOK)));
        // A periodic look never goes back to the schedule.
        assert_eq!(next_recheck(RECHECK_EVERY_LOOK, 1000, 0), None);
    }

    /// A texture copied back (`crate::texback`) is left in the state the
    /// list's recording left it in, not in COPY_SOURCE (state 0x800 instead
    /// of 0xc0 before), and its texels still reach title memory, whatever
    /// that last state is.
    #[test]
    fn water_readback_preserves_the_final_texture_state() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_SAMPLE_DESC};
        use windows::core::IUnknown;

        let Some(host) = crate::host::host() else { return };
        // An 8x8 R32_FLOAT texture is a kind copied back on this thread,
        // whatever `VICTORY_TEXTURE_BACK` says.
        struct ResetTestKinds(Option<&'static [(u64, u32, u32)]>);
        impl Drop for ResetTestKinds {
            fn drop(&mut self) {
                crate::texback::TEST_KINDS.set(self.0);
            }
        }
        let _test_kinds = ResetTestKinds(crate::texback::TEST_KINDS.replace(Some(&[(8, 8, 41)])));
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 8,
            Height: 8,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut image = std::ptr::null();
        assert_eq!(
            crate::resource::create_committed(
                std::ptr::null(),
                (&raw const heap).cast(),
                0,
                (&raw const desc).cast(),
                0,
                std::ptr::null(),
                std::ptr::from_ref(&ID3D12Resource::IID).cast(),
                &mut image,
            ),
            crate::object::S_OK
        );
        // SAFETY: create_committed returned an owned title COM reference.
        let _owner = unsafe { IUnknown::from_raw(image.cast_mut().cast()) };
        let copy = crate::resource::host_copy(image).unwrap();
        let (_, first, _) = crate::resource::title_texture(image).unwrap();
        let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
            | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
        for (last, value) in [(srv, 1.0f32), (uav, 2.0), (srv | source, 3.0), (source, 4.0)] {
            let list = host.new_list().unwrap();
            crate::list::ensure_state(&list, image, D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32);
            let rtv = host.rtv(Some(&copy.texture), None);
            // SAFETY: the list is open and the view names this render target.
            unsafe { list.list.ClearRenderTargetView(rtv, &[value; 4], None) };
            readable(
                &list,
                ResourceType::Uav,
                &View::Unordered(image as usize, 0, None),
            );
            crate::list::ensure_state(&list, image, last.0 as u32);
            list.close();
            host.execute(&[&list]);
            // SAFETY: the owned linear allocation starts with this texel and the readback has completed.
            assert_eq!(unsafe { (first as *const f32).read_unaligned() }, value);
            assert_eq!(copy.state.load(Ordering::Relaxed), last.0 as u32);
        }
    }

    /// With a heap map, a table whose entries lie below the identity window
    /// is read in place, and one whose entries reach past it (its title
    /// slots have no host slot at their own index) is made afresh in
    /// dynamic slots, which follow the map's slot.
    #[test]
    fn tables_past_the_heap_maps_window_are_made_afresh() {
        use crate::descriptor::host::{DYNAMIC, TEST_MAP};
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().expect("host list");
        let null: This = std::ptr::null();
        let mut heap_obj: This = null;
        let desc = [0u32, 64, 1, 0, 0, 0, 0, 0];
        let iid = ID3D12DescriptorHeap::IID;
        assert_eq!(
            crate::descriptor::create_heap(
                null,
                desc.as_ptr().cast(),
                std::ptr::from_ref(&iid).cast(),
                &mut heap_obj,
            ),
            crate::object::S_OK
        );
        let start = crate::descriptor::heap(heap_obj).start;
        TEST_MAP.set(Some((16, 24)));
        let heap = crate::descriptor::heap(heap_obj).host().expect("a host heap");
        TEST_MAP.set(None);
        assert_eq!(heap.count(), 16);

        let mut state = State::default();
        state.set_heaps(&[heap_obj]);
        // Entry 1 of the table: one descriptor past its start.
        let used = [UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        }];
        // A table at 2: entry 1 is title slot 3, in the window.
        state.set_table(false, 0, start + 2 * 32);
        assert!(state.tables(&list, &used, &[], &[], false).is_empty(), "read in place");
        // A table at 15: entry 1 is title slot 16, past it.
        state.set_table(false, 0, start + 15 * 32);
        let made = state.tables(&list, &used, &[], &[], false);
        assert_eq!(made.len(), 1, "made afresh");
        let first = made[0].1 / 32;
        assert!((25..25 + DYNAMIC).contains(&first), "{first}: a dynamic slot");
        list.close();
        drop(state);
        let release = crate::object::slot::<extern "system" fn(This) -> u32>(heap_obj, 0x10);
        assert_eq!(release(heap_obj), 0);
    }

    #[test]
    fn dispatch_x_thread_dimensions_convert_to_groups_and_partial_limits() {
        // Normal Dispatch / DispatchX without bit 5 passes group counts through.
        assert_eq!(
            dispatch_dimensions([48, 1, 1], [64, 1, 1], 0),
            Some(([48, 1, 1], [0, 0, 0]))
        );
        assert_eq!(
            dispatch_dimensions([48, 1, 1], [64, 1, 1], 0x8000),
            Some(([48, 1, 1], [0, 0, 0]))
        );
        // Bit 5 (0x20 / 0x8020): raw thread counts -> ceil(threads / group) + partial limits.
        assert_eq!(
            dispatch_dimensions([48, 1, 1], [64, 1, 1], 0x20),
            Some(([1, 1, 1], [48, 0, 0]))
        );
        assert_eq!(
            dispatch_dimensions([1, 1, 1], [64, 1, 1], 0x8020),
            Some(([1, 1, 1], [1, 0, 0]))
        );
        assert_eq!(
            dispatch_dimensions([65, 1, 1], [64, 1, 1], 0x20),
            Some(([2, 1, 1], [65, 0, 0]))
        );
        // Exact multiple of group size needs no partial-lane limit.
        assert_eq!(
            dispatch_dimensions([128, 1, 1], [64, 1, 1], 0x20),
            Some(([2, 1, 1], [0, 0, 0]))
        );
        // 3D partial dimensions.
        assert_eq!(
            dispatch_dimensions([10, 16, 5], [8, 8, 4], 0x20),
            Some(([2, 2, 2], [10, 0, 5]))
        );
        // Zero threads along any axis is a no-op.
        assert_eq!(dispatch_dimensions([0, 1, 1], [64, 1, 1], 0x20), None);
    }

    #[test]
    fn a_lone_record_opens_a_window_at_the_remembered_step() {
        // (a mesh dispatch is kind 10, a draw kind 0)
        let remembered = Some((7u64, 10u32, 12u32, 32u32));
        // the same buffer, kind and stride: sixteen records at the title's step
        assert_eq!(jump_window(remembered, (7, 10, 12), 1 << 20), Some((32, 16)));
        // never past the buffer: 100 bytes left hold three records 32 apart
        assert_eq!(jump_window(remembered, (7, 10, 12), 100), Some((32, 3)));
        // one record fits: nothing to open
        assert_eq!(jump_window(remembered, (7, 10, 12), 40), None);
        // another buffer, kind or stride, or nothing remembered: alone, as before
        assert_eq!(jump_window(remembered, (8, 10, 12), 1 << 20), None);
        assert_eq!(jump_window(remembered, (7, 0, 12), 1 << 20), None);
        assert_eq!(jump_window(remembered, (7, 10, 16), 1 << 20), None);
        assert_eq!(jump_window(None, (7, 10, 12), 1 << 20), None);
    }

    #[test]
    fn storing_dispatches_and_indirect_always_close_prelude_gather() {
        // Default (`close_all = false`): read-only dispatches keep gathering open,
        // storing dispatches MUST close gathering so ExecuteIndirect is never
        // hoisted into HostList::prelude ahead of its producer dispatch.
        assert!(!super::dispatch_should_close_gather(false, false));
        assert!(super::dispatch_should_close_gather(false, true));
        // `VICTORY_DISPATCH_GATHER_CLOSE=1` (`close_all = true`): every dispatch closes.
        assert!(super::dispatch_should_close_gather(true, false));
        assert!(super::dispatch_should_close_gather(true, true));

        // Default (`close_all = false`): storing indirect pipelines always close gathering;
        // non-storing indirect dispatches keep gathering open.
        assert!(!super::indirect_should_close_gather(false, false, false));
        assert!(!super::indirect_should_close_gather(false, true, false));
        assert!(super::indirect_should_close_gather(false, false, true));
        assert!(super::indirect_should_close_gather(false, true, true));
        // `VICTORY_INDIRECT_GATHER_CLOSE=1` (`close_all = true`): non-windowable (`!could`) closes too.
        assert!(super::indirect_should_close_gather(true, false, false));
        assert!(!super::indirect_should_close_gather(true, true, false));
    }

    #[test]
    fn root_constants_stay_inline_up_to_16_dwords_and_report_real_mutations() {
        let mut rc = super::RootConstants::default();
        assert!(rc.is_empty());
        assert!(!rc.set(&[], 0));
        assert!(rc.set(&[10, 20, 30], 2));
        assert_eq!(&*rc, &[0, 0, 10, 20, 30]);
        assert!(rc.overflow.is_empty(), "5 dwords must stay inline");
        // Re-writing identical values must return `false` so dirty_roots stays clean.
        assert!(!rc.set(&[10, 20, 30], 2));
        assert!(rc.set(&[99], 15));
        assert_eq!(rc.len(), 16);
        assert!(rc.overflow.is_empty(), "16 dwords must stay inline");
        // Spilling past 16 dwords preserves all earlier inline dwords.
        assert!(rc.set(&[77, 88], 16));
        assert_eq!(rc.len(), 18);
        assert_eq!(rc[2], 10);
        assert_eq!(rc[15], 99);
        assert_eq!(rc[16..18], [77, 88]);
        assert!(!rc.set(&[77, 88], 16));
    }

    #[test]
    fn pipe_bind_cache_tracks_per_stage_dirty_roots_independently() {
        let mut cache = super::PipeBindCache::default();
        cache.stages[0].dirty_roots = 0;
        cache.stages[1].dirty_roots = 0;
        // Dirtying root slot 5 marks BOTH stages dirty.
        cache.mark_dirty_root(1u64 << 5);
        assert_eq!(cache.stages[0].dirty_roots, 1u64 << 5);
        assert_eq!(cache.stages[1].dirty_roots, 1u64 << 5);
        // A 1-stage VS-only draw clearing stage 0 MUST leave stage 1 dirty for a later PS draw.
        cache.stages[0].dirty_roots = 0;
        assert_eq!(cache.stages[1].dirty_roots, 1u64 << 5);
        // Root parameter deduplication skips identical `(kind, addr)` binds until invalidated.
        assert!(cache.bind_param(3, super::ROOT_KIND_SRV, 0xdead_beef));
        assert!(!cache.bind_param(3, super::ROOT_KIND_SRV, 0xdead_beef));
        assert!(cache.bind_param(3, super::ROOT_KIND_SRV, 0xcafe_babe));
        cache.invalidate_param(3);
        assert!(cache.bind_param(3, super::ROOT_KIND_SRV, 0xcafe_babe));
    }

    #[test]
    fn table_plan_precomputes_cbv_mask_and_non_cbv_entries() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        let used = vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                slot: 1,
                table_offset_dwords: 16,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
            },
            UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Table,
                slot: 4,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                slot: 4,
                table_offset_dwords: 24,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
            },
        ];
        let plan = super::TablePlan::new(&used, &[], &[]);
        assert_eq!(plan.cbv_mask, 1u64 << 4);
        assert_eq!(plan.slots.len(), 2);
        assert_eq!(plan.slots[0].slot, 1);
        assert_eq!(plan.slots[0].max_offset_dwords, 16);
        assert_eq!(plan.slots[0].non_cbv, vec![(2, ResourceType::Srv)]);
        assert_eq!(plan.slots[1].slot, 4);
        assert_eq!(plan.slots[1].max_entry, 3);
        assert_eq!(plan.slots[1].non_cbv, vec![(3, ResourceType::Uav)]);
    }

    #[test]
    fn state_detach_and_reset_preserve_warm_collection_capacities() {
        let mut state = super::State::default();
        state.set_constants(false, 2, &[1, 2, 3, 4], 0);
        state.fresh_tables.reserve(64);
        state.table_words.reserve(64);
        let fresh_cap = state.fresh_tables.capacity();
        let words_cap = state.table_words.capacity();
        let gfx_cap = state.graphics.capacity();
        let detached = state.detach();
        assert_eq!(detached.tables_held(), 0);
        assert!(state.fresh_tables.capacity() >= fresh_cap);
        assert!(state.table_words.capacity() >= words_cap);
        assert!(state.graphics.capacity() >= gfx_cap);
        state.reset(std::ptr::null());
        assert!(state.fresh_tables.capacity() >= fresh_cap);
        assert!(state.table_words.capacity() >= words_cap);
        assert!(state.graphics.capacity() >= gfx_cap);
    }

    #[test]
    fn dynamic_slab_coalesces_adjacent_allocs_and_rolls_back_rejected_binds() {
        use windows::core::Interface;
        let desc = [0u32, 64, 1, 0, 0, 0, 0, 0];
        let iid = windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap::IID;
        let mut heap_ptr: crate::object::This = std::ptr::null();
        assert_eq!(
            crate::descriptor::create_heap(
                std::ptr::null(),
                desc.as_ptr().cast(),
                std::ptr::from_ref(&iid).cast(),
                &mut heap_ptr,
            ),
            crate::object::S_OK
        );
        let release_heap = |h: crate::object::This| {
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(h, 0x10)(h)
        };
        let heap = crate::descriptor::heap(heap_ptr);
        let Some(host) = heap.host() else {
            assert_eq!(release_heap(heap_ptr), 0);
            return;
        };
        let free_before = host.free_dynamic();
        let mut state = super::State::default();
        let hp = std::ptr::from_ref(heap) as usize;
        assert_eq!(host.dynamic_try_slab(16, u32::MAX), None, "try_slab skips cleanly below min_free");
        let a0 = state.alloc_dynamic(hp, host, 4).expect("first small slab alloc");
        let a1 = state.alloc_dynamic(hp, host, 6).expect("second small slab alloc");
        assert_eq!(a1, a0 + 4);
        assert_eq!(state.dynamic.len(), 1, "contiguous small-slab slices coalesce into 1 entry");
        let m0 = state.alloc_dynamic(hp, host, 12).expect("first med slab alloc");
        let m1 = state.alloc_dynamic(hp, host, 16).expect("second med slab alloc");
        assert_eq!(m1, m0 + 12);
        assert_eq!(state.tables_held(), 38);
        let reserved = state.dynamic.len();
        let reserved_last_n = state.dynamic.last().unwrap().3;
        let m2 = state.alloc_dynamic(hp, host, 10).expect("rejected slice");
        assert_eq!(m2, m0 + 28);
        assert_eq!(state.tables_held(), 48);
        state.release_rejected(reserved, reserved_last_n);
        assert_eq!(state.tables_held(), 38, "rejected slice rolled back cleanly");
        assert!(state.dynamic_slabs.iter().all(Option::is_none), "unused slab tails returned on reject");
        assert_eq!(host.free_dynamic(), free_before - 38, "exact used count retained");
        let detached = state.detach();
        assert_eq!(detached.tables_held(), 38);
        drop(detached);
        assert_eq!(host.free_dynamic(), free_before, "all dynamic slots returned on drop");
        assert_eq!(release_heap(heap_ptr), 0);
    }
}
