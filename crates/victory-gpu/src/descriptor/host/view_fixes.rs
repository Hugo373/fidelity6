//! VIcky: fixes for a bindless slot whose host view is null or wrong while
//! the texture's bytes are right .
//! Each is behind a switch, off by default; their counters are on one
//! line every five seconds (`view fixes:`, [`lines`]).
//!
//! - `VICTORY_POOL_RETRY=1` (path A, the heap map's pool used up): a title
//!   slot past the identity window that finds no pool slot reads the guard
//!   slot. The texture pass uploaded it all the same and marked it done, so
//!   the slot stayed null until its memory changed. With the switch:
//!   - the pass keeps such a slot due (next frame in a bake draw's pass,
//!     else in [`RETRY_FRAMES`]) and skips its upload
//!     ([`note_refused`], [`take_refused`], [`HostHeap::texture_slot_retry`]);
//!   - a slot made null because a newer view of other memory there made it
//!     stale (`HostHeap::unmake`), or because its memory is not mapped any
//!     more (`HostHeap::texture_slot_gone`), gives its pool slot back
//!     ([`HostHeap::fix_unmap`]; only with the slot state held alone);
//!   - a bake draw's pass reclaims at once when it meets a refusal, not at
//!     most every two seconds ([`BakePass`], [`bake_reclaim`]);
//!   - the reclaim also gives back the pool slots of placed textures whose
//!     memory is not mapped ([`HostHeap::unmapped_placed`]); those stay in
//!     the spans and the queue, and are made again once their memory is.
//! - `VICTORY_BAKE_SYNC=1` (path B): see `crate::draw::slot_audit`.
//! - `VICTORY_RECORD_STABLE=1` (path C, a torn record): a record is read
//!   until two reads agree ([`record`], at most [`STABLE_TRIES`] more
//!   reads), and read again after its making: a record that changed
//!   meanwhile is made again ([`after_make`]).
//! - `VICTORY_SHAPE_BLANK=1` (path D): the filler words 1 and 13 of a placed
//!   view's resource description are blank in its shape
//!   ([`shape_resource`], so two views that differ only there have one
//!   record) and are left out where a slot keeps showing the old view of a
//!   texture (`same_placed_texture`, [`same_resource`]), as
//!   `crate::resource::texture_at` keys its textures.
//! - `VICTORY_VIEW_SRGB`: not done (the host would need castable formats or
//!   typeless host copies of sRGB families); the audit counts `srgb-lost`.

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{HostHeap, Made, TITLE_SLOT_BYTES};
use crate::descriptor::slot_map::SlotMap;
use crate::descriptor::{VIEW_TAG, View, view_at};

/// A switch that is on only when set to `1`, said once when it is.
fn switch(name: &str, said: &str) -> bool {
    let on = std::env::var_os(name).is_some_and(|v| v == "1");
    if on {
        tracing::info!("{said} ({name}=1)");
    }
    on
}

/// `VICTORY_POOL_RETRY=1` (see the module's note).
pub(crate) fn pool_retry() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        switch(
            "VICTORY_POOL_RETRY",
            "view fixes: a texture slot refused a heap map pool slot stays due and is not uploaded; slots made null give \
             their pool slot back; bake passes reclaim at once; the reclaim takes placed slots whose memory is unmapped",
        )
    })
}

/// `VICTORY_BAKE_SYNC=1` (`crate::draw::slot_audit`).
pub(crate) fn bake_sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        switch(
            "VICTORY_BAKE_SYNC",
            "view fixes: the heap sync runs before a bake draw's texture pass, and the draw's candidate source slots are made",
        )
    })
}

/// `VICTORY_RECORD_STABLE=1` (see the module's note).
pub(crate) fn record_stable() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        switch(
            "VICTORY_RECORD_STABLE",
            "view fixes: a slot's record is read until two reads agree, and made again if it changed during its making",
        )
    })
}

/// `VICTORY_SHAPE_BLANK=1` (see the module's note).
pub(crate) fn shape_blank() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        switch(
            "VICTORY_SHAPE_BLANK",
            "view fixes: the filler words 1 and 13 of a placed view's description are blank in its shape and left out \
             where a slot keeps showing the old view of a texture",
        )
    })
}

/// Whether any of the fixes is on (for the five-second line).
pub(crate) fn any() -> bool {
    pool_retry() || bake_sync() || record_stable() || shape_blank()
}

/// The counters on the `view fixes:` line, since the start.
#[derive(Clone, Copy)]
pub(crate) enum N {
    /// POOL_RETRY: slots of the texture pass refused a pool slot, kept due.
    Kept,
    /// POOL_RETRY: pool slots given back by a stale slot's unmaking.
    UnmapStale,
    /// POOL_RETRY: pool slots given back when the memory went.
    UnmapGone,
    /// POOL_RETRY: reclaims at once for a bake draw's pass.
    BakeReclaims,
    /// POOL_RETRY: pool slots given back by the reclaim, of placed textures
    /// whose memory is not mapped.
    Unmapped,
    /// BAKE_SYNC: syncs before a bake draw's pass, and their microseconds.
    Syncs,
    SyncUs,
    /// BAKE_SYNC: candidate source slots made, and of them made anew.
    Made,
    MadeAnew,
    /// RECORD_STABLE: reads that differed and were read again; reads that
    /// still differed after [`STABLE_TRIES`].
    Retried,
    GaveUp,
    /// RECORD_STABLE: records found changed after their making, made again.
    Remade,
    /// The keep-old-view rule met two views of one texture that differ only
    /// in the filler words (kept with SHAPE_BLANK, made null without).
    Padding,
    /// Placed views written with filler in words 1 or 13 (each a shape of
    /// its own without SHAPE_BLANK).
    Filler,
    /// Makings that found no pool slot even after the reclaim: the slot
    /// reads the guard (counted with or without the switches).
    Guard,
}

const COUNTERS: usize = N::Guard as usize + 1;
static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// Adds `n` to counter `which`.
pub(crate) fn count(which: N, n: u64) {
    COUNTS[which as usize].fetch_add(n, Relaxed);
}

fn get(which: N) -> u64 {
    COUNTS[which as usize].load(Relaxed)
}

// D: the filler words.

/// `resource` (a placed view's resource description) as a shape keeps it:
/// with `blank`, its filler words 1 and 13 are 0. Counts filler seen.
pub(crate) fn shape_resource(resource: &[u32; 14], blank: bool) -> [u32; 14] {
    if resource[1] == 0 && resource[13] == 0 {
        return *resource;
    }
    count(N::Filler, 1);
    let mut out = *resource;
    if blank {
        (out[1], out[13]) = (0, 0);
    }
    out
}

/// Whether two resource descriptions are one texture's: equal, or with
/// `blank` equal but for the filler words 1 and 13. Pure, for testing.
pub(crate) fn same_resource_with(a: &[u32; 14], b: &[u32; 14], blank: bool) -> bool {
    if blank { a[0] == b[0] && a[2..13] == b[2..13] } else { a == b }
}

/// [`same_resource_with`] as `VICTORY_SHAPE_BLANK` says, counting the pairs
/// that differ only in the filler ([`N::Padding`]).
pub(super) fn same_resource(a: &[u32; 14], b: &[u32; 14]) -> bool {
    if a == b {
        return true;
    }
    if !same_resource_with(a, b, true) {
        return false;
    }
    count(N::Padding, 1);
    shape_blank()
}

// C: torn records.

/// Reads after the first that [`record`] takes at most for two to agree.
pub(crate) const STABLE_TRIES: u32 = 8;

/// Reads with `read` until two in a row agree, at most `tries` more:
/// (the last value read, how many reads differed from the one before, and
/// whether it gave up). Pure, for testing.
pub(crate) fn stable_read<T: PartialEq + Copy>(mut read: impl FnMut() -> T, tries: u32) -> (T, u32, bool) {
    let mut last = read();
    for n in 0..tries {
        let again = read();
        if again == last {
            return (again, n, false);
        }
        last = again;
    }
    (last, tries, true)
}

/// `N` words of title memory at `handle`, each read once (volatile, so that
/// two reads in a row are two reads).
pub(crate) fn words_now<const W: usize>(handle: u64) -> [u32; W] {
    if !handle.is_multiple_of(4) {
        // SAFETY: as below, unaligned.
        return unsafe { (handle as *const [u32; W]).read_unaligned() };
    }
    let at = handle as *const u32;
    // SAFETY: the handle is a descriptor slot of 32 bytes in title memory,
    // aligned to a word.
    std::array::from_fn(|k| unsafe { at.add(k).read_volatile() })
}

/// The record (tag and two words) at title descriptor `handle`: read once,
/// or with `VICTORY_RECORD_STABLE=1` until two reads agree.
pub(crate) fn record(handle: u64) -> [u32; 3] {
    if !record_stable() {
        // SAFETY: the handle is a descriptor slot in title memory.
        return unsafe { (handle as *const [u32; 3]).read_unaligned() };
    }
    let (words, differed, gave_up) = stable_read(|| words_now::<3>(handle), STABLE_TRIES);
    if differed > 0 {
        count(N::Retried, 1);
    }
    if gave_up {
        count(N::GaveUp, 1);
    }
    words
}

/// After a slot was made from `record` (giving `view`): with
/// `VICTORY_RECORD_STABLE=1` the record at `handle` is read again, and if it
/// changed meanwhile the slot is made again from it with `make` (at most
/// twice). The view made last.
pub(crate) fn after_make(
    handle: u64,
    mut record: [u32; 3],
    mut view: Option<View>,
    mut make: impl FnMut([u32; 3]) -> Option<View>,
) -> Option<View> {
    if !record_stable() {
        return view;
    }
    for _ in 0..2 {
        let now = self::record(handle);
        if now == record {
            break;
        }
        count(N::Remade, 1);
        record = now;
        view = make(now);
    }
    view
}

// A: the heap map's pool.

thread_local! {
    /// POOL_RETRY: the title slots this thread's makings found no pool slot
    /// for since [`take_refused`] last took them.
    static REFUSED: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    /// POOL_RETRY: 1 while a bake draw's pass may reclaim at once, 2 once it
    /// has ([`BakePass`]); 0 otherwise.
    static BAKE: Cell<u8> = const { Cell::new(0) };
}

/// A making of title slot `index` found no pool slot even after the
/// reclaim (`HostHeap::mirror_view`): counted, and with
/// `VICTORY_POOL_RETRY=1` noted for this thread's texture pass.
pub(super) fn note_refused(index: u32) {
    count(N::Guard, 1);
    if pool_retry() {
        // (Only the texture pass's thread takes them: on the sync's threads
        // they would pile up, so a thread keeps at most this many.)
        REFUSED.with_borrow_mut(|r| {
            if r.len() < 1 << 16 {
                r.push(index);
            }
        });
    }
}

/// The title slots noted by [`note_refused`] on this thread since the last
/// take (none without `VICTORY_POOL_RETRY=1`).
pub(crate) fn take_refused() -> Vec<u32> {
    if !pool_retry() {
        return Vec::new();
    }
    REFUSED.with_borrow_mut(std::mem::take)
}

/// POOL_RETRY: while it lives, this thread runs a bake draw's pass, which
/// may reclaim at once, once ([`bake_reclaim`]).
pub(crate) struct BakePass(u8);

impl BakePass {
    pub(crate) fn enter() -> Self {
        BakePass(BAKE.replace(1))
    }
}

impl Drop for BakePass {
    fn drop(&mut self) {
        BAKE.set(self.0);
    }
}

/// POOL_RETRY: frames a slot refused a pool slot waits before it is handed
/// out again outside a bake draw's pass (in one, 1): thousands of refused
/// slots must not fill each pass's 4,096 while the pool stays used up.
pub(crate) const RETRY_FRAMES: u64 = 8;

/// POOL_RETRY: the frame from which a slot refused a pool slot in `frame` is
/// due again ([`RETRY_FRAMES`]).
pub(crate) fn retry_due(frame: u64) -> u64 {
    frame + if BAKE.get() != 0 { 1 } else { RETRY_FRAMES }
}

/// Whether the reclaim may run now although its two seconds are not over:
/// once in a bake draw's pass, with `VICTORY_POOL_RETRY=1`.
pub(super) fn bake_reclaim() -> bool {
    if !pool_retry() || BAKE.get() != 1 {
        return false;
    }
    BAKE.set(2);
    count(N::BakeReclaims, 1);
    true
}

/// The heap map's pool as last seen ([`HostHeap::pool_seen`]): title slots
/// mapped, pool slots free, quarantined, refusals since the start; and
/// whether it was seen at all.
static POOL: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

impl HostHeap {
    /// POOL_RETRY: title slot `index` was made null (`made` held alone):
    /// its pool slot, if it holds one, is given back (quarantined until the
    /// submissions running now are done), counted as `why`.
    pub(super) fn fix_unmap(&self, made: &Made, index: u32, why: N) {
        if !pool_retry() {
            return;
        }
        let Some(map) = made.map.as_ref() else {
            return;
        };
        if index < map.window() {
            return;
        }
        // (Not if its unmaking was left for later, `par_stale`: it still
        // holds its view.)
        if !map.host(index).is_some_and(|host| made.key(host) == 0) {
            return;
        }
        // (VIcky, `VICTORY_POOL_PIN=1`: nor if it is pinned.)
        if super::pool_pin::pinned(self.id, index) {
            super::pool_pin::count(super::pool_pin::N::Spared, 1);
            return;
        }
        self.unmap(made, index);
        count(why, 1);
    }

    /// POOL_RETRY: the mapped title slots whose record is a view of a placed
    /// texture whose memory is not mapped (`start`: where the title's
    /// descriptors start), for the reclaim.
    pub(super) fn unmapped_placed(&self, map: &SlotMap, start: u64) -> Vec<u32> {
        map.mapped()
            .map(|(title, _)| title)
            .filter(|&title| {
                let handle = start + u64::from(title) * TITLE_SLOT_BYTES;
                // SAFETY: `title < title_count`, a slot of the live title heap.
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                if tag != VIEW_TAG {
                    return false;
                }
                match view_at(i, generation) {
                    Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        let len = crate::resource::placed_bytes(&resource).unwrap_or(1);
                        crate::texture::mapped_bytes(address as *const u8, len as usize) == 0
                    }
                    _ => false,
                }
            })
            .collect()
    }

    /// BAKE_SYNC: the record title slot `index`'s host slot was last made
    /// from (0: none, or no host slot).
    pub(crate) fn slot_key(&self, index: u32) -> u64 {
        let made = self.made.read().unwrap_or_else(|e| e.into_inner());
        made.host(index).and_then(|host| made.key_of(host)).unwrap_or(0)
    }

    /// POOL_RETRY: slot `index` (handed out with `write`) found no pool
    /// slot: it stays in the queue, due from frame `due`.
    pub(crate) fn texture_slot_retry(&self, index: u32, write: u64, due: u64) {
        crate::lot4::locks::mutex(crate::lot4::locks::Lock::Textures, &self.textures).not_ready(index, write, due);
        count(N::Kept, 1);
    }

    /// The heap map's pool, for the five-second line: looked at once a
    /// second at most, when the slot state is free.
    pub(crate) fn pool_seen(&self) {
        static LAST: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let last = LAST.load(Relaxed);
        if now < last.saturating_add(1000) || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
            return;
        }
        let Ok(made) = self.made.try_read() else {
            return;
        };
        let Some(stats) = made.map.as_ref().map(SlotMap::stats) else {
            return;
        };
        if let Some(map) = made.map.as_ref() {
            super::pool_pin::reserve_seen(map.reserve_counts());
        }
        drop(made);
        let values = [u64::from(stats.mapped), u64::from(stats.free), u64::from(stats.quarantined), stats.refused, 1];
        for (to, v) in POOL.iter().zip(values) {
            to.store(v, Relaxed);
        }
    }
}

/// The fewest free dynamic slots of a view heap since the start, and the
/// region's size ([`dynamic_left`]).
static DYNAMIC_LOW: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];

/// VIcky (Fable 2026-11-28): a view
/// heap's dynamic region (`super::DYNAMIC` slots) has `left` free after a
/// table took its slots; the low-water mark goes on the pool clause.
pub(super) fn dynamic_left(left: u32, size: u32) {
    DYNAMIC_LOW[0].fetch_min(u64::from(left), Relaxed);
    DYNAMIC_LOW[1].store(u64::from(size), Relaxed);
}

/// A clause for the five-second line of placed texture views: the heap
/// map's pool as last seen (empty before it is seen), and the dynamic
/// slots' low-water mark (empty before a table took any).
pub(crate) fn pool_clause() -> String {
    let [mapped, free, quarantined, refused, seen] = [0, 1, 2, 3, 4].map(|i| POOL[i].load(Relaxed));
    let pool = if seen == 0 {
        String::new()
    } else {
        format!(
            "; heap map pool: {mapped} title slots mapped, {free} pool slots free, {quarantined} quarantined, {refused} \
             refusals since the start ({} makings left reading the guard slot after the reclaim)",
            get(N::Guard)
        )
    };
    let [low, size] = [0, 1].map(|i| DYNAMIC_LOW[i].load(Relaxed));
    if low == u64::MAX {
        return pool;
    }
    format!("{pool}; dynamic view slots: at the lowest {low} of {size} free since the start")
}

/// The `view fixes:` line, every five seconds, while a fix or the slot
/// audit is on.
pub(crate) fn lines() {
    // VIcky (`VICTORY_POOL_PIN=1`): its own line.
    super::pool_pin::line();
    // VIcky (`VICTORY_BAKE_FRESH=1`): its own line.
    crate::draw::bake_fresh::line();
    if !any() && !crate::draw::slot_audit::on() {
        return;
    }
    let on = |b: bool| if b { "on" } else { "off" };
    tracing::info!(
        "view fixes, since the start: VICTORY_POOL_RETRY {}: {} texture slots refused a pool slot kept due (upload skipped), \
         {} pool slots given back by stale slots' unmaking, {} when their memory went, {} reclaims at once for bake passes, \
         {} pool slots of placed textures with unmapped memory given back by the reclaim; VICTORY_BAKE_SYNC {}: {} syncs \
         before bake passes ({:.1} ms in all), {} candidate slots made ({} of them anew); VICTORY_RECORD_STABLE {}: {} records \
         read again after two reads differed ({} still differing after {STABLE_TRIES}), {} changed during their making and \
         made again; VICTORY_SHAPE_BLANK {}: {} keeps of an old view met views that differ only in the filler words ({}), \
         {} placed views written with filler in words 1 or 13 ({}){}",
        on(pool_retry()),
        get(N::Kept),
        get(N::UnmapStale),
        get(N::UnmapGone),
        get(N::BakeReclaims),
        get(N::Unmapped),
        on(bake_sync()),
        get(N::Syncs),
        get(N::SyncUs) as f64 / 1000.0,
        get(N::Made),
        get(N::MadeAnew),
        on(record_stable()),
        get(N::Retried),
        get(N::GaveUp),
        get(N::Remade),
        on(shape_blank()),
        get(N::Padding),
        if shape_blank() { "kept" } else { "made null" },
        get(N::Filler),
        if shape_blank() { "one shape with the blank words" } else { "each a shape of its own" },
        crate::draw::slot_audit::clause(),
    );
}

#[cfg(test)]
mod tests {
    use super::super::TextureQueue;
    use super::*;

    /// A torn read is read again until two reads agree; a steady one is
    /// read twice; one that never settles gives up after the tries.
    #[test]
    fn a_torn_record_is_read_again_until_two_reads_agree() {
        let reads = [[1u32, 2, 3], [1, 9, 9], [1, 9, 9]];
        let mut at = 0;
        let (words, differed, gave_up) = stable_read(
            || {
                let w = reads[at.min(reads.len() - 1)];
                at += 1;
                w
            },
            STABLE_TRIES,
        );
        assert_eq!((words, differed, gave_up), ([1, 9, 9], 1, false));
        assert_eq!(at, 3, "the first, the one that differed, the one that agreed");
        let (words, differed, gave_up) = stable_read(|| [4u32, 5, 6], STABLE_TRIES);
        assert_eq!((words, differed, gave_up), ([4, 5, 6], 0, false));
        let mut n = 0u32;
        let (_, differed, gave_up) = stable_read(
            || {
                n += 1;
                [n, 0, 0]
            },
            STABLE_TRIES,
        );
        assert!(gave_up);
        assert_eq!(differed, STABLE_TRIES);
        assert_eq!(n, STABLE_TRIES + 1);
    }

    /// The filler words 1 and 13 are blank in a shape with the switch and
    /// kept without it; two descriptions that differ only there are one
    /// texture's with it, two without; any other word still tells them apart.
    #[test]
    fn the_filler_words_are_blank_in_shapes_and_left_out_of_the_same_texture() {
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let blank = shape_resource(&resource, true);
        assert_eq!((blank[1], blank[13]), (0, 0));
        assert_eq!(blank[0], resource[0]);
        assert_eq!(blank[2..13], resource[2..13]);
        assert_eq!(shape_resource(&resource, false), resource);
        let mut stacked = resource;
        (stacked[1], stacked[13]) = (0xdead_beef, 0x1234_5678);
        assert_eq!(shape_resource(&stacked, true), blank, "other filler, the same shape");
        assert!(same_resource_with(&resource, &stacked, true));
        assert!(!same_resource_with(&resource, &stacked, false));
        let mut wider = resource;
        wider[4] += 1;
        assert!(!same_resource_with(&resource, &wider, true));
        let mut other_kind = resource;
        other_kind[0] = 1;
        assert!(!same_resource_with(&resource, &other_kind, true));
        assert!(same_resource_with(&resource, &resource, false));
    }

    /// A slot refused a pool slot stays in the queue, due again from the
    /// frame said and not before; a slot done leaves it.
    #[test]
    fn a_pool_refusal_keeps_the_slot_due() {
        let mut q = TextureQueue::default();
        q.written(7, 10, 0, false);
        q.written(8, 10, 0, false);
        let due = q.due_by(10, 100, false);
        let w7 = due.iter().find(|d| d.0 == 7).unwrap().1;
        let w8 = due.iter().find(|d| d.0 == 8).unwrap().1;
        // Slot 7 refused (as `HostHeap::texture_slot_retry` does), slot 8 uploaded.
        q.not_ready(7, w7, 11);
        q.done(8, w8);
        assert!(q.due_by(10, 100, false).is_empty(), "not again in the same frame");
        let next: Vec<u32> = q.due_by(11, 100, false).into_iter().map(|d| d.0).collect();
        assert_eq!(next, [7], "due again the next frame; the uploaded one is out of the queue");
        // The refusals this thread noted are taken once (with the switch on;
        // without it nothing is noted and nothing taken).
        if pool_retry() {
            note_refused(7);
            assert_eq!(take_refused(), [7]);
        }
        assert!(take_refused().is_empty());
    }
}
