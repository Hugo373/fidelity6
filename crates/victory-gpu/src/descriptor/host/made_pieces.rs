//! VIcky, structural lever 1 of the 2026-11-29 round 3 plan
//! (`VICTORY_MADE_PIECES=1|alt|check`; off by default): every hot making of
//! a heap slot takes the heap's slot state (`made`) shared plus the slot's
//! piece, alone only for the work that changes the whole heap.
//!
//! Why (section 1): the title's
//! recording threads wait 68-72 ms a frame for `made` (46 % behind the heap
//! sync, 32-35 % behind the pass over buffer views, the rest behind each
//! other), and with `VICTORY_THIN` our translating threads wait 69 ms beside
//! the submitting thread's burst. `VICTORY_MADE_READ` answers 59-70 % of the
//! looks shared, but the shared look itself waits 64-66 ms behind the
//! holders that take `made` alone: the sync (17.9 ms of mirroring a frame),
//! the pass (8.2 ms a pass) and every making. Shortening the readers did
//! nothing while every writer still held the whole heap for one slot.
//!
//! What exists: `made` in [`par_mirror::PIECES`] pieces (slot `i` in piece
//! `i % 64`, [`par_mirror::Pieces`]), from noaclr 589848256d (in the tree
//! as `par_mirror`), with its rules for stale slots of other pieces
//! (`HostHeap::in_piece`, `HostHeap::par_stale`) and for keeps
//! ([`par_mirror::keep_now`]); `Made`'s keys are atomics and its pool and
//! cache have locks of their own. Only the pass's extra threads made slots
//! with `made` shared. The idea of a lock per slot for every maker is the
//! cool_fox tree's (6c17ce986, a1bdba4cf); here the 64 pieces stand in for
//! it, so `Made` keeps its shape and its 30 call sites.
//!
//! With the switch on, these take `made` shared and make each slot with its
//! piece locked:
//! - `HostHeap::mirror`, one slot at a time (draws, the title's view calls
//!   and copies, the sync's one-by-one walk), and `VICTORY_MIRROR_TRY`'s
//!   making at the call (a shared hold tried instead of an alone one);
//! - the heap sync's chunks ([`HostHeap::mirror_due_sync`], from the walk
//!   with `VICTORY_HEAP_SYNC_THREADS`), and
//! - the pass over buffer views on one thread, its chunks
//!   ([`HostHeap::mirror_chunk_pass`]) or its slots one by one
//!   (`HostHeap::mirror_with`); with the switch set its own threads take
//!   the pieces too (`par_mirror::pass_pieces`).
//!
//! Two threads making the same slot take the same piece: a slot is made
//! once from a record, and the second finds it made (`Count::Same`). Two
//! slots in different pieces touch only their own keys and heap map
//! entries; the sets they note into, the pool and the cache are behind
//! their own locks. A stale slot of another piece is unmade once the
//! making's piece is let go of, under its own piece, and only if nobody
//! made it again meanwhile (noaclr's check). No thread holds two pieces.
//!
//! What the switch changes against `par_mirror`'s rounds, which hold `made`
//! alone around their chunks:
//! - keeps are made at once ([`keeps_now`]): a draw may make a slot again
//!   before a chunk would have made its gathered keeps, and the resource a
//!   slot views must never be let go of after it;
//! - the sync's chunks make each slot the usual way (`HostHeap::mirror_made`)
//!   from the record the walk read (the lean chunk's records, with
//!   `VICTORY_HEAP_SYNC_LEAN`), never the lean chunk's way: it writes the
//!   heap map's entries at the chunk's end, which could zero an entry a
//!   draw had just written for the same slot;
//! - a making that finds the heap map's pool used up is made again alone
//!   (the usual way gives back other slots' pool slots, `HostHeap::reclaim`;
//!   74k pool slots are free in the title's world).
//!
//! What stays alone: the whole-heap work (`reclaim`, `make_room`, the
//! table sweep, the texture queue's looks, the diagnostics), the texture
//! pass over slots picked by index and the slots that waited for a texture
//! (`crate::descriptor::make_waiting`), both inside [`Alone`]: the terrain's
//! page table is made there (`crate::pickown`), and its slot is to be made
//! as before. `VICTORY_PARALLEL_MIRROR`'s rounds hold it alone too.
//! `VICTORY_MADE_READ`'s shared look takes the slot's piece with this switch
//! set: a making under the piece writes the key before the slot.
//!
//! What may differ from alone: the order of makings, so which pool slot a
//! title slot past the window takes, and of two placed views that make each
//! other stale, which one stays (the one noted last). With
//! `VICTORY_POOL_RETRY=1` a stale slot's pool slot is given back by the next
//! reclaim, not at once (`HostHeap::fix_unmap` is the alone way's). No copy
//! or upload is reordered (`crate::copykeep` is not in reach) and the frame
//! dump hooks run at the draw as before.
//!
//! `alt`: twenty seconds as before, twenty with, in turn; safe call by call
//! (an alone holder excludes every shared one). `JOURNAL_READ` and
//! `WIDE_FIRST` (lever 3) follow its phases when all are `alt`.
//!
//! `check`: the makings go the usual way, but one `HostHeap::mirror` in
//! [`CHECK_EVERY`] is first made the pieces' way with `made` held alone (so
//! nothing runs beside it), then the usual way from the same record, and the
//! keys compared. "Keys that change" must be 0 (as `VICTORY_PARALLEL_MIRROR`'s
//! check); a making that found the pool used up is counted apart.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::*;

/// `VICTORY_MADE_PIECES=1|alt|check` (structural lever 1).
pub(crate) static MADE_PIECES: crate::alt::Alt = crate::alt::Alt::new(
    "VICTORY_MADE_PIECES",
    "every making of a heap slot takes the slot state shared and the slot's piece, alone only for whole-heap work (structural lever 1)",
);

/// `check`: one `HostHeap::mirror` in this many is made both ways.
pub(crate) const CHECK_EVERY: u64 = 64;

thread_local! {
    /// The [`Alone`] scopes this thread is in.
    static ALONE: Cell<u32> = const { Cell::new(0) };
    /// While a making with `made` shared runs on this thread: keeps at
    /// once ([`keeps_now`]).
    static KEEPS_NOW: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Tests: (pieces now, check) for this thread, whatever the switch.
    pub(crate) static TEST_MODE: Cell<Option<(bool, bool)>> = const { Cell::new(None) };
}

/// Whether the switch is set at all (`1` or `alt`): the readers and makers
/// that would race a making under pieces take the piece too
/// (`HostHeap::mirror_looked`, the pass's threads).
pub(crate) fn set() -> bool {
    #[cfg(test)]
    if let Some((pieces, _)) = TEST_MODE.get() {
        return pieces;
    }
    MADE_PIECES.set()
}

/// Whether a making on this thread takes `made` shared and its piece now.
pub(crate) fn pieces_now() -> bool {
    if ALONE.get() > 0 {
        if set() {
            COUNTS.add(BY_RULE, 1);
        }
        return false;
    }
    #[cfg(test)]
    if let Some((pieces, _)) = TEST_MODE.get() {
        return pieces;
    }
    MADE_PIECES.on()
}

/// `check`: whether this `HostHeap::mirror` is made both ways.
pub(super) fn check_now() -> bool {
    if ALONE.get() > 0 {
        return false;
    }
    #[cfg(test)]
    if let Some((_, check)) = TEST_MODE.get() {
        return check;
    }
    static CALLS: AtomicU64 = AtomicU64::new(0);
    MADE_PIECES.check() && CALLS.fetch_add(1, Relaxed).is_multiple_of(CHECK_EVERY)
}

/// While alive, this thread's makings take `made` alone as before: the
/// texture pass over slots picked by index and the slots that waited for a
/// texture (`crate::pickown`'s page table is made there).
pub(crate) struct Alone(());

impl Alone {
    pub(crate) fn enter() -> Self {
        ALONE.set(ALONE.get() + 1);
        Alone(())
    }
}

impl Drop for Alone {
    fn drop(&mut self) {
        ALONE.set(ALONE.get() - 1);
    }
}

/// Whether a keep on this thread is made at once (`HostHeap::later`): in a
/// making with `made` shared, another thread may make the slot again before
/// a chunk's end would make it.
#[inline]
pub(crate) fn keeps_now() -> bool {
    KEEPS_NOW.get()
}

/// [`keeps_now`] while alive.
struct KeepsNow(bool);

impl KeepsNow {
    fn enter() -> Self {
        KeepsNow(KEEPS_NOW.replace(true))
    }
}

impl Drop for KeepsNow {
    fn drop(&mut self) {
        KEEPS_NOW.set(self.0);
    }
}

/// Since the line before: slots made with `made` shared one at a time, in
/// the sync's chunks, in the pass's; made again alone (pool used up); kept
/// alone by rule ([`Alone`]) with the switch set; waits for `made` shared by
/// the title's threads and ours (waits, nanoseconds); `check`: makings made
/// both ways, of them keys that changed, and those that found the pool used
/// up.
static COUNTS: crate::perthread::Counters<12> = crate::perthread::Counters::new();
const ONE: usize = 0;
const SYNC: usize = 1;
const PASS: usize = 2;
const AGAIN: usize = 3;
const BY_RULE: usize = 4;
const WAITS: usize = 5;
const CHECKED: usize = 9;
const CHANGED: usize = 10;
const CHECK_POOL: usize = 11;

/// Who made one slot with `made` shared ([`COUNTS`]; the sync's chunks
/// count theirs at once).
#[derive(Clone, Copy)]
enum Maker {
    One = ONE as isize,
    Pass = PASS as isize,
}

/// A wait of `ns` for `made` shared (`HostHeap::made_counted`).
pub(super) fn shared_waited(ns: u64) {
    let at = WAITS + 2 * usize::from(crate::lot4::locks::role() != 0);
    COUNTS.add(at, 1);
    COUNTS.add(at + 1, ns);
}

/// The title slots this thread found no pool slot for so far
/// (`HostHeap::host_slot`, not alone).
fn room_len() -> usize {
    ROOM_WANTED.with_borrow(Vec::len)
}

/// Those found since `from` ([`room_len`]), taken.
fn room_since(from: usize) -> Vec<u32> {
    ROOM_WANTED.with_borrow_mut(|wanted| if wanted.len() > from { wanted.split_off(from) } else { Vec::new() })
}

/// Title slot `index`'s key (0: none, or no host slot).
fn key_of(made: &Made, index: u32) -> u64 {
    made.host(index).and_then(|host| made.key_of(host)).unwrap_or(0)
}

/// Once a frame-rate line, with the heap sync's (after the waits for `made`
/// by holder, which give the recorders' waits): with the switch set or
/// `check`, per frame over `frames`.
pub(crate) fn line(frames: f64) {
    let c = COUNTS.take();
    let watched = crate::lot4::locks::watched_line(frames);
    if !(MADE_PIECES.set() || MADE_PIECES.check()) {
        return;
    }
    tracing::info!("{}", text(&c, frames, MADE_PIECES.said(), watched.as_deref()));
}

/// [`line`]'s text.
fn text(c: &[u64; 12], frames: f64, said: &str, watched: Option<&str>) -> String {
    let frames = frames.max(1.0);
    let per = |i: usize| c[i] as f64 / frames;
    let wait = |at: usize| format!("{:.2} ms in {:.0}", per(at + 1) / 1e6, per(at));
    let check = if said == "check" {
        format!(
            "; check: {} makings made the pieces' way and again alone, {} keys that change (must be 0), {} that found the \
             pool used up",
            c[CHECKED], c[CHANGED], c[CHECK_POOL]
        )
    } else {
        String::new()
    };
    format!(
        "slots made with the heap's slot state shared and their piece locked (VICTORY_MADE_PIECES {said}; structural lever \
         1), per frame: {:.0} one at a time (draws, the title's view calls and copies), {:.0} in the heap sync's chunks, \
         {:.0} in the pass over buffer views; {:.1} made again alone (the heap map's pool used up); {:.0} kept alone by \
         rule (the texture pass, slots that waited for a texture); waits for the slot state shared: the title's threads \
         {}, ours {}; {}{check}",
        per(ONE),
        per(SYNC),
        per(PASS),
        per(AGAIN),
        per(BY_RULE),
        wait(WAITS),
        wait(WAITS + 2),
        watched.unwrap_or("no waits at the locks a making takes next"),
    )
}

/// A slot made under pieces that may be made again alone: its place in the
/// caller's lookups, the slot (title slot, handle, for a draw, marks) and the
/// record it was made from.
type Again = (usize, (u32, u64, bool, bool), [u32; 3]);

impl HostHeap {
    /// `HostHeap::mirror`'s making of title slot `index` at `handle` from
    /// `record`, with the switch on now (or sampled for `check`); `None`:
    /// as before, `made` alone.
    pub(super) fn mirror_by_pieces(&self, index: u32, handle: u64, for_draw: bool, record: [u32; 3]) -> Option<Option<View>> {
        if check_now() {
            return Some(self.mirror_checked((index, handle, for_draw, true), record));
        }
        if !pieces_now() {
            return None;
        }
        if for_draw
            && record[0] == VIEW_TAG
            && !left::checking()
            && self.left.diverged.is_empty()
        {
            let key = u64::from(record[2]) << 32 | u64::from(record[1]);
            if key != 0
                && let Ok(made) = self.made.try_read()
                && made.host(index).and_then(|h| made.key_of(h)) == Some(key)
                && (!view_fixes::record_stable() || view_fixes::record(handle) == record)
                && let Some(view) = super::super::view_at(record[1], record[2])
            {
                self.taken_by_me();
                crate::draw::heap_pass::parts::count(crate::draw::heap_pass::parts::Count::Same);
                let caller = made_read::begin();
                made_read::same();
                made_read::end(caller);
                #[cfg(feature = "diagnostics")]
                note_kind::slot(note_kind::Slot::Same);
                return Some(Some(view));
            }
        }
        // (Counted by caller as the making's looking path counts, [`made_read`].)
        let caller = made_read::begin();
        let view = self.make_pieced((index, handle, for_draw, true), record, &mut Lookups::each(), Maker::One);
        made_read::end(caller);
        Some(view)
    }

    /// `HostHeap::mirror_with` (the pass over buffer views, one slot at a
    /// time) with the switch on now; `None`: as before.
    pub(super) fn mirror_with_pieces(
        &self,
        slot: (u32, u64, bool, bool),
        record: [u32; 3],
        lookups: &mut Lookups,
    ) -> Option<Option<View>> {
        pieces_now().then(|| self.make_pieced(slot, record, lookups, Maker::Pass))
    }

    /// `VICTORY_MIRROR_TRY`'s making at the call with the switch on now:
    /// `made` tried shared (it waits only behind whole-heap work) and the
    /// slot made under its piece. `None`: as before; `Some(false)`: `made`
    /// was held alone, the slot is left for the next drain as before.
    pub(super) fn mirror_tried_pieces(&self, index: u32, handle: u64, record: [u32; 3]) -> Option<bool> {
        if !pieces_now() {
            return None;
        }
        let made = match self.made.try_read() {
            Ok(made) => made,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Some(false),
        };
        self.taken_by_me();
        let (slot, from) = ((index, handle, false, true), room_len());
        let mut lookups = Lookups::each();
        self.piece_job(None, || self.pieced_making(&made, slot, record, &mut lookups, true));
        drop(made);
        COUNTS.add(ONE, 1);
        self.again_alone(&room_since(from), &[(0, slot, record)], std::slice::from_mut(&mut lookups));
        Some(true)
    }

    /// One slot made with `made` shared and its piece, made again alone if
    /// the heap map's pool was used up.
    fn make_pieced(&self, slot: (u32, u64, bool, bool), record: [u32; 3], lookups: &mut Lookups, maker: Maker) -> Option<View> {
        let from = room_len();
        let view = {
            let made = self.made_counted(false);
            self.piece_job(None, || self.pieced_making(&made, slot, record, lookups, true))
        };
        COUNTS.add(maker as usize, 1);
        let room = room_since(from);
        if room.is_empty() {
            return view;
        }
        self.again_alone(&room, &[(0, slot, record)], std::slice::from_mut(lookups)).pop().map_or(view, |(_, again)| again)
    }

    /// The making of `slot` from `record` with `made` held shared (or, for
    /// `check`, alone), under the slot's piece, keeps made at once; then the
    /// stale slots of other pieces it found, each under its own
    /// (`HostHeap::in_piece`). `stable`: with `VICTORY_RECORD_STABLE`, made
    /// again if the record changed meanwhile, as `HostHeap::mirror` does.
    fn pieced_making(&self, made: &Made, slot: (u32, u64, bool, bool), record: [u32; 3], lookups: &mut Lookups, stable: bool) -> Option<View> {
        let _keeps = KeepsNow::enter();
        self.in_piece(made, slot.0, || {
            let view = self.mirror_made(made, false, slot, record, lookups);
            if !stable {
                return view;
            }
            view_fixes::after_make(slot.1, record, view, |again| self.mirror_made(made, false, slot, again, lookups))
        })
    }

    /// Of `made` (slots made under pieces, [`Again`]), those in `room` (they
    /// found the heap map's pool used up): made again alone, as before (the
    /// alone way gives back the pool slots of slots without a live view,
    /// `HostHeap::reclaim`), each with its lookups in `lookups`. Their
    /// places and views.
    fn again_alone(&self, room: &[u32], made: &[Again], lookups: &mut [Lookups]) -> Vec<(usize, Option<View>)> {
        let again: Vec<&Again> = made.iter().filter(|(_, slot, _)| room.contains(&slot.0)).collect();
        if again.is_empty() {
            return Vec::new();
        }
        let _ = self.settle_quarantined_pool();
        let mut out: Vec<(usize, Option<View>)> = Vec::with_capacity(again.len());
        let mut retry_quarantine: Vec<&Again> = Vec::new();
        {
            let alone = self.made_alone();
            for &item in &again {
                let (at, slot, record) = *item;
                COUNTS.add(AGAIN, 1);
                let l = &mut lookups[at];
                let view = self.mirror_made(&alone, true, slot, record, l);
                let view = view_fixes::after_make(slot.1, record, view, | r | self.mirror_made(&alone, true, slot, r, l));
                if view.is_none() {
                    retry_quarantine.push(item);
                }
                out.push((at, view));
            }
        }
        if !retry_quarantine.is_empty() && self.settle_quarantined_pool() {
            let alone = self.made_alone();
            for &(at, slot, record) in retry_quarantine {
                let l = &mut lookups[at];
                let view = self.mirror_made(&alone, true, slot, record, l);
                let view = view_fixes::after_make(slot.1, record, view, | r | self.mirror_made(&alone, true, slot, r, l));
                if let Some(entry) = out.iter_mut().find(|(idx, _)| *idx == at) {
                    entry.1 = view;
                }
            }
        }
        out
    }

    /// `check`: `slot` made the pieces' way from `record` with `made` held
    /// alone (nothing runs beside it), then the usual way from the same
    /// record; the keys compared. The slot ends as the usual way leaves it.
    fn mirror_checked(&self, slot: (u32, u64, bool, bool), record: [u32; 3]) -> Option<View> {
        let (index, handle, ..) = slot;
        let made = self.made_alone();
        let from = room_len();
        self.piece_job(None, || self.pieced_making(&made, slot, record, &mut Lookups::each(), false));
        let pool = !room_since(from).is_empty();
        let between = key_of(&made, index);
        // (The making's looking path counted for the usual way only.)
        let caller = made_read::begin();
        let mut lookups = Lookups::each();
        let view = self.mirror_made(&made, true, slot, record, &mut lookups);
        let after = key_of(&made, index);
        let view = view_fixes::after_make(handle, record, view, |again| self.mirror_made(&made, true, slot, again, &mut lookups));
        drop(made);
        made_read::end(caller);
        COUNTS.add(CHECKED, 1);
        if pool {
            COUNTS.add(CHECK_POOL, 1);
        } else if between != after {
            COUNTS.add(CHANGED, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 32 {
                tracing::warn!(
                    "VICTORY_MADE_PIECES=check: title slot {index} made the pieces' way had key {between:#x}, made again \
                     alone {after:#x}"
                );
            }
        }
        view
    }

    /// The heap sync's making of `due` (title slot, handle, in slot order;
    /// with `lean` (`VICTORY_HEAP_SYNC_LEAN`) each from its record in
    /// `records`, `Some(true)`: as it is in place, compared): with the
    /// switch on now, in chunks of [`MIRROR_CHUNK`] with `made` shared, each
    /// slot under its piece, the usual way; else as before
    /// (`HostHeap::mirror_due`, `HostHeap::mirror_due_lean`).
    pub(crate) fn mirror_due_sync(&self, due: &[(u32, u64)], records: &[[u32; 3]], lean: Option<bool>) {
        if !pieces_now() || lean.is_some_and(|_| records.len() != due.len()) {
            match lean {
                Some(check) => self.mirror_due_lean(due, records, check),
                None => self.mirror_due(due),
            }
            return;
        }
        let mirrored = self.mirrored();
        // The record each slot is made from: the page copy's (lean), or read
        // in place (`HostHeap::record_at`, which also counts the slots past
        // the host heap).
        let record = |i: usize, (index, handle): (u32, u64)| -> Option<[u32; 3]> {
            match lean {
                Some(check) if index < mirrored => {
                    Some(if check { sync_lean::compared(handle, records[i]) } else { records[i] })
                }
                _ => self.record_at(index, handle, false),
            }
        };
        let from = room_len();
        // The slots whose making found the pool used up.
        let mut again: Vec<Again> = Vec::new();
        for (n, chunk) in due.chunks(MIRROR_CHUNK).enumerate() {
            RETIRE_LATER.set(Some(Vec::new()));
            {
                let made = self.made_counted(false);
                if lean.is_some() {
                    self.note_title_start(chunk);
                }
                self.piece_job(Some(true), || {
                    for (k, &(index, handle)) in chunk.iter().enumerate() {
                        let Some(record) = record(n * MIRROR_CHUNK + k, (index, handle)) else {
                            continue;
                        };
                        let (slot, at) = ((index, handle, false, true), room_len());
                        self.pieced_making(&made, slot, record, &mut Lookups::each(), false);
                        if room_len() > at {
                            again.push((again.len(), slot, record));
                        }
                    }
                });
                // (Not counted as lean chunks: only their records are the
                // lean chunk's, `sync_lean::counted`.)
            }
            if let Some(held) = RETIRE_LATER.take().filter(|held| !held.is_empty()) {
                crate::host::retire(held);
            }
        }
        COUNTS.add(SYNC, due.len() as u64);
        let room = room_since(from);
        if room.is_empty() {
            return;
        }
        RETIRE_LATER.set(Some(Vec::new()));
        let mut lookups: Vec<Lookups> = again.iter().map(|_| Lookups::each()).collect();
        self.again_alone(&room, &again, &mut lookups);
        if let Some(held) = RETIRE_LATER.take().filter(|held| !held.is_empty()) {
            crate::host::retire(held);
        }
    }

    /// The pass over buffer views' chunk on one thread (`draw::heap_pass`):
    /// with the switch on now, `made` shared and each slot under its piece
    /// (`HostHeap::mirror_shared`'s making, the slots that found the pool
    /// used up made again alone after); else `HostHeap::mirror_chunk`.
    pub(crate) fn mirror_chunk_pass(&self, slots: &[(u32, u64)], lookups: &mut [Lookups], marks: bool) -> Vec<Option<View>> {
        use crate::draw::heap_pass::parts::{Part, enter};
        if !pieces_now() {
            return self.mirror_chunk(slots, lookups, marks);
        }
        let from = room_len();
        let mut made_here: Vec<Again> = Vec::with_capacity(slots.len());
        let mut views = {
            let made = self.made_counted(false);
            self.piece_job(Some(false), || {
                slots
                    .iter()
                    .zip(lookups.iter_mut())
                    .enumerate()
                    .map(|(at, (&(index, handle), lookups))| {
                        let record = {
                            let _read = enter(Part::Read);
                            self.record_at(index, handle, true)?
                        };
                        let _decide = enter(Part::Decide);
                        let slot = (index, handle, true, marks);
                        made_here.push((at, slot, record));
                        self.pieced_making(&made, slot, record, lookups, true)
                    })
                    .collect::<Vec<_>>()
            })
        };
        COUNTS.add(PASS, slots.len() as u64);
        let room = room_since(from);
        if !room.is_empty() {
            for (at, view) in self.again_alone(&room, &made_here, lookups) {
                views[at] = view;
            }
        }
        views
    }
}

/// Tests: how many times each title slot of a heap was made (the making
/// path of `HostHeap::mirror_view`), by heap.
#[cfg(test)]
static MADE_TIMES: std::sync::Mutex<Option<std::collections::HashMap<(usize, u32), u32>>> = std::sync::Mutex::new(None);

/// Tests: title slot `index` of `heap` was made (not only looked at).
#[cfg(test)]
pub(super) fn made_once_more(heap: &HostHeap, index: u32) {
    let mut times = MADE_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    *times.get_or_insert_with(Default::default).entry((heap.id() as usize, index)).or_default() += 1;
}

#[cfg(test)]
mod tests {
    use super::super::fast_tests::{heap_with, keys_and_kept, release, turn_views, write_record};
    use super::*;

    /// A placed 2D texture view at `at`, `size` texels a side (BC7, one
    /// level).
    fn texture_view_of(at: u64, size: u32) -> View {
        let resource = [3, 0, 0, 0, size, 0, size, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        View::Placed(false, resource, desc)
    }

    /// How many times `heap`'s title slot `index` was made so far.
    fn times(heap: &HostHeap, index: u32) -> u32 {
        let times = MADE_TIMES.lock().unwrap_or_else(|e| e.into_inner());
        times.as_ref().and_then(|t| t.get(&(heap.id() as usize, index)).copied()).unwrap_or(0)
    }

    /// Runs `f` on `n` threads at once, each with this thread's
    /// `TEST_FAST` and the test mode `mode` gives it, and fails on a thread
    /// still running after a minute (a deadlock; the threads are left).
    fn together(n: u32, mode: fn(u32) -> (bool, bool), f: impl Fn(u32) + Send + Sync + 'static) {
        let fast = TEST_FAST.get();
        let f = std::sync::Arc::new(f);
        let threads: Vec<_> = (0..n)
            .map(|t| {
                let f = f.clone();
                std::thread::spawn(move || {
                    TEST_FAST.set(fast);
                    TEST_MODE.set(Some(mode(t)));
                    f(t);
                })
            })
            .collect();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        for (t, thread) in threads.into_iter().enumerate() {
            while !thread.is_finished() {
                assert!(std::time::Instant::now() < deadline, "thread {t} still running: a deadlock");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            thread.join().unwrap();
        }
    }

    /// Eight threads make the same 512 slots for draws, each in an order of
    /// its own, with the slot state shared and their pieces: each slot that
    /// holds a view of ours is made exactly once (the others find it made),
    /// and every slot ends as one thread alone leaves it.
    #[test]
    fn a_slot_is_made_once_under_contention() {
        const SLOTS: u32 = 512;
        let Some((title, start, heap)) = heap_with(SLOTS, (0, true, false)) else {
            return; // no host GPU
        };
        let base = 0x4b_0000_0000u64;
        let views = turn_views(base);
        for s in 0..SLOTS {
            write_record(start, s, &views[(s * 7 % views.len() as u32) as usize]);
        }
        together(
            8,
            |_| (true, false),
            move |t| {
                for k in 0..SLOTS {
                    let s = (k * (2 * t + 1) + t * 37) % SLOTS;
                    let _ = heap.mirror(s, start + u64::from(s) * TITLE_SLOT_BYTES, true);
                }
            },
        );
        for s in 0..SLOTS {
            assert_eq!(times(heap, s), 1, "slot {s} made {} times", times(heap, s));
        }
        let together = keys_and_kept(heap, 0..SLOTS);
        // The same records made by one thread alone.
        let (one_title, one_start, one) = heap_with(SLOTS, (0, true, false)).unwrap();
        for s in 0..SLOTS {
            write_record(one_start, s, &views[(s * 7 % views.len() as u32) as usize]);
            let _ = one.mirror(s, one_start + u64::from(s) * TITLE_SLOT_BYTES, true);
        }
        assert_eq!(keys_and_kept(one, 0..SLOTS), together);
        TEST_FAST.set(None);
        assert_eq!(release(title), 0);
        assert_eq!(release(one_title), 0);
    }

    /// Twelve threads on one heap, rounds of records each over slots of
    /// their own (as `twelve_threads_take_turns_on_one_heap`): the heap
    /// sync's chunks, the pass's chunks and the pass's slots one by one, and
    /// nine one-slot makers; half of them with the pieces, half alone (as
    /// the two phases of `alt` meet). No deadlock, every slot ends as the
    /// same rounds made in turn on one thread leave it, and the slots made
    /// by draws to the side, by every thread at once, are made once a round.
    #[test]
    fn makers_with_and_without_pieces_meet_on_one_heap() {
        const SLOTS: u32 = 4096;
        const ROUNDS: u32 = 8;
        const SYNC: std::ops::Range<u32> = 0..1536;
        const PASS: std::ops::Range<u32> = 1536..2048;
        const PASS_ONE: std::ops::Range<u32> = 2048..2304;
        const SHORT: u32 = 96;
        const SHARED: std::ops::Range<u32> = 3584..3712;
        let fast = (1 << 12, true, false);
        let Some((title, start, heap)) = heap_with(SLOTS, fast) else {
            return;
        };
        let views = std::sync::Arc::new(turn_views(0x4c_0000_0000));
        let view_of = move |slot: u32, round: u32| views[((slot * 7 + round * 13) % views.len() as u32) as usize].clone();
        let rounds = std::sync::Arc::new(move |heap: &HostHeap, start: u64, who: u32, rounds: std::ops::Range<u32>| {
            let handle = |i: u32| start + u64::from(i) * TITLE_SLOT_BYTES;
            let slots: std::ops::Range<u32> = match who {
                0 => SYNC,
                1 => PASS,
                2 => PASS_ONE,
                t => PASS_ONE.end + (t - 3) * SHORT..PASS_ONE.end + (t - 2) * SHORT,
            };
            for round in rounds {
                for s in slots.clone() {
                    write_record(start, s, &view_of(s, round));
                }
                match who {
                    0 => {
                        let due: Vec<(u32, u64)> = slots.clone().map(|s| (s, handle(s))).collect();
                        heap.mirror_due_sync(&due, &[], None);
                    }
                    1 => {
                        let all: Vec<u32> = slots.clone().collect();
                        for chunk in all.chunks(PASS_CHUNK) {
                            let ahead: Vec<(u32, u64)> = chunk.iter().map(|&i| (i, handle(i))).collect();
                            let mut lookups: Vec<Lookups> = ahead.iter().map(|_| Lookups::kept()).collect();
                            let _ = heap.mirror_chunk_pass(&ahead, &mut lookups, true);
                        }
                    }
                    2 => {
                        for s in slots.clone() {
                            let _ = heap.mirror_with(s, handle(s), &mut Lookups::each(), true);
                        }
                    }
                    _ => {
                        for s in slots.clone() {
                            let _ = heap.mirror(s, handle(s), false);
                        }
                    }
                }
            }
        });
        for s in SHARED {
            write_record(start, s, &turn_views(0x4c_0000_0000)[(s * 7 % 40) as usize]);
        }
        let each = rounds.clone();
        together(
            12,
            |t| (t % 2 == 0, false),
            move |t| {
                each(heap, start, t, 0..ROUNDS);
                // And the slots to the side, every thread at once.
                for s in SHARED {
                    let _ = heap.mirror(s, start + u64::from(s) * TITLE_SLOT_BYTES, true);
                }
            },
        );
        for s in SHARED {
            assert_eq!(times(heap, s), 1, "slot {s} to the side made {} times", times(heap, s));
        }
        let end = PASS_ONE.end + 9 * SHORT;
        let together = keys_and_kept(heap, 0..end);
        let (one_title, one_start, one) = heap_with(SLOTS, fast).unwrap();
        TEST_MODE.set(Some((false, false)));
        for round in 0..ROUNDS {
            for who in 0..12 {
                rounds(one, one_start, who, round..round + 1);
            }
        }
        TEST_MODE.set(None);
        let alone = keys_and_kept(one, 0..end);
        TEST_FAST.set(None);
        for (slot, (a, b)) in alone.iter().zip(&together).enumerate() {
            assert_eq!(a, b, "slot {slot}");
        }
        assert_eq!(release(title), 0);
        assert_eq!(release(one_title), 0);
    }

    /// After noaclr's `sharded_made_concurrent_mirror_and_stale_unmake_is_deadlock_free`
    /// (as `par_mirror`'s test, with the title's calls on several threads):
    /// pairs of placed texture views of one memory, slot p and slot p + 509
    /// (other pieces). A placed view the title writes is left for its draws
    /// (its key 0), so each round has two parts:
    /// 1. both views of every pair made by two threads at once, the firsts on
    ///    one and the seconds on the other: each makes the other stale (a
    ///    stale slot of another piece unmade after, no two pieces held). The
    ///    round ends and one view of each pair stays in the spans;
    /// 2. the seconds get newer views, made, and keyed as a draw would; the
    ///    firsts then views of that memory, made by four threads at once:
    ///    each makes its pair's second stale, which ends unmade and out of
    ///    the spans.
    #[test]
    fn stale_slots_of_other_pieces_are_unmade_without_deadlock() {
        const TITLES: u32 = 1024;
        const PAIR: u32 = 509;
        let Some((title, start, heap)) = heap_with(TITLES, (0, true, false)) else {
            return;
        };
        let handle = move |s: u32| start + u64::from(s) * TITLE_SLOT_BYTES;
        for round in 0..6u64 {
            let at = 0x4e_0000_0000u64 + 0x100_0000 + (round % 2) * 0x8_0000;
            // The first of a pair a small texture, the second a large one of
            // the same memory.
            for p in 0..PAIR {
                let memory = at + u64::from(p) * 0x10_0000;
                write_record(start, p, &texture_view_of(memory, 64));
                write_record(start, p + PAIR, &texture_view_of(memory, 128));
            }
            together(
                2,
                |_| (true, false),
                move |t| {
                    for p in 0..PAIR {
                        let s = p + t * PAIR;
                        let _ = heap.mirror(s, handle(s), false);
                    }
                },
            );
            {
                let made = heap.made.read().unwrap();
                let spans = heap.placed.read().unwrap();
                for p in 0..PAIR {
                    let spanned = [p, p + PAIR].map(|s| spans.by_slot.contains_key(&s));
                    assert!(spanned[0] != spanned[1], "round {round}, pair {p}: one view of the memory in the spans, {spanned:?}");
                    assert_eq!([key_of(&made, p), key_of(&made, p + PAIR)], [0, 0], "round {round}, pair {p}: left to the draws");
                }
            }
            // 2: the seconds' newer views (other memory), made and keyed.
            let at = at + 0x4_0000;
            let mut keys = vec![0u64; TITLES as usize];
            for p in 0..PAIR {
                keys[(p + PAIR) as usize] = write_record(start, p + PAIR, &texture_view_of(at + u64::from(p) * 0x10_0000, 128));
            }
            TEST_MODE.set(Some((true, false)));
            for s in PAIR..2 * PAIR {
                let _ = heap.mirror(s, handle(s), false);
            }
            TEST_MODE.set(None);
            {
                // (Keyed as a draw would; nothing else runs now.)
                let made = heap.made.read().unwrap();
                for s in PAIR..2 * PAIR {
                    made.set_key(made.host(s).unwrap(), keys[s as usize]);
                }
            }
            for p in 0..PAIR {
                write_record(start, p, &texture_view_of(at + u64::from(p) * 0x10_0000, 64));
            }
            together(
                4,
                |_| (true, false),
                move |t| {
                    for p in (t..PAIR).step_by(4) {
                        let _ = heap.mirror(p, handle(p), false);
                    }
                },
            );
            let made = heap.made.read().unwrap();
            let spans = heap.placed.read().unwrap();
            for p in 0..PAIR {
                let (a, b) = (p, p + PAIR);
                assert!(spans.by_slot.contains_key(&a), "round {round}, pair {p}: the newer view in the spans");
                assert!(!spans.by_slot.contains_key(&b), "round {round}, pair {p}: the stale view out of the spans");
                assert_eq!(key_of(&made, b), 0, "round {round}, pair {p}: the stale view unmade");
            }
        }
        TEST_FAST.set(None);
        assert_eq!(release(title), 0);
    }

    /// With the heap map's pool used up, a making with the slot state
    /// shared takes no other slot's pool slot: it is made again alone,
    /// which gives back the pool slots of slots without a live view (as
    /// `a_used_up_pool_gives_back_slots_without_views`), and the slot takes
    /// one.
    #[test]
    fn a_making_that_finds_the_pool_used_up_is_made_again_alone() {
        use super::super::tests::{entry, title_cbv, title_heap};
        if crate::host::host().is_none() {
            return;
        }
        let (title, start) = title_heap(64);
        TEST_MAP.set(Some((16, 20)));
        let heap = super::super::super::heap(title).host().expect("a host heap");
        TEST_MAP.set(None);
        TEST_MODE.set(Some((true, false)));
        for slot in 16..20 {
            title_cbv(start, slot, 0x1_0000 + u64::from(slot) * 0x100);
        }
        let freed = entry(heap, 17).1.expect("a pool slot");
        // SAFETY: a descriptor slot of the title heap.
        unsafe { ((start + 17 * TITLE_SLOT_BYTES) as *mut u8).write_bytes(0, 32) };
        let again = COUNTS.totals()[AGAIN];
        title_cbv(start, 30, 0x9_0000);
        assert!(COUNTS.totals()[AGAIN].wrapping_sub(again) >= 1, "made again alone");
        assert_eq!(entry(heap, 17), (0, None), "given back");
        let (running, _) = crate::host::submissions();
        let waited = std::time::Instant::now();
        while entry(heap, 30).1.is_none() && waited.elapsed() < std::time::Duration::from_secs(20) {
            if crate::host::submissions().1 >= running {
                let _ = heap.mirror(30, start + 30 * TITLE_SLOT_BYTES, false);
            } else {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
        assert_eq!(entry(heap, 30), (!freed, Some(freed)));
        TEST_MODE.set(None);
        assert_eq!(release(title), 0);
    }

    /// `check`: every making made both ways leaves the usual key, and none
    /// changes it; makings in [`Alone`] are not checked.
    #[test]
    fn the_check_finds_no_key_that_changes() {
        const SLOTS: u32 = 256;
        let Some((title, start, heap)) = heap_with(SLOTS, (1 << 10, true, false)) else {
            return;
        };
        let views = turn_views(0x4d_8000_0000);
        let handle = |s: u32| start + u64::from(s) * TITLE_SLOT_BYTES;
        let checked = |c: [u64; 12]| (c[CHECKED], c[CHANGED]);
        TEST_MODE.set(Some((false, true)));
        let before = checked(COUNTS.totals());
        for round in 0..3u32 {
            for s in 0..SLOTS {
                write_record(start, s, &views[((s * 5 + round * 11) % views.len() as u32) as usize]);
                let _ = heap.mirror(s, handle(s), s % 2 == 0);
            }
        }
        let after = checked(COUNTS.totals());
        assert_eq!(after.0.wrapping_sub(before.0), u64::from(3 * SLOTS), "every making checked");
        assert_eq!(after.1, before.1, "no key changed");
        {
            let _alone = Alone::enter();
            let _ = heap.mirror(0, handle(0), true);
        }
        assert_eq!(checked(COUNTS.totals()).0, after.0, "a making in Alone is not checked");
        TEST_MODE.set(None);
        TEST_FAST.set(None);
        let text = text(&[3, 2, 1, 0, 4, 2, 3_000_000, 1, 1_000_000, 5, 0, 1], 1.0, "check", Some("waits at the locks"));
        assert!(text.contains("3 one at a time"), "{text}");
        assert!(text.contains("the title's threads 3.00 ms in 2, ours 1.00 ms in 1"), "{text}");
        assert!(text.contains("check: 5 makings made the pieces' way and again alone, 0 keys that change"), "{text}");
        assert_eq!(release(title), 0);
    }

    /// The switch's ways for one thread: [`Alone`] wins over the switch (and
    /// counts with it set), scopes nest, and keeps are at once only inside a
    /// making with `made` shared.
    #[test]
    fn alone_scopes_and_keeps_now() {
        TEST_MODE.set(Some((true, false)));
        assert!(pieces_now());
        let before = COUNTS.totals()[BY_RULE];
        {
            let _a = Alone::enter();
            {
                let _b = Alone::enter();
                assert!(!pieces_now());
            }
            assert!(!pieces_now() && !check_now());
        }
        assert_eq!(COUNTS.totals()[BY_RULE].wrapping_sub(before), 2);
        assert!(pieces_now());
        assert!(!keeps_now());
        {
            let _k = KeepsNow::enter();
            assert!(keeps_now());
            {
                let _k = KeepsNow::enter();
            }
            assert!(keeps_now(), "an inner scope gives back the outer one's");
        }
        assert!(!keeps_now());
        TEST_MODE.set(None);
    }
}
