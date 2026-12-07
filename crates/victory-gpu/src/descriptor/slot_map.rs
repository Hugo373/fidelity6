//! Title view slots past a capped host heap's identity window, each given a
//! host slot of the heap's pool while it holds a view (see
//! `host::HostHeap`). NVIDIA takes 1,000,000 shader-visible views; The
//! title's view heap has 1,245,184 slots, 500,000 to 700,000 of
//! them in use, spread over the whole heap. Title slots below the window
//! keep their own index on the host; the others are mapped, and translated
//! shaders look the host slot up in the heap map (a buffer of [`entry`]
//! values, one per title slot from the window on) before they index the
//! heap.
//!
//! Pure bookkeeping: the caller writes the descriptors and the map buffer.
//! A host slot is never moved while its title slot holds a view. A slot
//! given back waits in quarantine until every submission that may have read
//! it through the old map entry has finished: the caller passes the number
//! of submissions started when it gives a slot back and the number finished
//! when it asks for one.
//!
//! VIcky (`VICTORY_HEAP_PASS_THREADS`): each title slot's entry is an atomic,
//! read without a lock, and the pool's bookkeeping is behind a lock of its
//! own, so that threads that make different title slots at once take and
//! give back pool slots one at a time and look their own entries up freely.
//! Whoever changes a title slot's entry holds that slot (the heap's slot
//! state, `host::HostHeap::made`), as before.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// The map buffer's entry for `host`: its bitwise not, 0 for none. A zeroed
/// buffer, and a read past its end (which returns 0), then give `u32::MAX`,
/// which translated shaders clamp to the heap's guard slot.
pub(crate) fn entry(host: Option<u32>) -> u32 {
    host.map_or(0, |h| !h)
}

/// The host slot an [`entry`] names, `None` for 0.
pub(crate) fn decode(entry: u32) -> Option<u32> {
    (entry != 0).then_some(!entry)
}

/// Title slots from `window` to `window + entries.len()` mapped onto the
/// host slots `first..first + pool`.
#[derive(Debug)]
pub(crate) struct SlotMap {
    window: u32,
    first: u32,
    pool: u32,
    /// Per title slot from the window on: its host slot as an [`entry`].
    entries: Vec<AtomicU32>,
    /// The pool's bookkeeping.
    state: Mutex<Pool>,
}

/// Which pool slots are handed out, free or waiting ([`SlotMap::state`]).
#[derive(Debug, Default)]
struct Pool {
    /// Pool slots never handed out start at `first + fresh`.
    fresh: u32,
    /// Pool slots given back that no submission can still read.
    free: Vec<u32>,
    /// Pool slots given back, with the submissions started at the time,
    /// oldest first.
    quarantine: VecDeque<(u64, u32)>,
    /// Title slots refused a host slot because the pool was used up.
    refused: u64,
    /// VIcky (`VICTORY_POOL_PIN`'s reserve, [`SlotMap::assign_with`]): makings
    /// not for a draw refused so that the reserve stays free, and makings for
    /// a draw that took a pool slot of the reserve.
    reserve: (u64, u64),
}

/// What [`SlotMap::stats`] counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) mapped: u32,
    pub(crate) free: u32,
    pub(crate) quarantined: u32,
    pub(crate) refused: u64,
}

impl SlotMap {
    /// A map of title slots `window..title_count` onto `pool` host slots
    /// from `first`.
    pub(crate) fn new(window: u32, title_count: u32, first: u32, pool: u32) -> Self {
        SlotMap {
            window,
            first,
            pool,
            entries: (0..title_count.saturating_sub(window)).map(|_| AtomicU32::new(0)).collect(),
            state: Mutex::new(Pool::default()),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, Pool> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Title slots refused a host slot because the pool was used up.
    #[cfg(test)]
    pub(crate) fn refused(&self) -> u64 {
        self.state().refused
    }

    /// The first title slot mapped.
    pub(crate) fn window(&self) -> u32 {
        self.window
    }

    /// The entries, as the map buffer holds them.
    pub(crate) fn len(&self) -> u32 {
        self.entries.len() as u32
    }

    /// The host slot of title slot `title`: its own index below the window,
    /// else the one mapped to it, if any.
    pub(crate) fn host(&self, title: u32) -> Option<u32> {
        match title.checked_sub(self.window) {
            None => Some(title),
            Some(at) => decode(self.entries.get(at as usize)?.load(Relaxed)),
        }
    }

    /// The map buffer's entry for title slot `title` (at index
    /// `title - window`).
    pub(crate) fn entry(&self, title: u32) -> u32 {
        title
            .checked_sub(self.window)
            .and_then(|at| self.entries.get(at as usize))
            .map_or(0, |e| e.load(Relaxed))
    }

    /// The host slot of title slot `title`, taking a pool slot for a mapped
    /// one that has none. `finished`: the submissions finished so far, which
    /// releases the quarantined slots no running submission can read.
    /// `None` past the title's slots, or when the pool is used up. (VIcky:
    /// the host takes them with [`SlotMap::assign_with`] now.)
    #[cfg(test)]
    pub(crate) fn assign(&self, title: u32, finished: u64) -> Option<u32> {
        self.assign_with(title, finished, 0, true)
    }

    /// [`SlotMap::assign`] with a reserve (VIcky, `VICTORY_POOL_PIN`): while
    /// `reserve` pool slots or fewer are free, only a making for a draw
    /// (`for_draw`) takes one; another is refused and counted apart from the
    /// refusals of a used-up pool ([`SlotMap::reserve_counts`]).
    pub(crate) fn assign_with(&self, title: u32, finished: u64, reserve: u32, for_draw: bool) -> Option<u32> {
        let Some(at) = title.checked_sub(self.window) else {
            return Some(title);
        };
        let slot = self.entries.get(at as usize)?;
        if let Some(host) = decode(slot.load(Relaxed)) {
            return Some(host);
        }
        let mut pool = self.state();
        while let Some(&(started, host)) = pool.quarantine.front()
            && started <= finished
        {
            pool.quarantine.pop_front();
            pool.free.push(host);
        }
        let free = self.pool - pool.fresh + pool.free.len() as u32;
        if reserve > 0 && free > 0 && free <= reserve {
            if !for_draw {
                pool.reserve.0 += 1;
                return None;
            }
            pool.reserve.1 += 1;
        }
        let host = match pool.free.pop() {
            Some(host) => host,
            None if pool.fresh < self.pool => {
                pool.fresh += 1;
                self.first + pool.fresh - 1
            }
            None => {
                pool.refused += 1;
                return None;
            }
        };
        slot.store(entry(Some(host)), Relaxed);
        Some(host)
    }

    /// Gives back the host slot of mapped title slot `title`, if it has
    /// one: quarantined until the submissions `started` so far finish.
    pub(crate) fn free(&self, title: u32, started: u64) -> Option<u32> {
        let at = title.checked_sub(self.window)?;
        let slot = self.entries.get(at as usize)?;
        let host = decode(slot.load(Relaxed))?;
        slot.store(0, Relaxed);
        self.state().quarantine.push_back((started, host));
        Some(host)
    }

    /// [`SlotMap::free`] in two steps (VIcky, `VICTORY_HEAP_SYNC_LEAN`):
    /// mapped title slot `title` has no host slot from now on; its host
    /// slot, if it had one, is the caller's to give to
    /// [`SlotMap::quarantine`].
    pub(crate) fn unset(&self, title: u32) -> Option<u32> {
        let at = title.checked_sub(self.window)?;
        let slot = self.entries.get(at as usize)?;
        let host = decode(slot.load(Relaxed))?;
        slot.store(0, Relaxed);
        Some(host)
    }

    /// The second step of [`SlotMap::unset`]: `hosts`, in order,
    /// quarantined until the submissions `started` so far finish.
    pub(crate) fn quarantine(&self, hosts: impl IntoIterator<Item = u32>, started: u64) {
        let mut pool = self.state();
        pool.quarantine.extend(hosts.into_iter().map(|host| (started, host)));
    }

    /// The title slots that hold a host slot, with it, in title order.
    pub(crate) fn mapped(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(at, e)| Some((self.window + at as u32, decode(e.load(Relaxed))?)))
    }

    /// Scans at most `max` entries starting from `from % len`, returning
    /// `(next_cursor, mapped_title_and_host_pairs)` for bounded proactive
    /// reclaim slices without walking all 1.1M entries at once.
    pub(crate) fn mapped_slice(&self, from: u32, max: u32) -> (u32, Vec<(u32, u32)>) {
        let len = self.entries.len();
        if len == 0 || max == 0 {
            return (0, Vec::new());
        }
        let start = (from as usize) % len;
        let take = (max as usize).min(len);
        let mut out = Vec::new();
        for step in 0..take {
            let at = (start + step) % len;
            if let Some(host) = decode(self.entries[at].load(Relaxed)) {
                out.push((self.window + at as u32, host));
            }
        }
        (((start + take) % len) as u32, out)
    }

    /// Mapped title slots, free and quarantined pool slots, refusals
    /// (VIcky: also for the pool clause of `view_fixes`, every build).
    pub(crate) fn stats(&self) -> Stats {
        let pool = self.state();
        let held = pool.fresh as usize - pool.free.len() - pool.quarantine.len();
        Stats {
            mapped: held as u32,
            free: self.pool - pool.fresh + pool.free.len() as u32,
            quarantined: pool.quarantine.len() as u32,
            refused: pool.refused,
        }
    }

    /// VIcky (`VICTORY_POOL_PIN`): makings refused to keep the reserve, and
    /// makings for a draw that took a slot of it ([`SlotMap::assign_with`]).
    pub(crate) fn reserve_counts(&self) -> (u64, u64) {
        self.state().reserve
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Title slots below the window are their own host slot; the others
    /// take pool slots in order, keep them, and none past the title's.
    #[test]
    fn title_slots_past_the_window_take_pool_slots_and_keep_them() {
        let m = SlotMap::new(16, 64, 20, 8);
        assert_eq!(m.len(), 48);
        assert_eq!(m.host(3), Some(3));
        assert_eq!(m.assign(3, 0), Some(3));
        assert_eq!(m.host(40), None);
        assert_eq!(m.assign(40, 0), Some(20));
        assert_eq!(m.assign(17, 0), Some(21));
        assert_eq!(
            m.assign(40, 0),
            Some(20),
            "a mapped slot keeps its host slot"
        );
        assert_eq!(m.host(40), Some(20));
        assert_eq!(m.host(63), None);
        assert_eq!(m.assign(64, 0), None, "past the title's slots");
        assert_eq!(m.free(3, 0), None, "slots below the window are not mapped");
        assert_eq!(
            m.stats(),
            Stats {
                mapped: 2,
                free: 6,
                quarantined: 0,
                refused: 0
            }
        );
    }

    /// The buffer holds each host slot's bitwise not; 0 (never written, or
    /// read past the end) is no slot, and reads as `u32::MAX`.
    #[test]
    fn entries_hold_the_host_slot_inverted() {
        assert_eq!(entry(None), 0);
        assert_eq!(entry(Some(131_072)), !131_072);
        assert_eq!(decode(entry(Some(0))), Some(0));
        assert_eq!(decode(entry(Some(999_997))), Some(999_997));
        assert_eq!(decode(0), None);
        assert_eq!(!0u32, u32::MAX, "what a shader makes of an empty entry");
        let m = SlotMap::new(16, 64, 20, 8);
        assert_eq!(m.entry(40), 0);
        m.assign(40, 0);
        assert_eq!(m.entry(40), !20);
        assert_eq!(m.entry(3), 0, "below the window: no entry");
        m.free(40, 0);
        assert_eq!(m.entry(40), 0);
    }

    /// A slot given back is not handed out while a submission started
    /// before it was given back may still run.
    #[test]
    fn freed_slots_wait_for_the_submissions_running_when_freed() {
        let m = SlotMap::new(0, 8, 100, 2);
        assert_eq!(m.assign(0, 0), Some(100));
        assert_eq!(m.assign(1, 0), Some(101));
        // Submission 5 had started (4 finished) when slot 0 emptied.
        assert_eq!(m.free(0, 5), Some(100));
        assert_eq!(m.free(0, 5), None, "given back once");
        assert_eq!(m.stats().quarantined, 1);
        assert_eq!(m.assign(2, 4), None, "submission 5 may still read it");
        assert_eq!(m.refused(), 1);
        assert_eq!(m.assign(2, 5), Some(100), "submission 5 finished");
        assert_eq!(m.stats().quarantined, 0);
        // Given back in order, released in order.
        assert_eq!(m.free(1, 6), Some(101));
        assert_eq!(m.free(2, 7), Some(100));
        assert_eq!(m.assign(3, 6), Some(101));
        assert_eq!(m.assign(4, 6), None);
        assert_eq!(m.assign(4, 7), Some(100));
    }

    /// With every pool slot held, new title slots are refused (they read
    /// the guard), and the held ones are not moved.
    #[test]
    fn a_used_up_pool_refuses_and_moves_nothing() {
        let m = SlotMap::new(4, 12, 4, 3);
        let held: Vec<_> = (4..7).map(|t| m.assign(t, 0)).collect();
        assert_eq!(held, [Some(4), Some(5), Some(6)]);
        assert_eq!(m.assign(7, u64::MAX), None);
        assert_eq!(m.assign(8, u64::MAX), None);
        assert_eq!(m.refused(), 2);
        assert_eq!((4..7).map(|t| m.host(t)).collect::<Vec<_>>(), held);
        assert_eq!(m.entry(7), 0);
        assert_eq!(m.stats().free, 0);
        m.free(5, 0);
        assert_eq!(m.assign(7, 0), Some(5));
        assert_eq!(m.host(4), Some(4));
        assert_eq!(m.host(6), Some(6));
    }

    /// The mapped title slots are listed with their host slots, in title
    /// order; a slot given back is not.
    #[test]
    fn mapped_lists_the_title_slots_holding_host_slots() {
        let m = SlotMap::new(16, 64, 20, 8);
        m.assign(40, 0);
        m.assign(17, 0);
        m.assign(63, 0);
        assert_eq!(m.mapped().collect::<Vec<_>>(), [(17, 21), (40, 20), (63, 22)]);
        m.free(40, 0);
        assert_eq!(m.mapped().collect::<Vec<_>>(), [(17, 21), (63, 22)]);
    }

    /// VIcky (`VICTORY_POOL_PIN`): the last `reserve` free pool slots go to
    /// makings for a draw only; the others are refused while the reserve is
    /// all that is free (counted apart from a used-up pool's refusals), and
    /// take slots again once more are free.
    #[test]
    fn the_reserve_is_left_to_makings_for_a_draw() {
        let m = SlotMap::new(0, 16, 100, 4);
        // 4 free, reserve 2: a sync making takes one (3 left), then another (2 left).
        assert_eq!(m.assign_with(0, 0, 2, false), Some(100));
        assert_eq!(m.assign_with(1, 0, 2, false), Some(101));
        // 2 free = the reserve: refused, the slot keeps no host slot.
        assert_eq!(m.assign_with(2, 0, 2, false), None);
        assert_eq!(m.host(2), None);
        assert_eq!(m.reserve_counts(), (1, 0));
        assert_eq!(m.refused(), 0, "not a used-up pool's refusal");
        // A making for a draw takes the reserve.
        assert_eq!(m.assign_with(3, 0, 2, true), Some(102));
        assert_eq!(m.assign_with(4, 0, 2, true), Some(103));
        assert_eq!(m.reserve_counts(), (1, 2));
        // Used up: a draw's making is refused as before.
        assert_eq!(m.assign_with(5, 0, 2, true), None);
        assert_eq!(m.refused(), 1);
        // Slots given back: above the reserve again, a sync making takes one.
        for t in [0, 1, 3] {
            m.free(t, 0);
        }
        assert_eq!(m.assign_with(2, 0, 2, false), Some(102), "3 free, above the reserve of 2");
        // A held slot is its own, whoever asks.
        assert_eq!(m.assign_with(4, 0, 2, false), Some(103));
        // Without a reserve (0), `assign` as before: the reserve's 2 taken.
        assert_eq!(m.assign(6, 0), Some(101));
        assert_eq!(m.assign(7, 0), Some(100));
        assert_eq!(m.reserve_counts(), (1, 2));
    }

    /// An empty pool (a window that leaves no room) maps nothing.
    #[test]
    fn an_empty_pool_maps_nothing() {
        let m = SlotMap::new(10, 20, 10, 0);
        assert_eq!(m.assign(9, 0), Some(9));
        assert_eq!(m.assign(10, 0), None);
        assert_eq!(m.entry(10), 0);
    }
}
