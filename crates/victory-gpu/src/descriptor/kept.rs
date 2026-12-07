//! The host resource each slot of a host heap views, held while the slot
//! does (`HostHeap::kept`), and VIcky's split of it in two
//! (`VICTORY_HEAP_KEPT_SPLIT=1`; off by default).
//!
//! Without the switch every slot is behind one lock, as before. Under load,
//! the heap sync spun 13.5 ms a frame on
//! that lock in `HostHeap::keep`, which it takes once for each of about
//! 100,000 slots a frame it mirrors, while the title's recording threads
//! take it for every dynamic slot a draw makes a table in
//! (`HostHeap::make_at`) and the pass over buffer views takes it too.
//!
//! The slots the heap mirrors the title's in (below the first dynamic
//! slot: the identity window, the heap map's pool and its slot) and the
//! dynamic slots are different slots: with the switch each part has its own
//! lock ([`Holds`]), and a draw's tables no longer wait for the sync's
//! mirroring or the other way round. The same resources are held in the
//! same slots; a slot's changes are made in the same order, under its
//! part's lock. Lock order as before: the heap's slot state (`made`)
//! before either part; the low part before the high one where both are
//! taken ([`Holds::both`]).
//!
//! With the switch the heap sync's mirroring of a chunk of slots
//! (`HostHeap::mirror_due`, which holds `made` alone for the chunk) also
//! takes the low part's lock once for the chunk, and the lock of the slots
//! marked as written for the pass over buffer views (`HostHeap::changed`)
//! once: the chunk's changes there are noted on its thread and made
//! together, in their order, before `made` is let go. Everything else that
//! changes those slots or marks holds `made` too, so none of them comes
//! between; one that reads a mirrored slot's resource without `made` sees
//! it as before the chunk or after it, as it could have before.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};

/// Number of 64-slot block shards per part so concurrent recording threads
/// writing disjoint dynamic tables or mirrored slots do not serialize on a
/// single `Lock::Kept` mutex.
const SHARDS: usize = 64;

/// Whether host heaps made from now on hold their slots' resources in two
/// parts (`VICTORY_HEAP_KEPT_SPLIT=1`), read once.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SPLIT.get() {
        return on;
    }
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_HEAP_KEPT_SPLIT").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "host heaps hold their mirrored and their dynamic slots' resources under sharded locks, and the heap \
                 sync batches its mirrored part per chunk (VICTORY_HEAP_KEPT_SPLIT=1)"
            );
        }
        on
    });
    *ON
}

#[cfg(test)]
thread_local! {
    /// Tests: the switch for heaps made on this thread, whatever the
    /// environment says.
    pub(crate) static TEST_SPLIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// One cacheline-aligned shard covering every 64th 64-slot block of a [`Part`].
#[repr(align(64))]
struct Shard<T> {
    /// Bit `lane` of `occupied[stripe]` is 1 iff `slots[(stripe << 6) | lane].is_some()`.
    /// Mutated only under `slots` mutex; read lock-free to skip `None -> None` writes.
    occupied: Vec<AtomicU64>,
    slots: Mutex<Vec<Option<T>>>,
}

struct Part<T> {
    shards: [Shard<T>; SHARDS],
    len: usize,
}

impl<T> Part<T> {
    fn new(len: usize) -> Self {
        let full_blocks = len >> 6;
        let rem = len & 63;
        let rem_shard = full_blocks & (SHARDS - 1);
        let shards = std::array::from_fn(|s| {
            let stripes = (full_blocks >> 6) + usize::from(s < rem_shard);
            let shard_len = (stripes << 6) + if s == rem_shard { rem } else { 0 };
            let words = shard_len.div_ceil(64);
            Shard {
                occupied: (0..words).map(|_| AtomicU64::new(0)).collect(),
                slots: Mutex::new((0..shard_len).map(|_| None).collect()),
            }
        });
        Part { shards, len }
    }

    #[inline]
    fn locate(at: usize) -> (usize, usize, usize, u64) {
        let block = at >> 6;
        let lane = at & 63;
        let shard = block & (SHARDS - 1);
        let stripe = block >> 6;
        let pos = (stripe << 6) | lane;
        (shard, stripe, pos, 1u64 << lane)
    }

    #[inline]
    fn replace_out(&self, at: usize, value: Option<T>) -> Option<T> {
        if at >= self.len {
            return None;
        }
        let (s, stripe, pos, bit) = Self::locate(at);
        let shard = &self.shards[s];
        if value.is_none() && shard.occupied[stripe].load(Ordering::Acquire) & bit == 0 {
            return None;
        }
        let mut slots = lock(&shard.slots);
        let slot = slots.get_mut(pos)?;
        if value.is_some() {
            shard.occupied[stripe].fetch_or(bit, Ordering::Release);
        } else {
            shard.occupied[stripe].fetch_and(!bit, Ordering::Release);
        }
        std::mem::replace(slot, value)
    }

    /// Replaces a contiguous slice `[start_at .. start_at + values.len())`,
    /// acquiring at most one lock per 64-slot block and appending evicted
    /// values into `evicted` so the caller can retire them in one batch.
    fn replace_contiguous(&self, start_at: usize, values: &mut [Option<T>], evicted: &mut Vec<T>) {
        let mut offset = 0usize;
        while offset < values.len() {
            let at = start_at + offset;
            if at >= self.len {
                break;
            }
            let (s, stripe, pos, _) = Self::locate(at);
            let lane = at & 63;
            let take = (64 - lane).min(values.len() - offset).min(self.len - at);
            let span_mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << lane };
            let mut set_mask = 0u64;
            for k in 0..take {
                if values[offset + k].is_some() {
                    set_mask |= 1u64 << (lane + k);
                }
            }
            let shard = &self.shards[s];
            if set_mask == 0 && shard.occupied[stripe].load(Ordering::Acquire) & span_mask == 0 {
                offset += take;
                continue;
            }
            let mut slots = lock(&shard.slots);
            let end = (pos + take).min(slots.len());
            for (k, slot) in slots[pos..end].iter_mut().enumerate() {
                if let Some(was) = std::mem::replace(slot, values[offset + k].take()) {
                    evicted.push(was);
                }
            }
            let clear_mask = span_mask & !set_mask;
            if set_mask != 0 {
                shard.occupied[stripe].fetch_or(set_mask, Ordering::Release);
            }
            if clear_mask != 0 {
                shard.occupied[stripe].fetch_and(!clear_mask, Ordering::Release);
            }
            drop(slots);
            offset += take;
        }
    }

    fn with<R>(&self, at: usize, f: impl FnOnce(Option<&Option<T>>) -> R) -> R {
        if at >= self.len {
            return f(None);
        }
        let (s, _, pos, _) = Self::locate(at);
        let slots = lock(&self.shards[s].slots);
        f(slots.get(pos))
    }
}

/// What each slot holds (`T`: a host resource), sharded into 64-slot blocks,
/// and with a split into `low` (mirrored) and `high` (dynamic) parts.
pub(crate) struct Holds<T> {
    low: Part<T>,
    high: Part<T>,
    /// The first slot of `high`: all the slots without a split.
    split: u32,
    /// Whether there is a split (`high` may still be empty).
    two: bool,
}

/// Both parts of a [`Holds`] locked in deterministic shard order, for cold
/// whole-heap inspection.
pub(crate) struct Both<'a, T> {
    low: Vec<MutexGuard<'a, Vec<Option<T>>>>,
    low_len: usize,
    high: Vec<MutexGuard<'a, Vec<Option<T>>>>,
    high_len: usize,
    split: u32,
}

fn lock<T>(part: &Mutex<T>) -> MutexGuard<'_, T> {
    crate::lot4::locks::mutex(crate::lot4::locks::Lock::Kept, part)
}

impl<T> Holds<T> {
    /// `slots` slots holding nothing; with `split`, the ones from there on
    /// in their own sharded part.
    pub(crate) fn new(slots: u32, split: Option<u32>) -> Self {
        let at = split.map_or(slots, |s| s.min(slots));
        Holds {
            low: Part::new(at as usize),
            high: Part::new((slots - at) as usize),
            split: at,
            two: split.is_some(),
        }
    }

    /// Whether the slots are held in two parts.
    pub(crate) fn split(&self) -> bool {
        self.two
    }

    /// Whether slot `index` is in the low part (all are without a split).
    pub(crate) fn low(&self, index: u32) -> bool {
        index < self.split
    }

    /// Slot `index`'s part and its place there.
    #[inline]
    fn part(&self, index: u32) -> (&Part<T>, usize) {
        if self.low(index) {
            (&self.low, index as usize)
        } else {
            (&self.high, (index - self.split) as usize)
        }
    }

    /// Slot `index` holds `value` from now on; `old` is given what it held
    /// AFTER releasing the shard's lock so retirement never nests under `Kept`.
    pub(crate) fn replace(&self, index: u32, value: Option<T>, old: impl FnOnce(T)) {
        let (part, at) = self.part(index);
        if let Some(was) = part.replace_out(at, value) {
            old(was);
        }
    }

    /// Contiguous range replacement for dynamic descriptor tables (`first .. first + values.len()`),
    /// batching shard locks per 64-slot block and collecting evicted values into `evicted`.
    pub(crate) fn replace_contiguous(&self, first: u32, values: &mut [Option<T>], evicted: &mut Vec<T>) {
        if values.is_empty() {
            return;
        }
        if !self.low(first) {
            self.high.replace_contiguous((first - self.split) as usize, values, evicted);
            return;
        }
        let low_take = ((self.split - first) as usize).min(values.len());
        self.low.replace_contiguous(first as usize, &mut values[..low_take], evicted);
        if low_take < values.len() {
            self.high.replace_contiguous(0, &mut values[low_take..], evicted);
        }
    }

    /// [`Holds::replace`] for each of `changes` in order, reusing the shard
    /// guard across consecutive low-part slots in the same 64-slot block and
    /// retiring evicted values in exact order outside shard locks.
    pub(crate) fn replace_together(&self, changes: Vec<(u32, Option<T>)>, mut old: impl FnMut(T)) {
        if changes.is_empty() {
            return;
        }
        let mut evicted: Vec<T> = Vec::new();
        let mut cur: Option<(usize, MutexGuard<'_, Vec<Option<T>>>)> = None;
        for (index, value) in changes {
            if !self.low(index) {
                drop(cur.take());
                for was in evicted.drain(..) {
                    old(was);
                }
                if let Some(was) = self.high.replace_out((index - self.split) as usize, value) {
                    old(was);
                }
                continue;
            }
            let at = index as usize;
            if at >= self.low.len {
                continue;
            }
            let (s, stripe, pos, bit) = Part::<T>::locate(at);
            let shard = &self.low.shards[s];
            if value.is_none() && cur.as_ref().is_none_or(|(cs, _)| *cs != s) && shard.occupied[stripe].load(Ordering::Acquire) & bit == 0 {
                continue;
            }
            if cur.as_ref().is_none_or(|(cs, _)| *cs != s) {
                drop(cur.take());
                cur = Some((s, lock(&shard.slots)));
            }
            let slots = &mut cur.as_mut().unwrap().1;
            if let Some(slot) = slots.get_mut(pos) {
                if value.is_some() {
                    shard.occupied[stripe].fetch_or(bit, Ordering::Release);
                } else {
                    shard.occupied[stripe].fetch_and(!bit, Ordering::Release);
                }
                if let Some(was) = std::mem::replace(slot, value) {
                    evicted.push(was);
                }
            }
        }
        drop(cur);
        for was in evicted {
            old(was);
        }
    }

    /// `f` given slot `index` (`None` past the slots), under its shard's lock.
    pub(crate) fn with<R>(&self, index: u32, f: impl FnOnce(Option<&Option<T>>) -> R) -> R {
        let (part, at) = self.part(index);
        part.with(at, f)
    }

    /// Both parts locked in ascending shard order, for cold inspection.
    pub(crate) fn both(&self) -> Both<'_, T> {
        let low = self.low.shards.iter().map(|s| lock(&s.slots)).collect();
        let high = self.high.shards.iter().map(|s| lock(&s.slots)).collect();
        Both {
            low,
            low_len: self.low.len,
            high,
            high_len: self.high.len,
            split: self.split,
        }
    }

    /// The slots.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.low.len + self.high.len
    }
}

impl<T> Both<'_, T> {
    /// Slot `index`; `None` past the slots.
    pub(crate) fn get(&self, index: u32) -> Option<&Option<T>> {
        let (guards, len, at) = if index < self.split {
            (&self.low, self.low_len, index as usize)
        } else {
            (&self.high, self.high_len, (index - self.split) as usize)
        };
        if at >= len {
            return None;
        }
        let (s, _, pos, _) = Part::<T>::locate(at);
        guards.get(s)?.get(pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What each slot holds, read one by one.
    fn held(holds: &Holds<u32>) -> Vec<Option<u32>> {
        (0..holds.len() as u32).map(|i| holds.with(i, |s| s.copied().flatten())).collect()
    }

    /// With and without a split, the same changes leave the same slots and
    /// give back the same old values in the same order.
    #[test]
    fn a_split_holds_the_same_as_one_part() {
        let changes = [(0, Some(1)), (5, Some(2)), (9, Some(3)), (5, None), (9, Some(4)), (0, Some(5)), (12, Some(6))];
        let mut seen = Vec::new();
        for split in [None, Some(6), Some(0), Some(10), Some(40)] {
            let holds = Holds::new(10, split);
            let mut olds = Vec::new();
            for &(i, v) in &changes {
                holds.replace(i, v, |old| olds.push((i, old)));
            }
            seen.push((held(&holds), olds));
            let both = holds.both();
            assert_eq!(both.get(9), Some(&Some(4)), "{split:?}");
            assert_eq!(both.get(10), None, "{split:?}: past the slots");
        }
        assert!(seen.windows(2).all(|w| w[0] == w[1]), "{seen:?}");
        assert_eq!(seen[0].0, [Some(5), None, None, None, None, None, None, None, None, Some(4)]);
        assert_eq!(seen[0].1, [(5, 2), (9, 3), (0, 1)]);
    }

    /// Changes made together are those made one by one, in their order.
    #[test]
    fn changes_made_together_are_those_made_one_by_one() {
        let changes = vec![(1, Some(7)), (2, Some(8)), (1, Some(9)), (7, Some(3)), (1, None), (2, Some(4))];
        let (one, together) = (Holds::new(8, Some(5)), Holds::new(8, Some(5)));
        let (mut olds_one, mut olds_together) = (Vec::new(), Vec::new());
        for (i, v) in changes.clone() {
            one.replace(i, v, |old| olds_one.push(old));
        }
        together.replace_together(changes, |old| olds_together.push(old));
        assert_eq!(held(&one), held(&together));
        assert_eq!(olds_one, olds_together);
        assert_eq!(olds_one, [7, 9, 8]);
    }

    /// The point of the split: a slot of the high part changes while the
    /// low part's lock is held elsewhere.
    #[test]
    fn the_high_part_does_not_wait_for_the_low_one() {
        let holds = std::sync::Arc::new(Holds::<u32>::new(8, Some(4)));
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let holder = {
            let holds = holds.clone();
            std::thread::spawn(move || {
                holds.with(1, |_| {
                    held_tx.send(()).unwrap();
                    go_rx.recv().unwrap();
                });
            })
        };
        held_rx.recv().unwrap();
        holds.replace(6, Some(3), |_| {});
        assert_eq!(holds.with(6, |s| s.copied().flatten()), Some(3));
        go_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    /// Disjoint 64-slot dynamic blocks inside `high` do not wait for each
    /// other, and `None -> None` writes on empty slots skip locking.
    #[test]
    fn disjoint_dynamic_shards_and_empty_clears_do_not_block() {
        let holds = std::sync::Arc::new(Holds::<u32>::new(256, Some(64)));
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let holder = {
            let holds = holds.clone();
            std::thread::spawn(move || {
                // Hold high shard 0 (index 64 -> at 0)
                holds.with(64, |_| {
                    held_tx.send(()).unwrap();
                    go_rx.recv().unwrap();
                });
            })
        };
        held_rx.recv().unwrap();
        // High shard 1 (index 128 -> at 64) proceeds concurrently:
        holds.replace(128, Some(42), |_| {});
        assert_eq!(holds.with(128, |s| s.copied().flatten()), Some(42));
        // Empty slot 65 inside locked high shard 0 takes the lock-free None->None fast path:
        holds.replace(65, None, |_| panic!("empty slot has nothing to retire"));
        go_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    #[test]
    fn eight_recorder_threads_64k_calls_sharded_vs_single_mutex() {
        const THREADS: usize = 8;
        const OPS_PER_THREAD: usize = 8_000; // ~64,000 calls/frame on heavy world scenes
        const DYNAMIC_BASE: usize = 131_072;
        const SLOTS: usize = DYNAMIC_BASE + 65_536;

        let single = std::sync::Arc::new(Mutex::new(vec![None::<u64>; SLOTS]));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS + 1));
        let mut handles = Vec::new();
        for t in 0..THREADS {
            let single = single.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..OPS_PER_THREAD {
                    let idx = DYNAMIC_BASE + ((t * 4096 + i) & 65_535);
                    if i & 3 == 0 {
                        single.lock().unwrap()[idx] = Some(i as u64);
                    } else if i & 3 == 1 {
                        let v = single.lock().unwrap()[idx];
                        std::hint::black_box(v);
                    } else {
                        single.lock().unwrap()[idx] = None;
                    }
                }
            }));
        }
        barrier.wait();
        let t_single = std::time::Instant::now();
        for h in handles {
            h.join().unwrap();
        }
        let single_ms = t_single.elapsed().as_secs_f64() * 1e3;

        let sharded = std::sync::Arc::new(Holds::<u64>::new(SLOTS as u32, Some(DYNAMIC_BASE as u32)));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS + 1));
        let mut handles = Vec::new();
        for t in 0..THREADS {
            let sharded = sharded.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..OPS_PER_THREAD {
                    let idx = (DYNAMIC_BASE + ((t * 4096 + i) & 65_535)) as u32;
                    if i & 3 == 0 {
                        sharded.replace(idx, Some(i as u64), |old| {
                            std::hint::black_box(old);
                        });
                    } else if i & 3 == 1 {
                        sharded.with(idx, |v| {
                            std::hint::black_box(v);
                        });
                    } else {
                        sharded.replace(idx, None, |old| {
                            std::hint::black_box(old);
                        });
                    }
                }
            }));
        }
        barrier.wait();
        let t_sharded = std::time::Instant::now();
        for h in handles {
            h.join().unwrap();
        }
        let sharded_ms = t_sharded.elapsed().as_secs_f64() * 1e3;
        println!(
            "BENCH Holds<T> 8 threads x 8k ops (64k/frame): single_mutex={single_ms:.3}ms sharded_64={sharded_ms:.3}ms speedup={:.2}x",
            single_ms / sharded_ms.max(1e-6)
        );
        assert_eq!(sharded.with(DYNAMIC_BASE as u32, |s| s.copied().flatten()), single.lock().unwrap()[DYNAMIC_BASE]);
    }

    #[test]
    fn replace_contiguous_batches_blocks_and_collects_evicted() {
        let holds = Holds::<u64>::new(512, Some(128));
        let mut vals: Vec<Option<u64>> = (0..100).map(|i| (i % 3 != 0).then_some(1000 + i as u64)).collect();
        let mut evicted = Vec::new();
        holds.replace_contiguous(180, &mut vals, &mut evicted);
        assert!(evicted.is_empty());
        for i in 0..100u32 {
            let expected = (i % 3 != 0).then_some(1000 + u64::from(i));
            assert_eq!(holds.with(180 + i, |s| s.copied().flatten()), expected);
        }
        let mut clear: Vec<Option<u64>> = (0..100).map(|_| None).collect();
        holds.replace_contiguous(180, &mut clear, &mut evicted);
        assert_eq!(evicted.len(), 66);
        for i in 0..100u32 {
            assert_eq!(holds.with(180 + i, |s| s.copied().flatten()), None);
        }
    }
}
