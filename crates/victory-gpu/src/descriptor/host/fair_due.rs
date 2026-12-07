//! VIcky: the order of the queue of textures picked by index, and what the
//! decoration bake's verify asks of it.
//!
//! **`VICTORY_FAIR_DUE=1`** (off by default): the due slots
//! are served in turns, one looked at before (its memory was not mapped, or
//! only part of it) and one never looked at, a slot looked at before first.
//! Without it every slot looked at before comes ahead of any fresh one, and
//! the pass takes at most 4,096 a time: in the opening cutscene 9,000-12,000
//! slots waiting for their memory and the rechecks filled every pass (Fable
//! 2026-11-28, K1 frame 1751: 21,879 due, about 627 uploads a frame while
//! the due count rose to 35,468), and slots never looked at waited 300 to
//! 1,500 frames.
//!
//! **`VICTORY_RELOOK_MS=<ms>`** (unset: 4,000, as before): the longest wait
//! between looks at a slot whose memory is not mapped (or no more of it),
//! in frames of about that many milliseconds, between 16 and 1,024 (256
//! unset). #1246 makes it 20,000: at 4,000 the cutscene's 4 frames a second
//! looked at its ~20,000 slots waiting for their memory every 16 frames.
//! The runtime's mappings already make a slot due; these looks are only
//! for what that does not tell.
//!
//! **The bake's drain** (`VICTORY_BAKE_VERIFY=1`, `crate::texbake`):
//! [`TextureQueue::due_all`] hands out every queued slot whatever its due
//! frame, in the fair order, for the uncapped pass before a bake draw; and
//! [`HostHeap::texture_slots_due_now`] makes the slots of a texture whose
//! memory the verify found changed due at this very frame (the passes over
//! memory events make them due from the next one).

use std::sync::OnceLock;

use super::{HostHeap, TextureQueue};

/// Whether the due slots are served in turns ([`order`];
/// `VICTORY_FAIR_DUE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_FAIR_DUE").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "textures picked by index: slots looked at before and slots never looked at are served in turns \
                 (VICTORY_FAIR_DUE=1, after fxceless #1246)"
            );
        }
        on
    })
}

/// `VICTORY_RELOOK_MS`, if set.
fn relook_ms() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        let ms = std::env::var("VICTORY_RELOOK_MS").ok().and_then(|v| v.trim().parse().ok()).filter(|&ms: &u64| ms > 0);
        if let Some(ms) = ms {
            tracing::info!(
                "textures picked by index whose memory is not mapped are looked at again at most every {ms} ms \
                 (VICTORY_RELOOK_MS, after fxceless #1246; 4,000 unset)"
            );
        }
        ms
    })
}

/// The longest wait in frames between looks at a slot with nothing to
/// upload now, for passes `took_ms` apart: about four seconds of frames,
/// 16 to 256, as before; with `VICTORY_RELOOK_MS` that many milliseconds,
/// 16 to 1,024.
pub(crate) fn most(took_ms: u64) -> u64 {
    relook_most(relook_ms(), took_ms)
}

/// [`most`] for `relook` (`VICTORY_RELOOK_MS`). Pure, for testing.
pub(crate) fn relook_most(relook: Option<u64>, took_ms: u64) -> u64 {
    let took = took_ms.max(1);
    match relook {
        Some(ms) => (ms / took).clamp(16, 1024),
        None => (4000 / took).clamp(16, 256),
    }
}

/// The order to serve due slots in, at most `max`: `again` (looked at
/// before) and `fresh` (never looked at), each as (frame written, slot,
/// write). Each kind newest write first; the fresh ones the newest and the
/// oldest in turns (slot order served the low slots of a backlog while the
/// shot on screen waited, run 52). Then, `fair`, the two kinds in turns, a
/// slot looked at before first; not `fair`, every slot looked at before
/// first, as before. Pure, for testing.
pub(crate) fn order(
    mut again: Vec<(u64, u32, u64)>,
    mut fresh: Vec<(u64, u32, u64)>,
    max: usize,
    fair: bool,
) -> Vec<(u32, u64)> {
    // By the number of the write, counted over the run.
    let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
    again.sort_unstable_by(newest_first);
    fresh.sort_unstable_by(newest_first);
    let mut fresh_order: Vec<(u32, u64)> = Vec::with_capacity(fresh.len().min(max));
    let (mut new, mut old) = (0, fresh.len());
    while new < old && fresh_order.len() < max {
        fresh_order.push((fresh[new].1, fresh[new].2));
        new += 1;
        if new < old && fresh_order.len() < max {
            old -= 1;
            fresh_order.push((fresh[old].1, fresh[old].2));
        }
    }
    let mut again_order = again.iter().map(|&(_, index, write)| (index, write));
    if !fair {
        let mut order: Vec<(u32, u64)> = again_order.take(max).collect();
        order.extend(fresh_order);
        order.truncate(max);
        return order;
    }
    let mut fresh_order = fresh_order.into_iter();
    let mut order = Vec::with_capacity(max.min(again.len() + fresh.len()));
    while order.len() < max {
        let (a, b) = (again_order.next(), fresh_order.next());
        if a.is_none() && b.is_none() {
            break;
        }
        order.extend(a);
        order.extend(b);
    }
    order.truncate(max);
    order
}

impl TextureQueue {
    /// [`TextureQueue::due`], `fair` or not ([`order`]).
    #[cfg(test)]
    pub(super) fn due_by(&self, frame: u64, max: usize, fair: bool) -> Vec<(u32, u64)> {
        let mut again: Vec<(u64, u32, u64)> = Vec::new();
        let mut fresh: Vec<(u64, u32, u64)> = Vec::new();
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.due <= frame) {
            let class = if w.looks > 0 || w.mapped > 0 { &mut again } else { &mut fresh };
            class.push((w.written, index, w.write));
        }
        order(again, fresh, max, fair)
    }

    /// Single-pass combined [`TextureQueue::due_by`] + [`TextureQueue::census`]
    /// so `texture_slots_due` walks the ~40k-slot `BTreeMap` once instead of twice.
    pub(super) fn due_and_census(&self, frame: u64, max: usize, fair: bool) -> (Vec<(u32, u64)>, [u64; 5]) {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        let mut again: Vec<(u64, u32, u64)> = Vec::new();
        let mut fresh: Vec<(u64, u32, u64)> = Vec::new();
        for (&index, w) in &self.slots {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
                if max > 0 {
                    let class = if w.looks > 0 || w.mapped > 0 { &mut again } else { &mut fresh };
                    class.push((w.written, index, w.write));
                }
            }
        }
        let due = if max == 0 { Vec::new() } else { order(again, fresh, max, fair) };
        (due, c)
    }

    /// The bake's drain: every slot of the queue whatever its due frame (a
    /// write a frame or two ahead, a hold for a DirectStorage write, a
    /// backoff after looks that found nothing), in the fair order; but not
    /// those held back for room on the card until a later frame (they come
    /// back when it has room) nor, `skip_rechecks`, those uploaded whole
    /// and waiting for a later look (the verify hashed their memory whole
    /// already).
    pub(crate) fn due_all(&self, frame: u64, skip_rechecks: bool) -> Vec<(u32, u64)> {
        let mut again: Vec<(u64, u32, u64)> = Vec::new();
        let mut fresh: Vec<(u64, u32, u64)> = Vec::new();
        for (&index, w) in &self.slots {
            if w.due > frame && (self.held.contains_key(&index) || (skip_rechecks && w.checked.2 != 0 && w.mapped == 0)) {
                continue;
            }
            let class = if w.looks > 0 || w.mapped > 0 { &mut again } else { &mut fresh };
            class.push((w.written, index, w.write));
        }
        order(again, fresh, usize::MAX, true)
    }

    /// The verify found slot `index`'s texture changed: due at `frame`
    /// itself, as a slot written now.
    pub(crate) fn due_now(&mut self, index: u32, frame: u64) {
        self.changed(index, frame, frame);
    }
}

impl HostHeap {
    /// See [`TextureQueue::due_all`].
    pub(crate) fn texture_slots_due_all(&self, frame: u64, skip_rechecks: bool) -> Vec<(u32, u64)> {
        crate::lot4::locks::mutex(crate::lot4::locks::Lock::Textures, &self.textures).due_all(frame, skip_rechecks)
    }

    /// See [`TextureQueue::due_now`], for each of `slots`. Returns how many.
    pub(crate) fn texture_slots_due_now(&self, slots: &[u32], frame: u64) -> usize {
        if slots.is_empty() {
            return 0;
        }
        let mut textures = crate::lot4::locks::mutex(crate::lot4::locks::Lock::Textures, &self.textures);
        for &slot in slots {
            textures.due_now(slot, frame);
        }
        slots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::TextureQueue;
    use super::{order, relook_most};

    /// Slots looked at before and slots never looked at are served in
    /// turns, one looked at before first: a pass that can take only some
    /// of a backlog of slots streaming in a part at a time still reaches
    /// the slots never looked at. Without the
    /// switch, every slot looked at before first, as before.
    #[test]
    fn the_texture_queue_serves_looked_at_and_fresh_slots_in_turns() {
        let mut q = TextureQueue::default();
        // Slots 100..110 looked at before (their memory not there yet).
        for i in 0..10u32 {
            q.written(100 + i, 1, 0, false);
        }
        for i in 0..10u32 {
            let w = q.due_by(u64::MAX, 100, false).iter().find(|d| d.0 == 100 + i).unwrap().1;
            q.later(100 + i, w, 1, 1);
        }
        // Slots 1..4 never looked at.
        for i in 1..4u32 {
            q.written(i, 2, 0, false);
        }
        let fair: Vec<u32> = q.due_by(10, 6, true).into_iter().map(|d| d.0).collect();
        assert_eq!(fair.len(), 6);
        assert!(fair[0] >= 100, "a slot looked at before comes first: {fair:?}");
        assert!(fair[1] < 100 && fair[3] < 100 && fair[5] < 100, "then in turns: {fair:?}");
        assert_eq!(fair.iter().filter(|&&i| i < 100).count(), 3, "every fresh slot is reached: {fair:?}");
        let before: Vec<u32> = q.due_by(10, 6, false).into_iter().map(|d| d.0).collect();
        assert!(before.iter().all(|&i| i >= 100), "without the switch, those looked at before fill it: {before:?}");
    }

    /// The order itself: each kind newest write first, the fresh ones the
    /// newest and the oldest in turns; in turns with `fair`, one of a kind
    /// left over at the end; cut at `max` either way.
    #[test]
    fn the_fair_order_interleaves_and_cuts_at_max() {
        let again = vec![(0, 10, 5), (0, 11, 9), (0, 12, 7)];
        let fresh = vec![(0, 1, 1), (0, 2, 2), (0, 3, 3), (0, 4, 4)];
        let slots = |v: Vec<(u32, u64)>| v.into_iter().map(|d| d.0).collect::<Vec<u32>>();
        assert_eq!(slots(order(again.clone(), fresh.clone(), 100, false)), [11, 12, 10, 4, 1, 3, 2]);
        assert_eq!(slots(order(again.clone(), fresh.clone(), 100, true)), [11, 4, 12, 1, 10, 3, 2]);
        assert_eq!(slots(order(again.clone(), fresh.clone(), 3, true)), [11, 4, 12]);
        assert_eq!(slots(order(again.clone(), fresh.clone(), 2, false)), [11, 12]);
        assert_eq!(slots(order(Vec::new(), fresh, 3, true)), [4, 1, 3]);
        assert_eq!(slots(order(again, Vec::new(), 100, true)), [11, 12, 10]);
    }

    /// `VICTORY_RELOOK_MS`: unset, about four seconds of frames between 16
    /// and 256, as before; set, that many milliseconds between 16 and 1,024.
    #[test]
    fn the_relook_wait_is_four_seconds_unless_said() {
        assert_eq!(relook_most(None, 250), 16);
        assert_eq!(relook_most(None, 10), 256);
        assert_eq!(relook_most(None, 0), 256);
        assert_eq!(relook_most(Some(20_000), 250), 80);
        assert_eq!(relook_most(Some(20_000), 10), 1024);
        assert_eq!(relook_most(Some(20_000), 5_000), 16);
    }

    /// The bake's drain hands out every queued slot whatever its due frame
    /// (written for a later frame, held for a DirectStorage write, backed
    /// off after looks), but not one held back for room on the card, nor,
    /// when asked, one uploaded whole and waiting for a later look; in the
    /// fair order.
    #[test]
    fn due_all_hands_out_every_queued_slot_but_held_and_rechecks() {
        let mut q = TextureQueue::default();
        // Due two frames on (a page write's re-due).
        q.written(1, 10, 12, false);
        // Due now.
        q.written(2, 10, 10, false);
        // Backed off after a look that found its memory not mapped.
        q.written(3, 10, 10, false);
        let w3 = q.slots[&3].write;
        q.later(3, w3, 10, 256);
        q.later(3, w3, 11, 256);
        assert!(q.slots[&3].due > 10);
        // Held back for room on the card until frame 100.
        q.written(4, 10, 10, false);
        let w4 = q.slots[&4].write;
        q.hold(4, w4, 100);
        // Uploaded whole, its next look at frame 50.
        q.written(5, 10, 10, false);
        let w5 = q.slots[&5].write;
        q.recheck(5, w5, 50, (0x1000, 0x1000), None, 0x1235, 0, 10);
        assert_eq!(q.due_by(10, 100, true).len(), 1, "the plain due list has slot 2 alone");
        let mut all: Vec<u32> = q.due_all(10, true).into_iter().map(|d| d.0).collect();
        assert_eq!(all[0], 3, "a slot looked at before first");
        all.sort_unstable();
        assert_eq!(all, [1, 2, 3]);
        let mut with_rechecks: Vec<u32> = q.due_all(10, false).into_iter().map(|d| d.0).collect();
        with_rechecks.sort_unstable();
        assert_eq!(with_rechecks, [1, 2, 3, 5]);
        // Its hold over (frame 100): handed out again.
        let mut later: Vec<u32> = q.due_all(100, true).into_iter().map(|d| d.0).collect();
        later.sort_unstable();
        assert_eq!(later, [1, 2, 3, 4, 5]);
    }

    /// The verify's mismatch path on the queue's side: a slot found changed
    /// is due at this very frame (not the next, as a memory event makes it),
    /// as a new write that drops what was known of it, whether it waited for
    /// a later look or had left the queue.
    #[test]
    fn a_verify_mismatch_is_due_at_this_frame() {
        let mut q = TextureQueue::default();
        q.written(7, 20, 20, false);
        let w = q.slots[&7].write;
        q.recheck(7, w, 60, (0x1000, 0x1000), None, 0x1235, 0, 20);
        assert!(q.due_by(30, 100, false).is_empty());
        q.due_now(7, 30);
        let due = q.due_by(30, 100, false);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].0, 7);
        assert_ne!(due[0].1, w, "a new write");
        assert!(q.checked(7).is_none(), "what was known of it is dropped");
        // A slot out of the queue (uploaded and done) comes back.
        q.done(7, due[0].1);
        assert!(q.due_by(30, 100, false).is_empty());
        q.due_now(7, 31);
        assert_eq!(q.due_by(31, 100, false).len(), 1);
    }

    #[test]
    fn due_and_census_matches_two_pass_on_40k_queue() {
        let mut q = TextureQueue::default();
        for i in 0..40_000u32 {
            q.written(i, (i % 120) as u64, (i % 150) as u64, i % 5 == 0);
            if i % 3 == 0 {
                let _ = q.due_by(100, 1, true);
            }
        }
        let t0 = std::time::Instant::now();
        let mut ref_due = Vec::new();
        let mut ref_census = [0u64; 5];
        for _ in 0..20 {
            ref_due = q.due_by(100, 512, true);
            ref_census = q.census(100);
        }
        let two_pass_ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;

        let t1 = std::time::Instant::now();
        let mut fast_due = Vec::new();
        let mut fast_census = [0u64; 5];
        for _ in 0..20 {
            (fast_due, fast_census) = q.due_and_census(100, 512, true);
        }
        let one_pass_ms = t1.elapsed().as_secs_f64() * 1e3 / 20.0;
        println!(
            "BENCH TextureQueue 40k slots: two_pass={two_pass_ms:.3}ms due_and_census={one_pass_ms:.3}ms speedup={:.2}x",
            two_pass_ms / one_pass_ms.max(1e-6)
        );
        assert_eq!(fast_due, ref_due);
        assert_eq!(fast_census, ref_census);
    }
}
