//! VIcky, structural lever 3 of the 2026-11-29 round 3 plan, its first half
//! (`VICTORY_JOURNAL_READ=1|alt`; off by default): the write-watch journal
//! read under a shared lock where an answer only reads it.
//!
//! Why ("Why the predictions
//! missed", 2 and 3): with `VICTORY_FRONT_WIDE` and `VICTORY_UNDER_WIDE` the
//! submitting thread's updates and merges run on the wide threads, and those
//! serialise on one mutex, the journal's (`super::JOURNAL`): 15.8 ms a frame
//! waited in `nothing_noted` and 8.0 in `writes_as` on the wide threads, of
//! 57.5 ms of update work, and 3.7-6.2 ms on the submitting
//! thread. Most of those holds answer from the journal alone: a range asked
//! ahead for the submission, or one whose blocks all have their bits
//! (`VICTORY_LIGHT_REFRESH`). Nothing in them writes the journal but the
//! asking counter.
//!
//! With the switch on, the journal is held shared by `nothing_noted`,
//! `asked_inner` and the two answering paths of `writes_as` (asked ahead;
//! the light refresh's bits), and the counter of askings they bump is an
//! atomic: each answer's number is made and read under the hold it answers
//! from, as it was under the mutex. Every other use takes the journal alone
//! as before: the kernel's askings (`GetWriteWatch`, the guards), the
//! askings ahead, the writes we tell it of, and a `writes_as` the journal
//! cannot answer, which takes it alone and looks again (another thread may
//! have asked ahead meanwhile). With the switch off, every use takes it
//! alone, as before.
//!
//! Why the answers stay what they were: a reader excludes every writer, so
//! the journal and the asking that stands are those of one moment, as
//! between two holds of the mutex; two readers only read it. The light
//! refresh's bits are set only by an asking that holds the journal alone
//! (`super::publish`), so a reader still holds the journal from before its
//! look at the bits until it has read the journal (`super::PUBLISHED`'s
//! rule); a write that clears a bit meanwhile is one that comes just after
//! the answer, as before. Two readers that answer by the bits get numbers of
//! their own, both newer than any page the journal holds.
//!
//! `alt`: twenty seconds as before, twenty with, in turn; safe answer by
//! answer (a writer excludes every reader). With `VICTORY_MADE_PIECES=alt`
//! too, its phases.
//!
//! The meter (always on): the journal's waits by thread (the submitting
//! thread, the wide threads, the others), alone and shared, and with the
//! switch the answers given shared and those sent on to the journal alone.

use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

/// `VICTORY_JOURNAL_READ=1|alt` (structural lever 3).
pub(crate) static JOURNAL_READ: crate::alt::Alt = crate::alt::Alt::following(
    "VICTORY_JOURNAL_READ",
    "the watch journal's answers that only read it take it shared (structural lever 3)",
    &crate::descriptor::host::made_pieces::MADE_PIECES,
);

#[cfg(test)]
thread_local! {
    /// Tests: whether this thread reads the journal shared, whatever the
    /// switch.
    pub(crate) static TEST_READ: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether an answer that only reads the journal takes it shared now.
pub(super) fn read_now() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_READ.get() {
        return on;
    }
    JOURNAL_READ.on()
}

/// Who waits for the journal: the submitting thread, a wide thread, or
/// another (the title's, the heap sync, the relay, ...).
fn waiter() -> usize {
    thread_local! {
        /// This thread's kind for [`waiter`], plus one (0: not looked at).
        static KIND: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }
    KIND.with(|k| {
        if k.get() == 0 {
            let kind = match std::thread::current().name() {
                Some(n) if n.starts_with("victory-submit") => 0,
                Some(n) if n.starts_with("victory-wide-") => 1,
                _ => 2,
            };
            k.set(kind + 1);
        }
        usize::from(k.get() - 1)
    })
}

/// Since the line before, per waiter ([`waiter`]) and hold (alone, shared):
/// waits and nanoseconds; then answers given shared and those sent on to the
/// journal alone.
static COUNTS: crate::perthread::Counters<14> = crate::perthread::Counters::new();
const ANSWERED: usize = 12;
const SENT_ON: usize = 13;

/// A wait of `ns` for the journal, `shared` or alone.
fn waited(shared: bool, ns: u64) {
    let at = (waiter() * 2 + usize::from(shared)) * 2;
    COUNTS.add(at, 1);
    COUNTS.add(at + 1, ns);
}

/// The journal held alone (poisoned or not), a wait counted.
pub(super) fn alone<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    match lock.try_write() {
        Ok(held) => held,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let began = std::time::Instant::now();
            let held = lock.write().unwrap_or_else(|e| e.into_inner());
            waited(false, began.elapsed().as_nanos() as u64);
            held
        }
    }
}

/// The journal held shared (poisoned or not), a wait counted.
pub(super) fn shared<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    match lock.try_read() {
        Ok(held) => held,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let began = std::time::Instant::now();
            let held = lock.read().unwrap_or_else(|e| e.into_inner());
            waited(true, began.elapsed().as_nanos() as u64);
            held
        }
    }
}

/// With the switch on: a `writes_as` answered under the shared hold
/// (`true`), or sent on to the journal alone.
pub(super) fn answered(shared: bool) {
    COUNTS.add(if shared { ANSWERED } else { SENT_ON }, 1);
}

/// Once a frame-rate line (always, when anything waited or was answered):
/// per frame over `frames`.
pub(crate) fn line(frames: f64) {
    let c = COUNTS.take();
    if c.iter().all(|&n| n == 0) {
        return;
    }
    tracing::info!("{}", text(&c, frames, JOURNAL_READ.said()));
}

/// [`line`]'s text.
fn text(c: &[u64; 14], frames: f64, said: &str) -> String {
    let frames = frames.max(1.0);
    let per = |i: usize| c[i] as f64 / frames;
    let who = |w: usize| {
        let (alone, shared) = (w * 2 * 2, (w * 2 + 1) * 2);
        format!("{:.2} ms in {:.0} / {:.2} ms in {:.0}", per(alone + 1) / 1e6, per(alone), per(shared + 1) / 1e6, per(shared))
    };
    format!(
        "the watch journal's lock (VICTORY_JOURNAL_READ {said}; structural lever 3), per frame: waits alone / shared: the \
         submitting thread {}, the wide threads {}, other threads {}; {:.0} answers from the journal under its read lock, \
         {:.0} sent on to take it alone",
        who(0),
        who(1),
        who(2),
        per(ANSWERED),
        per(SENT_ON),
    )
}

/// Tests: the kind [`waiter`] gives this thread, for a thread named `name`.
#[cfg(test)]
fn kind_of(name: &str) -> usize {
    std::thread::Builder::new().name(name.into()).spawn(waiter).unwrap().join().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Waits land by waiter and hold, and the line gives each.
    #[test]
    fn waits_are_counted_by_thread_and_hold() {
        assert_eq!(kind_of("victory-submit"), 0);
        assert_eq!(kind_of("victory-wide-3"), 1);
        assert_eq!(kind_of("victory-heap-sync"), 2);
        let mut c = [0u64; 14];
        // The wide threads waited 4 ms alone in 8 waits and 1 ms shared in 2.
        (c[2 * 2], c[2 * 2 + 1]) = (8, 4_000_000);
        (c[3 * 2], c[3 * 2 + 1]) = (2, 1_000_000);
        (c[ANSWERED], c[SENT_ON]) = (300, 20);
        let text = text(&c, 2.0, "alt, ON");
        assert!(text.contains("the wide threads 2.00 ms in 4 / 0.50 ms in 1"), "{text}");
        assert!(text.contains("the submitting thread 0.00 ms in 0 / 0.00 ms in 0"), "{text}");
        assert!(text.contains("150 answers from the journal under its read lock, 10 sent on"), "{text}");
        // A lock held alone elsewhere: a shared taker's wait is timed.
        let lock = std::sync::Arc::new(RwLock::new(0u32));
        let held = lock.write().unwrap();
        let (other, before) = (lock.clone(), COUNTS.totals());
        let t = std::thread::Builder::new()
            .name("victory-wide-9".into())
            .spawn(move || *shared(&other))
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        drop(held);
        assert_eq!(t.join().unwrap(), 0);
        let after = COUNTS.totals();
        let at = (2 + 1) * 2;
        assert_eq!(after[at].wrapping_sub(before[at]), 1, "one shared wait of a wide thread");
        assert!(after[at + 1].wrapping_sub(before[at + 1]) >= 10_000_000);
    }
}
