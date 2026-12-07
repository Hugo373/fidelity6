//! P7 (`VICTORY_LOT4_PROBE=1`): the hot locks' acquisitions, the ones that
//! had to wait and how long, and the ones taken on the other CCD than the
//! lock's last taker (a lock word that moves between the CCDs costs far
//! more than within one). One line a reading, per frame.
//!
//! Each lock site goes through [`mutex`], [`write`] or [`read`] (or counts a
//! `try_*` with [`tried`]): with the probes off that is the plain lock and
//! one load of a flag. On, a lock is tried first; only one that is held
//! elsewhere is timed (so an acquisition that does not wait costs no clock
//! reading). The counts are kept per thread (`crate::perthread`); the CCD
//! of a lock's last taker is one word per kind of lock, written only when
//! it changes (all of a kind's locks share it: `made` of every heap, say).
//!
//! VIcky, structural stage 0 (always on, not a probe): the waits for a
//! heap's `made` by who held it when the wait began ([`made_behind`]): the
//! heap sync, the pass over buffer views, another of the title's threads,
//! our submitting thread or another thread of ours. Each heap keeps the
//! role of its last taker (`HostHeap`'s `Turns::holder`, written only when
//! it changes); the stage 7 note (`VICTORY_MADE_READ`) asks for this before
//! the slot state is read shared: if most of the recorders' waits stand
//! behind the sync's or the pass's chunks, shared readers would wait as
//! long, and those holds are to be shortened instead.
//!
//! VIcky, structural lever 1 (`VICTORY_MADE_PIECES`; always on, not a
//! probe): the waits at the locks a making with `made` shared takes next
//! ([`watched_wait`]: its piece, `kept`, `placed`, the table of views), by
//! waiter. The lever's stop rule asks whether the waits it takes off `made`
//! only move there; the probe that counts every lock costs a processor
//! lookup per acquisition, so these are timed only when the lock was held
//! (a try first, as the probe does).

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

use crate::perthread::Counters;

/// The locks counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lock {
    /// `HostHeap::made` held alone (its write lock).
    Made,
    /// `HostHeap::made` held together (its read lock: the pass's threads).
    MadeShared,
    /// The pieces of `made` the threads that mirror together take
    /// (`VICTORY_PARALLEL_MIRROR`).
    MadePiece,
    /// The table of views (`crate::descriptor`'s `VIEWS`): read, written.
    Views,
    ViewsWrite,
    /// `crate::shadow`'s `BUFFERS`: the title buffers and their copies,
    /// held alone (every lookup and every change before
    /// `VICTORY_BUFFERS_STRIPES`; with it set, the lookups while it is off
    /// and the rare readers that walk the whole table).
    Buffers,
    /// `HostHeap::placed`: the spans of placed texture views.
    Placed,
    /// `HostHeap::kept`: the resources slots hold.
    Kept,
    /// `HostHeap::buffers`: the title slots holding buffer views.
    HeapBuffers,
    /// `HostHeap::changed`.
    Changed,
    /// `HostHeap::textures`: the queue of textures picked by index.
    Textures,
    /// `HostHeap::next`: the dynamic slots.
    Next,
    /// `crate::watch`'s guards.
    Guards,
    /// `Made::cache`: the made buffer views by record.
    Cache,
    /// VIcky (`VICTORY_BUFFERS_STRIPES`, `crate::stripes`): `BUFFERS` read
    /// on a stripe, and written (its whole lock and, with the switch set,
    /// every stripe).
    BuffersRead,
    BuffersWrite,
    /// `crate::shadow`'s `LOOSE`, the windows of title memory outside
    /// buffers (each lookup `BUFFERS` does not answer): held alone, read on
    /// a stripe, written (as `BUFFERS`).
    Loose,
    LooseRead,
    LooseWrite,
    /// VIcky (`VICTORY_MADE_TURNS`): `made` handed by a thread that makes a
    /// chunk of slots (the heap sync, the pass over buffer views) to a
    /// thread that waits for it, between two slots; the ms are the chunk
    /// maker's, from letting it go to having it again.
    MadeTurn,
}

const LOCKS: usize = 20;
const NAMES: [&str; LOCKS] = [
    "made (alone)",
    "made (shared, the pass's threads)",
    "made's pieces",
    "the table of views (read)",
    "the table of views (written)",
    "BUFFERS",
    "placed",
    "kept",
    "the heap's buffer slots",
    "changed",
    "textures",
    "next (dynamic slots)",
    "guards",
    "the made views' cache",
    "BUFFERS (read, striped)",
    "BUFFERS (written)",
    "windows (LOOSE)",
    "windows (LOOSE, read, striped)",
    "windows (LOOSE, written)",
    "made handed to a waiting thread between a chunk's slots",
];

/// Per lock: taken, of them after a wait, nanoseconds waited, taken on
/// another CCD than its last taker, tries that found it held.
const PER: usize = 5;
static COUNTS: Counters<{ LOCKS * PER }> = Counters::new();
const TAKEN: usize = 0;
const WAITED: usize = 1;
const WAIT_NS: usize = 2;
const CROSS: usize = 3;
const REFUSED: usize = 4;

/// Per lock: the CCD of its last taker, plus one (0: none yet).
static LAST: [AtomicU8; LOCKS] = [const { AtomicU8::new(0) }; LOCKS];

/// `lock` was taken, after `waited_ns` (0: at once).
fn taken(lock: Lock, waited_ns: Option<u64>) {
    let at = lock as usize * PER;
    COUNTS.add(at + TAKEN, 1);
    if let Some(ns) = waited_ns {
        COUNTS.add(at + WAITED, 1);
        COUNTS.add(at + WAIT_NS, ns);
    }
    let ccd = super::ccd::current().wrapping_add(1);
    let last = &LAST[lock as usize];
    let was = last.load(Relaxed);
    if was != ccd {
        if was != 0 {
            COUNTS.add(at + CROSS, 1);
        }
        last.store(ccd, Relaxed);
    }
}

/// A `try_*` of `lock` at a site that does not wait: counted as taken, or
/// as refused.
#[inline]
pub(crate) fn tried(lock: Lock, got: bool) {
    if !super::on() {
        return;
    }
    if got {
        taken(lock, None);
    } else {
        COUNTS.add(lock as usize * PER + REFUSED, 1);
    }
}

/// `lock` was taken after a wait of `ns` nanoseconds, at a site that
/// times its own waits.
#[inline]
pub(crate) fn waited(lock: Lock, ns: u64) {
    if super::on() {
        taken(lock, Some(ns));
    }
}

/// [`taken`] with the probes on.
#[inline]
fn taken_if_on(lock: Lock, waited_ns: Option<u64>) {
    if super::on() {
        taken(lock, waited_ns);
    }
}

/// VIcky (structural lever 1): the locks whose waits are counted always
/// ([`watched_wait`]), and their place in [`WATCHED`].
const fn watched(lock: Lock) -> Option<usize> {
    match lock {
        Lock::MadePiece => Some(0),
        Lock::Kept => Some(1),
        Lock::Placed => Some(2),
        Lock::Views => Some(3),
        Lock::ViewsWrite => Some(4),
        _ => None,
    }
}

const WATCHED_LOCKS: usize = 5;
const WATCHED_NAMES: [&str; WATCHED_LOCKS] =
    ["the pieces", "kept", "placed", "the table of views (read)", "the table of views (written)"];

/// VIcky (structural lever 1): per watched lock and waiter (the title's
/// threads, ours), waits and nanoseconds.
static WATCHED: Counters<{ WATCHED_LOCKS * 2 * 2 }> = Counters::new();

/// VIcky (structural lever 1): this thread waited `ns` for `lock`, if it is
/// one of the watched ([`watched`]).
#[inline]
fn watched_wait(lock: Lock, ns: u64) {
    if let Some(w) = watched(lock) {
        let at = (w * 2 + usize::from(role() != 0)) * 2;
        WATCHED.add(at, 1);
        WATCHED.add(at + 1, ns);
    }
}

/// VIcky (structural lever 1): the watched locks' waits since the line
/// before, per frame over `frames`; `None` without any.
pub(crate) fn watched_line(frames: f64) -> Option<String> {
    watched_text(&WATCHED.take(), frames)
}

/// [`watched_line`]'s text: per lock, the title's threads' ms (waits) and
/// ours.
fn watched_text(c: &[u64; WATCHED_LOCKS * 2 * 2], frames: f64) -> Option<String> {
    if c.iter().all(|&n| n == 0) {
        return None;
    }
    let frames = frames.max(1.0);
    let part = |w: usize| {
        let (title, ours) = (w * 2 * 2, (w * 2 + 1) * 2);
        format!(
            "{} {:.2} ms in {:.0} / {:.2} ms in {:.0}",
            WATCHED_NAMES[w],
            c[title + 1] as f64 / 1e6 / frames,
            c[title] as f64 / frames,
            c[ours + 1] as f64 / 1e6 / frames,
            c[ours] as f64 / frames
        )
    };
    Some(format!(
        "waits at the locks a making takes next, the title's threads / ours: {}",
        (0..WATCHED_LOCKS).map(part).collect::<Vec<_>>().join(", ")
    ))
}

/// `m` locked (poisoned or not), counted as `lock`.
#[inline]
pub(crate) fn mutex<T>(lock: Lock, m: &Mutex<T>) -> MutexGuard<'_, T> {
    if !super::on() && watched(lock).is_none() {
        return m.lock().unwrap_or_else(|e| e.into_inner());
    }
    match m.try_lock() {
        Ok(g) => {
            taken_if_on(lock, None);
            g
        }
        Err(TryLockError::Poisoned(e)) => {
            taken_if_on(lock, None);
            e.into_inner()
        }
        Err(TryLockError::WouldBlock) => {
            let waiting = std::time::Instant::now();
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            let ns = waiting.elapsed().as_nanos() as u64;
            taken_if_on(lock, Some(ns));
            watched_wait(lock, ns);
            g
        }
    }
}

/// `m`'s write lock (poisoned or not), counted as `lock`.
#[inline]
pub(crate) fn write<T>(lock: Lock, m: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    if !super::on() && watched(lock).is_none() {
        return m.write().unwrap_or_else(|e| e.into_inner());
    }
    match m.try_write() {
        Ok(g) => {
            taken_if_on(lock, None);
            g
        }
        Err(TryLockError::Poisoned(e)) => {
            taken_if_on(lock, None);
            e.into_inner()
        }
        Err(TryLockError::WouldBlock) => {
            let waiting = std::time::Instant::now();
            let g = m.write().unwrap_or_else(|e| e.into_inner());
            let ns = waiting.elapsed().as_nanos() as u64;
            taken_if_on(lock, Some(ns));
            watched_wait(lock, ns);
            g
        }
    }
}

/// `m`'s read lock (poisoned or not), counted as `lock`.
#[inline]
pub(crate) fn read<T>(lock: Lock, m: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    if !super::on() && watched(lock).is_none() {
        return m.read().unwrap_or_else(|e| e.into_inner());
    }
    match m.try_read() {
        Ok(g) => {
            taken_if_on(lock, None);
            g
        }
        Err(TryLockError::Poisoned(e)) => {
            taken_if_on(lock, None);
            e.into_inner()
        }
        Err(TryLockError::WouldBlock) => {
            let waiting = std::time::Instant::now();
            let g = m.read().unwrap_or_else(|e| e.into_inner());
            let ns = waiting.elapsed().as_nanos() as u64;
            taken_if_on(lock, Some(ns));
            watched_wait(lock, ns);
            g
        }
    }
}

/// Who reads the tables of host copies (`crate::stripes`): per table
/// (`BUFFERS`, the windows), the reads by the title's threads, the heap
/// sync (and the parallel mirror's crew), the pass over buffer views (and
/// its threads), the submitting thread, and our other threads.
const ROLES: usize = 5;
const ROLE_NAMES: [&str; ROLES] =
    ["the title's threads", "the heap sync", "the pass over buffer views", "the submitting thread", "other threads of ours"];
static READ_BY: Counters<{ 2 * ROLES }> = Counters::new();

thread_local! {
    /// This thread's role for [`read_by`], plus one (0: not looked at yet).
    static ROLE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// This thread's role ([`ROLE_NAMES`]), looked at once.
#[inline]
pub(crate) fn role() -> u8 {
    ROLE.with(|r| {
        if r.get() == 0 {
            r.set(role_of(std::thread::current().name()) as u8 + 1);
        }
        r.get() - 1
    })
}

/// VIcky (structural stage 0): waits for `made` by waiter (the title's
/// threads, ours) and by the role of the holder when it began ([`ROLES`],
/// and one more for "not known"): how many, and nanoseconds.
const HOLDERS: usize = ROLES + 1;
static MADE_BEHIND: Counters<{ 2 * HOLDERS * 2 }> = Counters::new();

/// VIcky (structural stage 0): this thread waited `ns` for a heap's `made`,
/// held when it began by a thread of role `holder` plus one (0: not known).
#[inline]
pub(crate) fn made_behind(holder: u8, ns: u64) {
    let waiter = usize::from(role() != 0);
    let holder = if holder == 0 { ROLES } else { usize::from(holder - 1).min(ROLES - 1) };
    let at = (waiter * HOLDERS + holder) * 2;
    MADE_BEHIND.add(at, 1);
    MADE_BEHIND.add(at + 1, ns);
}

/// The waits for `made` by holder ([`made_behind`]) since the line before,
/// per frame over `frames`; `None` without any.
pub(crate) fn made_behind_line(frames: f64) -> Option<String> {
    let c = MADE_BEHIND.take();
    behind_text(&c, frames)
}

/// [`made_behind_line`]'s text.
fn behind_text(c: &[u64; 2 * HOLDERS * 2], frames: f64) -> Option<String> {
    if c.iter().all(|&n| n == 0) {
        return None;
    }
    let frames = frames.max(1.0);
    let holder = |h: usize| if h == ROLES { "not known" } else { ROLE_NAMES[h] };
    let part = |waiter: usize| -> String {
        let ns: u64 = (0..HOLDERS).map(|h| c[(waiter * HOLDERS + h) * 2 + 1]).sum();
        let mut each = Vec::new();
        for h in 0..HOLDERS {
            let at = (waiter * HOLDERS + h) * 2;
            if c[at] > 0 {
                each.push(format!(
                    "{} {:.2} ms in {:.0} ({:.0} %)",
                    holder(h),
                    c[at + 1] as f64 / 1e6 / frames,
                    c[at] as f64 / frames,
                    100.0 * c[at + 1] as f64 / ns.max(1) as f64
                ));
            }
        }
        format!("{:.2} ms, behind: {}", ns as f64 / 1e6 / frames, if each.is_empty() { "none".into() } else { each.join(", ") })
    };
    Some(format!(
        "waits for the heap's slot state (made) by who held it when the wait began (structural stage 0; always on), per frame:          the title's threads {}; threads of ours {}",
        part(0),
        part(1)
    ))
}

/// The role of a thread named `name` ([`ROLE_NAMES`]).
fn role_of(name: Option<&str>) -> usize {
    match name {
        Some(n) if n.starts_with("victory-heap-sync") || n.starts_with("victory-mirror-") => 1,
        Some(n) if n.starts_with("victory-heap-pass") => 2,
        Some(n) if n.starts_with("victory-submit") => 3,
        Some(n) if n.starts_with("victory") => 4,
        _ => 0,
    }
}

/// A read of the table counted as `alone` (`Lock::Buffers` or
/// `Lock::Loose`), whatever the lock it takes, by this thread's role.
#[inline]
pub(crate) fn read_by(alone: Lock) {
    if !super::on() {
        return;
    }
    let table = usize::from(alone == Lock::Loose);
    READ_BY.add(table * ROLES + usize::from(role()), 1);
}

/// Nanoseconds waited for `made` (alone, shared, its pieces) since the
/// start, for [`super::ccd`]'s phase lines.
pub(crate) fn made_wait_ns() -> u64 {
    [Lock::Made, Lock::MadeShared, Lock::MadePiece].iter().map(|&l| COUNTS.total(l as usize * PER + WAIT_NS)).sum()
}

/// The reading's line: each lock taken at all, per frame over `frames`.
pub(crate) fn line(frames: f64) {
    let c = COUNTS.take();
    let mut parts = Vec::new();
    for (i, name) in NAMES.iter().enumerate() {
        let at = i * PER;
        let taken = c[at + TAKEN];
        if taken == 0 && c[at + REFUSED] == 0 {
            continue;
        }
        let refused = if c[at + REFUSED] > 0 { format!(", {:.0} tries found it held", c[at + REFUSED] as f64 / frames) } else { String::new() };
        parts.push(format!(
            "{name} {:.0} taken ({:.0} after a wait, {:.2} ms waited; {:.1} % on the other CCD than the last taker){refused}",
            taken as f64 / frames,
            c[at + WAITED] as f64 / frames,
            c[at + WAIT_NS] as f64 / 1e6 / frames,
            super::pct(c[at + CROSS], taken),
        ));
    }
    let (own, most, shared) = crate::perthread::threads();
    tracing::info!(
        "lot4 probe P7: locks per frame: {}; per-thread counters: {own} threads with a block of their own now, {most} at \
         most, {shared} found none free; {}",
        if parts.is_empty() { "none taken".into() } else { parts.join("; ") },
        super::ccd::state_text(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Taken, waited and refused land where the line reads them.
    #[test]
    fn acquisitions_and_waits_are_counted() {
        let m = Mutex::new(0u32);
        let before = COUNTS.totals();
        taken(Lock::Next, None);
        taken(Lock::Next, Some(1500));
        COUNTS.add(Lock::Next as usize * PER + REFUSED, 1);
        let after = COUNTS.totals();
        let at = Lock::Next as usize * PER;
        let d = |i: usize| after[at + i].wrapping_sub(before[at + i]);
        assert_eq!((d(TAKEN), d(WAITED), d(WAIT_NS), d(REFUSED)), (2, 1, 1500, 1));
        // Off (no VICTORY_LOT4_PROBE in tests): the plain lock.
        *mutex(Lock::Next, &m) += 1;
        assert_eq!(*m.lock().unwrap(), 1);
        let rw = RwLock::new(5u32);
        *write(Lock::Made, &rw) += 1;
        assert_eq!(*read(Lock::Made, &rw), 6);
    }

    /// VIcky (structural stage 0): a wait is counted for its waiter and its
    /// holder, and the line gives each holder's share.
    #[test]
    fn waits_for_made_are_counted_by_holder() {
        let mut c = [0u64; 2 * HOLDERS * 2];
        assert!(behind_text(&c, 1.0).is_none());
        // The title's threads (the first waiter): 3 ms behind the sync, 1 ms
        // behind the pass.
        let title = |holder: usize| holder * 2;
        (c[title(1)], c[title(1) + 1]) = (2, 3_000_000);
        (c[title(2)], c[title(2) + 1]) = (1, 1_000_000);
        let text = behind_text(&c, 1.0).unwrap();
        assert!(text.contains("the title's threads 4.00 ms, behind: the heap sync 3.00 ms in 2 (75 %), the pass over buffer views 1.00 ms in 1 (25 %)"), "{text}");
        assert!(text.contains("threads of ours 0.00 ms, behind: none"), "{text}");
        // Counted from a thread here (a test thread: one of the "title's").
        let before = MADE_BEHIND.totals();
        made_behind(0, 500);
        made_behind(4, 700);
        let after = MADE_BEHIND.totals();
        let d = |i: usize| after[i].wrapping_sub(before[i]);
        let waiter = usize::from(role() != 0);
        assert_eq!(d((waiter * HOLDERS + ROLES) * 2 + 1), 500, "a holder not known");
        assert_eq!(d((waiter * HOLDERS + 3) * 2 + 1), 700, "the submitting thread");
    }

    /// VIcky (structural lever 1): a wait at a watched lock is counted for
    /// its lock and waiter, even with the probes off; others are not.
    #[test]
    fn waits_at_the_watched_locks_are_counted_always() {
        let mut c = [0u64; WATCHED_LOCKS * 2 * 2];
        assert!(watched_text(&c, 1.0).is_none());
        // The title's threads waited 2 ms at kept in 4 waits; ours 1 ms at
        // the pieces in 2.
        (c[2 * 2], c[2 * 2 + 1]) = (4, 2_000_000);
        (c[2], c[2 + 1]) = (2, 1_000_000);
        let text = watched_text(&c, 2.0).unwrap();
        assert!(text.contains("the pieces 0.00 ms in 0 / 0.50 ms in 1"), "{text}");
        assert!(text.contains("kept 1.00 ms in 2 / 0.00 ms in 0"), "{text}");
        let waiter = usize::from(role() != 0);
        let before = WATCHED.totals();
        watched_wait(Lock::Placed, 300);
        watched_wait(Lock::Buffers, 700);
        let after = WATCHED.totals();
        let placed = (2 * 2 + waiter) * 2 + 1;
        assert_eq!(after[placed].wrapping_sub(before[placed]), 300);
        let all = |c: &[u64]| c.iter().fold(0u64, |a, &b| a.wrapping_add(b));
        assert_eq!(all(&after).wrapping_sub(all(&before)), 301, "BUFFERS is not watched");
        // A lock held elsewhere: its wait is timed with the probes off.
        let m = std::sync::Arc::new(Mutex::new(0u32));
        let held = m.lock().unwrap();
        let (m2, before) = (m.clone(), WATCHED.totals());
        let t = std::thread::spawn(move || *mutex(Lock::Kept, &m2) += 1);
        std::thread::sleep(std::time::Duration::from_millis(30));
        drop(held);
        t.join().unwrap();
        let after = WATCHED.totals();
        let waited: u64 = (0..2).map(|w| after[(2 + w) * 2 + 1].wrapping_sub(before[(2 + w) * 2 + 1])).sum();
        assert!(waited >= 10_000_000, "the wait at kept was timed: {waited} ns");
        assert_eq!(*m.lock().unwrap(), 1);
    }

    /// The readers of the tables of copies are told apart by thread name.
    #[test]
    fn readers_by_thread_name() {
        assert_eq!(role_of(Some("victory-heap-sync")), 1);
        assert_eq!(role_of(Some("victory-mirror-3")), 1);
        assert_eq!(role_of(Some("victory-heap-pass-2")), 2);
        assert_eq!(role_of(Some("victory-submit")), 3);
        assert_eq!(role_of(Some("victory-relay")), 4);
        assert_eq!(role_of(Some("worker")), 0);
        assert_eq!(role_of(None), 0);
    }

    /// What a counted lock site costs with the probes off (tests run
    /// without `VICTORY_LOT4_PROBE`), against the plain lock, one thread:
    /// `cargo test -p victory-gpu --profile diag --lib lot4::locks::tests::bench -- --ignored --nocapture`.
    #[test]
    #[ignore = "a benchmark: run alone, with --nocapture"]
    fn bench_off_against_plain() {
        assert!(!super::super::on(), "run without VICTORY_LOT4_PROBE");
        const N: u32 = 20_000_000;
        let m = Mutex::new(0u64);
        let time = |f: &dyn Fn()| {
            let started = std::time::Instant::now();
            for _ in 0..N {
                f();
            }
            started.elapsed().as_nanos() as f64 / f64::from(N)
        };
        for _ in 0..2 {
            let plain = time(&|| *m.lock().unwrap_or_else(|e| e.into_inner()) += 1);
            let counted = time(&|| *mutex(Lock::Next, &m) += 1);
            println!("lot4 locks bench (probes off): plain lock {plain:.2} ns, through the counting helper {counted:.2} ns");
        }
        assert_eq!(*m.lock().unwrap(), 4 * u64::from(N));
    }
}
