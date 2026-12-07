//! VIcky, structural lever 3 of the 2026-11-29 round 3 plan, its second half
//! (`VICTORY_WIDE_FIRST=1|alt`; off by default): the submitting thread's
//! jobs for the wide threads go ahead of everyone else's, and while it
//! waits for them it runs only its own.
//!
//! Why ("Why the predictions
//! missed", 3): `crate::shadow::wide` keeps one queue for every caller, first
//! come first served. With `VICTORY_UNDER_WIDE` the submitting thread's
//! jobs (the under-merge, the fronts' updates) queue behind the relay's
//! compares (82 ms a frame summed) and the snapshots (82): it stood 14.4 ms
//! a frame for jobs the wide threads had not reached, 20.4 ms in all in
//! `wide`, and while it waited it ran the relay's compares itself (2.1 ms a
//! frame). Under heavy workloads the submitting thread is the frame's wall; the
//! relay is on no critical path (the submitting thread waits 0.0-1.8 ms for
//! the card).
//!
//! With the switch on, `wide` called from the submitting thread puts its
//! jobs in a queue of their own, `first`; the kept threads take `first`
//! before the shared queue, and that before the work nobody waits for
//! (`later`); the submitting thread takes only from `first` while it waits.
//! Each job still runs once, and `wide` still returns once all of its own
//! are done. The relay's compares land later, so the copy-back may take
//! longer; nothing on the frame's path waits for it.
//!
//! `alt`: twenty seconds as before, twenty with, in turn; safe call by call
//! (the kept threads look at `first` whenever the switch is set, so a job
//! put there is never left). With `VICTORY_MADE_PIECES=alt` too, its phases.
//!
//! The meter (always on): the submitting thread's time in `wide`, running its
//! own jobs, running others', and standing for the rest.

use std::cell::Cell;
use std::time::Instant;

/// `VICTORY_WIDE_FIRST=1|alt` (structural lever 3).
pub(crate) static WIDE_FIRST: crate::alt::Alt = crate::alt::Alt::following(
    "VICTORY_WIDE_FIRST",
    "the submitting thread's jobs for the wide threads go ahead of the others', and it runs only its own (structural lever 3)",
    &crate::descriptor::host::made_pieces::MADE_PIECES,
);

#[cfg(test)]
thread_local! {
    /// Tests: (this thread counts as the submitting thread, the switch on),
    /// whatever its name and the switch.
    pub(crate) static TEST_FIRST: Cell<Option<(bool, bool)>> = const { Cell::new(None) };
}

#[cfg(test)]
/// Tests: the kept threads look at `first` (one test thread set the switch).
pub(crate) static TEST_SET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the switch is set at all (`1` or `alt`): the kept threads look
/// at `first`.
pub(super) fn set() -> bool {
    #[cfg(test)]
    if TEST_SET.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    WIDE_FIRST.set()
}

/// Whether this thread is the submitting thread (`victory-submit`).
pub(super) fn submitting() -> bool {
    #[cfg(test)]
    if let Some((submitting, _)) = TEST_FIRST.get() {
        return submitting;
    }
    crate::lot4::locks::role() == 3
}

/// Whether the submitting thread's `wide` call now puts its jobs first.
pub(super) fn first_now() -> bool {
    #[cfg(test)]
    if let Some((_, on)) = TEST_FIRST.get() {
        return on;
    }
    WIDE_FIRST.on()
}

thread_local! {
    /// Set by a job of the submitting thread's when it runs ([`own`]).
    static OWN: Cell<bool> = const { Cell::new(false) };
}

/// A job of the submitting thread's runs on this thread.
#[inline]
pub(super) fn own() {
    OWN.set(true);
}

/// Since the line before: the submitting thread's `wide` calls; nanoseconds
/// running its own jobs, and how many; running others', and how many;
/// standing for the rest.
static COUNTS: crate::perthread::Counters<12> = crate::perthread::Counters::new();
const CALLS: usize = 0;
const OWN_NS: usize = 1;
const OWN_JOBS: usize = 2;
const OTHERS_NS: usize = 3;
const OTHERS_JOBS: usize = 4;
const STOOD_NS: usize = 5;
/// 3g: jobs handed to each `wide` call, and the longest single job in them --
/// a straggler is what turns a join into a wait.
const JOBS_IN: usize = 6;
const MAX_JOB_NS: usize = 7;
/// 3g: the longest single job of the call that just ended, summed over the line so the
/// per-frame figure is a mean of per-call maxima.
const MAX_JOB_CALL_NS: usize = 11;
/// 3g: the queue lock the submitting thread takes to hand its jobs over, and
/// the tail after its own jobs are done (the last job finishing elsewhere).
const ENQUEUE_NS: usize = 8;
const TAIL_NS: usize = 9;

/// The submitting thread's time in one `wide` call (nothing on other
/// threads).
pub(super) struct Timing(bool);

impl Timing {
    /// For a `wide` call; `on_submitting`: by the submitting thread.
    pub(super) fn begin(on_submitting: bool, jobs_in: usize) -> Self {
        if on_submitting {
            COUNTS.add(CALLS, 1);
            COUNTS.add(JOBS_IN, jobs_in as u64);
        }
        Timing(on_submitting)
    }

    /// One job's time, kept as the longest of this call (3g: straggler skew).
    pub(super) fn job_took(&self, ns: u64) {
        if self.0 {
            COUNTS.raise(MAX_JOB_NS, ns);
        }
    }

    /// The call is over: the per-call maximum is read into the line's own slot and this
    /// thread's is cleared, so the next call starts fresh. (`take()` reports differences of
    /// running totals, and a monotonic maximum would never come down.)
    pub(super) fn end_call(&self) {
        if self.0 {
            let longest = COUNTS.get(MAX_JOB_NS);
            COUNTS.add(MAX_JOB_CALL_NS, longest);
            COUNTS.set(MAX_JOB_NS, 0);
        }
    }

    /// The time the caller held the workers' queue lock handing its jobs over.
    pub(super) fn enqueued(&self, ns: u64) {
        if self.0 {
            COUNTS.add(ENQUEUE_NS, ns);
        }
    }

    /// The tail after the caller's own jobs are done: the last job finishing on
    /// another thread. Zero when the caller ran everything itself.
    pub(super) fn tail(&self, ns: u64) {
        if self.0 {
            COUNTS.add(TAIL_NS, ns);
        }
    }

    /// Runs `job`, a job the caller took while it waits, timed as its own
    /// or another's.
    pub(super) fn run(&self, job: impl FnOnce()) {
        if !self.0 {
            job();
            return;
        }
        OWN.set(false);
        let began = Instant::now();
        job();
        let ns = began.elapsed().as_nanos() as u64;
        let mine = OWN.replace(false);
        COUNTS.add(if mine { OWN_NS } else { OTHERS_NS }, ns);
        COUNTS.add(if mine { OWN_JOBS } else { OTHERS_JOBS }, 1);
    }

    /// `stand`: the caller's wait for its jobs that other threads run.
    pub(super) fn stand<R>(&self, stand: impl FnOnce() -> R) -> R {
        if !self.0 {
            return stand();
        }
        let began = Instant::now();
        let out = stand();
        COUNTS.add(STOOD_NS, began.elapsed().as_nanos() as u64);
        out
    }
}

/// Once a frame-rate line (always, when the submitting thread called
/// `wide`): per frame over `frames`.
pub(crate) fn line(frames: f64) {
    let c = COUNTS.take();
    if c[CALLS] == 0 {
        return;
    }
    tracing::info!("{}", text(&c, frames, WIDE_FIRST.said()));
}

/// [`line`]'s text.
fn text(c: &[u64; 12], frames: f64, said: &str) -> String {
    let frames = frames.max(1.0);
    let per = |i: usize| c[i] as f64 / frames;
    format!(
        "the submitting thread in the wide threads' work (VICTORY_WIDE_FIRST {said}; structural lever 3), per frame: {:.0} \
         calls; {:.2} ms running its own jobs ({:.0}), {:.2} ms running others' ({:.0}: the relay's compares, snapshots), \
         {:.2} ms standing for the rest\n    \
         3g per frame: {:.0} jobs handed to a wide call, the longest single job {:.2} ms, \
         the queue lock to hand them over {:.2} ms, the tail after this thread ran out of jobs {:.2} ms",
        per(CALLS),
        per(OWN_NS) / 1e6,
        per(OWN_JOBS),
        per(OTHERS_NS) / 1e6,
        per(OTHERS_JOBS),
        per(STOOD_NS) / 1e6,
        per(JOBS_IN),
        per(MAX_JOB_CALL_NS) / 1e6,
        per(ENQUEUE_NS) / 1e6,
        per(TAIL_NS) / 1e6,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line's parts, and a job's time counted as its own only when it
    /// says so.
    #[test]
    fn the_submitting_thread_s_time_is_told_apart() {
        let text = text(&[10, 4_000_000, 20, 2_000_000, 6, 8_000_000, 300, 900_000, 50_000, 1_500_000, 0, 900_000], 2.0, "alt, ON");
        assert!(text.contains("5 calls; 2.00 ms running its own jobs (10), 1.00 ms running others' (3"), "{text}");
        assert!(text.contains("4.00 ms standing"), "{text}");
        let before = COUNTS.totals();
        let timing = Timing::begin(true, 3);
        timing.run(own);
        timing.run(|| {});
        timing.stand(|| ());
        let after = COUNTS.totals();
        let d = |i: usize| after[i].wrapping_sub(before[i]);
        assert_eq!((d(CALLS), d(OWN_JOBS), d(OTHERS_JOBS)), (1, 1, 1));
        let other = Timing::begin(false, 3);
        other.run(own);
        assert_eq!(COUNTS.totals()[OWN_JOBS], after[OWN_JOBS], "another thread's calls are not counted");
        OWN.set(false);
    }

    /// A kept thread takes the submitting thread's jobs first, then the
    /// shared queue's, then the work nobody waits for.
    #[test]
    fn kept_threads_take_the_first_queue_first() {
        use std::collections::VecDeque;
        use std::sync::Mutex;
        let workers = super::super::Workers {
            jobs: Mutex::new(VecDeque::new()),
            more: std::sync::Condvar::new(),
            later: Mutex::new(VecDeque::new()),
            first: Mutex::new(VecDeque::new()),
        };
        let ran = std::sync::Arc::new(Mutex::new(Vec::new()));
        let job = |name: &'static str| {
            let ran = ran.clone();
            Box::new(move || ran.lock().unwrap().push(name)) as super::super::Job
        };
        workers.later.lock().unwrap().push_back(job("later"));
        workers.jobs.lock().unwrap().push_back(job("shared"));
        workers.first.lock().unwrap().push_back(job("first"));
        let mut jobs = workers.jobs.lock().unwrap();
        while let Some(job) = super::super::take_next(&workers, &mut jobs, true) {
            job();
        }
        assert_eq!(*ran.lock().unwrap(), ["first", "shared", "later"]);
        // Without the switch the first queue is not looked at.
        drop(jobs);
        workers.first.lock().unwrap().push_back(job("left"));
        let mut jobs = workers.jobs.lock().unwrap();
        assert!(super::super::take_next(&workers, &mut jobs, false).is_none());
    }

    /// With the switch on, the submitting thread's `wide` runs none of the
    /// jobs another caller queued meanwhile (the relay's compares), every
    /// job runs once, and nobody waits for ever.
    #[test]
    fn the_submitting_thread_runs_only_its_own_jobs() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        use std::sync::{Arc, Mutex};
        TEST_SET.store(true, Relaxed);
        let me = std::thread::current().id();
        let others_on_me = Arc::new(AtomicUsize::new(0));
        let mine_ran = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        // The relay: slow jobs, round after round, from a thread of its own.
        let relay = {
            let (others_on_me, stop) = (others_on_me.clone(), stop.clone());
            let me = Arc::new(Mutex::new(me));
            std::thread::spawn(move || {
                let mut rounds = 0;
                while !stop.load(Relaxed) {
                    let jobs: Vec<Box<dyn FnOnce() + Send>> = (0..8)
                        .map(|_| {
                            let (others_on_me, me) = (others_on_me.clone(), me.clone());
                            Box::new(move || {
                                if std::thread::current().id() == *me.lock().unwrap() {
                                    others_on_me.fetch_add(1, Relaxed);
                                }
                                std::thread::sleep(std::time::Duration::from_micros(300));
                            }) as Box<dyn FnOnce() + Send>
                        })
                        .collect();
                    super::super::wide_run(jobs);
                    rounds += 1;
                }
                rounds
            })
        };
        TEST_FIRST.set(Some((true, true)));
        for _ in 0..40 {
            let jobs: Vec<Box<dyn FnOnce() + Send>> = (0..6)
                .map(|_| {
                    let mine_ran = mine_ran.clone();
                    Box::new(move || {
                        mine_ran.fetch_add(1, Relaxed);
                        std::thread::sleep(std::time::Duration::from_micros(100));
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            super::super::wide_run(jobs);
        }
        TEST_FIRST.set(None);
        stop.store(true, Relaxed);
        assert!(relay.join().unwrap() > 0, "the relay's rounds ended");
        assert_eq!(mine_ran.load(Relaxed), 40 * 6, "every job of ours ran once");
        assert_eq!(others_on_me.load(Relaxed), 0, "the submitting thread ran another caller's job");
    }
}
