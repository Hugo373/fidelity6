//! `VICTORY_WIDE_STRAGGLER=1`: attribute the wait in a single frontwide join.
//! Each front owns its trace. Snapshot and copy-back jobs on the same worker
//! pool cannot win it, and the longest-running job need not finish last.

use std::sync::{LazyLock, Mutex};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

pub(crate) fn on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        std::env::var_os("VICTORY_WIDE_STRAGGLER").is_some_and(|v| v == "1")
    });
    *ON
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1_000.0
}

/// Which branch of `Shadow::update_inner` a range's refresh took.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum Route {
    #[default]
    None,
    /// `self.place.is_some()`: the card reads title memory itself.
    InPlace,
    /// The range lies outside the copy's buffer.
    Outside,
    /// Copied in the gaps around ranges shaders are writing.
    Gaps,
    /// Straight through to `update_free`.
    Free,
}

impl Route {
    fn name(self) -> &'static str {
        match self {
            Route::None => "-",
            Route::InPlace => "in_place",
            Route::Outside => "outside",
            Route::Gaps => "gaps",
            Route::Free => "free",
        }
    }
}

/// Which branch of `Shadow::update_free` the range took.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum Free {
    #[default]
    None,
    /// `VICTORY_LIGHT_REFRESH`: the journal says nothing new.
    Light,
    /// The stamp alone answers for the range.
    Stamp,
    /// The write watch was asked and answered.
    Watch,
    /// Neither watched nor a view: the whole range copied.
    Whole,
}

impl Free {
    /// Which of two routes costs more to take. A range that goes around busy ranges calls
    /// `update_free` several times; the straggler's part records the dearest of them.
    pub(crate) fn dearer(self, other: Free) -> Free {
        let cost = |f: Free| match f {
            Free::None => 0,
            Free::Light => 1,
            Free::Stamp => 2,
            Free::Watch => 3,
            Free::Whole => 4,
        };
        if cost(other) > cost(self) { other } else { self }
    }

    fn name(self) -> &'static str {
        match self {
            Free::None => "-",
            Free::Light => "light",
            Free::Stamp => "stamp",
            Free::Watch => "watch",
            Free::Whole => "whole",
        }
    }
}

/// One range of a job, as the job saw it.
#[derive(Clone, Copy, Default)]
pub(crate) struct Part {
    pub(crate) id: u64,
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) route: Route,
    pub(crate) free: Free,
    pub(crate) copied: usize,
    pub(crate) ns: u64,
    pub(crate) first_bytes: Option<usize>,
}

/// The job that finished last determines the tail, even when a different
/// job ran for longer. Keep the timestamp, not the order of lock acquisition.
struct Call {
    last: Option<Job>,
    longest: Duration,
    jobs: u64,
    /// When the call's jobs were queued (the caller's `Trace::new`).
    queued: Instant,
    /// Port of `pr/1481` (`VICTORY_LINE_WAITS`, Ym1r1710): the latest any job
    /// of the call began. Not the same job as `last`, which is the one that
    /// finished last -- the tail is set by the finish, the split by the start.
    latest_start: Option<Instant>,
    /// The earliest a job on another thread began, after the jobs were queued.
    first_helper: Option<Duration>,
    /// The jobs the calling thread ran itself.
    line_jobs: u64,
}

impl Call {
    fn new(queued: Instant) -> Self {
        Self {
            last: None,
            longest: Duration::ZERO,
            jobs: 0,
            queued,
            latest_start: None,
            first_helper: None,
            line_jobs: 0,
        }
    }

    fn record(&mut self, job: Job) {
        self.jobs += 1;
        self.longest = self.longest.max(job.elapsed());
        // Everything the split needs is read before `job` is moved into `last`.
        let (started, finished, on_caller) = (job.started, job.finished, job.on_caller);
        if self.last.as_ref().is_none_or(|last| finished > last.finished) {
            self.last = Some(job);
        }
        self.latest_start = Some(self.latest_start.map_or(started, |at| at.max(started)));
        if on_caller {
            self.line_jobs += 1;
        } else {
            // `queued` is held by the call, not by a thread: the job runs on a
            // helper thread that never saw the caller set anything.
            let waited = started.saturating_duration_since(self.queued);
            self.first_helper = Some(self.first_helper.map_or(waited, |at| at.min(waited)));
        }
    }
}

impl Default for Call {
    /// Never used to hold a real call (`Trace::new` makes one with [`Call::new`]);
    /// `mem::take` needs it to leave the slot empty.
    fn default() -> Self {
        Self::new(Instant::now())
    }
}

pub(crate) struct Trace {
    began: Instant,
    caller: ThreadId,
    call: Mutex<Call>,
}

impl Trace {
    pub(crate) fn new() -> Self {
        let began = Instant::now();
        Self {
            began,
            caller: thread::current().id(),
            call: Mutex::new(Call::new(began)),
        }
    }

    pub(crate) fn run(&self, handed: usize, run: impl FnOnce(&mut Ranges)) {
        let (user, kernel) = crate::framelog::thread_times();
        let started = Instant::now();
        let mut ranges = Ranges::default();
        run(&mut ranges);
        let finished = Instant::now();
        let (user_end, kernel_end) = crate::framelog::thread_times();
        self.call.lock().unwrap_or_else(|e| e.into_inner()).record(Job {
            started,
            finished,
            user_us: user_end.saturating_sub(user),
            kernel_us: kernel_end.saturating_sub(kernel),
            on_caller: thread::current().id() == self.caller,
            handed,
            ranges,
        });
    }

    /// Called after the join, with the caller's timestamp at queue exhaustion.
    pub(super) fn complete(&self, standing: Instant) {
        let completed = Instant::now();
        let Call { last, longest, jobs, latest_start, first_helper, line_jobs, .. } =
            std::mem::take(&mut *self.call.lock().unwrap_or_else(|e| e.into_inner()));
        let Some(last) = last else { return };
        let tail = last.finished.saturating_duration_since(standing);
        let wake_gap = completed.saturating_duration_since(last.finished);
        let (cpu_us, blocked_us) = job_wait_split(last.elapsed(), last.user_us, last.kernel_us);
        // Port of `pr/1481`'s `unstarted`: of a wait from `standing` to now,
        // the part before the call's last job had BEGUN. The helpers had not
        // started it -- waking, or busy with others' jobs. The rest is helpers
        // still working. `standing` is the caller's stamp at queue exhaustion,
        // which is `pr/1481`'s `waiting`.
        let unstarted = match latest_start {
            Some(at) => at.saturating_duration_since(standing).min(tail),
            None => Duration::ZERO,
        };
        let mut sums = SUMS.lock().unwrap_or_else(|e| e.into_inner());
        sums.calls += 1;
        sums.jobs += jobs;
        sums.join += self.began.elapsed();
        sums.longest += longest;
        sums.tail += tail;
        sums.wake_gap += wake_gap;
        sums.last_cpu_us += cpu_us;
        sums.last_blocked_us += blocked_us;
        sums.unstarted += unstarted;
        sums.line_jobs += line_jobs;
        if let Some(at) = first_helper {
            sums.first_helper += at;
            sums.first_helper_calls += 1;
        }
        if !tail.is_zero() && sums.worst.as_ref().is_none_or(|w| w.tail < tail) {
            sums.worst = Some(Tail { tail, start_from_front: last.started - self.began, job: last });
        }
    }
}

fn job_wait_split(elapsed: Duration, user_us: u64, kernel_us: u64) -> (u64, u64) {
    let wall_us = elapsed.as_micros() as u64;
    let cpu_us = user_us.saturating_add(kernel_us).min(wall_us);
    (cpu_us, wall_us.saturating_sub(cpu_us))
}

#[derive(Default)]
pub(crate) struct Ranges {
    count: usize,
    copied: usize,
    slowest: Option<Part>,
}

impl Ranges {
    pub(crate) fn add(&mut self, part: Part) {
        self.count += 1;
        self.copied += part.copied;
        if self.slowest.is_none_or(|slowest| part.ns > slowest.ns) {
            self.slowest = Some(part);
        }
    }
}

struct Job {
    started: Instant,
    finished: Instant,
    user_us: u64,
    kernel_us: u64,
    on_caller: bool,
    handed: usize,
    ranges: Ranges,
}

impl Job {
    fn elapsed(&self) -> Duration {
        self.finished - self.started
    }
}

struct Tail {
    tail: Duration,
    start_from_front: Duration,
    job: Job,
}

#[derive(Default)]
struct Sums {
    calls: u64,
    jobs: u64,
    join: Duration,
    longest: Duration,
    tail: Duration,
    wake_gap: Duration,
    last_cpu_us: u64,
    last_blocked_us: u64,
    /// Port of `pr/1481`: of `tail`, the part before the call's last job had
    /// begun (helpers not started), and the first helper's start after the
    /// jobs were queued.
    unstarted: Duration,
    first_helper: Duration,
    first_helper_calls: u64,
    line_jobs: u64,
    worst: Option<Tail>,
}

static SUMS: LazyLock<Mutex<Sums>> = LazyLock::new(|| Mutex::new(Sums::default()));

pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let sums = std::mem::take(&mut *SUMS.lock().unwrap_or_else(|e| e.into_inner()));
    if sums.calls == 0 {
        return;
    }
    let frames = frames.max(1.0);
    tracing::info!(
        "3g frontwide: calls={} jobs={} join_ms/frame={:.2} tail_ms/frame={:.2} longest_job_ms/frame={:.2}",
        sums.calls, sums.jobs, ms(sums.join) / frames, ms(sums.tail) / frames, ms(sums.longest) / frames,
    );
    // Port of `pr/1481`'s wide split (`VICTORY_LINE_WAITS`, Ym1r1710), behind
    // the same switch as the rest of this module. Of the tail, how much was
    // spent before the call's last job had BEGUN -- the helpers had not
    // started it (waking, or on others' jobs) -- and how much with every job
    // begun, i.e. helpers still working. This is the quantity that separates
    // "the tail is a scheduling gap" from "the tail is the job's work".
    tracing::info!(
        "3h tail split (port of pr/1481), per frame: of {:.2} ms of tail (+ {:.2} ms post-finish condvar wake), \
         {:.2} ms before the call's last job had begun (helpers not started: waking, or on others' jobs), \
         {:.2} ms with all begun (helpers still working; last-job CPU {:.2} ms, OS wait/lock {:.2} ms); {:.1} jobs of \
         {:.1} run by the calling thread itself; the first helper began {:.0} us after the jobs were queued ({} calls)",
        ms(sums.tail) / frames,
        ms(sums.wake_gap) / frames,
        ms(sums.unstarted) / frames,
        ms(sums.tail.saturating_sub(sums.unstarted)) / frames,
        sums.last_cpu_us as f64 / 1e3 / frames,
        sums.last_blocked_us as f64 / 1e3 / frames,
        sums.line_jobs as f64 / frames,
        sums.jobs as f64 / frames,
        if sums.first_helper_calls > 0 {
            sums.first_helper.as_nanos() as f64 / sums.first_helper_calls as f64 / 1e3
        } else {
            0.0
        },
        sums.first_helper_calls,
    );
    if let Some(Tail { tail, start_from_front, job }) = sums.worst
        && let Some(part) = job.ranges.slowest
    {
        tracing::info!(
            tail_ms = format_args!("{:.2}", ms(tail)),
            start_after_dispatch_ms = format_args!("{:.2}", ms(start_from_front)),
            job_ms = format_args!("{:.2}", ms(job.elapsed())),
            user_us = job.user_us,
            kernel_us = job.kernel_us,
            on_caller = job.on_caller,
            job_input_bytes = job.handed,
            job_copied_bytes = job.ranges.copied,
            job_ranges = job.ranges.count,
            range_ms = format_args!("{:.2}", part.ns as f64 / 1e6),
            copy = part.id,
            from = format_args!("{:#x}", part.from),
            bytes = part.to - part.from,
            copied_bytes = part.copied,
            first_bytes = ?part.first_bytes,
            route = part.route.name(),
            refresh = part.free.name(),
            "3g frontwide: longest wait's last job and its slowest range"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_worker_can_gate_the_join_without_running_longest() {
        let start = Instant::now();
        let job = |started, finished, on_caller| Job {
            started: start + Duration::from_millis(started),
            finished: start + Duration::from_millis(finished),
            user_us: 0,
            kernel_us: 0,
            on_caller,
            handed: 0,
            ranges: Ranges::default(),
        };
        let mut first = Call::new(start);
        let mut other = Call::new(start);
        first.record(job(16, 19, false));
        other.record(job(0, 40, false));
        // Out-of-order publication must not replace the tail job.
        first.record(job(0, 15, true));
        let last = first.last.unwrap();
        assert!(!last.on_caller);
        assert_eq!(last.elapsed(), Duration::from_millis(3));
        assert_eq!(last.finished - (start + Duration::from_millis(15)), Duration::from_millis(4));
        assert_eq!(first.longest, Duration::from_millis(15));
    }

    #[test]
    fn slowest_range_is_selected_by_time_not_bytes() {
        let mut ranges = Ranges::default();
        ranges.add(Part { id: 1, to: 64 << 20, copied: 0, ns: 100, ..Default::default() });
        ranges.add(Part { id: 2, to: 4096, copied: 4096, ns: 7_000_000, first_bytes: Some(4096), ..Default::default() });
        let part = ranges.slowest.unwrap();
        assert_eq!((part.id, part.first_bytes, ranges.copied), (2, Some(4096), 4096));
    }

    /// Port of `pr/1481`: the tail's split is by the LAST JOB'S START, not by
    /// the last job's own duration. A job that finishes last but began long
    /// before the caller ran out of work contributes no "unstarted" time; a
    /// job that only BEGINS after the caller is standing contributes all of it.
    #[test]
    fn unstarted_is_the_part_before_the_last_job_began() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let job = |began: u64, done: u64, on_caller: bool| Job {
            started: at(began),
            finished: at(done),
            user_us: 0,
            kernel_us: 0,
            on_caller,
            handed: 0,
            ranges: Ranges::default(),
        };
        let split = |call: &Call, standing: u64| {
            let tail = call.last.as_ref().expect("a job").finished.saturating_duration_since(at(standing));
            let unstarted = call
                .latest_start
                .map(|began| began.saturating_duration_since(at(standing)).min(tail))
                .unwrap_or(Duration::ZERO);
            (tail, unstarted)
        };

        // A: the job that finishes last began at 10, the caller stands from 15.
        // Nothing is unstarted: the helpers were already working.
        let mut early = Call::new(start);
        early.record(job(0, 5, true));
        early.record(job(10, 40, false));
        let (tail, unstarted) = split(&early, 15);
        assert_eq!(tail, Duration::from_millis(25));
        assert_eq!(unstarted, Duration::ZERO, "the last job was already begun");

        // B: the job that finishes last only begins at 30, after the caller
        // has been standing since 15. The whole 15 ms gap is unstarted.
        let mut late = Call::new(start);
        late.record(job(0, 5, true));
        late.record(job(30, 32, false));
        let (tail, unstarted) = split(&late, 15);
        assert_eq!(tail, Duration::from_millis(17));
        assert_eq!(unstarted, Duration::from_millis(15), "the helpers had not started it");

        // C: the last job begins part-way through the wait: the split is that
        // part, and never more than the tail.
        let mut mid = Call::new(start);
        mid.record(job(20, 30, false));
        let (tail, unstarted) = split(&mid, 15);
        assert_eq!(tail, Duration::from_millis(15));
        assert_eq!(unstarted, Duration::from_millis(5));
        assert!(unstarted <= tail);

        // The job that ends the tail and the job that began last are not the
        // same job: `last` is by finish, `latest_start` is by start.
        let mut both = Call::new(start);
        both.record(job(2, 60, false));
        both.record(job(40, 41, false));
        assert_eq!(both.last.as_ref().unwrap().finished, at(60));
        assert_eq!(both.latest_start, Some(at(40)));
    }

    #[test]
    fn tail_wake_and_lock_wait_split_accounts_for_non_cpu_elapsed() {
        assert_eq!(job_wait_split(Duration::from_micros(5_000), 1_200, 300), (1_500, 3_500));
        assert_eq!(job_wait_split(Duration::from_micros(1_000), 900, 400), (1_000, 0));
    }
}
