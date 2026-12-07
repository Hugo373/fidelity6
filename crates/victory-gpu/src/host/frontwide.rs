//! VIcky, structural stage 4 (`VICTORY_FRONT_WIDE=1|alt|check`; off by
//! default): the host-copy updates that a part's front brings ahead of its
//! steps ([`super::front`], `VICTORY_REFRESH_FRONT=1`) run on the wide
//! threads (`crate::shadow::wide_run`), the submitting thread taking one
//! share itself.
//!
//! Why (stage 4): with
//! `REFRESH_FRONT` the updates are made in `Batch::front_next`, one after
//! the other on the submitting thread: 5,700-6,700 a frame, 23-30 ms in all,
//! 10 of that in kernel reads and 9.5 in plain copies. `VICTORY_WIDE_REFRESH`
//! already spreads a flush's updates over the same threads, a copy to a job;
//! a flush finds next to nothing once the fronts run.
//!
//! What the switch does in `front_next`, after the copies kept up to date
//! are set aside as before:
//! - Fronts complete clean journal hits in turn without asking twice.
//!   Updates that might need to copy go to the workers.
//! - With at least [`FLOOR_COPIES`] other updates and [`FLOOR_BYTES`] due
//!   among them, those are cut into at most [`MOST_JOBS`] jobs of about
//!   equal cost ([`shares_by`]), then run on the wide threads and this one;
//!   under the floor they are made in turn.
//! - Every update is done before `front_next` returns, so each still comes
//!   before the step that begins its part, and after the step before it.
//!   Each one writes its own copy (the part names a copy once) and reads
//!   title memory; the write-watch journal and the guards are behind their
//!   own locks, as they are for `VICTORY_WIDE_REFRESH`. What they bring is
//!   noted on the submitting thread before the jobs, as a wide flush notes
//!   it (nothing reads the notes until they are done).
//! - The time counted ("copies", "preparing") is the time it took, not the
//!   threads' sum.
//!
//! No texture is uploaded and no host-owned texture is touched here: only
//! host copies of buffers are written, each by one job. So neither the copy
//! destinations of `crate::copykeep` nor the textures `crate::pickown`
//! makes are in reach.
//!
//! `check`: the fronts are made in turn as usual; one front in
//! [`CHECK_EVERY`] that would be spread is spread, then each of its updates
//! is made again in turn with the copy's bytes compared before and after
//! (`Shadow::update_compared`). "Bytes that differ" must stay at 0 (the
//! title's other threads writing meanwhile can make a few). The copies end
//! as an update in turn leaves them.

use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed}};

use super::{Batch, Refreshed, preparing};
use crate::shadow::Shadow;

/// `VICTORY_FRONT_WIDE`; stages 5-7 follow its `alt` phases.
pub(crate) static FRONT_WIDE: crate::alt::Alt = crate::alt::Alt::new(
    "VICTORY_FRONT_WIDE",
    "a part's host-copy updates ahead of its steps run on the wide threads (structural stage 4)",
);

/// The fewest updates, other than the light ones, spread over the threads.
const FLOOR_COPIES: usize = 4;
/// The fewest bytes due among them.
const FLOOR_BYTES: usize = 256 << 10;
/// The most jobs a front is cut into.
const MOST_JOBS: usize = 32;
/// Slice size (64 KiB page-aligned) for unwatched PC whole-copy ranges so a
/// single multi-MB `MEM_PRIVATE` buffer cannot stall one worker for 15-26 ms.
const UNWATCHED_SLICE: usize = 256 << 10;
/// Slice size (64 KiB page-aligned) for watched/carded multi-MB buffers
/// (`0x2eae0000+174 MB`, `0xd6b610000+90 MB`) so one single `Shadow` refresh
/// does not hold `victory-submit` at a 14-16 ms straggler tail.
const WATCHED_SLICE: usize = 4 << 20;
/// `check`: one front in this many is spread and checked.
const CHECK_EVERY: u64 = 16;
/// `check`: the most bytes of an update compared.
const CHECK_MOST: usize = 1 << 20;

/// Since the line before: fronts spread, updates on the threads, their
/// bytes due, wall microseconds; light updates made in turn; fronts under
/// the floor; `check`: fronts checked, updates made again, bytes compared,
/// bytes that differed.
static COUNT: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const SPREAD: usize = 0;
const WIDE: usize = 1;
const WIDE_BYTES: usize = 2;
const WIDE_US: usize = 3;
const LIGHT: usize = 4;
const UNDER: usize = 5;
const CHECKED: usize = 6;
const AGAIN: usize = 7;
const COMPARED: usize = 8;
const DIFFERED: usize = 9;

/// `[ADOPTED_BATCHES, PRESTAGED_BYTES, WORKER_SLICES, SUBMIT_SLICES, DISCARDED_BATCHES, JOIN_US]`.
static PRESTAGE_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

const PS_QUEUED: u8 = 0;
const PS_RUNNING: u8 = 1;
const PS_DONE: u8 = 2;

struct PrestageGroup {
    left: Mutex<(usize, bool)>,
    ended: Condvar,
}

struct PrestageTask {
    state: AtomicU8,
    shadow: Arc<Shadow>,
    from: usize,
    to: usize,
    group: Arc<PrestageGroup>,
}

impl PrestageTask {
    fn run(&self, on_worker: bool) -> bool {
        if self
            .state
            .compare_exchange(PS_QUEUED, PS_RUNNING, AcqRel, Acquire)
            .is_err()
        {
            return false;
        }
        let bytes = Batch::update_traced(
            &self.shadow,
            self.from,
            self.to,
            #[cfg(feature = "diagnostics")]
            None,
            #[cfg(feature = "diagnostics")]
            None,
            Refreshed::Front,
        )
        .1;
        preparing(1, bytes);
        PRESTAGE_STATS[if on_worker { 2 } else { 3 }].fetch_add(1, Relaxed);
        self.finish_slot();
        true
    }

    fn cancel(&self) -> bool {
        if self
            .state
            .compare_exchange(PS_QUEUED, PS_DONE, AcqRel, Acquire)
            .is_err()
        {
            return false;
        }
        self.finish_slot();
        true
    }

    fn finish_slot(&self) {
        self.state.store(PS_DONE, std::sync::atomic::Ordering::Release);
        let mut left = self.group.left.lock().unwrap_or_else(|e| e.into_inner());
        left.0 = left.0.saturating_sub(1);
        if left.0 == 0 && left.1 {
            self.group.ended.notify_all();
        }
    }
}

struct PrestageBatch {
    list_ptrs: Vec<usize>,
    spans: Vec<(Arc<Shadow>, usize, usize)>,
    tasks: Vec<Arc<PrestageTask>>,
    group: Arc<PrestageGroup>,
}

static PRESTAGE: Mutex<Option<PrestageBatch>> = Mutex::new(None);

/// `VICTORY_FRONT_PRESTAGE=1` enables pre-built per-list step compaction and
/// `N+1` Part 0 unwatched `frontwide` pre-staging outside `host.submitted`
/// (opt-in pending live multi-scene confirmation).
pub(crate) fn prestage_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_FRONT_PRESTAGE").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "per-list step compaction and N+1 Part 0 unwatched frontwide pre-staging enabled (VICTORY_FRONT_PRESTAGE=1)"
            );
        }
        on
    });
    *ON
}

pub(crate) fn kick_prestage_spans(
    list_ptrs: Vec<usize>,
    spans: Vec<(Arc<Shadow>, usize, usize)>,
) {
    discard_prestage();
    let total_bytes: usize = spans.iter().map(|(_, f, t)| t.saturating_sub(*f)).sum();
    if list_ptrs.is_empty() || spans.is_empty() || total_bytes < (64 << 10) {
        return;
    }
    let mut slices: Vec<(Arc<Shadow>, usize, usize)> = Vec::with_capacity(spans.len());
    for (shadow, from, to) in &spans {
        if to.saturating_sub(*from) > UNWATCHED_SLICE {
            let mut at = *from;
            while at < *to {
                let next = ((at / crate::watch::PAGE) * crate::watch::PAGE + UNWATCHED_SLICE)
                    .max(at + crate::watch::PAGE)
                    .min(*to);
                slices.push((shadow.clone(), at, next));
                at = next;
            }
        } else if *from < *to {
            slices.push((shadow.clone(), *from, *to));
        }
    }
    if slices.is_empty() {
        return;
    }
    let group = Arc::new(PrestageGroup {
        left: Mutex::new((slices.len(), false)),
        ended: Condvar::new(),
    });
    let tasks: Vec<Arc<PrestageTask>> = slices
        .into_iter()
        .map(|(shadow, from, to)| {
            Arc::new(PrestageTask {
                state: AtomicU8::new(PS_QUEUED),
                shadow,
                from,
                to,
                group: group.clone(),
            })
        })
        .collect();
    let jobs: Vec<Box<dyn FnOnce() + Send>> = tasks
        .iter()
        .map(|t| {
            let task = t.clone();
            Box::new(move || {
                let _ = task.run(true);
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    *PRESTAGE.lock().unwrap_or_else(|e| e.into_inner()) = Some(PrestageBatch {
        list_ptrs,
        spans,
        tasks,
        group,
    });
    crate::shadow::wide_later(jobs);
}

#[cfg(windows)]
pub(super) fn kick_prestage_next(cur_runs: &[&super::HostList]) {
    if !prestage_on() || !mode().0 {
        return;
    }
    let Some((list_ptrs, mut spans)) = crate::queue::peek_next_unwatched() else {
        return;
    };
    let mut written = super::line().written.clone();
    for list in cur_runs {
        let mut d = list.deferred();
        d.ensure_prep();
        for (_, addr, len) in &d.prep.gpu_writes {
            if *len > 0 {
                written.push((*addr, addr.saturating_add(*len)));
            }
        }
    }
    super::merge_ranges(&mut written);
    spans.retain(|(shadow, from, to)| {
        *from < *to && !super::touches(&written, *from, *to) && !shadow.writes_pending()
    });
    kick_prestage_spans(list_ptrs, spans);
}

fn cancel_and_wait(batch: PrestageBatch) {
    for task in batch.tasks.iter().rev() {
        let _ = task.cancel();
    }
    let mut left = batch.group.left.lock().unwrap_or_else(|e| e.into_inner());
    while left.0 > 0 {
        left.1 = true;
        left = batch.group.ended.wait(left).unwrap_or_else(|e| e.into_inner());
    }
    left.1 = false;
}

pub(super) fn discard_prestage() {
    let Some(batch) = PRESTAGE.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    PRESTAGE_STATS[4].fetch_add(1, Relaxed);
    cancel_and_wait(batch);
}

pub(super) fn adopt_prestage(
    runs: &[&super::HostList],
    current: &mut crate::host::FxHashMap<usize, (Arc<Shadow>, usize, usize)>,
) {
    let Some(batch) = PRESTAGE.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let matches = !runs.is_empty()
        && runs.len() <= batch.list_ptrs.len()
        && runs
            .iter()
            .zip(&batch.list_ptrs)
            .all(|(l, &p)| std::ptr::from_ref(*l) as usize == p);
    if !matches {
        PRESTAGE_STATS[4].fetch_add(1, Relaxed);
        cancel_and_wait(batch);
        return;
    }
    let began = std::time::Instant::now();
    for task in batch.tasks.iter().rev() {
        let _ = task.run(false);
    }
    {
        let mut left = batch.group.left.lock().unwrap_or_else(|e| e.into_inner());
        while left.0 > 0 {
            left.1 = true;
            left = batch.group.ended.wait(left).unwrap_or_else(|e| e.into_inner());
        }
        left.1 = false;
    }
    let join_us = began.elapsed().as_micros() as u64;
    preparing(0, join_us);
    let mut total_bytes = 0u64;
    for (shadow, from, to) in batch.spans {
        total_bytes += (to - from) as u64;
        Batch::brought_always(current, &shadow, from, to);
    }
    PRESTAGE_STATS[0].fetch_add(1, Relaxed);
    PRESTAGE_STATS[1].fetch_add(total_bytes, Relaxed);
    PRESTAGE_STATS[5].fetch_add(join_us, Relaxed);
}

#[cfg(test)]
thread_local! {
    /// Tests: (on, check) for this thread, whatever the switch; with check,
    /// every front is checked.
    static TEST_MODE: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

/// (on now, set to `check`).
fn mode() -> (bool, bool) {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.get() {
        return mode;
    }
    (FRONT_WIDE.on(), FRONT_WIDE.check())
}

/// `check`: whether this front is one of those checked.
fn sampled() -> bool {
    #[cfg(test)]
    if TEST_MODE.get().is_some() {
        return true;
    }
    static FRONTS: AtomicU64 = AtomicU64::new(0);
    FRONTS.fetch_add(1, Relaxed).is_multiple_of(CHECK_EVERY)
}

/// `VICTORY_FRONT_COST=0` balances a front's shares by bytes again.
fn cost_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_FRONT_COST").is_none_or(|v| v != "0");
        tracing::info!(
            on,
            "a front's shares are balanced by what an update costs, not by its bytes (VICTORY_FRONT_COST=0 balances by bytes)"
        );
        on
    });
    *ON
}

/// Estimated nanoseconds of one update for [`shares_by`].
/// The fixed term accounts for asking the watch (~45.8 µs measured), locking,
/// and walking. Unwatched updates copy every byte; watched ones usually do not.
fn update_cost(bytes: usize, unwatched: bool) -> usize {
    const ASK_NS: usize = 46_000;
    if unwatched {
        ASK_NS + bytes.saturating_mul(8)
    } else {
        ASK_NS + (bytes / 8).min(12_000_000)
    }
}

/// Greedy largest-first assignment to the least-loaded job.
fn shares_by(costs: &[usize], jobs: usize) -> Vec<Vec<usize>> {
    let jobs = jobs.clamp(1, costs.len().max(1));
    let mut order: Vec<usize> = (0..costs.len()).collect();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(costs[i]));
    let mut groups: Vec<(usize, Vec<usize>)> = vec![(0, Vec::new()); jobs];
    for i in order {
        let lightest = groups.iter_mut().min_by_key(|g| g.0).expect("at least one group");
        lightest.0 += costs[i];
        lightest.1.push(i);
    }
    groups.into_iter().map(|g| g.1).filter(|g| !g.is_empty()).collect()
}

/// A front's updates due (copy, from, to): what the switch leaves to be
/// made in turn, after making the rest. Without the switch (and in the
/// fronts `check` passes over) all of them.
pub(super) fn spread(
    due: Vec<(Arc<Shadow>, usize, usize)>,
    current: &mut crate::host::FxHashMap<usize, (Arc<Shadow>, usize, usize)>,
) -> Vec<(Arc<Shadow>, usize, usize)> {
    if due.len() < FLOOR_COPIES {
        return due;
    }
    let (on, check) = mode();
    if !(on || check) || (check && !sampled()) {
        return due;
    }
    // Keep the remaining work in the caller's allocation.
    let mut heavy = due;
    heavy.retain(|(shadow, from, to)| {
        if shadow.try_light_front_update(*from, to - from) {
            Batch::brought(current, shadow, *from, *to);
            COUNT[LIGHT].fetch_add(1, Relaxed);
            false
        } else {
            true
        }
    });
    let bytes: usize = heavy.iter().map(|r| r.2 - r.1).sum();
    if heavy.len() < FLOOR_COPIES || bytes < FLOOR_BYTES {
        COUNT[UNDER].fetch_add(1, Relaxed);
        return heavy;
    }
    let orig_updates = heavy.len() as u64;
    let started = std::time::Instant::now();
    let copied = Arc::new(AtomicU64::new(0));
    // Noted now: nothing reads the notes before the jobs are done.
    for (shadow, from, to) in &heavy {
        Batch::brought(current, shadow, *from, *to);
    }
    let kept: Vec<(Arc<Shadow>, usize, usize)> = if check { heavy.clone() } else { Vec::new() };
    if !check {
        let mut sliced: Vec<(Arc<Shadow>, usize, usize)> = Vec::with_capacity(heavy.len());
        for (shadow, from, to) in heavy {
            let slice_bytes = if shadow.unwatched() && !shadow.carded() {
                UNWATCHED_SLICE
            } else {
                WATCHED_SLICE
            };
            if to - from > slice_bytes {
                let mut at = from;
                while at < to {
                    let next = ((at / crate::watch::PAGE) * crate::watch::PAGE + slice_bytes)
                        .max(at + crate::watch::PAGE)
                        .min(to);
                    sliced.push((shadow.clone(), at, next));
                    at = next;
                }
            } else {
                sliced.push((shadow, from, to));
            }
        }
        heavy = sliced;
    }
    let by_cost = cost_on();
    let costs: Vec<usize> = heavy
        .iter()
        .map(|(s, from, to)| {
            let bytes = to - from;
            if by_cost { update_cost(bytes, s.unwatched()) } else { bytes }
        })
        .collect();
    let groups = shares_by(
        &costs,
        (crate::shadow::wide_threads() * 4).min(MOST_JOBS).min(costs.len()),
    );
    let mut slots: Vec<Option<(Arc<Shadow>, usize, usize)>> = heavy.into_iter().map(Some).collect();
    #[cfg(feature = "diagnostics")]
    let trace = crate::shadow::straggler::on().then(|| Arc::new(crate::shadow::straggler::Trace::new()));
    let jobs: Vec<Box<dyn FnOnce() + Send>> = groups
        .into_iter()
        .map(|group| {
            let mine: Vec<(Arc<Shadow>, usize, usize)> = group.into_iter().filter_map(|i| slots[i].take()).collect();
            let copied = copied.clone();
            #[cfg(feature = "diagnostics")]
            let trace = trace.clone();
            Box::new(move || {
                // Keep bytes local until this worker finishes. The submit
                // thread publishes the wall time once at the join.
                let mut bytes = 0;
                #[cfg(feature = "diagnostics")]
                if let Some(trace) = trace {
                    let handed = mine.iter().map(|(_, from, to)| to - from).sum();
                    trace.run(handed, |ranges| {
                        for (shadow, from, to) in mine {
                            let mut part = Default::default();
                            bytes += Batch::update_traced(&shadow, from, to, None, Some(&mut part), Refreshed::Front).1;
                            ranges.add(part);
                        }
                    });
                    copied.fetch_add(bytes, Relaxed);
                    return;
                }
                for (shadow, from, to) in mine {
                    bytes += Batch::update_traced(
                        &shadow, from, to,
                        #[cfg(feature = "diagnostics")] None,
                        #[cfg(feature = "diagnostics")] None,
                        Refreshed::Front,
                    ).1;
                }
                copied.fetch_add(bytes, Relaxed);
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    #[cfg(feature = "diagnostics")]
    match trace {
        Some(trace) => crate::shadow::wide_run_traced(jobs, &trace),
        None => crate::shadow::wide_run(jobs),
    }
    #[cfg(not(feature = "diagnostics"))]
    crate::shadow::wide_run(jobs);
    // The time it took, not the threads' sum (as a wide flush counts it).
    let took = started.elapsed().as_micros() as u64;
    preparing(0, took);
    preparing(1, copied.load(Relaxed));
    COUNT[SPREAD].fetch_add(1, Relaxed);
    COUNT[WIDE].fetch_add(orig_updates, Relaxed);
    COUNT[WIDE_BYTES].fetch_add(bytes as u64, Relaxed);
    COUNT[WIDE_US].fetch_add(took, Relaxed);
    if check {
        COUNT[CHECKED].fetch_add(1, Relaxed);
        for (shadow, from, to) in kept {
            let (compared, differed) = shadow.update_compared(from, to - from, CHECK_MOST);
            COUNT[AGAIN].fetch_add(1, Relaxed);
            COUNT[COMPARED].fetch_add(compared as u64, Relaxed);
            if differed > 0 {
                let n = COUNT[DIFFERED].fetch_add(differed as u64, Relaxed);
                if n == 0 {
                    tracing::info!(
                        copy = shadow.id(),
                        address = format_args!("{from:#x}"),
                        len = to - from,
                        differed,
                        "VICTORY_FRONT_WIDE=check: an update made again in turn after the wide threads changed bytes \
                         (the title writing meanwhile, or something the jobs missed)"
                    );
                }
            }
        }
    }
    Vec::new()
}

/// Once a frame-rate line, with the switch set: per frame over `frames`.
pub(super) fn line(frames: f64) {
    if !(FRONT_WIDE.set() || FRONT_WIDE.check()) {
        return;
    }
    let c: Vec<u64> = COUNT.iter().map(|n| n.swap(0, Relaxed)).collect();
    let ps: [u64; 6] = std::array::from_fn(|i| PRESTAGE_STATS[i].swap(0, Relaxed));
    let prestage_clause = if ps[0] > 0 || ps[4] > 0 {
        let f = frames.max(1.0);
        format!(
            "; N+1 prestage: {:.1}/f adopted ({:.1} MB/f, {:.2} ms join, {:.0} worker + {:.0} submit slices, {:.1}/f discarded)",
            ps[0] as f64 / f,
            ps[1] as f64 / f / 1e6,
            ps[5] as f64 / f / 1e3,
            ps[2] as f64 / f,
            ps[3] as f64 / f,
            ps[4] as f64 / f,
        )
    } else {
        String::new()
    };
    tracing::info!("{}{prestage_clause}", text(&c, frames, FRONT_WIDE.said()));
}

/// [`line`]'s text.
fn text(c: &[u64], frames: f64, said: &str) -> String {
    let frames = frames.max(1.0);
    let per = |i: usize| c[i] as f64 / frames;
    let check = if said == "check" {
        format!(
            "; check: {:.1} fronts spread and made again in turn, {:.0} updates, {:.1} MB compared, {} bytes that differ",
            per(CHECKED),
            per(AGAIN),
            per(COMPARED) / 1e6,
            c[DIFFERED]
        )
    } else {
        String::new()
    };
    format!(
        "a part's host-copy updates on the wide threads (VICTORY_FRONT_WIDE {said}; structural stage 4), per frame: \
         {:.1} fronts spread, {:.0} updates on the threads ({:.1} MB due, {:.2} ms on the submitting thread while they ran); \
         {:.0} light updates kept in turn; {:.1} fronts under the floor ({FLOOR_COPIES} updates, {} KiB){check}",
        per(SPREAD),
        per(WIDE),
        per(WIDE_BYTES) / 1e6,
        per(WIDE_US) / 1e3,
        per(LIGHT),
        per(UNDER),
        FLOOR_BYTES >> 10,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every place lands in exactly one group, no group is empty, there are
    /// at most as many as asked, and the groups' costs are close (the
    /// largest-first rule: no group exceeds the mean by more than the
    /// largest cost).
    #[test]
    fn shares_cover_every_copy_once_with_close_sums() {
        let mut seed = 11u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..300 {
            let n = 1 + random() as usize % 40;
            let sizes: Vec<usize> = (0..n).map(|_| 1 + random() as usize % 300_000).collect();
            let jobs = 1 + random() as usize % 8;
            let costs: Vec<usize> = sizes.iter().map(|&n| update_cost(n, false)).collect();
            let groups = shares_by(&costs, jobs);
            assert!(!groups.is_empty() && groups.len() <= jobs.min(n), "round {round}");
            assert!(groups.iter().all(|g| !g.is_empty()), "round {round}");
            let mut seen: Vec<usize> = groups.iter().flatten().copied().collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..n).collect::<Vec<_>>(), "round {round}");
            let sum = |g: &Vec<usize>| g.iter().map(|&i| costs[i]).sum::<usize>();
            let mean = costs.iter().sum::<usize>() / groups.len();
            let largest = *costs.iter().max().unwrap();
            assert!(groups.iter().all(|g| sum(g) <= mean + largest), "round {round}");
        }
        assert_eq!(shares_by(&[], 6), Vec::<Vec<usize>>::new());
        assert_eq!(shares_by(&[5, 5, 5, 5], 2).iter().map(|g| g.len()).collect::<Vec<_>>(), [2, 2]);
    }

    #[test]
    fn fixed_ask_cost_keeps_small_watched_ranges_off_the_same_worker() {
        // At 20 µs per ask the three smaller watched ranges all go to the
        // same worker. At the measured cost that worker finishes last,
        // delaying the submitter even though there are only two jobs.
        let sizes = [768, 320, 256, 128].map(|kib| kib << 10);
        let costs = sizes.map(|bytes| update_cost(bytes, false));
        let groups = shares_by(&costs, 2);
        assert!(groups.iter().all(|g| g.len() == 2), "{groups:?}");
    }

    /// On the software adapter: six copies of plain memory (not watched, so
    /// each update copies its range whole) brought up to date by a front
    /// spread over the wide threads end as the title's bytes, with nothing
    /// left to make in turn; under the floor all are left in turn; `check`
    /// makes them again in turn and finds no byte that differs.
    #[test]
    fn warp_a_front_spread_brings_every_copy_up_to_date() {
        let _warp = crate::test_warp::hold();
        const LEN: usize = 64 << 10;
        let titles: Vec<Vec<u8>> = (0..6).map(|c| (0..LEN).map(|i| (i * (c + 3) + i / 251) as u8).collect()).collect();
        let mut sides: Vec<Vec<u8>> = (0..6).map(|_| vec![0u8; LEN]).collect();
        let mut copies = Vec::new();
        for (title, side) in titles.iter().zip(&mut sides) {
            let Some(shadow) = Shadow::on_warp(side.as_mut_ptr(), title.as_ptr() as usize, LEN) else {
                return;
            };
            copies.push(Arc::new(shadow));
        }
        // The first `len` bytes of each copy.
        let due = |n: usize, len: usize| -> Vec<(Arc<Shadow>, usize, usize)> {
            copies.iter().zip(&titles).take(n).map(|(s, t)| (s.clone(), t.as_ptr() as usize, t.as_ptr() as usize + len)).collect()
        };
        let mut current = crate::host::FxHashMap::default();
        // Off: everything is left to be made in turn.
        TEST_MODE.set(Some((false, false)));
        assert_eq!(spread(due(6, LEN), &mut current).len(), 6);
        // On, under the floor in bytes (6 x 16 KiB): left in turn.
        TEST_MODE.set(Some((true, false)));
        assert_eq!(spread(due(6, 16 << 10), &mut current).len(), 6);
        assert!(sides.iter().all(|s| s.iter().all(|&b| b == 0)), "nothing made under the floor");
        // On, over it: all made on the threads, none left.
        assert!(spread(due(6, LEN), &mut current).is_empty());
        for (title, side) in titles.iter().zip(&sides) {
            assert!(title == side, "a copy not brought up to date");
        }
        // Check: made again in turn, compared, nothing differs.
        let differed = COUNT[DIFFERED].load(Relaxed);
        let again = COUNT[AGAIN].load(Relaxed);
        TEST_MODE.set(Some((false, true)));
        assert!(spread(due(6, LEN), &mut current).is_empty());
        assert_eq!(COUNT[DIFFERED].load(Relaxed), differed);
        assert!(COUNT[AGAIN].load(Relaxed) >= again + 6);
        TEST_MODE.set(None);
        drop(copies);
    }

    /// The line says the counts per frame, and the check's part only in
    /// `check`.
    #[test]
    fn the_line_says_the_counts() {
        let mut c = vec![0u64; COUNT.len()];
        (c[SPREAD], c[WIDE], c[WIDE_BYTES], c[WIDE_US], c[LIGHT], c[UNDER]) = (20, 600, 40_000_000, 30_000, 5000, 4);
        let text = text(&c, 10.0, "alt, ON");
        assert!(text.contains("2.0 fronts spread, 60 updates on the threads (4.0 MB due, 3.00 ms"), "{text}");
        assert!(text.contains("500 light updates kept in turn; 0.4 fronts under the floor"), "{text}");
        assert!(!text.contains("check:"), "{text}");
        (c[CHECKED], c[AGAIN], c[COMPARED], c[DIFFERED]) = (10, 300, 50_000_000, 0);
        let text = super::text(&c, 10.0, "check");
        assert!(text.contains("check: 1.0 fronts spread and made again in turn, 30 updates, 5.0 MB compared, 0 bytes that differ"), "{text}");
    }

    #[test]
    fn unwatched_copies_outweigh_watched_spans_and_slice_cleanly() {
        // One 174 MiB watched span must not outweigh four 4 MiB unwatched copies
        // and lump all four unwatched copies onto a single worker group.
        let costs = [
            update_cost(174 << 20, false),
            update_cost(4 << 20, true),
            update_cost(4 << 20, true),
            update_cost(4 << 20, true),
            update_cost(4 << 20, true),
        ];
        assert!(costs[1] > costs[0], "4 MiB unwatched memcpy costs more than a watched bitmap walk");
        let groups = shares_by(&costs, 4);
        assert_eq!(groups.len(), 4);
        for g in &groups {
            let unwatched_in_group = g.iter().filter(|&&i| i >= 1).count();
            assert_eq!(unwatched_in_group, 1, "each 4 MiB unwatched copy lands on its own worker: {groups:?}");
        }
        // Verify >256 KiB unwatched copies slice cleanly across wide threads.
        let _warp = crate::test_warp::hold();
        const BIG: usize = 768 << 10;
        let title: Vec<u8> = (0..BIG).map(|i| (i.wrapping_mul(131) ^ (i >> 9)) as u8).collect();
        let mut side = vec![0u8; BIG];
        let Some(shadow) = Shadow::on_warp(side.as_mut_ptr(), title.as_ptr() as usize, BIG) else {
            return;
        };
        shadow.update(title.as_ptr() as usize, 1);
        assert!(shadow.unwatched());
        side[0] = 0;
        let shadow = Arc::new(shadow);
        let mut others_t: Vec<Vec<u8>> = (0..3).map(|k| vec![(k + 7) as u8; 64 << 10]).collect();
        let mut others_s: Vec<Vec<u8>> = (0..3).map(|_| vec![0u8; 64 << 10]).collect();
        let mut due = vec![(shadow.clone(), title.as_ptr() as usize, title.as_ptr() as usize + BIG)];
        for (t, s) in others_t.iter_mut().zip(&mut others_s) {
            let Some(sh) = Shadow::on_warp(s.as_mut_ptr(), t.as_ptr() as usize, t.len()) else {
                return;
            };
            due.push((Arc::new(sh), t.as_ptr() as usize, t.as_ptr() as usize + t.len()));
        }
        let mut current = crate::host::FxHashMap::default();
        TEST_MODE.set(Some((true, false)));
        assert!(spread(due, &mut current).is_empty());
        TEST_MODE.set(None);
        assert_eq!(side, title, "sliced unwatched copy must match byte-for-byte");
    }

    #[test]
    fn warp_prestage_adopts_matching_lists_and_discards_mismatched() {
        let _warp = crate::test_warp::hold();
        let Some(host) = super::super::host() else {
            return;
        };
        const LEN: usize = 512 << 10;
        let title: Vec<u8> = (0..LEN).map(|i| ((i * 37 + 19) & 0xff) as u8).collect();
        let mut side = vec![0u8; LEN];
        let Some(shadow) = Shadow::on_warp(side.as_mut_ptr(), title.as_ptr() as usize, LEN) else {
            return;
        };
        let shadow = Arc::new(shadow);
        let list_a = host.new_list().expect("list a");
        let list_b = host.new_list().expect("list b");
        list_a.close();
        list_b.close();
        let ptr_a = std::ptr::from_ref(&list_a) as usize;
        let base = title.as_ptr() as usize;

        kick_prestage_spans(vec![ptr_a], vec![(shadow.clone(), base, base + LEN)]);
        let mut current = crate::host::FxHashMap::default();
        adopt_prestage(&[&list_a], &mut current);
        assert_eq!(side, title, "prestaged slices must copy the full unwatched range");
        assert_eq!(
            current.get(&(Arc::as_ptr(&shadow) as usize)).map(|&(_, a, b)| (a, b)),
            Some((base, base + LEN)),
        );

        side.fill(0);
        let mut current2 = crate::host::FxHashMap::default();
        kick_prestage_spans(vec![ptr_a], vec![(shadow.clone(), base, base + LEN)]);
        adopt_prestage(&[&list_b], &mut current2);
        assert!(current2.is_empty(), "mismatched list must not adopt prestaged current");
    }
}
