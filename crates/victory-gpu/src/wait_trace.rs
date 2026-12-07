//! Trace explicit bottom-of-pipe writes for memory waits seen at a
//! queue head during an RT builder descriptor refusal.

use crate::list::ValueWait;
use crate::queue::Written;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

struct Watch {
    line: usize,
    wait: ValueWait,
    released: bool,
    armed_ns: u64,
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static WATCHES: Mutex<Vec<Watch>> = Mutex::new(Vec::new());

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_RT_WAIT_WRITES").is_some_and(|v| v == "1"))
}

static EPOCH: OnceLock<Instant> = OnceLock::new();

/// Common monotonic clock. Zero means the trace is off or the stage never
/// happened; record enqueue/selection even before there is a watch.
pub(crate) fn stamp() -> u64 {
    if enabled() { stamp_at(Instant::now()) } else { 0 }
}

pub(crate) fn stamp_at(at: Instant) -> u64 {
    at.saturating_duration_since(*EPOCH.get_or_init(|| at)).as_nanos() as u64 + 1
}

#[derive(Default)]
pub(crate) struct ListTiming {
    enqueue_ns: AtomicU64,
    select_ns: AtomicU64,
}

impl ListTiming {
    pub(crate) fn enqueued(&self, at: u64) {
        self.enqueue_ns.store(at, Relaxed);
    }

    pub(crate) fn selected(&self, at: u64) {
        self.select_ns.store(at, Relaxed);
    }

    pub(crate) fn reset(&self) {
        if enabled() {
            self.clear();
        }
    }

    fn clear(&self) {
        self.enqueue_ns.store(0, Relaxed);
        self.select_ns.store(0, Relaxed);
    }

    fn stages(&self) -> (u64, u64) {
        (self.enqueue_ns.load(Relaxed), self.select_ns.load(Relaxed))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Send {
    pub(crate) prepare_ns: u64,
    pub(crate) lock_ns: u64,
    pub(crate) send_ns: u64,
}

pub(crate) fn arm(line: usize, wait: ValueWait) {
    let armed_ns = stamp();
    if armed_ns == 0 {
        return;
    }
    let mut watches = WATCHES.lock().unwrap_or_else(|e| e.into_inner());
    if watches.len() >= 16 || watches.iter().any(|w| !w.released && w.line == line && w.wait == wait) {
        return;
    }
    let watch = watches.len() + 1;
    watches.push(Watch { line, wait, released: false, armed_ns });
    ACTIVE.store(true, Release);
    tracing::info!(watch, frame = crate::frame::current(), line, armed_ns, ?wait, "RT queue-head wait armed");
}

pub(crate) fn active() -> bool {
    ACTIVE.load(Acquire)
}

/// A scheduler operation. Capture its start even before the watch is
/// armed, so a dispatch already in progress at refusal is not lost.
pub(crate) fn scheduler(begin_ns: u64, stage: &'static str, queues: &[usize], parts: usize, lists: usize) {
    if begin_ns != 0 && active() {
        let end_ns = stamp();
        tracing::info!(stage, begin_ns, end_ns, ?queues, parts, lists, "RT producer scheduler span");
    }
}

pub(crate) fn selection(at_ns: u64, queue: usize, lists: usize) {
    if active() {
        tracing::info!(at_ns, queue, lists, "RT producer scheduler selected");
    }
}

pub(crate) fn prerequisite(begin_ns: u64, queue: usize, kind: &'static str, address: usize, met: bool) {
    if begin_ns != 0 && active() {
        let end_ns = stamp();
        if !met || end_ns - begin_ns >= 100_000 {
            tracing::info!(begin_ns, end_ns, queue, kind, address, met, "RT producer scheduler prerequisite");
        }
    }
}

// Called after the scheduler uses the normal readiness path. This read
// is for the report only; it does not decide whether to pop the wait.
pub(crate) fn passed(line: usize, wait: ValueWait, forced_unmet: bool) {
    if !active() {
        return;
    }
    let mut watches = WATCHES.lock().unwrap_or_else(|e| e.into_inner());
    for (index, w) in watches.iter_mut().enumerate() {
        if !w.released && w.line == line && w.wait == wait {
            w.released = true;
            let observed = wait.observed();
            tracing::info!(watch = index + 1, frame = crate::frame::current(), ?observed, forced_unmet,
                           "RT queue-head wait released");
        }
    }
}

pub(crate) fn write(stage: &'static str, submission: u64, list: usize, at: usize, what: Written, bytes: usize) {
    write_event(stage, submission, list, (at, what, bytes), None);
}

pub(crate) fn sent(submission: u64, list: usize, at: usize, what: Written, bytes: usize, timing: &ListTiming, send: Send) {
    write_event("sent", submission, list, (at, what, bytes), Some((timing, send)));
}

fn write_event(
    stage: &'static str,
    submission: u64,
    list: usize,
    (at, what, bytes): (usize, Written, usize),
    timing: Option<(&ListTiming, Send)>,
) {
    if !active() {
        return;
    }
    let Written::Value(value) = what else { return };
    let watches = WATCHES.lock().unwrap_or_else(|e| e.into_inner());
    for (index, w) in watches.iter().enumerate() {
        if let Some(satisfies) = write_match(&w.wait, at, value, bytes) {
            tracing::info!(watch = index + 1, frame = crate::frame::current(), stage, submission,
                           list, at, value, bytes, satisfies, "RT queue-head wait write");
            if satisfies
                && let Some((timing, Send { prepare_ns, lock_ns, send_ns })) = timing
            {
                let (enqueue_ns, select_ns) = timing.stages();
                tracing::info!(watch = index + 1, submission, list, armed_ns = w.armed_ns,
                               enqueue_ns, select_ns, prepare_ns, lock_ns, send_ns,
                               "RT queue-head producer timing");
            }
        }
    }
}

// A store overlapping a different portion of the wait is not accepted
// as a prediction by the scheduler; only exact-address, full-width values
// are marked satisfying. Other overlapping stores are still evidence.
pub(crate) fn write_match(wait: &ValueWait, at: usize, value: u64, bytes: usize) -> Option<bool> {
    let (address, width) = wait.place();
    (at < address + width && address < at + bytes)
        .then(|| at == address && bytes >= width && wait.holds_for(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn producer_stages_follow_the_list_through_detach_and_reuse() {
        let timing = ListTiming::default();
        timing.enqueued(120);
        let detached = Box::new(timing);
        detached.selected(150);
        assert_eq!(detached.stages(), (120, 150));
        detached.clear();
        detached.enqueued(240);
        assert_eq!(detached.stages(), (240, 0), "no stale selection time for the next recording");
    }
}
