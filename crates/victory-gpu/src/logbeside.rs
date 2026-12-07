//! VIcky, structural stage 0 (`VICTORY_LOG_BESIDE=1|alt`; off by default):
//! the frame-rate lines (`host::meter`), the frame log's readings
//! ([`crate::framelog`]), the copies line (`crate::copystat`, inside the
//! frame-rate lines) and the capture saves (`crate::capture`) are built and
//! written by a thread of ours, not by the title's render thread.
//!
//! Why (section 1): on the
//! render thread `Meter::frame` cost 4.6 ms a frame (4.2 of them writing
//! the log, `NtWriteFile`) and `capture::save_read_back` 2.4 (a PNG made
//! and written every 32 frames), in bursts: 9 of the last 12 long frames had
//! "copy and show" at 48-160 ms, and the mean frame was 6.5 to
//! 6.7 ms over the usual one. The title's next frame waits
//! for its render thread, so every millisecond written there is the
//! frame's.
//!
//! What changes with the switch:
//! - The lines are the same lines in the same order among themselves (one
//!   thread takes the work in the order it was given); lines of other
//!   threads may fall between them, and each is stamped when written, a
//!   moment later than before. The frame-rate lines read and reset their
//!   counters on that thread too, so a counter may take a few more
//!   milliseconds' worth into its second than before (the counters are
//!   atomics or behind locks of their own).
//! - A capture's bytes are copied out of its read-back buffer on the render
//!   thread, as before it was read there; only the PNG and the file are
//!   made beside. The read-back buffer is made for each capture and the
//!   copy into it has run, so nothing can write the bytes meanwhile.
//! - At most [`QUEUED`] pieces of work wait; past that the giver waits for
//!   room (as it waited for the writes before).
//!
//! Nothing here touches what is drawn. `alt`: twenty seconds as before,
//! twenty beside, in turn (`crate::alt`); the phase is taken per piece of
//! work, and the frame log's readings say it.

use std::sync::OnceLock;
use std::sync::mpsc::SyncSender;

/// `VICTORY_LOG_BESIDE`.
pub(crate) static LOG_BESIDE: crate::alt::Alt = crate::alt::Alt::new(
    "VICTORY_LOG_BESIDE",
    "log lines and capture saves written by a thread of ours, off the title's render thread (structural stage 0)",
);

/// The most pieces of work waiting for the thread.
const QUEUED: usize = 256;

type Job = Box<dyn FnOnce() + Send>;

#[cfg(test)]
thread_local! {
    /// Tests: whether this thread gives its work beside, whatever the switch.
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether work given now goes to the thread.
fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    LOG_BESIDE.on()
}

/// The thread's line, made with the thread on first use (`None` if the
/// thread could not be made: the work is done in place, as without the
/// switch).
fn line() -> Option<&'static SyncSender<Job>> {
    static LINE: OnceLock<Option<SyncSender<Job>>> = OnceLock::new();
    LINE.get_or_init(|| {
        let (give, take) = std::sync::mpsc::sync_channel::<Job>(QUEUED);
        std::thread::Builder::new()
            .name("victory-log".into())
            .spawn(move || {
                // Off the fast cores where there are enough slow ones: the
                // title keeps its own threads on the fast ones.
                crate::framelog::keep_on_slow_cores("victory-log");
                while let Ok(job) = take.recv() {
                    job();
                }
            })
            .ok()
            .map(|_| give)
    })
    .as_ref()
}

/// Runs `job` on the thread when the switch is on now, else here.
pub(crate) fn run(job: impl FnOnce() + Send + 'static) {
    if !on() {
        job();
        return;
    }
    match line() {
        Some(line) => {
            if let Err(std::sync::mpsc::SendError(job)) = line.send(Box::new(job)) {
                job();
            }
        }
        None => job(),
    }
}

/// Whether work given now goes beside, for a line that says so.
pub(crate) fn said() -> &'static str {
    LOG_BESIDE.said()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// With the switch on, the work runs on the thread of ours, in the
    /// order it was given; off, at once on the giver's thread.
    #[test]
    fn work_runs_beside_in_order_or_in_place() {
        let seen: Arc<Mutex<Vec<(u32, String)>>> = Arc::default();
        TEST_ON.set(Some(true));
        for i in 0..100u32 {
            let seen = seen.clone();
            run(move || {
                let name = std::thread::current().name().unwrap_or("").to_owned();
                seen.lock().unwrap().push((i, name));
            });
        }
        let (done, wait) = std::sync::mpsc::channel();
        run(move || done.send(()).unwrap());
        wait.recv_timeout(std::time::Duration::from_secs(10)).expect("the thread ran the work");
        {
            let seen = seen.lock().unwrap();
            assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), (0..100).collect::<Vec<_>>());
            assert!(seen.iter().all(|s| s.1 == "victory-log"), "{:?}", seen.first());
        }
        TEST_ON.set(Some(false));
        let here = std::thread::current().id();
        let ran = Arc::new(Mutex::new(None));
        let r = ran.clone();
        run(move || *r.lock().unwrap() = Some(std::thread::current().id()));
        assert_eq!(*ran.lock().unwrap(), Some(here), "off: in place");
        TEST_ON.set(None);
    }
}
