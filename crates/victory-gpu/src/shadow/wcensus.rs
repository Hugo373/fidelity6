//! VIcky (H2b stage 0, `VICTORY_WINDOW_CENSUS=1`; diagnostics builds, off
//! by default): what the windows of title memory outside buffers hold, on
//! the memory lines every `VICTORY_WINDOW_CENSUS_SECONDS` (30): their bytes
//! over the title's views and over the holes between views, the bytes below
//! the lowest address asked for in each, the windows by the kind of ask
//! that made them, the windows no page was taken into for 120 frames, and
//! the bytes that would each be one run of a section once cut at the holes
//! (stage 0: whether windows cut
//! to their mapped runs, `VICTORY_WINDOW_RUNS`, can pay). Our upload
//! buffers by maker are followed with it ([`crate::host::upmakers`]).
//!
//! Logging only: nothing of what is copied, when or where changes. The
//! windows are read under the table's lock once a census (copies of their
//! handles); the views under theirs once.

// Without diagnostics only its counting is built, for its tests.
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{ASKERS, LOOSE, Shadow};

/// Whether the census is on (`VICTORY_WINDOW_CENSUS=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_WINDOW_CENSUS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "the windows of title memory and our upload buffers are counted on the memory lines every {} s (VICTORY_WINDOW_CENSUS=1)",
                every().as_secs()
            );
        }
        on
    })
}

/// Time between two censuses: `VICTORY_WINDOW_CENSUS_SECONDS` (30; 5 at
/// least, the memory lines' own step).
fn every() -> Duration {
    static EVERY: OnceLock<Duration> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let seconds =
            std::env::var("VICTORY_WINDOW_CENSUS_SECONDS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(30);
        Duration::from_secs(seconds.max(5))
    })
}

/// A window no page was taken into for this many frames counts as idle.
const IDLE_FRAMES: u64 = 120;

/// One window as the census sees it.
pub(super) struct Row {
    pub(super) id: u64,
    pub(super) start: u64,
    pub(super) len: u64,
    /// [`super::Asker`] as a number.
    pub(super) first: u8,
    /// The lowest address asked for in it (`u64::MAX`: none yet).
    pub(super) low: u64,
    /// The sum of its pages' taking marks (`Shadow::copied`): it changes
    /// whenever a page is taken again.
    pub(super) taken: u64,
}

/// What the census counts (bytes unless said).
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Tally {
    pub(super) windows: u64,
    pub(super) bytes: u64,
    /// Of the windows' bytes: in title views, and not in a view in windows
    /// that touch one (unmapped holes).
    pub(super) in_views: u64,
    pub(super) holes: u64,
    /// Windows that touch no view at all (private or unmapped memory) and
    /// their bytes.
    pub(super) off_views: [u64; 2],
    /// Bytes below the lowest address asked for in each window.
    pub(super) below: u64,
    /// Bytes of the pieces, cut at the holes, that are one run of one
    /// section each (what one placed buffer each could show).
    pub(super) one_run: u64,
    /// Windows no page was taken into for [`IDLE_FRAMES`] frames, bytes.
    pub(super) idle: [u64; 2],
    /// Windows and bytes by the kind of ask that made them, in
    /// [`ASKERS`]' order.
    pub(super) by_asker: [[u64; 2]; 7],
}

/// The census of `rows`, with `views` (bytes in title views, bytes in
/// one-run pieces) and `idle` for each row.
pub(super) fn tally(rows: &[Row], views: &[(u64, u64)], idle: &[bool]) -> Tally {
    let mut t = Tally::default();
    for ((r, &(in_views, one_run)), &idle) in rows.iter().zip(views).zip(idle) {
        t.windows += 1;
        t.bytes += r.len;
        let in_views = in_views.min(r.len);
        if in_views == 0 {
            t.off_views[0] += 1;
            t.off_views[1] += r.len;
        } else {
            t.in_views += in_views;
            t.holes += r.len - in_views;
        }
        t.one_run += one_run.min(in_views);
        if r.low != u64::MAX && r.low > r.start {
            t.below += (r.low - r.start).min(r.len);
        }
        if idle {
            t.idle[0] += 1;
            t.idle[1] += r.len;
        }
        let asker = &mut t.by_asker[usize::from(r.first).min(ASKERS.len() - 1)];
        asker[0] += 1;
        asker[1] += r.len;
    }
    t
}

/// The census's state: when it last ran, its frame then, and per window
/// (by number) the sum of its taking marks and the frame that sum was
/// last seen to change at.
struct Last {
    at: Instant,
    frame: u64,
    marks: HashMap<u64, (u64, u64)>,
}

static LAST: Mutex<Option<Last>> = Mutex::new(None);

/// The windows alive, each once.
fn windows() -> Vec<Arc<Shadow>> {
    let loose = LOOSE.read(false);
    let mut seen = HashSet::new();
    loose.values().filter(|s| seen.insert(Arc::as_ptr(s) as usize)).cloned().collect()
}

/// The census lines when one is due (with the memory lines), else none.
pub(crate) fn lines() -> Vec<String> {
    if !on() {
        return Vec::new();
    }
    let now = Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.as_ref().is_some_and(|l| now.duration_since(l.at) < every()) {
        return Vec::new();
    }
    let started = Instant::now();
    // The table's lock only for the handles; each window's marks under
    // its own lock after.
    let rows: Vec<Row> = windows()
        .iter()
        .map(|s| Row {
            id: s.id,
            start: s.start,
            len: s.len,
            first: s.first_asker,
            low: s.asked[0].load(Ordering::Relaxed),
            taken: s.copied.lock().unwrap_or_else(|e| e.into_inner()).iter().fold(0u64, |a, &m| a.wrapping_add(m)),
        })
        .collect();
    let spans: Vec<(u64, u64)> = rows.iter().map(|r| (r.start, r.len)).collect();
    let views = crate::inplace::window_views(&spans);
    let frame = crate::frame::current();
    let (mut marks, since) = match last.take() {
        Some(l) => (l.marks, frame.saturating_sub(l.frame)),
        None => (HashMap::new(), 0),
    };
    let idle: Vec<bool> = rows
        .iter()
        .map(|r| {
            let seen = marks.entry(r.id).or_insert((r.taken, frame));
            if seen.0 != r.taken {
                *seen = (r.taken, frame);
            }
            frame.saturating_sub(seen.1) >= IDLE_FRAMES
        })
        .collect();
    let live: HashSet<u64> = rows.iter().map(|r| r.id).collect();
    marks.retain(|id, _| live.contains(id));
    *last = Some(Last { at: now, frame, marks });
    drop(last);
    let t = tally(&rows, &views, &idle);
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let by: Vec<String> = ASKERS
        .iter()
        .zip(&t.by_asker)
        .map(|(name, &[n, bytes])| format!("{name} {n} {:.0} MB", mb(bytes)))
        .collect();
    let mut lines = vec![format!(
        "memory, window census (VICTORY_WINDOW_CENSUS=1): {} windows {:.0} MB; over the title's views {:.0} MB, unmapped holes \
         between views {:.0} MB, windows over no view at all (private or unmapped memory) {} of {:.0} MB; below the lowest address \
         asked for {:.0} MB; one run of a section each once cut at the holes {:.0} MB; no page taken for {IDLE_FRAMES} frames or more \
         {} windows {:.0} MB ({since} frames since the last census); made by: {}; counted in {:.1} ms",
        t.windows,
        mb(t.bytes),
        mb(t.in_views),
        mb(t.holes),
        t.off_views[0],
        mb(t.off_views[1]),
        mb(t.below),
        mb(t.one_run),
        t.idle[0],
        mb(t.idle[1]),
        by.join(", "),
        started.elapsed().as_secs_f64() * 1000.0,
    )];
    lines.extend(crate::host::upmakers::line());
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(start: u64, len: u64, first: u8, low: u64) -> Row {
        Row { id: start, start, len, first, low, taken: 0 }
    }

    /// Bytes over views and holes, windows over no view, bytes below the
    /// lowest ask, idle windows and the makers are each counted once.
    #[test]
    fn the_census_counts_each_window_once() {
        const M: u64 = 1 << 20;
        let rows = [
            // Half in views, a quarter of that one run; asked from 1 MiB on.
            row(0x1000_0000, 4 * M, 1, 0x1000_0000 + M),
            // Over no view; never asked for with a low address (MAX).
            row(0x2000_0000, 4 * M, 6, u64::MAX),
            // All in views and one run; asked at its start.
            row(0x3000_0000, M, 2, 0x3000_0000),
        ];
        let views = [(2 * M, M / 2), (0, 0), (M, M)];
        let t = tally(&rows, &views, &[false, true, false]);
        assert_eq!((t.windows, t.bytes), (3, 9 * M));
        assert_eq!((t.in_views, t.holes), (3 * M, 2 * M));
        assert_eq!(t.off_views, [1, 4 * M]);
        assert_eq!(t.below, M);
        assert_eq!(t.one_run, M + M / 2);
        assert_eq!(t.idle, [1, 4 * M]);
        assert_eq!(t.by_asker[1], [1, 4 * M]);
        assert_eq!(t.by_asker[2], [1, M]);
        assert_eq!(t.by_asker[6], [1, 4 * M]);
        assert_eq!(t.by_asker[0], [0, 0]);
    }
}
