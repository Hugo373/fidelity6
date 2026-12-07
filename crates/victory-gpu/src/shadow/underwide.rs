//! VIcky, structural stage 5 (`VICTORY_UNDER_WIDE=1|alt|check`; off by
//! default): the title's bytes under the shader writes of flights in the
//! air are compared and put in on the wide threads, a copy to a job
//! (`crate::host::late_exact`'s merge, [`merge`]).
//!
//! Port of b6202840a from the cool_fox tree (author field "local", published
//! by codec_d at f4b48ad7): "Title bytes under flights' writes compared with
//! AVX2 on threads of their own". Theirs spreads one copy's stale pages over
//! threads of their own (`land::each_under`), each page under the copy's
//! reference lock, the runs cap a shared counter. Ours keeps
//! `Shadow::merge_under_writes_as` whole per copy (its dense pages, patches,
//! quiet pages and the census, which theirs does not have) and spreads the
//! copies instead, on the wide threads (`crate::shadow::wide_run`): each job
//! is one copy's span, under that copy's own locks as in turn.
//!
//! Why (stage 5): on the
//! submitting thread `stale_under_flights` > `merge_under_writes` took up to
//! 20.1 ms a frame (13.0 ms in `under_runs`; 1,306 pages and 22,249 runs a
//! frame).
//!
//! What stays as in turn:
//! - The runs cap (`VICTORY_MERGE_RUNS`) is one counter for the call, shared
//!   by the jobs ([`Shared`]: a page takes its runs only if that many are
//!   left, as before). Which copy runs out first can differ from the order
//!   in turn; a copy that runs out asks for a settle, as before.
//! - The whole pages ([`super::dense_whole`], [`super::dense_first`]) are
//!   gathered per job and joined in the spans' order, so
//!   `whole_pages_done` and `patch_round` see what they see in turn.
//! - Any job that asks for a settle makes the call ask for one. In turn the
//!   copies after the first that asked were not looked at; here they are
//!   merged all the same. Both are right: a page merged has the title's
//!   bytes in its reference and is taken, and after the settle the refresh
//!   brings the rest, as for the pages merged before the one that asked.
//! - The submitting thread waits in `wide_run` (it takes jobs too), so no
//!   refresh of ours writes a copy's CPU side meanwhile; the relay's merges
//!   take the same per-copy lock as before. No caller of `wide` holds a
//!   copy's reference lock while it waits there, so a job that waits for one
//!   cannot hold up its own holder.
//!
//! No texture is touched. This decides whose bytes win where the title and
//! a shader wrote the same page: a run put in twice or out of order would
//! show as flicker in what shaders write (cloth, particles).
//!
//! `check`: the merge is done in turn, as usual; in one call in
//! [`CHECK_EVERY`] (with two copies or more) a dry look goes first on the
//! wide threads, as the switch would spread it, writing nothing
//! (`Shadow::merge_under_writes_in` with `dry`, the runs cap shared; the
//! write watch asked as the merge asks it, what it finds kept in the journal
//! for the merge after). Each copy's pages looked at, runs found and settle are
//! compared with what the merge in turn then counts for it; a copy that
//! differs is counted ("must be 0"; the title writing between the two, or a
//! cap that runs out in another order, can make a few).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use super::{Shadow, WholePage, dense_first, dense_patch, patch_noted, patch_round, whole_pages_done};

/// `VICTORY_UNDER_WIDE`; with `alt`, the phases of `VICTORY_FRONT_WIDE`
/// when that one is `alt` too.
pub(crate) static UNDER_WIDE: crate::alt::Alt = crate::alt::Alt::following(
    "VICTORY_UNDER_WIDE",
    "the title's bytes under flights' shader writes merged on the wide threads, a copy to a job (structural stage 5)",
    &crate::host::frontwide::FRONT_WIDE,
);

/// The fewest copies spread.
const MIN_COPIES: usize = 2;
/// `check`: one call in this many is looked at dry first.
const CHECK_EVERY: u64 = 16;

/// The runs a merge may still put in, one by one (`VICTORY_MERGE_RUNS`).
pub(crate) trait RunsLeft {
    /// Takes `n` runs if that many are left; whether it did.
    fn try_take(&mut self, n: usize) -> bool;
    /// Takes one run, none if none is left.
    fn take_one(&mut self);
    /// How many are left.
    fn left(&self) -> usize;
}

impl RunsLeft for usize {
    fn try_take(&mut self, n: usize) -> bool {
        if n > *self {
            return false;
        }
        *self -= n;
        true
    }

    fn take_one(&mut self) {
        *self = self.saturating_sub(1);
    }

    fn left(&self) -> usize {
        *self
    }
}

/// Runs left shared by the jobs of one call.
pub(crate) struct Shared<'a>(pub(crate) &'a AtomicUsize);

impl RunsLeft for Shared<'_> {
    fn try_take(&mut self, n: usize) -> bool {
        self.0.fetch_update(Relaxed, Relaxed, |left| left.checked_sub(n)).is_ok()
    }

    fn take_one(&mut self) {
        let _ = self.0.fetch_update(Relaxed, Relaxed, |left| Some(left.saturating_sub(1)));
    }

    fn left(&self) -> usize {
        self.0.load(Relaxed)
    }
}

/// A copy's merge, counted as the line counts it: pages looked at, runs put
/// in (or, dry, that would be).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) pages: u64,
    pub(crate) runs: u64,
}

/// `VICTORY_MERGE_RUNS`: at most this many changed runs go up to copies in
/// the card's memory a call, each a copy of its own there. (Run 218 had 500
/// to 5,400 changed runs a frame of a few bytes each, and the cap of 512
/// settled the flights twice a frame, 50 ms of the submitting thread.)
fn runs_cap() -> usize {
    static RUNS: OnceLock<usize> = OnceLock::new();
    *RUNS.get_or_init(|| {
        std::env::var("VICTORY_MERGE_RUNS").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(512, |n| n.clamp(1, 1 << 16))
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: (on, check) for this thread, whatever the switch; with check,
    /// every call is looked at.
    static TEST_MODE: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

/// (on now, set to `check`).
fn mode() -> (bool, bool) {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.get() {
        return mode;
    }
    (UNDER_WIDE.on(), UNDER_WIDE.check())
}

/// `check`: whether this call is one of those looked at.
fn sampled() -> bool {
    #[cfg(test)]
    if TEST_MODE.get().is_some() {
        return true;
    }
    static CALLS: AtomicU64 = AtomicU64::new(0);
    CALLS.fetch_add(1, Relaxed).is_multiple_of(CHECK_EVERY)
}

/// Since the line before: calls merged in turn, calls spread, copies on the
/// threads, microseconds in the merge (both ways); `check`: calls looked at,
/// copies compared, copies that differed.
static COUNT: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const IN_TURN: usize = 0;
const SPREAD: usize = 1;
const COPIES: usize = 2;
const MERGE_US: usize = 3;
const LOOKED: usize = 4;
const COMPARED: usize = 5;
const DIFFERED: usize = 6;

/// With `crate::host::late_exact`, for the spans of a submission's refreshes
/// over copies shaders of flights in the air may write (copy, from, to;
/// each copy once): the title's bytes put in beside the flights' writes.
/// Whether the flights must still be settled.
pub(crate) fn merge(spans: &[(Arc<Shadow>, usize, usize)]) -> bool {
    if spans.is_empty() {
        return false;
    }
    let started = std::time::Instant::now();
    let patched = patch_noted();
    let (patch, first) = (dense_patch(), dense_first());
    let (on, check) = mode();
    let (settle, whole) = if on && spans.len() >= MIN_COPIES {
        COUNT[SPREAD].fetch_add(1, Relaxed);
        COUNT[COPIES].fetch_add(spans.len() as u64, Relaxed);
        let done = spread(spans, patch, first, false);
        let settle = done.iter().any(|d| d.0);
        let whole = done.into_iter().zip(spans).filter(|(d, _)| !d.1.is_empty()).map(|(d, s)| (s.0.clone(), d.1)).collect();
        (settle, whole)
    } else {
        COUNT[IN_TURN].fetch_add(1, Relaxed);
        let looked = (check && spans.len() >= MIN_COPIES && sampled()).then(|| spread(spans, patch, first, true));
        let mut runs_left = runs_cap();
        let mut whole: Vec<(Arc<Shadow>, Vec<WholePage>)> = Vec::new();
        let mut merged: Vec<(bool, Tally)> = Vec::new();
        let settle = spans.iter().any(|(shadow, from, to)| {
            let mut pages = Vec::new();
            let settle = if looked.is_some() {
                // Counted per copy, for the compare.
                let mut tally = Tally::default();
                let settle =
                    shadow.merge_under_writes_in(*from, *to - *from, &mut runs_left, &mut pages, patch, first, Some(&mut tally), false);
                merged.push((settle, tally));
                settle
            } else {
                shadow.merge_under_writes(*from, *to - *from, &mut runs_left, &mut pages)
            };
            if !pages.is_empty() {
                whole.push((shadow.clone(), pages));
            }
            settle
        });
        if let Some(looked) = looked {
            compare(spans, &looked, &merged);
        }
        (settle, whole)
    };
    whole_pages_done(whole, settle);
    patch_round(patched, settle);
    COUNT[MERGE_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    settle
}

/// Each span's merge on the wide threads (`dry`: looked at only), the runs
/// cap shared: per span in order, whether it asked for a settle, its whole
/// pages and its tally.
fn spread(spans: &[(Arc<Shadow>, usize, usize)], patch: bool, first: Option<u64>, dry: bool) -> Vec<(bool, Vec<WholePage>, Tally)> {
    type Done = Mutex<Option<(bool, Vec<WholePage>, Tally)>>;
    let left = Arc::new(AtomicUsize::new(runs_cap()));
    let done: Arc<Vec<Done>> = Arc::new(spans.iter().map(|_| Mutex::new(None)).collect());
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(spans[i].2.saturating_sub(spans[i].1)));
    let jobs: Vec<Box<dyn FnOnce() + Send>> = order
        .into_iter()
        .map(|i| {
            let (shadow, from, to) = &spans[i];
            let (shadow, from, to, left, done) = (shadow.clone(), *from, *to, left.clone(), done.clone());
            Box::new(move || {
                let (mut pages, mut tally) = (Vec::new(), Tally::default());
                let settle =
                    shadow.merge_under_writes_in(from, to - from, &mut Shared(&left), &mut pages, patch, first, Some(&mut tally), dry);
                *done[i].lock().unwrap_or_else(|e| e.into_inner()) = Some((settle, pages, tally));
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    super::wide_run(jobs);
    done.iter().map(|d| d.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()).collect()
}

/// `check`: the dry look of each span against what the merge in turn did
/// with it (those it reached: in turn the merge stops at the first copy
/// that asks for a settle).
fn compare(spans: &[(Arc<Shadow>, usize, usize)], looked: &[(bool, Vec<WholePage>, Tally)], merged: &[(bool, Tally)]) {
    COUNT[LOOKED].fetch_add(1, Relaxed);
    let differing = differing(looked, merged);
    COUNT[COMPARED].fetch_add(merged.len().min(looked.len()) as u64, Relaxed);
    for &i in &differing {
        let n = COUNT[DIFFERED].fetch_add(1, Relaxed);
        if n < 16 || (n + 1).is_power_of_two() {
            tracing::info!(
                n = n + 1,
                copy = spans[i].0.id(),
                span = format_args!("{:#x}..{:#x}", spans[i].1, spans[i].2),
                looked = format_args!("{:?}, settle {}", looked[i].2, looked[i].0),
                merged = format_args!("{:?}, settle {}", merged[i].1, merged[i].0),
                "VICTORY_UNDER_WIDE=check: a copy's merge under flights' writes looked at on the wide threads differs from the merge in turn"
            );
        }
    }
}

/// The places of the spans whose dry look and merge in turn differ (pages,
/// runs or settle), of those both have.
fn differing(looked: &[(bool, Vec<WholePage>, Tally)], merged: &[(bool, Tally)]) -> Vec<usize> {
    looked.iter().zip(merged).enumerate().filter(|(_, (l, m))| l.0 != m.0 || l.2 != m.1).map(|(i, _)| i).collect()
}

/// Once a frame-rate line, with the switch set: per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !(UNDER_WIDE.set() || UNDER_WIDE.check()) {
        return;
    }
    let c: Vec<u64> = COUNT.iter().map(|n| n.swap(0, Relaxed)).collect();
    tracing::info!("{}", text(&c, frames, UNDER_WIDE.said()));
}

/// [`line`]'s text.
fn text(c: &[u64], frames: f64, said: &str) -> String {
    let frames = frames.max(1.0);
    let per = |i: usize| c[i] as f64 / frames;
    let check = if said == "check" {
        format!(
            "; check: {:.2} calls looked at dry on the wide threads first, {:.1} copies compared, {} copies that differ",
            per(LOOKED),
            per(COMPARED),
            c[DIFFERED]
        )
    } else {
        String::new()
    };
    format!(
        "the title's bytes under flights' shader writes (VICTORY_UNDER_WIDE {said}; structural stage 5), per frame: \
         {:.2} ms merging on the submitting thread; {:.1} calls in turn, {:.1} spread over the wide threads ({:.1} copies){check}",
        per(MERGE_US) / 1e3,
        per(IN_TURN),
        per(SPREAD),
        per(COPIES),
    )
}

#[cfg(test)]
mod tests {
    use super::super::{Card, Dense, PAGE};
    use super::*;

    /// The runs left, alone or shared: a page takes its runs only if that
    /// many are left, one run is taken down to 0 and no further; shared by
    /// threads, no more runs are ever taken than there were.
    #[test]
    fn runs_left_are_taken_as_before_alone_or_shared() {
        let mut left = 5usize;
        assert!(left.try_take(3) && left == 2);
        assert!(!left.try_take(3) && left == 2, "more than are left: none taken");
        assert!(left.try_take(0) && left == 2);
        left.take_one();
        left.take_one();
        left.take_one();
        assert_eq!(left.left(), 0);
        let shared = AtomicUsize::new(10_000);
        let taken = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for t in 0..8 {
                let (shared, taken) = (&shared, &taken);
                s.spawn(move || {
                    let mut mine = Shared(shared);
                    for k in 0..2_000usize {
                        let n = 1 + (k * 7 + t) % 5;
                        if mine.try_take(n) {
                            taken.fetch_add(n, Relaxed);
                        }
                    }
                });
            }
        });
        assert_eq!(taken.load(Relaxed) + shared.load(Relaxed), 10_000, "runs taken twice or lost");
        let mut mine = Shared(&shared);
        while mine.left() > 0 {
            mine.take_one();
        }
        mine.take_one();
        assert_eq!(mine.left(), 0);
    }

    /// A span differs when its settle, pages or runs do; spans the merge in
    /// turn did not reach are not compared.
    #[test]
    fn spans_differ_by_settle_pages_or_runs() {
        let t = |pages, runs| Tally { pages, runs };
        let looked = vec![(false, Vec::new(), t(2, 9)), (false, Vec::new(), t(1, 1)), (true, Vec::new(), t(3, 0)), (false, Vec::new(), t(0, 0))];
        let merged = vec![(false, t(2, 9)), (false, t(1, 2)), (false, t(3, 0))];
        assert_eq!(differing(&looked, &merged), [1, 2]);
        assert!(text(&[1, 2, 7, 3000, 2, 6, 0], 2.0, "check").contains("3.0 copies compared, 0 copies that differ"));
    }

    /// On the software adapter, copies in the card's memory over
    /// write-watched title memory, flights' shaders writing all of them: the
    /// merge spread over the wide threads puts in the same bytes, notes the
    /// same ranges to go up and counts the same as the merge in turn of the
    /// same title bytes over copies made alike; the dry look (`check`) finds
    /// those counts before either and writes nothing.
    #[test]
    fn warp_the_merge_spread_puts_in_what_the_merge_in_turn_puts_in() {
        let _warp = crate::test_warp::hold();
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const COPIES_N: usize = 5;
        const LEN: usize = 2 * PAGE;
        let content: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        // Title memory, write-watched as the title's is, one block a copy;
        // each copy's title bytes changed in a few runs of its own.
        let titles: Vec<*mut u8> = (0..COPIES_N)
            .map(|_| {
                // SAFETY: a plain allocation of our own.
                unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>()
            })
            .collect();
        assert!(titles.iter().all(|t| !t.is_null()));
        let wanted: Vec<Vec<u8>> = (0..COPIES_N)
            .map(|c| {
                let mut w = content.clone();
                for i in [10 + c, 700 + 3 * c, PAGE + 40 + c, PAGE + 9000 - c] {
                    w[i] ^= 0x5a;
                }
                w
            })
            .collect();
        for (title, w) in titles.iter().zip(&wanted) {
            // SAFETY: inside the allocation, ours alone.
            unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), *title, LEN) };
        }
        // Copies alike, each over its title block, its CPU side as it was
        // before the title's changes; `None` without the software adapter.
        let make = |sides: &mut Vec<Vec<u8>>| -> Option<Vec<(Arc<Shadow>, usize, usize)>> {
            let mut spans = Vec::new();
            for (title, side) in titles.iter().zip(sides.iter_mut()) {
                let mut shadow = Shadow::on_warp(side.as_mut_ptr(), *title as usize, LEN)?;
                shadow.card = Some(Card {
                    staging: super::super::warp_buffer()?,
                    before: Mutex::new(None),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    // 0: no card bytes counted (`Drop` takes them off again).
                    size: 0,
                    dense: Dense::default(),
                });
                *shadow.pending.lock().unwrap() = vec![(*title as usize, *title as usize + LEN)];
                spans.push((Arc::new(shadow), *title as usize, *title as usize + LEN));
            }
            Some(spans)
        };
        let dirty = |spans: &[(Arc<Shadow>, usize, usize)]| -> Vec<Vec<(usize, usize)>> {
            spans.iter().map(|s| s.0.card.as_ref().unwrap().dirty.lock().unwrap().ranges.clone()).collect()
        };
        // In turn.
        let mut sides_turn: Vec<Vec<u8>> = (0..COPIES_N).map(|_| content.clone()).collect();
        let Some(spans) = make(&mut sides_turn) else {
            return;
        };
        // The dry look first (`check`): its counts, nothing written.
        let looked = spread(&spans, false, None, true);
        assert!(sides_turn.iter().all(|s| *s == content), "the dry look wrote");
        let mut runs_left = 512usize;
        let turn: Vec<(bool, Tally)> = spans
            .iter()
            .map(|(shadow, from, to)| {
                let mut tally = Tally::default();
                let settle = shadow.merge_under_writes_in(*from, to - from, &mut runs_left, &mut Vec::new(), false, None, Some(&mut tally), false);
                (settle, tally)
            })
            .collect();
        assert!(turn.iter().all(|t| !t.0 && t.1 == Tally { pages: 2, runs: 4 }), "{turn:?}");
        let counts = |done: &[(bool, Vec<WholePage>, Tally)]| -> Vec<(bool, Tally)> { done.iter().map(|d| (d.0, d.2)).collect() };
        assert!(differing(&looked, &turn).is_empty(), "{:?} against {turn:?}", counts(&looked));
        let dirty_turn = dirty(&spans);
        drop(spans);
        // Spread, over copies made alike from the same title bytes.
        let mut sides_wide: Vec<Vec<u8>> = (0..COPIES_N).map(|_| content.clone()).collect();
        let Some(spans) = make(&mut sides_wide) else {
            return;
        };
        let wide = spread(&spans, false, None, false);
        assert_eq!(counts(&wide), turn);
        assert_eq!(dirty(&spans), dirty_turn, "the ranges to go up");
        drop(spans);
        assert_eq!(sides_wide, sides_turn, "the bytes put in");
        assert_eq!(sides_turn, wanted, "the title's bytes are in");
        for title in titles {
            // SAFETY: our own allocation, released once.
            unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) };
        }
    }
}
