//! VIcky: a submission's refreshes of host copies by part, and
//! `VICTORY_REFRESH_FRONT=1` (off by default), which brings each copy up to
//! date once per part, ahead of the part's steps. After codec-d/cool_fox
//! dc2a3ad4 (`refresh_ahead`, `written_spans`) and 37332f4d (`refresh_front`,
//! `front_spans`); theirs runs on threads, this one on the submitting thread.
//!
//! A part is the run of a submission's steps, across its lists, between two
//! steps that write title memory: a title buffer copy (`Step::Copy`) and
//! work that may write it (`Step::Run`). Inside a part nothing of ours
//! writes title memory: fills write upload memory, shader writes take a
//! snapshot of the copy, textures refresh their staging.
//!
//! Without the switch a refresh step is merged per copy into the
//! submission's batch, and done when a step gives that copy to shaders
//! (`Batch::flush_one`), or at the part's end for all (`Batch::flush`). A
//! list of dispatches records "refresh this range, shaders write it" for
//! each dispatch, so one copy can be brought up to date many times in a
//! part, each an asking of the journal or the guards.
//!
//! With it, at the start of each part, every copy the part refreshes is
//! brought up to date once, over the span of its refreshes that come before
//! the part first gives it to shaders; the part's refresh steps inside that
//! span are then skipped. What a part refreshes of a copy after giving it to
//! its shaders is left where it stands (in the batch, done around the ranges
//! the shaders write), as without the switch.
//!
//! The rule is `VICTORY_REFRESH_ONCE`'s (on with this switch: a range
//! brought up to date in a submission is not brought again until a step of
//! ours writes title memory there), and `VICTORY_ASK_ONCE`'s (on by
//! default): what the title's other threads write while a submission is
//! being prepared is taken by the next submission. A refresh comes earlier
//! than its step, but never across a step that writes title memory: each
//! part is brought up to date only once the step before it has run (a title
//! copy notes its bytes in the journal, `crate::watch::wrote`; other work
//! ends the submission's one asking and clears what counts as up to date).
//!
//! `VICTORY_REFRESH_FRONT_CHECK=1` (diagnostics) does one part in 16 both
//! ways: the part is brought up to date ahead, and each of its refresh steps
//! that the front covers is done again at its place, the copy's bytes
//! compared before and after.

use std::sync::Arc;
use std::sync::OnceLock;

use super::{Batch, HostList, Refreshed, Step};
use crate::shadow::Shadow;

/// `VICTORY_REFRESH_FRONT=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_FRONT").is_some_and(|v| v == "1"))
}

/// `VICTORY_REFRESH_FRONT_CHECK=1`, with the switch.
#[cfg(feature = "diagnostics")]
fn check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on() && *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_FRONT_CHECK").is_some_and(|v| v == "1"))
}

/// What a step is to the refreshes by part ([`parts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Touch {
    /// A copy (by address) is brought up to date over `[from, to)`.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written: the part ends.
    Title,
}

/// A copy refreshed in a part: the span of its refreshes before the part
/// first gave it to shaders (`from >= to`: none), and whether the part
/// refreshed it after that too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PartCopy {
    pub(super) copy: usize,
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) late: bool,
}

impl PartCopy {
    /// Whether something of it is brought up to date ahead of the part.
    fn ahead(&self) -> bool {
        self.from < self.to
    }
}

/// The copies each part of `steps` refreshes, in the order they are first
/// met (refreshed or given to shaders); a copy given to shaders and never
/// refreshed in a part is left out.
pub(super) fn parts(steps: impl IntoIterator<Item = Touch>) -> Vec<Vec<PartCopy>> {
    let mut parts = Vec::new();
    let mut part: Vec<PartCopy> = Vec::new();
    // Whether the part gave each of `part` (by place) to shaders yet.
    let mut given: Vec<bool> = Vec::new();
    let mut at: super::FxHashMap<usize, usize> = super::FxHashMap::default();
    let mut last = usize::MAX;
    let finish = |parts: &mut Vec<Vec<PartCopy>>, part: &mut Vec<PartCopy>| {
        part.retain(|c| c.ahead() || c.late);
        parts.push(std::mem::take(part));
    };
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // Most come several times on end.
                let i = if part.get(last).is_some_and(|c| c.copy == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        part.push(PartCopy { copy, from: usize::MAX, to: 0, late: false });
                        given.push(false);
                        part.len() - 1
                    })
                };
                last = i;
                let c = &mut part[i];
                if given[i] {
                    c.late = true;
                } else {
                    (c.from, c.to) = (c.from.min(from), c.to.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    part.push(PartCopy { copy, from: usize::MAX, to: 0, late: false });
                    given.push(false);
                    part.len() - 1
                });
                given[i] = true;
            }
            Touch::Title => {
                finish(&mut parts, &mut part);
                given.clear();
                at.clear();
                last = usize::MAX;
            }
        }
    }
    finish(&mut parts, &mut part);
    parts
}

/// A submission's parts ([`parts`]) as its lists' steps give them, and the
/// copies they name (kept only when they are to be brought up to date).
pub(super) struct Walk {
    pub(super) parts: Vec<Vec<PartCopy>>,
    copies: super::FxHashMap<usize, Arc<Shadow>>,
}

/// What one [`walk`] read, so its cost can be said as a function of something
/// (diagnostics builds only). `steps` is every deferred step of every list of the submission;
/// `touches` is what it turned into (a `Step::Fill`/`Texture`/`HeapPass`/`Inspect` is skipped);
/// `parts` and `pairs` are what [`parts`] produced.
#[cfg(feature = "diagnostics")]
#[derive(Default, Clone, Copy)]
pub(crate) struct Walked {
    pub(super) steps: u64,
    pub(super) touches: u64,
    pub(super) refresh: u64,
    pub(super) write: u64,
    pub(super) title: u64,
    pub(super) parts: u64,
    pub(super) pairs: u64,
    /// The largest part's pair count, and how many parts had any.
    pub(super) largest: u64,
    pub(super) named: u64,
    /// Copies kept (cloned `Arc`s) because `keep` was on.
    pub(super) kept: u64,
}

/// The last [`Walked`], for the timeline's report.
#[cfg(feature = "diagnostics")]
pub(super) static LAST_WALKED: std::sync::Mutex<Walked> = std::sync::Mutex::new(Walked {
    steps: 0, touches: 0, refresh: 0, write: 0, title: 0, parts: 0, pairs: 0, largest: 0, named: 0, kept: 0,
});

#[derive(Default)]
pub(crate) struct CompactedSteps {
    pub(crate) refresh_spans: Vec<(Arc<Shadow>, usize, usize)>,
    pub(crate) gpu_writes: Vec<(Arc<Shadow>, usize, usize)>,
    pub(crate) blocking_indices: Vec<u32>,
    pub(crate) touches: Vec<Touch>,
    pub(crate) part0_unwatched: Vec<(Arc<Shadow>, usize, usize)>,
    pub(crate) has_title_barrier: bool,
    #[cfg(feature = "diagnostics")]
    pub(crate) walked: Walked,
}

impl CompactedSteps {
    pub(crate) fn clear(&mut self) {
        self.refresh_spans.clear();
        self.gpu_writes.clear();
        self.blocking_indices.clear();
        self.touches.clear();
        self.part0_unwatched.clear();
        self.has_title_barrier = false;
        #[cfg(feature = "diagnostics")]
        {
            self.walked = Walked::default();
        }
    }
}

#[derive(Clone, Copy)]
struct SegEntry {
    from: usize,
    to: usize,
    wrote: bool,
    late: bool,
}

/// Compacts `copies` into per-list deduplicated spans, GPU writes, blocking step
/// indices, and an algebraically equivalent `Touch` stream for [`parts`].
pub(super) fn compact_steps(copies: &[Step], out: &mut CompactedSteps) {
    out.clear();
    if copies.is_empty() {
        return;
    }
    let mut span_idx: super::FxHashMap<usize, usize> = super::FxHashMap::default();
    let mut first_events: Vec<(usize, bool)> = Vec::new();
    let mut by_ptr: super::FxHashMap<usize, SegEntry> = super::FxHashMap::default();
    let mut in_part0 = true;

    let flush_segment = |out: &mut CompactedSteps,
                         first_events: &mut Vec<(usize, bool)>,
                         by_ptr: &mut super::FxHashMap<usize, SegEntry>,
                         span_idx: &super::FxHashMap<usize, usize>,
                         in_part0: bool| {
        for &(key, first_was_write) in first_events.iter() {
            let e = by_ptr[&key];
            if first_was_write {
                out.touches.push(Touch::Write(key));
            } else {
                out.touches.push(Touch::Refresh(key, e.from, e.to));
                if in_part0 && e.from < e.to {
                    let shadow = &out.refresh_spans[span_idx[&key]].0;
                    if shadow.unwatched() && !shadow.carded() && !shadow.in_place() {
                        out.part0_unwatched.push((shadow.clone(), e.from, e.to));
                    }
                }
            }
        }
        for &(key, first_was_write) in first_events.iter() {
            let e = by_ptr[&key];
            if !first_was_write && e.wrote {
                out.touches.push(Touch::Write(key));
            }
            if e.late {
                out.touches.push(Touch::Refresh(key, 0, 0));
            }
        }
        first_events.clear();
        by_ptr.clear();
    };

    for (step_idx, step) in copies.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            out.walked.steps += 1;
        }
        match step {
            Step::Refresh(shadow, address, len) => {
                let key = Arc::as_ptr(shadow) as usize;
                let end = *address + *len;
                match span_idx.get(&key) {
                    Some(&idx) => {
                        let s = &mut out.refresh_spans[idx];
                        s.1 = s.1.min(*address);
                        s.2 = s.2.max(end);
                    }
                    None => {
                        span_idx.insert(key, out.refresh_spans.len());
                        out.refresh_spans.push((shadow.clone(), *address, end));
                    }
                }
                match by_ptr.get_mut(&key) {
                    Some(e) => {
                        if e.wrote {
                            e.late = true;
                        } else {
                            e.from = e.from.min(*address);
                            e.to = e.to.max(end);
                        }
                    }
                    None => {
                        by_ptr.insert(
                            key,
                            SegEntry {
                                from: *address,
                                to: end,
                                wrote: false,
                                late: false,
                            },
                        );
                        first_events.push((key, false));
                    }
                }
                #[cfg(feature = "diagnostics")]
                {
                    out.walked.touches += 1;
                    out.walked.refresh += 1;
                }
            }
            Step::GpuWrite(shadow, address, len) => {
                let key = Arc::as_ptr(shadow) as usize;
                out.gpu_writes.push((shadow.clone(), *address, *len));
                match by_ptr.get_mut(&key) {
                    Some(e) => e.wrote = true,
                    None => {
                        by_ptr.insert(
                            key,
                            SegEntry {
                                from: usize::MAX,
                                to: 0,
                                wrote: true,
                                late: false,
                            },
                        );
                        first_events.push((key, true));
                    }
                }
                #[cfg(feature = "diagnostics")]
                {
                    out.walked.touches += 1;
                    out.walked.write += 1;
                }
            }
            Step::Copy(..) | Step::Run(_) => {
                out.blocking_indices.push(step_idx as u32);
                flush_segment(out, &mut first_events, &mut by_ptr, &span_idx, in_part0);
                in_part0 = false;
                out.has_title_barrier = true;
                out.touches.push(Touch::Title);
                #[cfg(feature = "diagnostics")]
                {
                    out.walked.touches += 1;
                    out.walked.title += 1;
                }
            }
            Step::Fill(..) | Step::Texture(_) => {
                out.blocking_indices.push(step_idx as u32);
            }
            Step::Host(_) | Step::TextureHost(..) | Step::HeapPass(_) => {}
            #[cfg(feature = "diagnostics")]
            Step::Inspect(..) => {}
        }
    }
    flush_segment(out, &mut first_events, &mut by_ptr, &span_idx, in_part0);
}

/// Reads the steps of `runs`, in the order they will run.
pub(super) fn walk(runs: &[&HostList], keep: bool) -> Walk {
    if super::frontwide::prestage_on() {
        let mut copies: super::FxHashMap<usize, Arc<Shadow>> = super::FxHashMap::default();
        let mut touches = Vec::new();
        #[cfg(feature = "diagnostics")]
        let mut walked = Walked::default();
        for list in runs {
            let mut d = list.deferred();
            d.ensure_prep();
            touches.extend_from_slice(&d.prep.touches);
            if keep {
                for (shadow, _, _) in &d.prep.refresh_spans {
                    let key = Arc::as_ptr(shadow) as usize;
                    copies.entry(key).or_insert_with(|| shadow.clone());
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                walked.steps += d.prep.walked.steps;
                walked.touches += d.prep.walked.touches;
                walked.refresh += d.prep.walked.refresh;
                walked.write += d.prep.walked.write;
                walked.title += d.prep.walked.title;
            }
        }
        #[cfg(feature = "diagnostics")]
        if keep {
            walked.kept = copies.len() as u64;
        }
        let parts = parts(touches);
        #[cfg(feature = "diagnostics")]
        {
            walked.parts = parts.len() as u64;
            for part in &parts {
                walked.pairs += part.len() as u64;
                if !part.is_empty() {
                    walked.named += 1;
                }
                walked.largest = walked.largest.max(part.len() as u64);
            }
            *LAST_WALKED.lock().unwrap_or_else(|e| e.into_inner()) = walked;
        }
        return Walk { parts, copies };
    }
    let mut copies: super::FxHashMap<usize, Arc<Shadow>> = super::FxHashMap::default();
    let total_steps: usize = runs.iter().map(|l| l.deferred().copies.len()).sum();
    let mut touches = Vec::with_capacity(total_steps);
    #[cfg(feature = "diagnostics")]
    let mut walked = Walked::default();
    for list in runs {
        let mut last = 0;
        for step in &list.deferred().copies {
            #[cfg(feature = "diagnostics")]
            {
                walked.steps += 1;
            }
            touches.push(match step {
                Step::Refresh(shadow, address, len) => {
                    let key = Arc::as_ptr(shadow) as usize;
                    if keep && key != last {
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        last = key;
                        #[cfg(feature = "diagnostics")]
                        {
                            walked.kept += 1;
                        }
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        walked.touches += 1;
                        walked.refresh += 1;
                    }
                    Touch::Refresh(key, *address, *address + *len)
                }
                Step::GpuWrite(shadow, ..) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        walked.touches += 1;
                        walked.write += 1;
                    }
                    Touch::Write(Arc::as_ptr(shadow) as usize)
                }
                Step::Copy(..) | Step::Run(_) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        walked.touches += 1;
                        walked.title += 1;
                    }
                    Touch::Title
                }
                Step::Fill(..) | Step::Host(_) | Step::TextureHost(..) | Step::Texture(_) | Step::HeapPass(_) => continue,
                #[cfg(feature = "diagnostics")]
                Step::Inspect(..) => continue,
            });
        }
    }
    let parts = parts(touches);
    #[cfg(feature = "diagnostics")]
    {
        walked.parts = parts.len() as u64;
        for part in &parts {
            walked.pairs += part.len() as u64;
            if !part.is_empty() {
                walked.named += 1;
            }
            walked.largest = walked.largest.max(part.len() as u64);
        }
        *LAST_WALKED.lock().unwrap_or_else(|e| e.into_inner()) = walked;
    }
    Walk { parts, copies }
}

/// `VICTORY_FRONT_COUNT=1`: count the (copy, part) pairs for the frame line.
///
/// **Off by default, because it is not free.** `count` builds a `HashSet` of the
/// submission's view-memory copies and walks every pair: measured at 3.05-3.21 ms a
/// submission, ~12 % of the submitting thread's whole call, charged to the frame in every
/// diagnostics run. A timing build that leaves it on
/// measures part of its own probe, so it is opt-in from here on.
#[cfg(feature = "diagnostics")]
pub(super) fn count_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_FRONT_COUNT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("the submission's (copy, part) pairs are counted for the frame line (VICTORY_FRONT_COUNT=1)");
        }
        on
    })
}

/// Diagnostics: the frame line's (copy, part) pairs of a submission;
/// `views` are the copies (by address) its one asking found to be view
/// memory the guards hold.
#[cfg(feature = "diagnostics")]
pub(super) fn count(parts: &[Vec<PartCopy>], views: &[usize]) {
    use crate::copystat::{C, add};
    let views: std::collections::HashSet<usize> = views.iter().copied().collect();
    let (mut named, mut pairs, mut viewed, mut late) = (0, 0, 0, 0);
    for part in parts.iter().filter(|p| !p.is_empty()) {
        named += 1;
        for c in part {
            pairs += 1;
            viewed += u64::from(views.contains(&c.copy));
            late += u64::from(c.late);
        }
    }
    add(C::FrontParts, named);
    add(C::FrontPairs, pairs);
    add(C::FrontPairsViews, viewed);
    add(C::FrontPairsLate, late);
}

impl Batch {
    /// Before the steps of a submission: its parts as [`walk`] found them
    /// (with the copies kept), and the first part's copies brought up to
    /// date.
    pub(super) fn front_begin(&mut self, walk: Walk) {
        let Walk { parts, copies } = walk;
        self.front_parts = parts
            .into_iter()
            .rev()
            .map(|part| {
                part.into_iter()
                    .filter(PartCopy::ahead)
                    .filter_map(|c| Some((copies.get(&c.copy)?.clone(), c.from, c.to)))
                    .collect()
            })
            .collect();
        self.front_next();
    }

    /// At the start of the submission, and after each step that wrote title
    /// memory: the next part's copies brought up to date, each once over its
    /// span, and noted so that the part's refresh steps inside it are
    /// skipped ([`Batch::front_covers`]). A span inside what is up to date in
    /// the submission already, and not written by a step of ours since, is
    /// left alone.
    pub(super) fn front_next(&mut self) {
        self.front.clear();
        let Some(part) = self.front_parts.pop() else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            static TURN: AtomicU64 = AtomicU64::new(0);
            self.front_checked = check() && TURN.fetch_add(1, Relaxed).is_multiple_of(16);
            if self.front_checked {
                CHECKS[PARTS].fetch_add(1, Relaxed);
            }
        }
        let mut due = part;
        due.retain(|(shadow, from, to)| {
            let key = Arc::as_ptr(shadow) as usize;
            self.front.insert(key, (*from, *to));
            let kept = self.current.get(&key).is_some_and(|&(_, a, b)| a <= *from && *to <= b);
            #[cfg(feature = "diagnostics")]
            if kept {
                crate::copystat::add(crate::copystat::C::FrontKept, 1);
            }
            !kept
        });
        // One write-watch asking for the copies that lie close together, as
        // a flush makes (none while the submission's one asking stands).
        let ahead = due.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges = due.iter().filter(|r| !r.0.unwatched()).map(|r| (r.1, r.2));
            crate::watch::ask_ahead(ranges);
            let us = started.elapsed().as_micros() as u64;
            super::preparing(0, us);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::AskAheadUs, us);
            // 3b: this is what a Step::Copy's step timer was mostly paying for.
            #[cfg(feature = "diagnostics")]
            crate::timeline::front_part(
                crate::timeline::FRONT_ASK,
                started.elapsed().as_nanos() as u64,
            );
        } else {
            #[cfg(feature = "diagnostics")]
            crate::timeline::front_part(crate::timeline::FRONT_ASK, 0);
        }
        // VIcky (`VICTORY_FRONT_WIDE`, structural stage 4): on the wide
        // threads, what is left made in turn here.
        #[cfg(feature = "diagnostics")]
        let spread_began = std::time::Instant::now();
        let due = super::frontwide::spread(due, &mut self.current);
        #[cfg(feature = "diagnostics")]
        crate::timeline::front_part(
            crate::timeline::FRONT_SPREAD,
            spread_began.elapsed().as_nanos() as u64,
        );
        #[cfg(feature = "diagnostics")]
        let update_began = std::time::Instant::now();
        for (shadow, from, to) in due {
            Self::update(&shadow, from, to, #[cfg(feature = "diagnostics")] None, Refreshed::Front);
            Self::brought(&mut self.current, &shadow, from, to);
        }
        #[cfg(feature = "diagnostics")]
        crate::timeline::front_part(
            crate::timeline::FRONT_UPDATE,
            update_began.elapsed().as_nanos() as u64,
        );
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }

    /// Whether the refresh of `[address, address + len)` of `shadow`'s copy
    /// was brought up to date ahead of the part's steps (and is skipped). In
    /// a part being checked it is done again here, compared.
    pub(super) fn front_covers(&self, shadow: &Arc<Shadow>, address: usize, len: usize) -> bool {
        let Some(&(from, to)) = self.front.get(&(Arc::as_ptr(shadow) as usize)) else {
            return false;
        };
        if address < from || address + len > to {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if self.front_checked {
            check_at_step(shadow, address, len);
        }
        true
    }

    /// The submission's steps have all run: every part was met.
    pub(super) fn front_end(&mut self) {
        self.front.clear();
        if self.front_parts.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            if CHECKS[UNMET].fetch_add(1, Relaxed) < 4 {
                tracing::warn!(
                    left = self.front_parts.len(),
                    "VICTORY_REFRESH_FRONT: a submission's steps ended before all the parts its walk found were met"
                );
            }
        }
        self.front_parts.clear();
    }
}

/// Diagnostics (`VICTORY_REFRESH_FRONT_CHECK=1`), since the start: parts
/// checked, refresh steps done again at their place, bytes compared, bytes
/// that differed, steps that found any, and submissions whose parts were
/// not all met ([`Batch::front_end`]).
#[cfg(feature = "diagnostics")]
static CHECKS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
#[cfg(feature = "diagnostics")]
const PARTS: usize = 0;
#[cfg(feature = "diagnostics")]
const STEPS: usize = 1;
#[cfg(feature = "diagnostics")]
const COMPARED: usize = 2;
#[cfg(feature = "diagnostics")]
const DIFFERED: usize = 3;
#[cfg(feature = "diagnostics")]
const STEPS_DIFFERING: usize = 4;
#[cfg(feature = "diagnostics")]
const UNMET: usize = 5;

/// The most bytes of a refresh step compared ([`check_at_step`]).
#[cfg(feature = "diagnostics")]
const CHECK_MOST: usize = 256 << 10;

/// A refresh step the front covered, done again at its place: what the
/// update changed in the copy (title memory written since the front by the
/// title's other threads, which the next submission takes without the
/// switch too, or something the front missed).
#[cfg(feature = "diagnostics")]
fn check_at_step(shadow: &Shadow, address: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let (compared, differed) = shadow.update_compared(address, len, CHECK_MOST);
    CHECKS[STEPS].fetch_add(1, Relaxed);
    CHECKS[COMPARED].fetch_add(compared as u64, Relaxed);
    if differed > 0 {
        CHECKS[DIFFERED].fetch_add(differed as u64, Relaxed);
        let n = CHECKS[STEPS_DIFFERING].fetch_add(1, Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            tracing::info!(
                n,
                copy = shadow.id(),
                address = format_args!("{address:#x}"),
                len,
                differed,
                compared,
                "VICTORY_REFRESH_FRONT_CHECK: a refresh step done again at its place changed bytes the front had brought"
            );
        }
    }
}

/// The copies line's words on the check, if it is on.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_clause() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    if !check() {
        return String::new();
    }
    let c: Vec<u64> = CHECKS.iter().map(|a| a.load(Relaxed)).collect();
    format!(
        "; check since the start (VICTORY_REFRESH_FRONT_CHECK=1): {} parts, {} refresh steps done again at their \
         place, {:.1} MB compared, {} bytes differed in {} steps; {} submissions with parts not met",
        c[PARTS],
        c[STEPS],
        c[COMPARED] as f64 / 1e6,
        c[DIFFERED],
        c[STEPS_DIFFERING],
        c[UNMET],
    )
}

#[cfg(test)]
mod tests {
    use super::Touch::{Refresh, Title, Write};
    use super::{PartCopy, parts};

    fn copy(copy: usize, from: usize, to: usize, late: bool) -> PartCopy {
        PartCopy { copy, from, to, late }
    }

    #[test]
    fn a_part_brings_each_copy_up_to_its_first_write_by_shaders() {
        let found = parts([
            Refresh(1, 10, 20),
            Refresh(1, 12, 25),
            Refresh(2, 0, 5),
            Write(1),
            // After the part gave copy 1 to shaders: left to the batch.
            Refresh(1, 0, 100),
            Refresh(2, 30, 40),
            Write(2),
            Refresh(1, 200, 300),
        ]);
        assert_eq!(found, [vec![copy(1, 10, 25, true), copy(2, 0, 40, false)]]);
    }

    #[test]
    fn a_step_that_writes_title_memory_starts_a_part() {
        let found = parts([
            Refresh(1, 10, 20),
            Write(1),
            Title,
            // The next part is brought up to date again, its own way.
            Refresh(1, 30, 40),
            Refresh(1, 0, 5),
            Title,
            Title,
            Write(3),
            Refresh(3, 1, 2),
            Refresh(4, 7, 9),
        ]);
        assert_eq!(
            found,
            [
                vec![copy(1, 10, 20, false)],
                vec![copy(1, 0, 40, false)],
                vec![],
                // Copy 3 was given to shaders before any refresh: nothing of it ahead.
                vec![copy(3, usize::MAX, 0, true), copy(4, 7, 9, false)],
            ]
        );
    }

    #[test]
    fn copies_only_written_are_left_out_and_order_is_kept() {
        let found = parts([Write(9), Refresh(5, 0, 1), Refresh(3, 4, 6), Refresh(5, 8, 9), Write(7)]);
        assert_eq!(found, [vec![copy(5, 0, 9, false), copy(3, 4, 6, false)]]);
        assert_eq!(parts([]), [Vec::<PartCopy>::new()]);
    }

    #[test]
    fn the_span_ahead_covers_every_refresh_before_the_first_write() {
        // Whatever the order, each refresh before its copy's first write in
        // the part lies inside the span ahead, and each one after it is
        // marked late (so nothing is skipped that was not brought ahead).
        let steps = [
            Refresh(1, 50, 60),
            Refresh(2, 5, 6),
            Refresh(1, 0, 10),
            Refresh(2, 100, 200),
            Write(2),
            Refresh(1, 70, 80),
            Refresh(2, 0, 1),
            Write(1),
            Refresh(1, 90, 95),
        ];
        let found = parts(steps);
        let mut given = std::collections::HashSet::new();
        for step in steps {
            match step {
                Refresh(c, from, to) => {
                    let p = found[0].iter().find(|p| p.copy == c).unwrap();
                    if given.contains(&c) {
                        assert!(p.late);
                    } else {
                        assert!(p.from <= from && to <= p.to);
                    }
                }
                Write(c) => {
                    given.insert(c);
                }
                Title => unreachable!(),
            }
        }
    }

    #[test]
    fn compacted_segments_preserve_parts_across_multi_list_submissions() {
        let mut seed = 0x9e37_79b9u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..300 {
            let n_lists = 1 + (rng() as usize % 5);
            let mut raw_all = Vec::new();
            let mut comp_all = Vec::new();
            for _ in 0..n_lists {
                let n_steps = rng() as usize % 40;
                let mut first_events: Vec<(usize, bool)> = Vec::new();
                let mut by_ptr: super::super::FxHashMap<usize, super::SegEntry> = Default::default();
                let flush = |out: &mut Vec<super::Touch>,
                             fe: &mut Vec<(usize, bool)>,
                             bp: &mut super::super::FxHashMap<usize, super::SegEntry>| {
                    for &(k, fw) in fe.iter() {
                        let e = bp[&k];
                        out.push(if fw { Write(k) } else { Refresh(k, e.from, e.to) });
                    }
                    for &(k, fw) in fe.iter() {
                        let e = bp[&k];
                        if !fw && e.wrote {
                            out.push(Write(k));
                        }
                        if e.late {
                            out.push(Refresh(k, 0, 0));
                        }
                    }
                    fe.clear();
                    bp.clear();
                };
                for _ in 0..n_steps {
                    let kind = rng() % 10;
                    let key = 1 + (rng() as usize % 6);
                    if kind < 6 {
                        let a = (rng() as usize) % 200;
                        let b = a + ((rng() as usize) % 50);
                        raw_all.push(Refresh(key, a, b));
                        match by_ptr.get_mut(&key) {
                            Some(e) => {
                                if e.wrote {
                                    e.late = true;
                                } else {
                                    e.from = e.from.min(a);
                                    e.to = e.to.max(b);
                                }
                            }
                            None => {
                                by_ptr.insert(key, super::SegEntry { from: a, to: b, wrote: false, late: false });
                                first_events.push((key, false));
                            }
                        }
                    } else if kind < 9 {
                        raw_all.push(Write(key));
                        match by_ptr.get_mut(&key) {
                            Some(e) => e.wrote = true,
                            None => {
                                by_ptr.insert(key, super::SegEntry { from: usize::MAX, to: 0, wrote: true, late: false });
                                first_events.push((key, true));
                            }
                        }
                    } else {
                        raw_all.push(Title);
                        flush(&mut comp_all, &mut first_events, &mut by_ptr);
                        comp_all.push(Title);
                    }
                }
                flush(&mut comp_all, &mut first_events, &mut by_ptr);
            }
            assert_eq!(parts(comp_all), parts(raw_all), "mismatch in round {round}");
        }
    }
}
