//! VIcky (`VICTORY_WINDOW_RUNS=1`, H2b stage 1; off by default, a switch for
//! whole runs): a window of title memory outside buffers is the run of
//! mapped pages around its ask, cut to the ask's 4 MiB cell and to 64 KiB,
//! instead of the whole cell .
//!
//! Why: the windows lie over the title's page-pool views, with holes. About
//! 40 % of their bytes were never copied (HB0: 5.4-5.7 GB of 9.0 GB), most
//! likely the unmapped pages of their cells.
//!
//! The rules ([`taken`], [`window_for`], [`outgrown_by`], [`overlapped`]):
//! - An ask takes a window that is there if one holds it. An ask without a
//!   length (a root view: it reads from its address on, to wherever the
//!   data ends) takes only a window that is not outgrown; an ask with a
//!   length takes any that holds all of it (a descriptor slot's the oldest,
//!   so the pass that brings the slot's copy up to date finds what the slot
//!   found; a draw's the newest kind first).
//! - Else it makes one: the run of title views holding its first byte, in
//!   its cell, on 64 KiB. An ask with a length that goes past that run (a
//!   hole inside it) is widened to the end of the run its last byte lies in.
//!   Whatever lies in the way stops nothing: the windows not outgrown that
//!   the new one lies over are outgrown from then on.
//! - Never past its window: a window ends where its cell ends, or where no
//!   page is mapped (the run's end; checked with the kernel that no memory
//!   of another kind is readable there). When the title later maps pages
//!   right behind a window ([`super::title_mapped`]), the window is outgrown:
//!   asks without a length take it no more, and the next one makes the
//!   window of the joined run. The old window replaces the run when unsure:
//!   an ask across a cell line, a first byte in no title view, memory
//!   readable past the run (each counted).
//! - Root constant buffer views ask for 64 KiB (what one reads at most), cut
//!   at the cell's end, instead of one byte: a constant buffer near the end
//!   of its run then gets a window that holds all of it
//!   ([`super::find_constants`]).
//!
//! shortcut: a window outgrown stays for the asks with a length that hold
//! it, and for what holds it already (lists, slots), until the sweep lets
//! it go; the joined window lies over it meanwhile ("lie over" on the
//! memory line). A list recorded before the title mapped pages behind its
//! window and run after it wrote there would read past the window: a draw
//! of memory not mapped when it was recorded.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::{LOOSE, Shadow, WINDOW};

/// The pieces windows are cut on.
pub(super) const GRAIN: u64 = 64 << 10;

/// What a root constant buffer view reads at most: 4,096 constants of 16
/// bytes.
pub(super) const CONSTANTS: u64 = 64 << 10;

/// Whether windows are cut to their mapped runs (`VICTORY_WINDOW_RUNS=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_WINDOW_RUNS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "windows of title memory outside buffers are the mapped runs around their asks, cut to their 4 MiB cell \
                 (VICTORY_WINDOW_RUNS=1; VICTORY_WINDOW_TAILS and VICTORY_WINDOW_KB do nothing with it)"
            );
        }
        on
    })
}

/// How a window was made, for the counts ([`MADE`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Made {
    /// The mapped run around the ask.
    Run = 0,
    /// An ask with a length that went past its run: widened over the hole
    /// to the end of the run its last byte is in (or its own end).
    Widened,
    /// The old window (whole cells): the ask crosses a cell line.
    Crosses,
    /// The old window: the ask's first byte is in no title view.
    NotViews,
    /// The old window: memory past the run reads, though no view is there.
    MappedPast,
}

/// Since the start: windows made by [`Made`]; windows outgrown by a
/// mapping behind them; windows lain over by a window made later (outgrown
/// then too); outgrown windows whose run was theirs again (taken again);
/// root constant buffer views asked for as 64 KiB.
pub(super) static MADE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(super) static OUTGROWN: AtomicU64 = AtomicU64::new(0);
pub(super) static LAIN_OVER: AtomicU64 = AtomicU64::new(0);
pub(super) static TAKEN_AGAIN: AtomicU64 = AtomicU64::new(0);
pub(super) static CONSTANT_ASKS: AtomicU64 = AtomicU64::new(0);

/// The longest window made so far: how far below an ask the windows that
/// may hold it begin (the old windows of asks across cell lines are longer
/// than a cell).
static LONGEST: AtomicU64 = AtomicU64::new(WINDOW);

/// Mappings of title memory (from, to) not yet looked at for windows they
/// outgrow ([`settle`]), and how many came since the last look.
static PENDING: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static PENDING_N: AtomicU64 = AtomicU64::new(0);

/// A window as the choice sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Seen {
    pub(super) start: u64,
    pub(super) len: u64,
    /// Its copy's number: lower is older.
    pub(super) id: u64,
    pub(super) outgrown: bool,
}

/// Of `windows`, the one an ask of `[address, end)` takes, if any:
/// - without a length (`unsized_ask`): the oldest that holds `address` and
///   is not outgrown;
/// - with a length, for an ask that may take any (`any`: a draw's, which
///   binds the copy it found and brings that one up to date): the oldest
///   not outgrown that holds all of it, else the oldest that does;
/// - with a length otherwise (a descriptor slot's: the pass over the heap
///   must find what the slot found): the oldest that holds all of it,
///   outgrown or not. Windows only come later, so it stays the answer for
///   as long as it lives (a slot keeps it alive).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn taken(windows: impl Iterator<Item = Seen>, address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<(u64, u64)> {
    taken_with_reach(windows, address, end, unsized_ask, any, 0)
}

pub(super) fn taken_with_reach(
    windows: impl Iterator<Item = Seen>,
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    reach: u64,
) -> Option<(u64, u64)> {
    let ask_cell = address & !(WINDOW - 1);
    let horizon = ask_cell + WINDOW + reach;
    let (mut fresh, mut oldest): (Option<Seen>, Option<Seen>) = (None, None);
    for w in windows {
        let stop = w.start + w.len;
        let holds = w.start <= address
            && if unsized_ask {
                address < stop && (w.start >= ask_cell || stop >= horizon)
            } else {
                end <= stop
            };
        if !holds {
            continue;
        }
        if !w.outgrown && fresh.is_none_or(|f| w.id < f.id) {
            fresh = Some(w);
        }
        if oldest.is_none_or(|o| w.id < o.id) {
            oldest = Some(w);
        }
    }
    let pick = match (unsized_ask, any) {
        (true, _) => fresh,
        (false, true) => fresh.or(oldest),
        (false, false) => oldest,
    };
    pick.map(|w| (w.start, w.len))
}

/// The window (start, bytes) an ask of `[address, end)` makes, and how.
/// `run(at, lo, hi)`: the run of title views holding `at`, cut to `[lo,
/// hi)` (`crate::inplace::mapped_run`); `readable(at)`: whether the page at
/// `at` reads at all (`crate::host::readable`).
///
/// The window's end is the cell's end, or a page no view shows and that
/// does not read: what reads on from an ask inside it meets no data of
/// the title's before the window ends.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn window_for(
    address: u64,
    end: u64,
    unsized_ask: bool,
    run: impl Fn(u64, u64, u64) -> Option<(u64, u64)>,
    readable: impl Fn(u64) -> bool,
) -> ((u64, u64), Made) {
    window_for_reach(address, end, unsized_ask, 0, run, readable)
}

pub(super) fn window_for_reach(
    address: u64,
    end: u64,
    unsized_ask: bool,
    reach: u64,
    run: impl Fn(u64, u64, u64) -> Option<(u64, u64)>,
    readable: impl Fn(u64) -> bool,
) -> ((u64, u64), Made) {
    let cell = address & !(WINDOW - 1);
    let top = cell + WINDOW;
    let horizon = top + reach;
    if end > top {
        return (super::window_of(address, end, WINDOW), Made::Crosses);
    }
    let old = || (cell, WINDOW + reach);
    let Some((from, to)) = run(address, cell, horizon) else {
        return (old(), Made::NotViews);
    };
    let (mut to, mut made) = (to, Made::Run);
    if !unsized_ask && end > to {
        made = Made::Widened;
        to = run(end - 1, cell, horizon).map_or(end, |(_, r)| r.max(end));
    }
    let mut stop = to.next_multiple_of(GRAIN).min(horizon);
    // Cut up to 64 KiB, the end may have met the next run: on to its end.
    if stop < horizon
        && let Some((_, r)) = run(stop, cell, horizon)
    {
        stop = r.next_multiple_of(GRAIN).min(horizon);
    }
    if stop < horizon && readable(stop) {
        return (old(), Made::MappedPast);
    }
    let start = from & !(GRAIN - 1);
    ((start, stop - start), made)
}

/// Of `windows`, those a mapping of `[at, to)` outgrows: windows not
/// outgrown yet whose end lies in it (the page right behind them shows
/// something now), not those that already reached their cell's `WINDOW + reach`
/// horizon.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn outgrown_by(windows: impl Iterator<Item = Seen>, at: u64, to: u64) -> impl Iterator<Item = Seen> {
    outgrown_by_reach(windows, at, to, 0)
}

pub(super) fn outgrown_by_reach(
    windows: impl Iterator<Item = Seen>,
    at: u64,
    to: u64,
    reach: u64,
) -> impl Iterator<Item = Seen> {
    windows.filter(move |w| {
        let stop = w.start + w.len;
        let horizon = (w.start & !(WINDOW - 1)) + WINDOW + reach;
        !w.outgrown && (at..to).contains(&stop) && stop < horizon
    })
}

/// Of `windows`, those not outgrown that a window `(start, len)` made now
/// lies over, but not one of that very span.
pub(super) fn overlapped(windows: impl Iterator<Item = Seen>, start: u64, len: u64) -> impl Iterator<Item = Seen> {
    windows.filter(move |w| !w.outgrown && (w.start, w.len) != (start, len) && w.start < start + len && start < w.start + w.len)
}

/// The title mapped `[at, at + len)`: windows ending in it are outgrown at
/// the next lookup ([`settle`]). Called by the runtime's mapping, before
/// the title can write there; nothing with the switch off.
pub(crate) fn mapped(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let (from, to) = (at as u64, at as u64 + len as u64);
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    match pending.last_mut() {
        // One mapping right after the one before: one range.
        Some(last) if last.1 == from => last.1 = to,
        _ => pending.push((from, to)),
    }
    // Under the lock, as `settle` clears it.
    PENDING_N.fetch_add(1, Ordering::SeqCst);
}

/// The windows of `map` that begin from `lo` up to `hi` (included), as
/// [`Seen`].
fn seen(map: &std::collections::BTreeMap<(u64, u64), Arc<Shadow>>, lo: u64, hi: u64) -> impl Iterator<Item = Seen> + '_ {
    map.range((lo, 0)..=(hi, u64::MAX)).map(|(&(start, len), s)| Seen { start, len, id: s.id, outgrown: s.outgrown.load(Ordering::Relaxed) })
}

/// The cell lines below `address`'s cell down to `longest` below
/// `address`: where an old window of whole cells that holds `address` may
/// begin (no other window reaches past its cell).
fn lines_below(address: u64, longest: u64) -> impl Iterator<Item = u64> {
    let cell = address & !(WINDOW - 1);
    let lowest = address.saturating_sub(longest);
    (1..).map_while(move |k: u64| cell.checked_sub(k * WINDOW).filter(|&line| line >= lowest))
}

/// The windows of `map` that may hold `address`: those that begin in its
/// cell at or below it, and those that begin exactly on a cell line below
/// it, as far down as the longest window made reaches. Run windows stay in
/// their cell; only the old windows of whole cells (asks across a cell
/// line) are longer, and they begin on a cell line: a few lookups instead of
/// a walk over every window below.
fn holding(map: &std::collections::BTreeMap<(u64, u64), Arc<Shadow>>, address: u64) -> impl Iterator<Item = Seen> + '_ {
    let cell = address & !(WINDOW - 1);
    seen(map, cell, address).chain(lines_below(address, LONGEST.load(Ordering::Relaxed)).flat_map(move |line| seen(map, line, line)))
}

/// Marks the windows of `map` the mappings since the last look outgrow.
/// Under the table's lock (read is enough: the marks are atomic), before
/// any choice: an ask after a mapping sees what it outgrew. The count is
/// cleared under the mappings' lock once the marks are made, so a reader on
/// another stripe that finds it cleared finds the marks too, and one that
/// does not waits here for them.
fn settle(map: &std::collections::BTreeMap<(u64, u64), Arc<Shadow>>) {
    if PENDING_N.load(Ordering::SeqCst) == 0 {
        return;
    }
    let reach = super::reach();
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for (from, to) in pending.drain(..) {
        let found: Vec<Seen> =
            outgrown_by_reach(seen(map, from.saturating_sub(WINDOW + reach), to), from, to, reach).collect();
        for w in found {
            if let Some(s) = map.get(&(w.start, w.len))
                && !s.outgrown.swap(true, Ordering::SeqCst)
            {
                OUTGROWN.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    PENDING_N.store(0, Ordering::SeqCst);
}

/// [`super::loose`] with the switch on: the window of an ask of `[address,
/// end)`, taken or made.
pub(super) fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let reach = super::reach();
    let cell = address & !(WINDOW - 1);
    let map = LOOSE.read(super::striped());
    settle(&map);
    if let Some(key) = taken_with_reach(holding(&map, address), address, end, unsized_ask, any, reach)
        && let Some(shadow) = map.get(&key)
    {
        super::note_ask(shadow, address, end, unsized_ask);
        return Some(shadow.clone());
    }
    let mut map = map.upgrade(super::stripes_set());
    super::bump_map_epoch();
    settle(&map);
    if let Some(key) = taken_with_reach(holding(&map, address), address, end, unsized_ask, any, reach)
        && let Some(shadow) = map.get(&key)
    {
        super::note_ask(shadow, address, end, unsized_ask);
        return Some(shadow.clone());
    }
    let ((start, len), made) = window_for_reach(
        address,
        end,
        unsized_ask,
        reach,
        crate::inplace::mapped_run,
        |at| crate::host::readable(at as usize),
    );
    MADE[made as usize].fetch_add(1, Ordering::Relaxed);
    // What the new window lies over in its cell is outgrown from now on: asks
    // without a length take the new one, without disturbing adjacent cells.
    let longest = LONGEST.fetch_max(len, Ordering::Relaxed).max(len);
    let over_lo = if made == Made::Crosses { start.saturating_sub(longest) } else { cell };
    let over_hi = if made == Made::Crosses { start + len - 1 } else { (start + len - 1).min(cell + WINDOW - 1) };
    let over: Vec<Seen> = overlapped(seen(&map, over_lo, over_hi), start, len).collect();
    for w in over {
        if let Some(s) = map.get(&(w.start, w.len))
            && !s.outgrown.swap(true, Ordering::Relaxed)
        {
            LAIN_OVER.fetch_add(1, Ordering::Relaxed);
        }
    }
    // The very span there already: outgrown (it would have been taken
    // otherwise), and its run is that span again (the pages behind it went).
    if let Some(shadow) = map.get(&(start, len)) {
        if shadow.outgrown.swap(false, Ordering::Relaxed) {
            TAKEN_AGAIN.fetch_add(1, Ordering::Relaxed);
        }
        super::note_ask(shadow, address, end, unsized_ask);
        return Some(shadow.clone());
    }
    super::make_window(&mut map, start, len, address, end, unsized_ask)
}

/// For the memory lines: the counts since the start, and the outgrown
/// windows a second since the last line.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(windows_bytes: u64, cover: impl FnOnce() -> u64) -> Option<String> {
    static LAST: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);
    if !on() {
        return None;
    }
    let outgrown = OUTGROWN.load(Ordering::Relaxed);
    let rate = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        let rate = last.map_or(0.0, |(at, n)| (outgrown - n) as f64 / now.duration_since(at).as_secs_f64().max(1e-3));
        *last = Some((now, outgrown));
        rate
    };
    let made: Vec<u64> = MADE.iter().map(|m| m.load(Ordering::Relaxed)).collect();
    let cover = cover();
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    Some(format!(
        "memory, window runs (VICTORY_WINDOW_RUNS=1, reach {} KiB): since the start {} windows made as mapped runs, {} of asks \
         with a length widened over a hole; old windows {} across a cell line, {} over no view, {} with memory readable past the run; \
         outgrown {outgrown} ({rate:.2} a second since the last line), lain over by a newer window {}, taken again {}; root CBV \
         asks of 64 KiB {}; now {:.0} MB of windows over {:.0} MB of title memory ({:.0} MB lie over another)",
        super::reach() >> 10,
        made[Made::Run as usize],
        made[Made::Widened as usize],
        made[Made::Crosses as usize],
        made[Made::NotViews as usize],
        made[Made::MappedPast as usize],
        LAIN_OVER.load(Ordering::Relaxed),
        TAKEN_AGAIN.load(Ordering::Relaxed),
        CONSTANT_ASKS.load(Ordering::Relaxed),
        mb(windows_bytes),
        mb(cover),
        mb(windows_bytes.saturating_sub(cover)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    const K: u64 = 64 << 10;
    /// A cell of title memory for the tests.
    const CELL: u64 = 0x7_1200_0000;

    /// Title views: (address, bytes), section 1 at the address's offset.
    fn views(spans: &[(u64, u64)]) -> BTreeMap<usize, (usize, usize, u64)> {
        spans.iter().map(|&(at, n)| (at as usize, (n as usize, 1, at))).collect()
    }

    fn run_of(v: &BTreeMap<usize, (usize, usize, u64)>) -> impl Fn(u64, u64, u64) -> Option<(u64, u64)> + '_ {
        |at, lo, hi| crate::inplace::run_in(v, at as usize, lo as usize, hi as usize).map(|(s, e)| (s as u64, e as u64))
    }

    /// Readable where a view is, as with no memory of another kind.
    fn readable_of(v: &BTreeMap<usize, (usize, usize, u64)>) -> impl Fn(u64) -> bool + '_ {
        |at| crate::inplace::run_in(v, at as usize, 0, usize::MAX).is_some()
    }

    fn win(start: u64, len: u64, id: u64, outgrown: bool) -> Seen {
        Seen { start, len, id, outgrown }
    }

    /// A window is the run around its ask, cut at the holes, to its cell
    /// and to 64 KiB.
    #[test]
    fn a_window_is_the_mapped_run_around_its_ask() {
        // Pages 0-5 of the cell mapped (0-1 by a view that begins in the
        // cell below), 7 alone, 9-10; the next cell's first page too (the
        // window stays in its cell).
        let v = views(&[(CELL - 4 * K, 6 * K), (CELL + 2 * K, 4 * K), (CELL + 7 * K, K), (CELL + 9 * K, 2 * K), (CELL + WINDOW, K)]);
        let (run, readable) = (run_of(&v), readable_of(&v));
        // Without a length, in the first run: that run only.
        assert_eq!(window_for(CELL + 3 * K + 5, CELL + 3 * K + 6, true, &run, &readable), ((CELL, 6 * K), Made::Run));
        // The view below the cell reaches into it: cut at the cell's line.
        let v2 = views(&[(CELL - 4 * K, 8 * K)]);
        assert_eq!(window_for(CELL + K, CELL + K + 1, true, run_of(&v2), readable_of(&v2)), ((CELL, 4 * K), Made::Run));
        // With a length inside the run: the run.
        assert_eq!(window_for(CELL + 9 * K, CELL + 10 * K, false, &run, &readable), ((CELL + 9 * K, 2 * K), Made::Run));
        // A page alone.
        assert_eq!(window_for(CELL + 7 * K + 8, CELL + 7 * K + 9, true, &run, &readable), ((CELL + 7 * K, K), Made::Run));
        // A run that ends on the cell's line ends the window there.
        let v3 = views(&[(CELL + WINDOW - 2 * K, 3 * K)]);
        assert_eq!(
            window_for(CELL + WINDOW - K, CELL + WINDOW - K + 1, true, run_of(&v3), readable_of(&v3)),
            ((CELL + WINDOW - 2 * K, 2 * K), Made::Run)
        );
    }

    /// An ask with a length over a hole is widened to the run its last
    /// byte is in, or to its own end on 64 KiB; never to a mapped page.
    #[test]
    fn an_ask_over_a_hole_is_widened() {
        let v = views(&[(CELL + 2 * K, 4 * K), (CELL + 7 * K, K), (CELL + 9 * K, 2 * K)]);
        let (run, readable) = (run_of(&v), readable_of(&v));
        // From run one into the page alone: up to that page's end.
        assert_eq!(window_for(CELL + 5 * K, CELL + 7 * K + 16, false, &run, &readable), ((CELL + 2 * K, 6 * K), Made::Widened));
        // Ending in the hole after run three: up to its own end on 64 KiB
        // (page 11 is not mapped, nor page 12).
        assert_eq!(window_for(CELL + 9 * K, CELL + 11 * K + 4, false, &run, &readable), ((CELL + 9 * K, 3 * K), Made::Widened));
        // Ending in page 8, the hole before run three: its 64 KiB step is
        // where run three begins, so the window takes run three as well.
        assert_eq!(window_for(CELL + 7 * K, CELL + 8 * K + 4, false, &run, &readable), ((CELL + 7 * K, 4 * K), Made::Widened));
        // The same with a page of its own before the next run.
        let v2 = views(&[(CELL + 2 * K, K), (CELL + 4 * K, 2 * K)]);
        assert_eq!(
            window_for(CELL + 2 * K, CELL + 3 * K + 8, false, run_of(&v2), readable_of(&v2)),
            ((CELL + 2 * K, 4 * K), Made::Widened)
        );
        // A root constant buffer view near its run's end: 64 KiB asked, the
        // window holds all of it, on to the end of the page alone its 64
        // KiB step meets (and ends where nothing is mapped).
        let cbv = CELL + 6 * K - 256;
        let ((start, len), made) = window_for(cbv, cbv + CONSTANTS, false, &run, &readable);
        assert_eq!((start, len, made), (CELL + 2 * K, 6 * K, Made::Widened));
        assert!(start + len >= cbv + CONSTANTS);
        assert!(!readable(start + len), "nothing mapped right behind it");
    }

    /// The old window when unsure: across a cell line, over no view, or
    /// with memory that reads past the run.
    #[test]
    fn the_old_window_when_unsure() {
        let v = views(&[(CELL + 2 * K, 4 * K)]);
        let run = run_of(&v);
        let never = |_: u64| false;
        // Across the cell's line.
        let at = CELL + WINDOW - 16;
        assert_eq!(window_for(at, at + 64, false, &run, never), (super::super::window_of(at, at + 64, WINDOW), Made::Crosses));
        assert_eq!(window_for(at, at + 64, false, &run, never).0, (CELL, 2 * WINDOW));
        // Over no view.
        assert_eq!(window_for(CELL + 9 * K, CELL + 9 * K + 1, true, &run, never), ((CELL, WINDOW), Made::NotViews));
        // Readable past the run (private memory there): the whole cell.
        assert_eq!(window_for(CELL + 3 * K, CELL + 3 * K + 1, true, &run, |_| true), ((CELL, WINDOW), Made::MappedPast));
    }

    /// An ask without a length takes only a window that is not outgrown; a
    /// slot's ask the oldest that holds it; a draw's one not outgrown first.
    #[test]
    fn which_window_an_ask_takes() {
        let old = win(CELL, 2 * K, 5, true);
        let joined = win(CELL, 4 * K, 9, false);
        let next = win(CELL + 6 * K, 2 * K, 7, false);
        let all = [old, joined, next];
        let at = CELL + K;
        assert_eq!(taken(all.into_iter(), at, at + 1, true, false), Some((CELL, 4 * K)), "without a length: not outgrown");
        assert_eq!(taken([old].into_iter(), at, at + 1, true, false), None, "only an outgrown one: make the joined one");
        assert_eq!(taken(all.into_iter(), at, at + 16, false, false), Some((CELL, 2 * K)), "a slot's: the oldest");
        assert_eq!(taken(all.into_iter(), at, at + 16, false, true), Some((CELL, 4 * K)), "a draw's: not outgrown first");
        assert_eq!(taken([old].into_iter(), at, at + 16, false, true), Some((CELL, 2 * K)), "a draw's: else the oldest");
        // A range only part of which a window holds is not held by it.
        assert_eq!(taken(all.into_iter(), CELL + 3 * K, CELL + 5 * K, false, true), None);
        // Without a length, an address past every window's end.
        assert_eq!(taken(all.into_iter(), CELL + 5 * K, CELL + 5 * K + 1, true, true), None);
    }

    /// A mapping right behind a window outgrows it; one that leaves a hole,
    /// lies inside it, or follows a window ending on a cell line does not.
    #[test]
    fn mappings_behind_a_window_outgrow_it() {
        let a = win(CELL, 2 * K, 1, false);
        let whole = win(CELL + WINDOW, WINDOW, 2, false);
        let done = win(CELL + 4 * K, K, 3, true);
        let all = [a, whole, done];
        let hit = |at: u64, to: u64| outgrown_by(all.into_iter(), at, to).map(|w| w.id).collect::<Vec<_>>();
        assert_eq!(hit(CELL + 2 * K, CELL + 3 * K), [1], "right behind");
        assert_eq!(hit(CELL + K, CELL + 3 * K), [1], "over its end");
        assert!(hit(CELL + 3 * K, CELL + 4 * K).is_empty(), "a hole between");
        assert!(hit(CELL, CELL + K).is_empty(), "inside it");
        assert!(hit(CELL + 2 * WINDOW, CELL + 2 * WINDOW + K).is_empty(), "behind a cell line");
        assert!(hit(CELL + 5 * K, CELL + 6 * K).is_empty(), "outgrown already");
    }

    /// The cell lines an old window holding an address may begin on: the
    /// cells below its own, as far as the longest window reaches.
    #[test]
    fn old_windows_are_looked_for_on_the_cell_lines_below() {
        let at = CELL + 5 * K;
        assert!(lines_below(at, WINDOW).collect::<Vec<_>>().is_empty(), "a cell long: none below");
        assert_eq!(lines_below(at, 2 * WINDOW).collect::<Vec<_>>(), [CELL - WINDOW]);
        assert_eq!(lines_below(at, 3 * WINDOW + 5 * K).collect::<Vec<_>>(), [CELL - WINDOW, CELL - 2 * WINDOW, CELL - 3 * WINDOW]);
        // Near address 0: no line below 0.
        assert_eq!(lines_below(WINDOW + 8, 16 * WINDOW).collect::<Vec<_>>(), [0]);
        assert!(lines_below(8, 16 * WINDOW).next().is_none());
    }

    /// A window made lies over the windows not outgrown it overlaps, not
    /// over those beside it nor its own span.
    #[test]
    fn a_new_window_lies_over_what_it_overlaps() {
        let all = [win(CELL, 2 * K, 1, false), win(CELL + 2 * K, 2 * K, 2, false), win(CELL + K, K, 3, true), win(CELL, 4 * K, 4, false)];
        let over: Vec<u64> = overlapped(all.into_iter(), CELL, 4 * K).map(|w| w.id).collect();
        assert_eq!(over, [1, 2]);
        let beside: Vec<u64> = overlapped(all.into_iter(), CELL + 4 * K, K).map(|w| w.id).collect();
        assert!(beside.is_empty());
    }

    /// A long walk of mappings, unmappings and asks in one cell, with the
    /// rules as `loose` applies them: an ask without a length never gets a
    /// window that a mapped page lies right behind (it would read past its
    /// end), an ask with a length always gets one that holds it, and the
    /// windows not outgrown never overlap.
    #[test]
    fn no_read_runs_past_its_window() {
        let pages = WINDOW / K;
        let mut mapped = vec![false; pages as usize];
        let mut windows: Vec<Seen> = Vec::new();
        let mut next_id = 1;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rand = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let (mut made, mut outgrown) = (0, 0);
        for _ in 0..8_000 {
            let v = views(
                &(0..pages)
                    .filter(|&p| mapped[p as usize])
                    .map(|p| (CELL + p * K, K))
                    .collect::<Vec<_>>(),
            );
            match rand(10) {
                // Map a few pages: the windows they outgrow are outgrown.
                0..=2 => {
                    let (from, n) = (rand(pages), 1 + rand(6));
                    let to = (from + n).min(pages);
                    for p in from..to {
                        mapped[p as usize] = true;
                    }
                    let hit: Vec<u64> = outgrown_by(windows.clone().into_iter(), CELL + from * K, CELL + to * K).map(|w| w.id).collect();
                    for w in windows.iter_mut().filter(|w| hit.contains(&w.id)) {
                        w.outgrown = true;
                        outgrown += 1;
                    }
                }
                // Unmap a few.
                3 => {
                    let (from, n) = (rand(pages), 1 + rand(4));
                    for p in from..(from + n).min(pages) {
                        mapped[p as usize] = false;
                    }
                }
                // The sweep lets go of some (idle, held by nothing).
                4 => windows.retain(|_| rand(4) != 0),
                // An ask, with or without a length, of a mapped page.
                _ => {
                    let page = rand(pages);
                    if !mapped[page as usize] {
                        continue;
                    }
                    let unsized_ask = rand(2) == 0;
                    let address = CELL + page * K + rand(K);
                    let end = if unsized_ask { address + 1 } else { (address + 1 + rand(3 * K)).min(CELL + WINDOW) };
                    let any = rand(2) == 0;
                    let key = match taken(windows.clone().into_iter(), address, end, unsized_ask, any) {
                        Some(key) => key,
                        None => {
                            let (key, how) = window_for(address, end, unsized_ask, run_of(&v), readable_of(&v));
                            assert!(how == Made::Run || how == Made::Widened, "{how:?}");
                            let over: Vec<u64> = overlapped(windows.clone().into_iter(), key.0, key.1).map(|w| w.id).collect();
                            for w in windows.iter_mut().filter(|w| over.contains(&w.id)) {
                                w.outgrown = true;
                            }
                            match windows.iter_mut().find(|w| (w.start, w.len) == key) {
                                Some(w) => w.outgrown = false,
                                None => {
                                    windows.push(win(key.0, key.1, next_id, false));
                                    next_id += 1;
                                    made += 1;
                                }
                            }
                            key
                        }
                    };
                    let (start, stop) = (key.0, key.0 + key.1);
                    assert!(start <= address && end <= stop, "holds the ask");
                    if unsized_ask {
                        assert!(
                            stop == CELL + WINDOW || !mapped[((stop - CELL) / K) as usize],
                            "a mapped page right behind the window of {address:#x}: {start:#x}..{stop:#x}"
                        );
                    }
                }
            }
            let fresh: Vec<&Seen> = windows.iter().filter(|w| !w.outgrown).collect();
            for (i, a) in fresh.iter().enumerate() {
                for b in &fresh[i + 1..] {
                    assert!(a.start + a.len <= b.start || b.start + b.len <= a.start, "{a:?} and {b:?} overlap");
                }
            }
        }
        assert!(made > 100 && outgrown > 10, "the walk exercised the rules: {made} made, {outgrown} outgrown");
    }

    #[test]
    fn not_views_and_mapped_past_keep_cell_fallback_under_window_runs() {
        const CELL: u64 = 0x8_0000_0000;
        let (span, how) = window_for(CELL + 0x20_000, CELL + 0x30_000, false, |_, _, _| None, |_| false);
        assert_eq!((span, how), ((CELL, WINDOW), Made::NotViews));
        let (span_past, how_past) = window_for(
            CELL + 0x10_000,
            CELL + 0x20_000,
            true,
            |_, _, _| Some((CELL + 0x10_000, CELL + 0x20_000)),
            |_| true,
        );
        assert_eq!((span_past, how_past), ((CELL, WINDOW), Made::MappedPast));
    }

    #[test]
    fn cross_cell_reach_extends_mapped_runs_and_outgrows_across_cell_line() {
        let reach = 2560 << 10; // 2.5 MiB > 2.4 MB longest stream offset
        // A 2.4 MB vehicle vertex block starting 256 KiB below CELL + WINDOW
        // and mapped 2.25 MiB into the next cell gets all 2.5 MiB in one run.
        let v = views(&[(CELL + WINDOW - 4 * K, 40 * K)]);
        let ask = CELL + WINDOW - 2 * K;
        let ((start, len), how) = window_for_reach(ask, ask + 1, true, reach, run_of(&v), readable_of(&v));
        assert_eq!((start, len, how), (CELL + WINDOW - 4 * K, 40 * K, Made::Run));
        assert!((start + len) - ask >= 38 * K, "full 2.4 MB stream block stays in bounds");

        // If the next cell's pages map AFTER the initial window was cut at CELL + WINDOW,
        // outgrown_by_reach marks the 4 MiB-clamped window outgrown so the next unsized ask widens it.
        let clamped = win(CELL + WINDOW - 4 * K, 4 * K, 1, false);
        let next_cell_whole = win(CELL + WINDOW, WINDOW + reach, 2, false);
        let hit: Vec<u64> =
            outgrown_by_reach([clamped, next_cell_whole].into_iter(), CELL + WINDOW, CELL + WINDOW + 36 * K, reach)
                .map(|w| w.id)
                .collect();
        assert_eq!(hit, [1], "run clamped at cell line outgrows when next cell maps; full-horizon window does not");

        // An unsized ask in the NEXT cell must NOT take the previous cell's reach tail
        // if that tail stops short of the next cell's own horizon.
        let prev_reach_tail = win(CELL + WINDOW - 4 * K, 4 * K + reach, 3, false);
        let ask_in_next = CELL + WINDOW + reach - K;
        assert_eq!(
            taken_with_reach([prev_reach_tail].into_iter(), ask_in_next, ask_in_next + 1, true, false, reach),
            None,
            "unsized ask in next cell makes next cell's own window rather than truncating at prev cell's reach end"
        );
        // A sized ask inside that overlap CAN still reuse it without making another window.
        assert_eq!(
            taken_with_reach([prev_reach_tail].into_iter(), ask_in_next, ask_in_next + 4096, false, true, reach),
            Some((prev_reach_tail.start, prev_reach_tail.len))
        );
    }
}
