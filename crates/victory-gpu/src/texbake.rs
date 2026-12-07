//! VIcky: the decoration bake's sources verified before its draw.
//! Off by default; with every
//! switch unset nothing here runs and no line is printed.
//!
//! The title bakes its characters' decorations once, with pixel shaders that
//! pick their sources by index (`crate::draw` `BAKE_PIXEL_SHADERS`): a source
//! whose host copy is not what its memory holds at that draw is baked wrong
//! for the whole cutscene (rendering clothing as a mosaic or wrong palette in
//! most runs). The audit at the bake draws found the queue 2-4k slots
//! behind and, after a drained pass, still 57-596 textures differing, 93-98 %
//! of them shown at another address too: the queue had no event for them.
//! So the bake does not trust the queue; it checks memory.
//!
//! **`VICTORY_BAKE_VERIFY=1`**, before each bake draw's pass:
//! 1. **settle**: while a DirectStorage write noted pending
//!    (`crate::texstale::pending_ranges`) overlaps a texture to verify, wait,
//!    at most [`SETTLE_MS`];
//! 2. **verify**: every record of what a detiling took
//!    (`crate::texexact::Record`, turned on by this switch) whose texture has
//!    a current view (a slot viewing that very texture, or staged for draws
//!    lately) and mapped memory is hashed whole (`texexact::memory_hash`) on
//!    the wide threads (`crate::shadow::wide_run`, split by bytes) against
//!    the hash its detiling took; one that differs has its slots due at this
//!    very frame (`HostHeap::texture_slots_due_now`) and its staging read
//!    again (`crate::texture::restage_in`). Memory all zeros now is counted
//!    and left alone, as part E leaves it (not written yet);
//! 3. **drain**: the pass then takes every queued slot whose memory is mapped
//!    (`TextureQueue::due_all`), with no time span and no 4,096 cap, and no
//!    holds for writes, in rounds until one uploads nothing (at most
//!    [`DRAIN_ROUNDS`]); the pass's 2 GiB cap stays, and when it is hit the
//!    rest waits for the next list (said in a line);
//! 4. the first bake draw of a frame verifies every record; later ones that
//!    frame only the records with an event since (memory mapped, unmapped or
//!    written under them, `event`), new or changed records, those found
//!    differing earlier that frame, and the candidate sources.
//!
//! One line a bake frame, `bake verify:` (records walked, MB hashed, ms,
//! mismatches, uploads, due after, cap hit), with the later bake draws'
//! verifies of the frame before summed in it.
//!
//! **`VICTORY_BAKE_SOURCES=1`**: the bake draw's small buffers and constants
//! are scanned for words that name texture views (`crate::draw`
//! `bake_sources`, a heuristic): those textures are verified first, and the
//! audit's bake line (`VICTORY_TEXTURE_AUDIT`) says "of N candidate sources,
//! D differ" after the pass: D is the candidates whose memory differs from
//! what was last detiled and that the bake draw's list does not upload.
//! Without `VICTORY_BAKE_VERIFY` the candidates alone are verified (and made
//! due) before the usual bake pass.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use crate::texexact::Record;

#[cfg(test)]
mod tests;

/// The longest the settle waits for DirectStorage writes.
pub(crate) const SETTLE_MS: u64 = 200;

/// The most rounds of one drain.
pub(crate) const DRAIN_ROUNDS: u32 = 16;

/// Whether `name` is `1`.
fn set(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// `VICTORY_BAKE_VERIFY=1`.
pub(crate) fn verify_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = set("VICTORY_BAKE_VERIFY");
        if on {
            EVENTS_ON.store(true, Relaxed);
            tracing::info!(
                "decoration bakes verified (VICTORY_BAKE_VERIFY=1): before each bake draw's pass, DirectStorage writes \
                 settled (at most {SETTLE_MS} ms), every recorded texture with a current view hashed against what was last \
                 detiled (the first bake draw of a frame; later ones what changed since), and the queue drained whole, in \
                 rounds; lines 'bake verify:'"
            );
        }
        on
    })
}

/// `VICTORY_BAKE_SOURCES=1`.
pub(crate) fn sources_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = set("VICTORY_BAKE_SOURCES");
        if on {
            tracing::info!(
                "decoration bakes: the bake draw's small buffers and constants scanned for words naming texture views \
                 (VICTORY_BAKE_SOURCES=1, a heuristic): those verified first; 'of N candidate sources, D differ' on the \
                 audit's bake lines and on 'bake verify:'"
            );
        }
        on
    })
}

/// Whether what each detiling took is kept per texture for this file
/// (`crate::texexact::records`).
pub(crate) fn records_wanted() -> bool {
    verify_on() || sources_on()
}

// Memory events since the last verify (the later bake draws of a frame).

static EVENTS_ON: AtomicBool = AtomicBool::new(false);
/// The ranges (start, end), and whether some were dropped.
static EVENTS: Mutex<(Vec<(u64, u64)>, bool)> = Mutex::new((Vec::new(), false));
const EVENTS_MOST: usize = 1 << 15;

/// Title memory `[at, at + len)` under texture views was mapped, unmapped or
/// written (`crate::descriptor::host` `remapped`, `page_written`; locks one
/// mutex and calls nothing).
pub(crate) fn event(at: usize, len: usize) {
    if !EVENTS_ON.load(Relaxed) || len == 0 {
        return;
    }
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(last) = events.0.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if events.0.len() >= EVENTS_MOST {
        events.0.clear();
        events.1 = true;
    }
    events.0.push((start, end));
}

/// The events since the last call, sorted and joined, and whether some
/// were dropped.
fn take_events() -> (Vec<(u64, u64)>, bool) {
    let (ranges, dropped) = std::mem::take(&mut *EVENTS.lock().unwrap_or_else(|e| e.into_inner()));
    (joined(ranges), dropped)
}

/// `ranges` (start, end) sorted and joined where they overlap or touch,
/// empty ones left out. Pure, for testing.
pub(crate) fn joined(ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    let mut sorted: Vec<(u64, u64)> = ranges.into_iter().filter(|&(s, e)| s < e).collect();
    sorted.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(sorted.len());
    for (s, e) in sorted {
        match out.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Whether `[start, end)` overlaps any of `ranges` (as [`joined`] leaves
/// them). Pure, for testing.
pub(crate) fn touches(ranges: &[(u64, u64)], start: u64, end: u64) -> bool {
    let i = ranges.partition_point(|&(s, _)| s < end);
    i > 0 && ranges[i - 1].1 > start
}

// The verify.

/// A recorded texture the verify looks at.
#[derive(Clone, Debug)]
pub(crate) struct Item {
    pub(crate) resource: usize,
    pub(crate) rec: Record,
    /// The slots whose view is of this very texture.
    pub(crate) slots: Vec<u32>,
    /// A candidate source of the bake draw.
    pub(crate) candidate: bool,
}

/// What hashing an item found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Found {
    Same,
    Differs,
    /// Memory all zeros now, and not what was detiled: left alone.
    Zeros,
    /// No byte of it mapped now: left out.
    Unmapped,
}

/// The verdict on an item whose memory has hash `hash` (`zeros`: all zeros)
/// against its record. Pure, for testing.
pub(crate) fn verdict(rec: &Record, hash: u64, zeros: bool) -> Found {
    if hash == rec.hash {
        Found::Same
    } else if zeros {
        Found::Zeros
    } else {
        Found::Differs
    }
}

/// Hashes the memory of each of `items` and says what it found, in order:
/// on this thread, or on the wide threads in about `jobs` pieces of even
/// bytes (`crate::shadow::wide_run`). `hash` is the memory's hash and
/// whether it is all zeros (`crate::texexact::memory_hash`); `mapped`,
/// whether any byte of it is mapped. Returns the verdicts and the bytes
/// hashed.
pub(crate) fn hash_items(
    items: &[Item],
    jobs: usize,
    hash: fn(u64, u64) -> (u64, bool),
    mapped: fn(u64, u64) -> bool,
) -> (Vec<Found>, u64) {
    let look = move |rec: &Record| -> (Found, u64) {
        if !mapped(rec.at, rec.len) {
            return (Found::Unmapped, 0);
        }
        let (h, zeros) = hash(rec.at, rec.len);
        (verdict(rec, h, zeros), rec.len)
    };
    let total: u64 = items.iter().map(|i| i.rec.len.max(1)).sum();
    if jobs < 2 || items.len() < 2 {
        let mut bytes = 0;
        let found = items
            .iter()
            .map(|i| {
                let (f, b) = look(&i.rec);
                bytes += b;
                f
            })
            .collect();
        return (found, bytes);
    }
    // Pieces of even bytes, in order.
    let share = total.div_ceil(jobs as u64).max(1);
    let mut pieces: Vec<Vec<(usize, Record)>> = vec![Vec::new()];
    let mut in_piece = 0u64;
    for (k, item) in items.iter().enumerate() {
        if in_piece >= share {
            pieces.push(Vec::new());
            in_piece = 0;
        }
        in_piece += item.rec.len.max(1);
        pieces.last_mut().expect("a piece").push((k, item.rec));
    }
    let out: Arc<Mutex<Vec<(usize, Found, u64)>>> = Arc::new(Mutex::new(Vec::with_capacity(items.len())));
    let work: Vec<Box<dyn FnOnce() + Send>> = pieces
        .into_iter()
        .map(|piece| {
            let out = out.clone();
            Box::new(move || {
                let found: Vec<(usize, Found, u64)> = piece
                    .iter()
                    .map(|(k, rec)| {
                        let (f, b) = look(rec);
                        (*k, f, b)
                    })
                    .collect();
                out.lock().unwrap_or_else(|e| e.into_inner()).extend(found);
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    crate::shadow::wide_run(work);
    let mut found = vec![Found::Unmapped; items.len()];
    let mut bytes = 0;
    for (k, f, b) in std::mem::take(&mut *out.lock().unwrap_or_else(|e| e.into_inner())) {
        found[k] = f;
        bytes += b;
    }
    (found, bytes)
}

/// Of `items` and what hashing them found: the slots to make due now, and
/// the memory ranges (start, end) of the textures that differ, for their
/// staging to be read again. Pure, for testing.
pub(crate) fn mismatches(items: &[Item], found: &[Found]) -> (Vec<u32>, Vec<(u64, u64)>) {
    let mut slots = Vec::new();
    let mut ranges = Vec::new();
    for (item, f) in items.iter().zip(found) {
        if *f == Found::Differs {
            slots.extend(item.slots.iter().copied());
            ranges.push((item.rec.at, item.rec.at.saturating_add(item.rec.len)));
        }
    }
    slots.sort_unstable();
    slots.dedup();
    (slots, ranges)
}

/// What the verifies of one frame know.
#[derive(Default)]
struct FrameState {
    frame: u64,
    /// Records found the same this frame: (record's frame, hash).
    same: HashMap<usize, (u64, u64)>,
    /// Records found differing this frame.
    open: HashSet<usize>,
}

static FRAME_STATE: Mutex<Option<FrameState>> = Mutex::new(None);

/// Whether a later bake draw of the frame verifies `item`: a candidate, a
/// record not found the same this frame (new, changed, or differing), or one
/// under an event since (`events`, joined). Pure, for testing.
pub(crate) fn wanted_again(
    item: &Item,
    same: &HashMap<usize, (u64, u64)>,
    open: &HashSet<usize>,
    events: &[(u64, u64)],
) -> bool {
    item.candidate
        || open.contains(&item.resource)
        || same.get(&item.resource) != Some(&(item.rec.frame, item.rec.hash))
        || touches(events, item.rec.at, item.rec.at.saturating_add(item.rec.len))
}

/// What a bake draw's verify found, for its line once the pass is done
/// ([`after_pass`]).
pub(crate) struct Check {
    n: u64,
    full: bool,
    verify: bool,
    began: std::time::Instant,
    settle_ms: f64,
    pending: (usize, usize),
    records: usize,
    no_view: usize,
    walked: usize,
    unmapped: usize,
    bytes: u64,
    hash_ms: f64,
    differ: usize,
    aliased: usize,
    zeros: usize,
    due_now: usize,
    /// The candidate sources with a record: resource, address, bytes, hash.
    candidates: Vec<(usize, u64, u64, u64)>,
    candidates_differ: usize,
}

/// The settle: waits while a DirectStorage write noted pending overlaps any
/// of `ranges` (joined), at most [`SETTLE_MS`]. Returns the milliseconds
/// waited and how many of `ranges` such writes overlapped at the start and
/// at the end.
fn settle(ranges: &[(u64, u64)]) -> (f64, usize, usize) {
    let began = std::time::Instant::now();
    let overlapped = || {
        let pending = joined(crate::texstale::pending_ranges());
        if pending.is_empty() {
            return 0;
        }
        ranges.iter().filter(|&&(s, e)| touches(&pending, s, e)).count()
    };
    let first = overlapped();
    let mut now = first;
    while now > 0 && began.elapsed() < std::time::Duration::from_millis(SETTLE_MS) {
        std::thread::sleep(std::time::Duration::from_millis(1));
        now = overlapped();
    }
    (began.elapsed().as_secs_f64() * 1e3, first, now)
}

/// Before a bake draw's pass (the `n`-th bake draw, in `frame`): with
/// `VICTORY_BAKE_VERIFY` the settle and the verify (see the file's note), with
/// `VICTORY_BAKE_SOURCES` alone the verify of `candidates` (slots). The
/// textures found differing are due now.
pub(crate) fn before_pass(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
    n: u64,
    candidates: Vec<u32>,
) -> Option<Check> {
    let verify = verify_on();
    if !verify && !sources_on() {
        return None;
    }
    let began = std::time::Instant::now();
    let records = crate::texexact::records_snapshot();
    let starts: Vec<u64> = records.iter().map(|(_, r)| r.at).collect();
    let slots = host.texture_audit_slots(&starts);
    let staged = crate::texture::staged_lately(frame, 16);
    // The candidates' textures (the very textures their slots view).
    let candidate_textures: HashSet<usize> = candidates
        .iter()
        .filter_map(|&s| match heap.handle(s).and_then(crate::descriptor::view) {
            Some(crate::descriptor::View::Placed(false, desc, view)) => {
                let address = u64::from(view[10]) | u64::from(view[11]) << 32;
                crate::resource::placed_known(address, &desc).map(|r| r as usize)
            }
            _ => None,
        })
        .collect();
    let mut no_view = 0;
    let mut all: Vec<Item> = Vec::with_capacity(records.len());
    for ((resource, rec), at_slots) in records.iter().zip(slots) {
        let viewing: Vec<u32> = at_slots
            .into_iter()
            .filter(|&s| heap.handle(s).is_some_and(|h| crate::texexact::audit::views(h, *resource, rec.at)))
            .collect();
        let candidate = candidate_textures.contains(resource);
        if viewing.is_empty() && !staged.contains(resource) && !candidate {
            no_view += 1;
            continue;
        }
        all.push(Item { resource: *resource, rec: *rec, slots: viewing, candidate });
    }
    // Full at the frame's first bake draw; later ones what changed since.
    let full = {
        let mut state = FRAME_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(FrameState::default);
        let (events, dropped) = take_events();
        if state.frame != frame || dropped {
            *state = FrameState { frame, ..Default::default() };
            true
        } else {
            all.retain(|item| wanted_again(item, &state.same, &state.open, &events));
            false
        }
    };
    if !verify {
        all.retain(|item| item.candidate);
    }
    // Candidates first.
    all.sort_by_key(|item| !item.candidate);
    let ranges = joined(all.iter().map(|i| (i.rec.at, i.rec.at.saturating_add(i.rec.len))).collect());
    let (settle_ms, first, last) = if verify { settle(&ranges) } else { (0.0, 0, 0) };
    let hashing = std::time::Instant::now();
    let split = all.iter().position(|i| !i.candidate).unwrap_or(all.len());
    let mapped = |at: u64, len: u64| crate::texture::mapped_bytes(at as *const u8, len as usize) > 0;
    let (mut found, mut bytes) = hash_items(&all[..split], 1, crate::texexact::memory_hash, mapped);
    let (rest, rest_bytes) = hash_items(&all[split..], 2 * crate::shadow::wide_threads(), crate::texexact::memory_hash, mapped);
    found.extend(rest);
    bytes += rest_bytes;
    let hash_ms = hashing.elapsed().as_secs_f64() * 1e3;
    let (due, restage) = mismatches(&all, &found);
    let due_now = host.texture_slots_due_now(&due, frame);
    if !restage.is_empty() {
        crate::texture::restage_in(&restage);
    }
    let count = |f: Found| found.iter().filter(|&&x| x == f).count();
    let aliased = all
        .iter()
        .zip(&found)
        .filter(|(i, f)| **f == Found::Differs && crate::watch::shown_elsewhere(i.rec.at as usize, i.rec.len as usize))
        .count();
    {
        let mut state = FRAME_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = state.as_mut().filter(|s| s.frame == frame) {
            for (item, f) in all.iter().zip(&found) {
                match f {
                    Found::Same => {
                        state.same.insert(item.resource, (item.rec.frame, item.rec.hash));
                        state.open.remove(&item.resource);
                    }
                    Found::Differs | Found::Zeros => {
                        state.same.remove(&item.resource);
                        state.open.insert(item.resource);
                    }
                    Found::Unmapped => {}
                }
            }
        }
    }
    let candidates: Vec<(usize, u64, u64, u64)> =
        all.iter().filter(|i| i.candidate).map(|i| (i.resource, i.rec.at, i.rec.len, i.rec.hash)).collect();
    let candidates_differ = all.iter().zip(&found).filter(|(i, f)| i.candidate && **f == Found::Differs).count();
    Some(Check {
        n,
        full,
        verify,
        began,
        settle_ms,
        pending: (first, last),
        records: records.len(),
        no_view,
        walked: all.len() - count(Found::Unmapped),
        unmapped: count(Found::Unmapped),
        bytes,
        hash_ms,
        differ: count(Found::Differs),
        aliased,
        zeros: count(Found::Zeros),
        due_now,
        candidates,
        candidates_differ,
    })
}

/// What the drain did (`crate::draw` `heap_textures`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Drained {
    pub(crate) rounds: u32,
    pub(crate) uploads: u64,
    pub(crate) bytes: u64,
    pub(crate) cap: bool,
    pub(crate) stopped: bool,
}

thread_local! {
    /// The last drain on this thread (the bake draw's own).
    static DRAINED: std::cell::Cell<Option<Drained>> = const { std::cell::Cell::new(None) };
    /// The candidate sources of this thread's last bake draw after its pass:
    /// how many, how many differed before it, how many differ after it.
    static SOURCES: RefCell<Option<(usize, usize, usize)>> = const { RefCell::new(None) };
}

/// The drain before a bake draw is done.
pub(crate) fn drained(d: Drained) {
    DRAINED.set(Some(d));
    if d.cap {
        tracing::warn!(
            rounds = d.rounds,
            uploads = d.uploads,
            mb = d.bytes >> 20,
            "bake verify: the drain before a bake draw hit the pass's 2 GiB cap; the rest is drained in the next list"
        );
    }
    if d.rounds >= DRAIN_ROUNDS && !d.cap && !d.stopped {
        tracing::warn!(rounds = d.rounds, "bake verify: the drain before a bake draw stopped after its most rounds");
    }
}

/// VIcky (`VICTORY_POOL_PIN`, `crate::draw::bake_uploads`): runs `f` (a drain
/// of a bake draw's own sources) leaving this thread's last drain as it was,
/// for the bake verify's line.
pub(crate) fn keep_drained<R>(f: impl FnOnce() -> R) -> R {
    let kept = DRAINED.take();
    let r = f();
    DRAINED.set(kept);
    r
}

/// The pass stopped: the card has no room and it refused `refused` slots
/// (`crate::draw` `Look::Stop`), `drain`: in the drain before a bake draw.
/// Said with `VICTORY_BAKE_VERIFY` (the first 16, then one in 256).
pub(crate) fn stopped(refused: u32, drain: bool, frame: u64) {
    if !verify_on() {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Relaxed) + 1;
    if n <= 16 || n.is_multiple_of(256) {
        tracing::warn!(
            frame,
            refused,
            stops = n,
            "textures picked by index: the pass stopped, the card has no room for new host copies{} \
             (VICTORY_BAKE_VERIFY)",
            if drain { " (in the drain before a bake draw: what it did not reach is baked as it is)" } else { "" }
        );
    }
}

/// For the audit's bake line (`crate::texexact::audit::bake`): "of N
/// candidate sources, D differ" after this thread's last bake pass, or
/// nothing.
pub(crate) fn sources_clause() -> String {
    match SOURCES.with(|s| *s.borrow()) {
        Some((n, before, after)) if sources_on() => format!(
            "; of {n} candidate sources, {after} differ (VICTORY_BAKE_SOURCES, a heuristic: memory against the bytes last \
             detiled, not uploaded by the draw's list; {before} differed before the pass)"
        ),
        _ => String::new(),
    }
}

/// Since the last line: the later bake draws' verifies (count, records
/// walked, mismatches, uploads, caps hit), and since the start the same
/// for all verifies.
static LATER: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static TOTAL: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// After the bake draw's pass (`Check` from [`before_pass`]): the candidate
/// sources against memory now, and the frame's line.
pub(crate) fn after_pass(check: Check, host: &crate::descriptor::host::HostHeap, list: &crate::host::HostList, frame: u64) {
    let drain = DRAINED.take().unwrap_or_default();
    // The candidates: memory now against the bytes last detiled, those this
    // list does not upload.
    let after = check
        .candidates
        .iter()
        .filter(|&&(resource, at, len, hash)| {
            crate::texture::mapped_bytes(at as *const u8, len as usize) > 0
                && crate::texexact::memory_hash(at, len).0 != hash
                && !list.used(resource)
        })
        .count();
    SOURCES.with(|s| *s.borrow_mut() = Some((check.candidates.len(), check.candidates_differ, after)));
    let counts = [1, check.walked as u64, check.differ as u64, drain.uploads, u64::from(drain.cap)];
    for (t, c) in TOTAL.iter().zip(counts) {
        t.fetch_add(c, Relaxed);
    }
    if !check.full {
        for (l, c) in LATER.iter().zip(counts) {
            l.fetch_add(c, Relaxed);
        }
        return;
    }
    let due_after = host.texture_slots_due(frame, 0).1[1];
    let [later, l_walked, l_differ, l_uploads, l_caps] = LATER.each_ref().map(|c| c.swap(0, Relaxed));
    let what = if check.verify { "bake verify:" } else { "bake sources:" };
    tracing::info!(
        "{what} frame {frame} (presented frame {}), bake draw {}, full verify: settled {:.0} ms ({} ranges of textures under pending \
         DirectStorage writes at the start, {} at the end); {} records walked of {} ({} without a current view, {} \
         unmapped), {:.1} MB hashed in {:.0} ms; {} mismatches ({} shown at another address too; {} with all-zero memory \
         left alone), {} slots made due now; drain: {} uploads ({:.1} MB) in {} rounds{}, {due_after} due after; cap hit: \
         {}; candidate sources: {}, {} differed, {after} differ after the pass (not uploaded by its list); {:.0} ms in \
         all; since the last line, {later} later bake draws verified {l_walked} records, {l_differ} mismatches, \
         {l_uploads} uploads, cap hit {l_caps} times",
        crate::queue::presented(),
        check.n,
        check.settle_ms,
        check.pending.0,
        check.pending.1,
        check.walked,
        check.records,
        check.no_view,
        check.unmapped,
        check.bytes as f64 / f64::from(1u32 << 20),
        check.hash_ms,
        check.differ,
        check.aliased,
        check.zeros,
        check.due_now,
        drain.uploads,
        drain.bytes as f64 / f64::from(1u32 << 20),
        drain.rounds,
        if drain.stopped { " (stopped: the card has no room)" } else { "" },
        if drain.cap { "yes" } else { "no" },
        check.candidates.len(),
        check.candidates_differ,
        check.began.elapsed().as_secs_f64() * 1e3,
    );
}

/// Every five seconds with the frame line (`crate::texstale::lines`): the
/// switches of this file and of the ports beside it that are on.
pub(crate) fn lines() {
    if records_wanted() {
        let [verifies, walked, differ, uploads, caps] = TOTAL.each_ref().map(|c| c.load(Relaxed));
        tracing::info!(
            "bake verify (VICTORY_BAKE_VERIFY {}, VICTORY_BAKE_SOURCES {}), since the start: {verifies} bake draws \
             verified, {walked} records walked, {differ} mismatches made due, {uploads} uploads by their drains, cap hit \
             {caps} times",
            if verify_on() { "on" } else { "off" },
            if sources_on() { "on" } else { "off" },
        );
    }
    crate::shadow::whole_pages::line();
    crate::texalias::line();
    crate::copykeep::line();
    crate::pickown::line();
}
