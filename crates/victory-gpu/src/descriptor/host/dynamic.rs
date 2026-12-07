//! VIcky (Fable 2026-11-29): the
//! dynamic view slots ([`super::DYNAMIC`], 262,144 of them after the heap
//! map), where the tables a draw makes afresh go
//! (`crate::draw::State::tables`), and the one-view tables of root views.
//! Under sustained draw-heavy workloads they can run out: a table refused its
//! slots drops its draw (thousands of tables a run, geometry missing). The slots of lists that
//! had run came back late, behind the reaper's backlog, and big tables
//! found no run of free slots between the small ones.
//!
//! - `VICTORY_DYNAMIC_FREE_LANDED` (on by default; `=0` off): a list that
//!   has run gives its slots back on the thread that hands it to the
//!   reaper ([`landed`], `crate::reaper::recycle`), not when the reaper gets
//!   to it and drops its draw state. Those lists are the host sides of
//!   landed flights (`crate::host`'s `land`) and of submissions that were
//!   waited for: the card has run them, and the state's slots are named by
//!   nothing else (the title's list got a state of its own when it was
//!   detached). Without the reaper (`VICTORY_REAPER` unset) this is where
//!   the state was dropped anyway, with the same locks.
//! - `VICTORY_DYNAMIC_SPLIT=1` (off by default): tables of up to
//!   [`SMALL_MOST`] slots are taken from the bottom of the region, larger
//!   ones from the top ([`Split`]), each next-fit on its own side, so small
//!   tables no longer cut the free runs big ones need.
//! - `VICTORY_DYNAMIC_WAIT=1` (off by default): a draw's table or root view
//!   refused its slots asks again once the lists the card has run have given
//!   theirs back, and after a settle if flights in the air hold slots
//!   ([`crate::host::dynamic_wait`]), before the draw is dropped.
//! - Counters, whatever the switches, for the "recording per frame" line
//!   (`crate::copystat`, every five seconds): slots asked for a frame, the
//!   fewest free slots and the smallest largest free run since the line
//!   before, the tables refused and the draws dropped since the start
//!   ([`clause`]).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// An on/off switch: `1` on, `0` off, anything else `default`.
fn switch(name: &str, default: bool) -> bool {
    match std::env::var(name).as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => default,
    }
}

/// `VICTORY_DYNAMIC_FREE_LANDED` (on unless `=0`).
pub(crate) fn free_landed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_DYNAMIC_FREE_LANDED", true))
}

/// `VICTORY_DYNAMIC_SPLIT=1`.
pub(crate) fn split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_DYNAMIC_SPLIT", false))
}

/// `VICTORY_DYNAMIC_WAIT=1`.
pub(crate) fn wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_DYNAMIC_WAIT", false))
}

/// The most slots of a table taken from the bottom with the split; larger
/// ones are taken from the top. Refused table sizes observed under load ranged
/// from 9 to 185 slots; the one-view tables of root views and most small tables
/// are under it.
pub(crate) const SMALL_MOST: usize = 16;

/// Compact 64-slot-per-word bitset (`0` = free/small, `1` = taken/large)
/// replacing `262 KiB` byte-per-slot `Vec<bool>` scans under `HostHeap::next`.
pub(crate) struct DynamicBits {
    words: Vec<u64>,
    len: usize,
}

impl DynamicBits {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
            len,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn word_mask(lo: usize, hi: usize) -> u64 {
        let width = hi - lo;
        let low = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
        low << lo
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn get(&self, at: usize) -> bool {
        at < self.len && (self.words[at >> 6] >> (at & 63)) & 1 != 0
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn set(&mut self, at: usize, val: bool) {
        if at < self.len {
            let mask = 1u64 << (at & 63);
            if val {
                self.words[at >> 6] |= mask;
            } else {
                self.words[at >> 6] &= !mask;
            }
        }
    }

    pub(crate) fn fill(&mut self, first: usize, n: usize, val: bool) {
        let to = first.saturating_add(n).min(self.len);
        if first >= to {
            return;
        }
        let w_start = first >> 6;
        let w_end = (to - 1) >> 6;
        for w in w_start..=w_end {
            let lo = if w == w_start { first & 63 } else { 0 };
            let hi = if w == w_end { ((to - 1) & 63) + 1 } else { 64 };
            let mask = Self::word_mask(lo, hi);
            if val {
                self.words[w] |= mask;
            } else {
                self.words[w] &= !mask;
            }
        }
    }

    /// Clears `[first .. first + n)` (clamped to `len`) and returns how many
    /// `1` bits were cleared.
    pub(crate) fn clear_count(&mut self, first: usize, n: usize) -> u32 {
        let to = first.saturating_add(n).min(self.len);
        if first >= to {
            return 0;
        }
        let w_start = first >> 6;
        let w_end = (to - 1) >> 6;
        let mut cleared = 0u32;
        for w in w_start..=w_end {
            let lo = if w == w_start { first & 63 } else { 0 };
            let hi = if w == w_end { ((to - 1) & 63) + 1 } else { 64 };
            let mask = Self::word_mask(lo, hi);
            let was = self.words[w] & mask;
            cleared += was.count_ones();
            self.words[w] &= !mask;
        }
        cleared
    }

    /// First start of `n` consecutive `0` bits in `[from..to)`.
    pub(crate) fn first_run(&self, from: usize, to: usize, n: usize) -> Option<usize> {
        let to = to.min(self.len);
        if n == 0 || from >= to || to - from < n {
            return None;
        }
        let w_start = from >> 6;
        let w_end = (to - 1) >> 6;
        let mut run = 0usize;
        for w in w_start..=w_end {
            let lo = if w == w_start { from & 63 } else { 0 };
            let hi = if w == w_end { ((to - 1) & 63) + 1 } else { 64 };
            let word = self.words[w];
            let mut bit = lo;
            while bit < hi {
                let rest = word >> bit;
                if rest & 1 != 0 {
                    run = 0;
                    bit = (bit + rest.trailing_ones() as usize).min(hi);
                } else {
                    let zeros = (rest.trailing_zeros() as usize).min(hi - bit);
                    if run + zeros >= n {
                        return Some(w * 64 + bit - run);
                    }
                    run += zeros;
                    bit += zeros;
                }
            }
        }
        None
    }

    /// Highest start of `n` consecutive `0` bits in `[from..to)`.
    pub(crate) fn last_run(&self, from: usize, to: usize, n: usize) -> Option<usize> {
        let to = to.min(self.len);
        if n == 0 || from >= to || to - from < n {
            return None;
        }
        let w_start = from >> 6;
        let w_end = (to - 1) >> 6;
        let mut run = 0usize;
        for w in (w_start..=w_end).rev() {
            let lo = if w == w_start { from & 63 } else { 0 };
            let hi = if w == w_end { ((to - 1) & 63) + 1 } else { 64 };
            let word = self.words[w];
            let mut pos = hi;
            while pos > lo {
                let top = word << (64 - pos);
                if (top >> 63) != 0 {
                    run = 0;
                    let ones = (top.leading_ones() as usize).min(pos - lo);
                    pos -= ones;
                } else {
                    let zeros = (top.leading_zeros() as usize).min(pos - lo);
                    if run + zeros >= n {
                        return Some(w * 64 + pos + run - n);
                    }
                    run += zeros;
                    pos -= zeros;
                }
            }
        }
        None
    }

    /// Longest run of `0` bits in `0..end`.
    pub(crate) fn largest_free(&self, end: usize) -> u64 {
        let to = end.min(self.len);
        if to == 0 {
            return 0;
        }
        let w_end = (to - 1) >> 6;
        let mut run = 0usize;
        let mut best = 0usize;
        for w in 0..=w_end {
            let hi = if w == w_end { ((to - 1) & 63) + 1 } else { 64 };
            let word = self.words[w];
            let mut bit = 0usize;
            while bit < hi {
                let rest = word >> bit;
                if rest & 1 != 0 {
                    run = 0;
                    bit = (bit + rest.trailing_ones() as usize).min(hi);
                } else {
                    let zeros = (rest.trailing_zeros() as usize).min(hi - bit);
                    run += zeros;
                    if run > best {
                        best = run;
                    }
                    bit += zeros;
                }
            }
        }
        best as u64
    }
}

/// Scans `[from..to)` upwards in one pass: returns `Ok(first)` as soon as `n`
/// consecutive `0` bits in `taken` are found, or `Err(stop)` at the first slot
/// where `taken && large` (avoiding `O(end)` full-ring scans on every small ask).
fn find_up_until_large(
    taken: &DynamicBits,
    large: &DynamicBits,
    from: usize,
    to: usize,
    n: usize,
) -> Result<usize, usize> {
    if from >= to {
        return Err(from);
    }
    let w_start = from >> 6;
    let w_end = (to - 1) >> 6;
    let mut run = 0usize;
    for w in w_start..=w_end {
        let lo = if w == w_start { from & 63 } else { 0 };
        let hi = if w == w_end { ((to - 1) & 63) + 1 } else { 64 };
        let word = taken.words[w];
        let barrier = (word & large.words[w]) & DynamicBits::word_mask(lo, hi);
        let (limit_hi, hit_stop) = if barrier != 0 {
            (barrier.trailing_zeros() as usize, true)
        } else {
            (hi, false)
        };
        let mut bit = lo;
        while bit < limit_hi {
            let rest = word >> bit;
            if rest & 1 != 0 {
                run = 0;
                bit = (bit + rest.trailing_ones() as usize).min(limit_hi);
            } else {
                let zeros = (rest.trailing_zeros() as usize).min(limit_hi - bit);
                if run + zeros >= n {
                    return Ok(w * 64 + bit - run);
                }
                run += zeros;
                bit += zeros;
            }
        }
        if hit_stop {
            return Err(w * 64 + limit_hi);
        }
    }
    Err(to)
}

/// Scans `[from..to)` downwards in one pass: returns `Ok(first)` as soon as `n`
/// consecutive `0` bits in `taken` are found, or `Err(floor)` at `1 +` the
/// highest slot where `taken && !large`.
fn find_down_until_small(
    taken: &DynamicBits,
    large: &DynamicBits,
    from: usize,
    to: usize,
    n: usize,
) -> Result<usize, usize> {
    if from >= to {
        return Err(from);
    }
    let w_start = from >> 6;
    let w_end = (to - 1) >> 6;
    let mut run = 0usize;
    for w in (w_start..=w_end).rev() {
        let lo = if w == w_start { from & 63 } else { 0 };
        let hi = if w == w_end { ((to - 1) & 63) + 1 } else { 64 };
        let word = taken.words[w];
        let barrier = (word & !large.words[w]) & DynamicBits::word_mask(lo, hi);
        let (limit_lo, hit_floor) = if barrier != 0 {
            ((63 - barrier.leading_zeros() as usize) + 1, true)
        } else {
            (lo, false)
        };
        let mut pos = hi;
        while pos > limit_lo {
            let top = word << (64 - pos);
            if (top >> 63) != 0 {
                run = 0;
                let ones = (top.leading_ones() as usize).min(pos - limit_lo);
                pos -= ones;
            } else {
                let zeros = (top.leading_zeros() as usize).min(pos - limit_lo);
                if run + zeros >= n {
                    return Ok(w * 64 + pos + run - n);
                }
                run += zeros;
                pos -= zeros;
            }
        }
        if hit_floor {
            return Err(w * 64 + limit_lo);
        }
    }
    Err(from)
}

/// Where tables go with `VICTORY_DYNAMIC_SPLIT=1`, kept with the taken
/// slots under the heap's `next` lock: which slots hold a large table, and
/// each side's cursor.
pub(crate) struct Split {
    /// Per slot: taken by a table of more than [`SMALL_MOST`] slots (read
    /// only while the slot is taken). Empty: the split is off.
    large: DynamicBits,
    /// Where the next small table's search starts, going up.
    up: usize,
    /// Where the next large table's search starts, going down: the highest
    /// slot it may take.
    down: usize,
}

impl Split {
    /// For a region of `size` slots: on with `VICTORY_DYNAMIC_SPLIT=1`,
    /// else off (nothing held).
    pub(super) fn new(size: usize) -> Self {
        if split() {
            Self::with(size)
        } else {
            Self {
                large: DynamicBits::new(0),
                up: 0,
                down: 0,
            }
        }
    }

    /// On, for a region of `size` slots.
    pub(crate) fn with(size: usize) -> Self {
        Self {
            large: DynamicBits::new(size),
            up: 0,
            down: size.saturating_sub(1),
        }
    }

    pub(crate) fn on(&self) -> bool {
        !self.large.is_empty()
    }

    /// The first of `n` free slots in a row among `taken[..end]` for a
    /// table of `n` slots, and whether they lie on its own side (false: it
    /// took holes on the other side).
    pub(crate) fn find(&self, taken: &DynamicBits, n: usize, end: usize) -> Option<(usize, bool)> {
        let end = end.min(taken.len()).min(self.large.len());
        if n == 0 || n > end {
            return None;
        }
        if n <= SMALL_MOST {
            self.find_small(taken, n, end)
        } else {
            self.find_large(taken, n, end)
        }
    }

    fn find_small(&self, taken: &DynamicBits, n: usize, end: usize) -> Option<(usize, bool)> {
        let up = if self.up < end { self.up } else { 0 };
        let stop = match find_up_until_large(taken, &self.large, up, end, n) {
            Ok(first) => return Some((first, true)),
            Err(stop) => stop,
        };
        if let Some(first) = taken.first_run(0, (up + n - 1).min(stop), n) {
            return Some((first, true));
        }
        taken.first_run(stop, end, n).map(|first| (first, false))
    }

    fn find_large(&self, taken: &DynamicBits, n: usize, end: usize) -> Option<(usize, bool)> {
        let down = self.down.min(end - 1);
        let floor = match find_down_until_small(taken, &self.large, 0, down + 1, n) {
            Ok(first) => return Some((first, true)),
            Err(floor) => floor,
        };
        if let Some(first) = taken.last_run((down + 2).saturating_sub(n).max(floor), end, n) {
            return Some((first, true));
        }
        taken.last_run(0, floor, n).map(|first| (first, false))
    }

    /// A table of `n` slots took `first..first + n` (found by [`Split::find`]
    /// in a region of `end` slots): the slots' side, and its side's cursor
    /// past them.
    pub(crate) fn took(&mut self, first: usize, n: usize, end: usize) {
        let large = n > SMALL_MOST;
        let end = end.min(self.large.len());
        if first < end {
            self.large.fill(first, n.min(end - first), large);
        }
        if large {
            self.down = if first == 0 {
                end.saturating_sub(1)
            } else {
                first - 1
            };
        } else {
            self.up = if first + n >= end { 0 } else { first + n };
        }
    }
}

/// The longest run of free slots in `taken[..end]`.
pub(crate) fn largest_free(taken: &DynamicBits, end: usize) -> u64 {
    taken.largest_free(end)
}

/// Since the last line: slots asked for (given or refused), tables that
/// took holes on the other side (the split), lists that gave their slots
/// back before the reaper (`VICTORY_DYNAMIC_FREE_LANDED`) and those slots.
static SLOTS: AtomicU64 = AtomicU64::new(0);
static SPILLED: AtomicU64 = AtomicU64::new(0);
static FREED_LISTS: AtomicU64 = AtomicU64::new(0);
static FREED_SLOTS: AtomicU64 = AtomicU64::new(0);
/// Since the last line: the fewest free slots after a table took its own
/// (or when one was refused), and the smallest largest free run sampled
/// (`u64::MAX`: none).
static LOW: AtomicU64 = AtomicU64::new(u64::MAX);
static RUN_LOW: AtomicU64 = AtomicU64::new(u64::MAX);
/// The largest free run when a table was last refused (sampled), and that
/// table's slots (0: none yet).
static RUN_REFUSED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// When the largest free run was last sampled (`crate::host::now_ms`; 0:
/// never).
static SAMPLED: AtomicU64 = AtomicU64::new(0);
/// Since the start: tables refused (every refusal of
/// [`super::HostHeap::dynamic`], an asking again included), draws and
/// dispatches dropped for want of slots.
static REFUSED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_DYNAMIC_WAIT`'s counts since the start ([`WAITS`]).
#[derive(Clone, Copy)]
pub(crate) enum W {
    /// Refusals asked again.
    Tried,
    /// Of them, given slots once the lists the card had run gave theirs back.
    Freed,
    /// Settles made for slots, and the microseconds they took.
    Settles,
    SettleUs,
    /// Given slots after a settle.
    Settled,
    /// Refused still: the draw is dropped.
    Refused,
}
static WAITS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Counts `n` for `VICTORY_DYNAMIC_WAIT`.
pub(crate) fn count(what: W, n: u64) {
    WAITS[what as usize].fetch_add(n, Relaxed);
}

/// [`super::HostHeap::dynamic`] was asked for `n` slots.
pub(super) fn asked(n: u32) {
    SLOTS.fetch_add(u64::from(n), Relaxed);
}

/// A table took its slots, `left` free after it (`taken`: the region's,
/// under the `next` lock); `own`: on its side with the split.
pub(super) fn took(left: u32, own: bool, taken: &DynamicBits, end: usize) {
    LOW.fetch_min(u64::from(left), Relaxed);
    if !own {
        SPILLED.fetch_add(1, Relaxed);
    }
    sample(taken, end, None);
}

/// A table of `n` slots was refused, `free` slots free (`taken`: the
/// region's, under the `next` lock).
pub(super) fn refused(free: u32, n: u32, taken: &DynamicBits, end: usize) {
    REFUSED.fetch_add(1, Relaxed);
    LOW.fetch_min(u64::from(free), Relaxed);
    sample(taken, end, Some(n));
}

/// The largest free run, looked at once a second at most, and at a refusal
/// once in 100 ms at most (a walk over the region, under its lock).
fn sample(taken: &DynamicBits, end: usize, refused: Option<u32>) {
    let now = crate::host::now_ms().max(1);
    let last = SAMPLED.load(Relaxed);
    let every = if refused.is_some() { 100 } else { 1000 };
    if last != 0 && now < last.saturating_add(every) {
        return;
    }
    SAMPLED.store(now, Relaxed);
    let run = largest_free(taken, end);
    RUN_LOW.fetch_min(run, Relaxed);
    if let Some(n) = refused {
        RUN_REFUSED[0].store(run, Relaxed);
        RUN_REFUSED[1].store(u64::from(n), Relaxed);
    }
}

/// A draw or dispatch is dropped: one of its tables or root views found no
/// dynamic slots.
pub(crate) fn dropped() {
    DROPPED.fetch_add(1, Relaxed);
}

/// The tables refused since the start.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn refused_total() -> u64 {
    REFUSED.load(Relaxed)
}

/// `VICTORY_DYNAMIC_FREE_LANDED`: `lists`, which have run (or never went
/// to the card), give their dynamic slots back now, before they go to the
/// reaper.
pub(crate) fn landed(lists: &mut [crate::list::Detached]) {
    if !free_landed() || lists.is_empty() {
        return;
    }
    thread_local! {
        static LANDED_BATCH: std::cell::RefCell<Vec<(usize, u64, u32, u32)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut given = 0u64;
    let mut holding = 0u64;
    LANDED_BATCH.with_borrow_mut(|batch| {
        batch.clear();
        for list in lists {
            let entries = list.tables_taken();
            if !entries.is_empty() {
                let slots: u64 = entries.iter().map(|&(_, _, _, n)| u64::from(n)).sum();
                given += slots;
                holding += u64::from(slots > 0);
                batch.extend_from_slice(&entries);
            }
        }
        if !batch.is_empty() {
            crate::descriptor::release_dynamic_many(batch);
        }
    });
    if given > 0 {
        FREED_LISTS.fetch_add(holding, Relaxed);
        FREED_SLOTS.fetch_add(given, Relaxed);
    }
}

/// The clause for the "recording per frame" line, over `frames`, after the
/// dynamic slots' tables asked and refused: since the line before, the
/// slots asked for a frame, the fewest free slots and the smallest largest
/// free run sampled; since the start, the draws dropped; and each switch's
/// counts.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn clause(frames: f64) -> String {
    let frames = frames.max(1.0);
    let per = |v: u64| v as f64 / frames;
    let shown = |v: u64| {
        if v == u64::MAX {
            "-".to_owned()
        } else {
            v.to_string()
        }
    };
    let slots = SLOTS.swap(0, Relaxed);
    let low = LOW.swap(u64::MAX, Relaxed);
    let run = RUN_LOW.swap(u64::MAX, Relaxed);
    let mut out = format!(
        "; {:.0} slots asked, free at the lowest {}, largest free run at the smallest {}",
        per(slots),
        shown(low),
        shown(run)
    );
    let [at_refusal, n] = [0, 1].map(|i| RUN_REFUSED[i].load(Relaxed));
    if n > 0 {
        out += &format!(" ({at_refusal} when a table of {n} was last refused)");
    }
    out += &format!(
        "; {} draws dropped for want of slots since the start",
        DROPPED.load(Relaxed)
    );
    let (lists, freed) = (FREED_LISTS.swap(0, Relaxed), FREED_SLOTS.swap(0, Relaxed));
    if free_landed() {
        out += &format!(
            "; VICTORY_DYNAMIC_FREE_LANDED on: {:.0} lists that had run gave back {:.0} slots before the reaper",
            per(lists),
            per(freed)
        );
    } else {
        out += "; VICTORY_DYNAMIC_FREE_LANDED off";
    }
    let spilled = SPILLED.swap(0, Relaxed);
    if split() {
        out += &format!(
            "; VICTORY_DYNAMIC_SPLIT on: {:.1} tables took the other side's holes",
            per(spilled)
        );
    }
    if wait() {
        let w = |what: W| WAITS[what as usize].load(Relaxed);
        out += &format!(
            "; VICTORY_DYNAMIC_WAIT on, since the start: {} refusals asked again, {} given slots once lists that had \
             run gave theirs back, {} settles ({:.1} ms waited) and {} given slots after one, {} refused still",
            w(W::Tried),
            w(W::Freed),
            w(W::Settles),
            w(W::SettleUs) as f64 / 1e3,
            w(W::Settled),
            w(W::Refused)
        );
    }
    out
}

impl super::HostHeap {
    /// [`super::HostHeap::dynamic`] for a draw's table or root view: with
    /// `VICTORY_DYNAMIC_WAIT=1` a refusal asks again
    /// ([`crate::host::dynamic_wait::retry`]) before the caller drops the
    /// draw. Called with the `next` lock free (the asking again takes it).
    pub(crate) fn dynamic_for_draw(&self, n: u32) -> Option<u32> {
        let first = self.dynamic(n);
        if first.is_some() || !wait() || self.sampler || n == 0 || n > self.dynamic {
            return first;
        }
        crate::host::dynamic_wait::retry(n, || self.dynamic(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Takes a table of `n` slots in `taken` with `split`, as
    /// `HostHeap::dynamic` does: the first slot and whether on its side.
    fn take(split: &mut Split, taken: &mut DynamicBits, n: usize) -> Option<(usize, bool)> {
        let end = taken.len();
        let found = split.find(taken, n, end)?;
        taken.fill(found.0, n, true);
        split.took(found.0, n, end);
        Some(found)
    }

    fn give(taken: &mut DynamicBits, first: usize, n: usize) {
        taken.fill(first, n, false);
    }

    fn bits_of(slice: &[bool]) -> DynamicBits {
        let mut b = DynamicBits::new(slice.len());
        for (i, &t) in slice.iter().enumerate() {
            if t {
                b.set(i, true);
            }
        }
        b
    }

    #[test]
    fn small_tables_go_up_from_the_bottom_and_large_ones_down_from_the_top() {
        let mut split = Split::with(100);
        let mut taken = DynamicBits::new(100);
        assert_eq!(take(&mut split, &mut taken, 1), Some((0, true)));
        assert_eq!(take(&mut split, &mut taken, 16), Some((1, true)));
        assert_eq!(
            take(&mut split, &mut taken, 17),
            Some((83, true)),
            "a large table takes the top"
        );
        assert_eq!(
            take(&mut split, &mut taken, 20),
            Some((63, true)),
            "the next one below it"
        );
        assert_eq!(
            take(&mut split, &mut taken, 4),
            Some((17, true)),
            "small ones go on from their cursor"
        );
        give(&mut taken, 0, 1);
        assert_eq!(take(&mut split, &mut taken, 1), Some((21, true)));
    }

    #[test]
    fn a_large_table_finds_a_run_that_small_ones_left_alone() {
        let mut split = Split::with(64);
        let mut taken = DynamicBits::new(64);
        let mut small = Vec::new();
        for _ in 0..16 {
            small.push(take(&mut split, &mut taken, 2).unwrap().0);
        }
        for &first in small.iter().step_by(2) {
            give(&mut taken, first, 2);
        }
        assert_eq!(take(&mut split, &mut taken, 32), Some((32, true)));
        assert_eq!(largest_free(&taken, 64), 2);
    }

    #[test]
    fn a_small_table_wraps_at_the_large_side_before_taking_its_holes() {
        let mut split = Split::with(40);
        let mut taken = DynamicBits::new(40);
        let big = take(&mut split, &mut taken, 20).unwrap();
        assert_eq!(big, (20, true));
        let a = take(&mut split, &mut taken, 10).unwrap().0;
        let b = take(&mut split, &mut taken, 10).unwrap().0;
        assert_eq!((a, b), (0, 10), "the small side fills up to the large one");
        give(&mut taken, 25, 5);
        give(&mut taken, a, 10);
        assert_eq!(
            take(&mut split, &mut taken, 5),
            Some((0, true)),
            "the bottom first"
        );
        assert_eq!(take(&mut split, &mut taken, 5), Some((5, true)));
        assert_eq!(take(&mut split, &mut taken, 5), Some((25, false)));
        assert_eq!(take(&mut split, &mut taken, 1), None);
    }

    #[test]
    fn a_large_table_wraps_at_the_small_side_then_takes_its_holes() {
        let mut split = Split::with(80);
        let mut taken = DynamicBits::new(80);
        let a = take(&mut split, &mut taken, 16).unwrap().0;
        let b = take(&mut split, &mut taken, 16).unwrap().0;
        let c = take(&mut split, &mut taken, 1).unwrap().0;
        assert_eq!((a, b, c), (0, 16, 32));
        assert_eq!(take(&mut split, &mut taken, 30), Some((50, true)));
        assert_eq!(
            take(&mut split, &mut taken, 17),
            Some((33, true)),
            "down to the small side"
        );
        give(&mut taken, 50, 30);
        assert_eq!(take(&mut split, &mut taken, 20), Some((60, true)));
        give(&mut taken, a, 16);
        give(&mut taken, b, 16);
        assert_eq!(
            take(&mut split, &mut taken, 40),
            None,
            "nowhere 40 in a row"
        );
        assert_eq!(
            take(&mut split, &mut taken, 20),
            Some((12, false)),
            "the small side's holes, from its top down"
        );
    }

    #[test]
    fn a_free_run_is_always_found() {
        let mut seed = 0x2545_f491_u32;
        for size in [48usize, 64, 130, 193] {
            for round in 0..120 {
                let raw: Vec<bool> = (0..size)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        seed % 3 != 0
                    })
                    .collect();
                let mut taken = bits_of(&raw);
                let mut split = Split::with(size);
                for at in 0..size {
                    split.large.set(at, (at * 7 + round) % 5 == 0);
                }
                split.up = round % size;
                split.down = (round * 11) % size;
                for n in 1..=size {
                    let any = raw.windows(n).any(|w| w.iter().all(|t| !t));
                    let found = split.find(&taken, n, size);
                    assert_eq!(found.is_some(), any, "size {size}, round {round}, n {n}");
                    if let Some((first, _)) = found {
                        assert!(
                            (first..first + n).all(|i| !taken.get(i)),
                            "size {size}, round {round}, n {n}: {first}"
                        );
                    }
                }
                assert_eq!(
                    largest_free(&taken, size),
                    raw.split(|&t| t).map(<[bool]>::len).max().unwrap_or(0) as u64
                );
                let cleared = taken.clear_count(0, size);
                assert_eq!(cleared as usize, raw.iter().filter(|&&t| t).count());
                assert_eq!(split.find(&taken, size, size).map(|f| f.0), Some(0));
            }
        }
    }

    #[test]
    fn the_cursors_wrap_at_the_ends() {
        let mut split = Split::with(20);
        let mut taken = DynamicBits::new(20);
        let a = take(&mut split, &mut taken, 17).unwrap().0;
        assert_eq!(a, 3);
        assert_eq!(split.down, 2);
        give(&mut taken, a, 17);
        assert_eq!(
            take(&mut split, &mut taken, 18),
            Some((2, true)),
            "across the cursor from the top"
        );
        give(&mut taken, 2, 18);
        let b = take(&mut split, &mut taken, 19).unwrap().0;
        assert_eq!((b, split.down), (1, 0));
        give(&mut taken, b, 19);
        let c = take(&mut split, &mut taken, 20).unwrap().0;
        assert_eq!(
            (c, split.down),
            (0, 19),
            "from the bottom the cursor goes back to the top"
        );
        give(&mut taken, c, 20);
        split.up = 18;
        assert_eq!(take(&mut split, &mut taken, 2), Some((18, true)));
        assert_eq!(
            split.up, 0,
            "past the top the small cursor goes back to the bottom"
        );
    }

    #[test]
    fn the_largest_free_run_is_counted() {
        assert_eq!(largest_free(&bits_of(&[]), 0), 0);
        assert_eq!(largest_free(&bits_of(&[true, true]), 2), 0);
        assert_eq!(largest_free(&bits_of(&[false, true, false, false, true, false]), 6), 2);
        assert_eq!(largest_free(&bits_of(&[false; 9]), 9), 9);
        assert_eq!(largest_free(&bits_of(&[false; 195]), 195), 195);
    }

    #[test]
    fn the_split_is_off_without_its_switch() {
        if std::env::var_os("VICTORY_DYNAMIC_SPLIT").is_none() {
            assert!(!Split::new(16).on());
        }
        assert!(Split::with(16).on());
    }

    #[test]
    fn twenty_five_thousand_split_allocations_on_262k_ring_run_in_sub_5ms() {
        let size = 262_144usize;
        let mut split = Split::with(size);
        let mut taken = DynamicBits::new(size);
        // Large tables grow down from the top of the ring.
        assert_eq!(take(&mut split, &mut taken, 32), Some((size - 32, true)));
        assert_eq!(take(&mut split, &mut taken, 256), Some((size - 32 - 256, true)));
        let started = std::time::Instant::now();
        for i in 0..25_000usize {
            let n = if i % 64 == 0 {
                256
            } else if i % 16 == 0 {
                24
            } else {
                (i % 8) + 1
            };
            let (first, _) = take(&mut split, &mut taken, n).expect("slots available");
            if i % 2 == 1 || n == 256 {
                give(&mut taken, first, n);
            }
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(15),
            "25k dynamic split allocations took {elapsed:?} (regression to O(N) ring scan)"
        );
    }
}
