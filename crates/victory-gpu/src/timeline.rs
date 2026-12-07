//! 4.20 — the submitting thread's critical path, as `alt` phases in one run.
//!
//! WHY. `copystat` sums `Instant::elapsed` across threads (measurement rule 6), so a 92 ms
//! sum over four threads is ~23 ms of wall, and every Phase 4 lever that moved its own
//! counter moved nothing. Three hypotheses were left standing and nothing in the tree told
//! them apart (ROADMAP, "Contribution order"):
//!
//!   * **off the critical path** — the sum is not the wall; the work runs beside the frame.
//!   * **gated by a wait** — the thread is blocked on a fence, the queue, a lock or the card,
//!     and its own CPU is not the limiter.
//!   * **underpowered measurement** — a 7 % floor could not decide it.
//!
//! WHAT THIS MEASURES, on the submitting thread only:
//!
//!   * per phase, the **span** (wall between two boundaries) and the **sum** of the
//!     discrete waits inside it, so "work" and "wait" are separate numbers;
//!   * every discrete wait attributed to its cause: the `submitted` lock (another submission
//!     in preparation), a settle by `WHY_*` (card / fence / memory / stale), the card, the
//!     heap-sync join, the title's queue;
//!   * per submission, the **wall of the whole call** against the **sum of its phases**: the
//!     remainder is what no phase claims, which is the number that separates the three
//!     hypotheses.
//!
//! `VICTORY_SUBMIT_TIMELINE=1` on; `=alt` twenty seconds off and twenty on, in turn from the
//! first submission, each change said in the log; unset or `0` off, and then the marks cost
//! one `Instant::now` per submission and nothing else (the phase's own atomics are only
//! touched while on).
//!
//! Nothing here changes the order of work, the lists, the waits or the picture. It reads
//! clocks.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The phases of [`crate::host::Host::submit`], in order. A phase is the wall between two
/// boundaries; a wait recorded inside one is also counted in its own cause.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Phase {
    /// From the call to the `submitted` lock held: another submission was preparing.
    Lock,
    /// Joining the heap passes these lists wait for.
    Passes,
    /// Settling flights, or waiting for what is in the air (`late_blocked`).
    Deps,
    /// `sync_heaps` when not beside.
    Sync,
    /// The sweep over what no list names.
    Sweep,
    /// Slots that waited for a texture's host copy; the sync started beside.
    Refresh,
    /// The submission's one write-watch asking; a settle behind flights.
    Ask,
    /// `front::walk`, `run_deferred`, the preludes: command-list assembly.
    Lists,
    /// `Batch::flush`: the refreshes this submission pays for.
    Flush,
    /// The snapshots of the ranges shaders may write.
    Snapshots,
    /// The heap sync's join (`beside.join`).
    HeapJoin,
    /// `check_submission`, lanes, slot audit, a settle when card results run low.
    Capacity,
    /// `card_before`: what changed on the CPU side goes up.
    CardBefore,
    /// `ExecuteCommandLists` and `Signal`.
    Send,
    /// After the send: declared writes, texture backs, the relay's copy-back.
    After,
}

impl Phase {
    pub(crate) const ALL: [Self; 15] = [
        Self::Lock, Self::Passes, Self::Deps, Self::Sync, Self::Sweep, Self::Refresh,
        Self::Ask, Self::Lists, Self::Flush, Self::Snapshots, Self::HeapJoin, Self::Capacity,
        Self::CardBefore, Self::Send, Self::After,
    ];

    pub(crate) const NAMES: [&'static str; 15] = [
        "lock", "passes", "deps", "sync", "sweep", "refresh", "ask", "lists", "flush",
        "snapshots", "heap_join", "capacity", "card_before", "send", "after",
    ];

    fn index(self) -> usize {
        match self {
            Self::Lock => 0, Self::Passes => 1, Self::Deps => 2, Self::Sync => 3,
            Self::Sweep => 4, Self::Refresh => 5, Self::Ask => 6, Self::Lists => 7,
            Self::Flush => 8, Self::Snapshots => 9, Self::HeapJoin => 10, Self::Capacity => 11,
            Self::CardBefore => 12, Self::Send => 13, Self::After => 14,
        }
    }
}

/// What the `lists` phase is made of, in order. `lists` was the largest item on the
/// submitting thread (7-11 ms of a 16 ms call) and had no lever; these say which part of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Sub {
    /// `front::walk` over the submission's parts.
    Walk,
    /// Building the submission's per-copy refresh spans (a `HashMap` over every `Step::Refresh`
    /// of every list) before the one asking.
    AskSpans,
    /// `crate::watch::ask_once`: the kernel write-watch askings of the submission, by
    /// reservation when that is on, else `ask_ahead` plus one `GetWriteWatch` per range
    /// `ask_ahead` left alone.
    AskOnce,
    /// `look_at_holes`: the light refresh's re-ask of holes known by their bits
    /// (`NtQueryVirtualMemory`), done inside `ask_once`.
    AskHoles,
    /// `front::count` (diagnostics builds only): it builds a `HashSet` of the submission's
    /// view-memory copies and walks the (copy, part) pairs. Not production work, so it is
    /// timed apart from `Walk` rather than attributed to it.
    Count,
    /// `run_deferred`: the list's deferred steps, per list.
    Deferred,
    /// The shaders' notes list (`crate::memory::notes`), once a frame.
    Notes,
    /// The list's prelude.
    Prelude,
    /// `lists.push(list.list.cast())`: the casts themselves.
    Cast,
}

impl Sub {
    pub(crate) const ALL: [Self; 9] = [
        Self::Walk, Self::Count, Self::Deferred, Self::Notes, Self::Prelude, Self::Cast,
        Self::AskSpans, Self::AskOnce, Self::AskHoles,
    ];
    pub(crate) const NAMES: [&'static str; 9] = [
        "walk", "count", "deferred", "notes", "prelude", "cast",
        "ask_spans", "ask_once", "ask_holes",
    ];

    fn index(self) -> usize {
        match self {
            Self::Walk => 0, Self::Count => 1, Self::Deferred => 2, Self::Notes => 3,
            Self::Prelude => 4, Self::Cast => 5,
            Self::AskSpans => 6, Self::AskOnce => 7, Self::AskHoles => 8,
        }
    }
}

/// A discrete wait, attributed to what it waited for. The `WHY_*` values are
/// `crate::host`'s; they are named here so a report reads without the source.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Cause {
    /// The `submitted` lock: another submission held preparation.
    Lock,
    /// `WHY_SYNC` (2): the sweep's moment with nothing in the air.
    Sync,
    /// `WHY_CARD_DONE` (3): the card finished a flight.
    CardDone,
    /// `WHY_VALUE` (4): title memory reached a value.
    Value,
    /// `WHY_STALE` (5): a flight's copy-back wrote what this submission refreshes.
    Stale,
    /// `WHY_READ` (6): what this submission reads is still being written.
    Read,
    /// `WHY_RUN` (7): a list's own work.
    Run,
    /// `WHY_MOST` (8): the card's results run low.
    Most,
    /// `WHY_WRITES` (9): title memory the flights write.
    Writes,
    /// `WHY_FENCE` (10): a host fence.
    Fence,
    /// The heap sync's join.
    HeapJoin,
    /// The card, in `card_before` / the relay's fetch.
    Card,
    /// The title's queue: a memory wait at a queue head.
    Queue,
}

impl Cause {
    pub(crate) const ALL: [Self; 13] = [
        Self::Lock, Self::Sync, Self::CardDone, Self::Value, Self::Stale, Self::Read,
        Self::Run, Self::Most, Self::Writes, Self::Fence, Self::HeapJoin, Self::Card,
        Self::Queue,
    ];

    pub(crate) const NAMES: [&'static str; 13] = [
        "lock", "why_sync", "why_card_done", "why_value", "why_stale", "why_read",
        "why_run", "why_most", "why_writes", "why_fence", "heap_join", "card", "queue",
    ];

    fn index(self) -> usize {
        match self {
            Self::Lock => 0, Self::Sync => 1, Self::CardDone => 2, Self::Value => 3,
            Self::Stale => 4, Self::Read => 5, Self::Run => 6, Self::Most => 7,
            Self::Writes => 8, Self::Fence => 9, Self::HeapJoin => 10, Self::Card => 11,
            Self::Queue => 12,
        }
    }

    /// `crate::host`'s `WHY_*` number to a cause.
    pub(crate) fn of_why(why: usize) -> Self {
        match why {
            2 => Self::Sync,
            3 => Self::CardDone,
            4 => Self::Value,
            5 => Self::Stale,
            6 => Self::Read,
            7 => Self::Run,
            8 => Self::Most,
            9 => Self::Writes,
            10 => Self::Fence,
            _ => Self::Run,
        }
    }
}

/// Which thread the phases are on. The submitting thread's own path is the question; the
/// others are recorded so a phase that lands elsewhere is visible instead of missing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Thread {
    /// `victory-submit`: a submission sent ahead (`late`).
    Submit,
    /// The recording thread that calls `execute` and waits.
    Recording,
    /// `victory-late-wait`.
    LateWait,
    /// Any other thread that entered the path.
    Other,
}

impl Thread {
    const ALL: [Self; 4] = [Self::Submit, Self::Recording, Self::LateWait, Self::Other];
    const NAMES: [&'static str; 4] = ["submit", "recording", "late_wait", "other"];

    fn index(self) -> usize {
        match self {
            Self::Submit => 0, Self::Recording => 1, Self::LateWait => 2, Self::Other => 3,
        }
    }
}

/// 0 off, 1 on, 2 `alt`.
static MODE: LazyLock<u8> = LazyLock::new(|| match std::env::var("VICTORY_SUBMIT_TIMELINE").as_deref() {
    Ok("1") => 1,
    Ok("alt") => 2,
    _ => 0,
});
/// Where the `alt` phases count from: the first submission measured.
static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);
/// The phase last said: 0 off, 1 on, 2 none yet.
static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn mode() -> u8 {
    *MODE
}

/// Whether the timeline is measuring now. With `alt`, the phase of now; each change is said
/// in the log, so an A/B reads its own windows off the log.
pub(crate) fn on() -> bool {
    match mode() {
        0 => false,
        1 => true,
        _ => {
            let now = (EPOCH.elapsed().as_secs() / 20) % 2 == 1;
            let last = LAST.swap(u8::from(now), Relaxed);
            if last != u8::from(now) && last != 2 {
                let t = take();
                tracing::info!(
                    "submit timeline {} (VICTORY_SUBMIT_TIMELINE=alt); since the change before: {}",
                    if now { "ON" } else { "off" },
                    text(&t.phases, &t.waits, t.subs, t.wall, t.sum, t.longest,
                         &t.sub_ns, &t.kind_ns, &t.kind_n, &KIND_NAMES, &t.walk, &t.walk_largest,
                         &t.ask_holes_ns, &t.ask_holes_n),
                );
            } else if last == 2 {
                tracing::info!("submit timeline measured in twenty-second phases (VICTORY_SUBMIT_TIMELINE=alt)");
            }
            now
        }
    }
}

/// Per (thread, phase): total ns, the longest, and how many submissions had it.
const T: usize = Thread::ALL.len();
const P: usize = 15;
const C: usize = Cause::ALL.len();
const S: usize = Sub::ALL.len();

static PHASE_NS: [AtomicU64; T * P] = [const { AtomicU64::new(0) }; T * P];
static PHASE_MAX: [AtomicU64; T * P] = [const { AtomicU64::new(0) }; T * P];
static PHASE_N: [AtomicU64; T * P] = [const { AtomicU64::new(0) }; T * P];
/// Per (thread, cause): total ns of discrete waits, and how many.
static CAUSE_NS: [AtomicU64; T * C] = [const { AtomicU64::new(0) }; T * C];
static CAUSE_N: [AtomicU64; T * C] = [const { AtomicU64::new(0) }; T * C];
/// Per thread: what `front::walk` read, summed (`crate::host::front::Walked`'s fields).
static WALK_STEPS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALK_TOUCHES: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALK_REFRESH: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALK_WRITE: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALK_TITLE: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALK_PARTS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALK_PAIRS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALK_LARGEST: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALK_NAMED: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALK_KEPT: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALK_CALLS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];

/// Adds one `front::walk`'s counts to this thread's totals.
#[allow(clippy::too_many_arguments)]
pub(crate) fn walked(
    steps: u64, touches: u64, refresh: u64, write: u64, title: u64,
    parts: u64, pairs: u64, largest: u64, named: u64, kept: u64,
) {
    if !on() {
        return;
    }
    let t = this_thread().index();
    add(&WALK_STEPS[t], steps);
    add(&WALK_TOUCHES[t], touches);
    add(&WALK_REFRESH[t], refresh);
    add(&WALK_WRITE[t], write);
    add(&WALK_TITLE[t], title);
    add(&WALK_PARTS[t], parts);
    add(&WALK_PAIRS[t], pairs);
    max(&WALK_LARGEST[t], largest);
    add(&WALK_NAMED[t], named);
    add(&WALK_KEPT[t], kept);
    add(&WALK_CALLS[t], 1);
}

/// Per thread: `look_at_holes` inside `ask_once` (`NtQueryVirtualMemory` on holes known by
/// their bits), total ns and how many submissions ran it.
static ASK_HOLES_NS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static ASK_HOLES_N: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];

/// One submission's `look_at_holes` time ([`crate::watch::ask_once`]).
pub(crate) fn ask_holes(ns: u64) {
    if !on() {
        return;
    }
    let t = this_thread().index();
    add(&ASK_HOLES_NS[t], ns);
    add(&ASK_HOLES_N[t], 1);
}

/// 3b: inside one `Step::Copy` of a list (`crate::host::run_deferred`), the three things it
/// does, per thread: total ns and how many copies. Bracketed rather than inferred: the
/// ~700 us a copy costs was previously attributed to "a question to Windows" without
/// measuring each sub-step directly.
static COPY_NS: [[AtomicU64; 3]; T] = [const { [const { AtomicU64::new(0) }; 3] }; T];
static COPY_N: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
/// What the destination commit check and the kernel copy cost, kept apart inside `copy_mapped`.
static COPY_MAPPED_NS: [[AtomicU64; 2]; T] = [const { [const { AtomicU64::new(0) }; 2] }; T];

/// Which part of a `Step::Copy`.
pub(crate) const COPY_TITLE_WROTE: usize = 0;
pub(crate) const COPY_MAPPED: usize = 1;
pub(crate) const COPY_WROTE: usize = 2;
/// Inside `copy_mapped`: the destination question, and the copy itself.
pub(crate) const MAPPED_ASK: usize = 0;
pub(crate) const MAPPED_COPY: usize = 1;

/// One bracket inside a `Step::Copy` (`kind` is one of the `COPY_*` above).
#[inline]
pub(crate) fn copy_part(kind: usize, ns: u64) {
    if !on() {
        return;
    }
    let t = this_thread().index();
    add(&COPY_NS[t][kind], ns);
    if kind == COPY_MAPPED {
        add(&COPY_N[t], 1);
    }
}

/// One bracket inside `copy_mapped` (`kind` is `MAPPED_ASK` or `MAPPED_COPY`).
#[inline]
pub(crate) fn copy_mapped_part(kind: usize, ns: u64) {
    if !on() {
        return;
    }
    add(&COPY_MAPPED_NS[this_thread().index()][kind], ns);
}

/// 3b: inside `Batch::front_next` (what a `Step::Copy`'s step timer was really paying for),
/// per thread: total ns of its two costly parts and how many calls.
static FRONT_ASK_NS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static FRONT_SPREAD_NS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static FRONT_UPDATE_NS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static FRONT_CALLS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];

/// One bracket inside `Batch::front_next`: 0 the `ask_ahead`, 1 the `frontwide::spread`,
/// 2 the updates the part's copies are brought up to date with.
#[inline]
pub(crate) fn front_part(kind: usize, ns: u64) {
    if !on() {
        return;
    }
    let t = this_thread().index();
    match kind {
        0 => add(&FRONT_ASK_NS[t], ns),
        1 => add(&FRONT_SPREAD_NS[t], ns),
        _ => add(&FRONT_UPDATE_NS[t], ns),
    }
    if kind == 0 {
        add(&FRONT_CALLS[t], 1);
    }
}

pub(crate) const FRONT_ASK: usize = 0;
pub(crate) const FRONT_SPREAD: usize = 1;
pub(crate) const FRONT_UPDATE: usize = 2;

/// Per (thread, sub-phase of `lists`): total ns and how many.
static SUB_NS: [AtomicU64; T * S] = [const { AtomicU64::new(0) }; T * S];
/// Per (thread, deferred-step kind): total ns and how many (`DeferredKind::of`).
const K: usize = 16;
static KIND_NS: [AtomicU64; T * K] = [const { AtomicU64::new(0) }; T * K];
static KIND_N: [AtomicU64; T * K] = [const { AtomicU64::new(0) }; T * K];
/// Per thread: submissions, their whole-call wall, and the sum of their phase spans.
static SUBS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALL_NS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static SUM_NS: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];
static WALL_MAX: [AtomicU64; T] = [const { AtomicU64::new(0) }; T];

thread_local! {
    /// Which kind of thread this is, set at the entry points.
    static ROLE: std::cell::Cell<Thread> = const { std::cell::Cell::new(Thread::Other) };
}

/// Names this thread's role for the timeline ([`crate::host`]'s entry points).
pub(crate) fn role(thread: Thread) {
    ROLE.with(|r| r.set(thread));
}

fn this_thread() -> Thread {
    ROLE.with(|r| r.get())
}

fn add(counter: &AtomicU64, ns: u64) {
    counter.fetch_add(ns, Relaxed);
}

fn max(counter: &AtomicU64, ns: u64) {
    counter.fetch_max(ns, Relaxed);
}

/// One submission's phases, filled as it goes. Dropped without [`Submission::finish`] when
/// the path returns early, so an early return is not counted as a zero.
pub(crate) struct Submission {
    thread: Thread,
    began: Instant,
    last: Instant,
    spans: [u64; P],
    waits: [u64; C],
    wait_n: [u64; C],
    subs: [u64; S],
    sub_n: [u64; S],
    kinds: [u64; K],
    kind_n: [u64; K],
    /// Inside `lists` the sub-phase clock runs; outside it this is `None`.
    sub_last: Option<Instant>,
    sub_open: Option<Sub>,
    live: bool,
}

impl Submission {
    /// Starts a submission's timeline. `None` when off: the caller then skips every mark.
    pub(crate) fn begin() -> Option<Self> {
        if !on() {
            return None;
        }
        let now = Instant::now();
        Some(Self {
            thread: this_thread(),
            began: now,
            last: now,
            spans: [0; P],
            waits: [0; C],
            wait_n: [0; C],
            subs: [0; S],
            sub_n: [0; S],
            kinds: [0; K],
            kind_n: [0; K],
            sub_last: None,
            sub_open: None,
            live: true,
        })
    }

    /// Closes the phase that ends here and opens the next.
    #[inline]
    pub(crate) fn mark(&mut self, phase: Phase) {
        if self.live {
            let now = Instant::now();
            let ns = now.saturating_duration_since(self.last).as_nanos() as u64;
            self.spans[phase.index()] += ns;
            self.last = now;
        }
    }

    /// Starts the sub-phase `sub` of `lists`. The one named before it is closed by this.
    #[inline]
    pub(crate) fn sub_open(&mut self, sub: Sub) {
        if self.live {
            let now = Instant::now();
            if let (Some(last), Some(open)) = (self.sub_last.replace(now), self.sub_open) {
                let ns = now.saturating_duration_since(last).as_nanos() as u64;
                self.subs[open.index()] += ns;
                self.sub_n[open.index()] += 1;
            }
            self.sub_open = Some(sub);
        }
    }

    /// Closes the running sub-phase of `lists`.
    #[inline]
    pub(crate) fn sub_close(&mut self) {
        if self.live {
            if let (Some(last), Some(open)) = (self.sub_last.take(), self.sub_open.take()) {
                let ns = Instant::now().saturating_duration_since(last).as_nanos() as u64;
                self.subs[open.index()] += ns;
                self.sub_n[open.index()] += 1;
            }
        }
    }

    /// One deferred step of a list, by its kind (`crate::host::DeferredKind::of` as a number)
    /// and how long it took.
    #[inline]
    pub(crate) fn step(&mut self, kind: usize, ns: u64) {
        if self.live && kind < K {
            self.kinds[kind] += ns;
            self.kind_n[kind] += 1;
        }
    }

    /// A discrete wait inside the current phase, with its cause.
    #[inline]
    pub(crate) fn wait(&mut self, cause: Cause, started: Instant) {
        if self.live {
            let ns = started.elapsed().as_nanos() as u64;
            self.waits[cause.index()] += ns;
            self.wait_n[cause.index()] += 1;
        }
    }

    /// Ends the submission: the last phase, then the whole-call wall against the phases' sum.
    pub(crate) fn finish(mut self, last: Phase) {
        if !self.live {
            return;
        }
        self.sub_close();
        self.mark(last);
        self.live = false;
        let t = self.thread.index();
        for q in 0..S {
            let at = t * S + q;
            if self.subs[q] != 0 {
                add(&SUB_NS[at], self.subs[q]);
            }
        }
        for k in 0..K {
            let at = t * K + k;
            if self.kinds[k] != 0 {
                add(&KIND_NS[at], self.kinds[k]);
                add(&KIND_N[at], self.kind_n[k]);
            }
        }
        for p in 0..P {
            let at = t * P + p;
            let ns = self.spans[p];
            if ns != 0 {
                add(&PHASE_NS[at], ns);
                max(&PHASE_MAX[at], ns);
                add(&PHASE_N[at], 1);
            }
        }
        for c in 0..C {
            let at = t * C + c;
            if self.waits[c] != 0 {
                add(&CAUSE_NS[at], self.waits[c]);
                add(&CAUSE_N[at], self.wait_n[c]);
            }
        }
        let wall = self.began.elapsed().as_nanos() as u64;
        let sum: u64 = self.spans.iter().sum();
        add(&SUBS[t], 1);
        add(&WALL_NS[t], wall);
        add(&SUM_NS[t], sum);
        max(&WALL_MAX[t], wall);
    }
}

/// What one report is made of: the phases, the waits, and per thread the submissions, the
/// whole-call wall, the phases' sum and the longest call. Taken together and zeroed, so the
/// wall and the sum are read from the same instant as the phases they are compared with.
struct Taken {
    phases: [u64; T * P],
    waits: [u64; T * C],
    subs: [u64; T],
    wall: [u64; T],
    sum: [u64; T],
    longest: [u64; T],
    /// The sub-phases of `lists`, per thread.
    sub_ns: [u64; T * S],
    /// The deferred-step kinds, per thread: total ns and count.
    kind_ns: [u64; T * K],
    kind_n: [u64; T * K],
    /// What `front::walk` read, per thread: steps, touches, refresh, write, title, parts,
    /// pairs, named parts, kept copies, calls.
    walk: [[u64; 10]; T],
    walk_largest: [u64; T],
    ask_holes_ns: [u64; T],
    ask_holes_n: [u64; T],
}

fn take() -> Taken {
    let mut t = Taken {
        phases: [0; T * P],
        waits: [0; T * C],
        subs: [0; T],
        wall: [0; T],
        sum: [0; T],
        longest: [0; T],
        sub_ns: [0; T * S],
        kind_ns: [0; T * K],
        kind_n: [0; T * K],
        walk: [[0; 10]; T],
        walk_largest: [0; T],
        ask_holes_ns: [0; T],
        ask_holes_n: [0; T],
    };
    for i in 0..T {
        t.ask_holes_ns[i] = ASK_HOLES_NS[i].swap(0, Relaxed);
        t.ask_holes_n[i] = ASK_HOLES_N[i].swap(0, Relaxed);
    }
    for i in 0..T * S {
        t.sub_ns[i] = SUB_NS[i].swap(0, Relaxed);
    }
    for i in 0..T {
        t.walk[i] = [
            WALK_STEPS[i].swap(0, Relaxed), WALK_TOUCHES[i].swap(0, Relaxed),
            WALK_REFRESH[i].swap(0, Relaxed), WALK_WRITE[i].swap(0, Relaxed),
            WALK_TITLE[i].swap(0, Relaxed), WALK_PARTS[i].swap(0, Relaxed),
            WALK_PAIRS[i].swap(0, Relaxed), WALK_NAMED[i].swap(0, Relaxed),
            WALK_KEPT[i].swap(0, Relaxed), WALK_CALLS[i].swap(0, Relaxed),
        ];
        t.walk_largest[i] = WALK_LARGEST[i].swap(0, Relaxed);
    }
    for i in 0..T * K {
        t.kind_ns[i] = KIND_NS[i].swap(0, Relaxed);
        t.kind_n[i] = KIND_N[i].swap(0, Relaxed);
    }
    for i in 0..T * P {
        t.phases[i] = PHASE_NS[i].swap(0, Relaxed);
        PHASE_MAX[i].store(0, Relaxed);
        PHASE_N[i].store(0, Relaxed);
    }
    for i in 0..T * C {
        t.waits[i] = CAUSE_NS[i].swap(0, Relaxed);
        CAUSE_N[i].swap(0, Relaxed);
    }
    for i in 0..T {
        for k in 0..3 {
            COPY_NS[i][k].swap(0, Relaxed);
        }
        for k in 0..2 {
            COPY_MAPPED_NS[i][k].swap(0, Relaxed);
        }
        COPY_N[i].swap(0, Relaxed);
        FRONT_ASK_NS[i].swap(0, Relaxed);
        FRONT_SPREAD_NS[i].swap(0, Relaxed);
        FRONT_UPDATE_NS[i].swap(0, Relaxed);
        FRONT_CALLS[i].swap(0, Relaxed);
        t.subs[i] = SUBS[i].swap(0, Relaxed);
        t.wall[i] = WALL_NS[i].swap(0, Relaxed);
        t.sum[i] = SUM_NS[i].swap(0, Relaxed);
        t.longest[i] = WALL_MAX[i].swap(0, Relaxed);
    }
    t
}

/// The line's text: per thread, the whole-call wall against the phases' sum, then the phases
/// by span, then the waits by cause.
#[allow(clippy::too_many_arguments)]
fn text(
    phases: &[u64; T * P],
    waits: &[u64; T * C],
    subs: [u64; T],
    wall: [u64; T],
    sum: [u64; T],
    longest: [u64; T],
    sub_ns: &[u64; T * S],
    kind_ns: &[u64; T * K],
    kind_n: &[u64; T * K],
    kind_names: &[&str; K],
    walk: &[[u64; 10]; T],
    walk_largest: &[u64; T],
    ask_holes_ns: &[u64; T],
    ask_holes_n: &[u64; T],
) -> String {
    let mut out = String::new();
    for t in 0..T {
        let n = subs[t];
        if n == 0 {
            continue;
        }
        let wall = wall[t];
        let sum = sum[t];
        let longest = longest[t];
        out += &format!(
            "\n  [{}] {} submissions: whole call {:.2} ms each (longest {:.2}), phases sum {:.2} ms, \
             unattributed {:.2} ms",
            Thread::NAMES[t],
            n,
            wall as f64 / 1e6 / n as f64,
            longest as f64 / 1e6,
            sum as f64 / 1e6 / n as f64,
            (wall.saturating_sub(sum)) as f64 / 1e6 / n as f64,
        );
        let mut parts = String::new();
        for p in 0..P {
            let ns = phases[t * P + p];
            if ns != 0 {
                parts += &format!("{} {:.2}", Phase::NAMES[p], ns as f64 / 1e6 / n as f64);
            }
        }
        if !parts.is_empty() {
            out += &format!("\n    ms a submission by phase: {parts}");
        }
        let mut causes = String::new();
        for c in 0..C {
            let ns = waits[t * C + c];
            if ns != 0 {
                causes += &format!("{} {:.2}", Cause::NAMES[c], ns as f64 / 1e6 / n as f64);
            }
        }
        if !causes.is_empty() {
            out += &format!("\n    ms a submission in waits by cause: {causes}");
        }
        let mut inside = String::new();
        for q in 0..S {
            let ns = sub_ns[t * S + q];
            if ns != 0 {
                inside += &format!("{} {:.2}", Sub::NAMES[q], ns as f64 / 1e6 / n as f64);
            }
        }
        if !inside.is_empty() {
            out += &format!("\n    ms a submission inside `lists`: {inside}");
        }
        let w = walk[t];
        if w[9] != 0 {
            let calls = w[9];
            out += &format!(
                "\n    front::walk read a submission: {} deferred steps -> {} touches ({} refresh, {} write, {} title) \
                 -> {} parts ({} named, largest {} pairs), {} (copy, part) pairs, {} copies kept",
                w[0] as f64 / calls as f64,
                w[1] as f64 / calls as f64,
                w[2] as f64 / calls as f64,
                w[3] as f64 / calls as f64,
                w[4] as f64 / calls as f64,
                w[5] as f64 / calls as f64,
                w[7] as f64 / calls as f64,
                walk_largest[t],
                w[6] as f64 / calls as f64,
                w[8] as f64 / calls as f64,
            );
        }
        if ask_holes_n[t] != 0 {
            out += &format!(
                "\n    ask_once's look_at_holes (NtQueryVirtualMemory on holes): {:.3} ms a submission",
                ask_holes_ns[t] as f64 / 1e6 / n as f64,
            );
        }
        let fc = FRONT_CALLS[t].load(Relaxed);
        if fc != 0 {
            out += &format!(
                "\n    Batch::front_next ({:.1} calls a submission): ask_ahead {:.3} ms, \
                 frontwide::spread {:.3} ms, bringing the part's copies up to date {:.3} ms",
                fc as f64 / n as f64,
                FRONT_ASK_NS[t].load(Relaxed) as f64 / 1e6 / n as f64,
                FRONT_SPREAD_NS[t].load(Relaxed) as f64 / 1e6 / n as f64,
                FRONT_UPDATE_NS[t].load(Relaxed) as f64 / 1e6 / n as f64,
            );
        }
        let cn = COPY_N[t].load(Relaxed);
        if cn != 0 {
            let g = |k: usize| COPY_NS[t][k].load(Relaxed) as f64 / 1e6 / n as f64;
            let mg = |k: usize| COPY_MAPPED_NS[t][k].load(Relaxed) as f64 / 1e6 / n as f64;
            out += &format!(
                "\n    inside Step::Copy ({:.1} copies a submission): title_wrote {:.3} ms, \
                 copy_mapped {:.3} ms (of it: ask {:.3}, copy {:.3}), watch::wrote {:.3} ms",
                cn as f64 / n as f64,
                g(COPY_TITLE_WROTE),
                g(COPY_MAPPED),
                mg(MAPPED_ASK),
                mg(MAPPED_COPY),
                g(COPY_WROTE),
            );
        }
        let mut steps = String::new();
        for k in 0..K {
            let ns = kind_ns[t * K + k];
            if ns != 0 {
                steps += &format!(
                    "{} {:.2} ({} steps, {:.1} us each)",
                    kind_names[k],
                    ns as f64 / 1e6 / n as f64,
                    kind_n[t * K + k] / n,
                    ns as f64 / 1e3 / kind_n[t * K + k].max(1) as f64,
                );
            }
        }
        if !steps.is_empty() {
            out += &format!("\n    ms a submission in deferred steps: {steps}");
        }
    }
    out
}

/// The deferred-step kind names, by `crate::host::DeferredKind`'s discriminant order.
static KIND_NAMES: LazyLock<[&'static str; K]> = LazyLock::new(|| {
    let mut names = ["?"; K];
    for (i, n) in ["copy", "fill", "refresh_queue", "title_work", "host_work", "gpu_write",
                   "texture", "heap_pass", "prelude", "texture_host", "inspect"].into_iter().enumerate() {
        names[i] = n;
    }
    names
});

/// The timeline's line for the frame meter. Empty when off or nothing was measured.
pub(crate) fn line() -> String {
    if mode() == 0 {
        return String::new();
    }
    let mut any = false;
    for i in 0..T {
        if SUBS[i].load(Relaxed) != 0 {
            any = true;
        }
    }
    if !any {
        return String::new();
    }
    // (A live look, not taken: the meter line leaves the counters for the `alt` report.)
    let phases: [u64; T * P] = std::array::from_fn(|i| PHASE_NS[i].load(Relaxed));
    let waits: [u64; T * C] = std::array::from_fn(|i| CAUSE_NS[i].load(Relaxed));
    let subs: [u64; T] = std::array::from_fn(|i| SUBS[i].load(Relaxed));
    let wall: [u64; T] = std::array::from_fn(|i| WALL_NS[i].load(Relaxed));
    let sum: [u64; T] = std::array::from_fn(|i| SUM_NS[i].load(Relaxed));
    let longest: [u64; T] = std::array::from_fn(|i| WALL_MAX[i].load(Relaxed));
    let sub_ns: [u64; T * S] = std::array::from_fn(|i| SUB_NS[i].load(Relaxed));
    let kind_ns: [u64; T * K] = std::array::from_fn(|i| KIND_NS[i].load(Relaxed));
    let kind_n: [u64; T * K] = std::array::from_fn(|i| KIND_N[i].load(Relaxed));
    let walk: [[u64; 10]; T] = std::array::from_fn(|t| {
        [
            WALK_STEPS[t].load(Relaxed), WALK_TOUCHES[t].load(Relaxed), WALK_REFRESH[t].load(Relaxed),
            WALK_WRITE[t].load(Relaxed), WALK_TITLE[t].load(Relaxed), WALK_PARTS[t].load(Relaxed),
            WALK_PAIRS[t].load(Relaxed), WALK_NAMED[t].load(Relaxed), WALK_KEPT[t].load(Relaxed),
            WALK_CALLS[t].load(Relaxed),
        ]
    });
    let walk_largest: [u64; T] = std::array::from_fn(|i| WALK_LARGEST[i].load(Relaxed));
    let ask_holes_ns: [u64; T] = std::array::from_fn(|i| ASK_HOLES_NS[i].load(Relaxed));
    let ask_holes_n: [u64; T] = std::array::from_fn(|i| ASK_HOLES_N[i].load(Relaxed));
    format!(
        "submit timeline (VICTORY_SUBMIT_TIMELINE), since the last line:{}",
        text(&phases, &waits, subs, wall, sum, longest, &sub_ns, &kind_ns, &kind_n, &KIND_NAMES, &walk, &walk_largest, &ask_holes_ns, &ask_holes_n)
    )
}

/// The meter's line: a LIVE look, not a take. Taking here zeroed the counters every second,
/// so the 20-second `alt` report that followed held only the last second or so of submissions
/// (14 instead of ~1,100) -- the per-submission ratios were right, the totals were not.
pub(crate) fn report() -> String {
    if mode() == 0 {
        return String::new();
    }
    let mut any = false;
    for i in 0..T {
        if SUBS[i].load(Relaxed) != 0 {
            any = true;
        }
    }
    if !any {
        return String::new();
    }
    let phases: [u64; T * P] = std::array::from_fn(|i| PHASE_NS[i].load(Relaxed));
    let waits: [u64; T * C] = std::array::from_fn(|i| CAUSE_NS[i].load(Relaxed));
    let subs: [u64; T] = std::array::from_fn(|i| SUBS[i].load(Relaxed));
    let wall: [u64; T] = std::array::from_fn(|i| WALL_NS[i].load(Relaxed));
    let sum: [u64; T] = std::array::from_fn(|i| SUM_NS[i].load(Relaxed));
    let longest: [u64; T] = std::array::from_fn(|i| WALL_MAX[i].load(Relaxed));
    let sub_ns: [u64; T * S] = std::array::from_fn(|i| SUB_NS[i].load(Relaxed));
    let kind_ns: [u64; T * K] = std::array::from_fn(|i| KIND_NS[i].load(Relaxed));
    let kind_n: [u64; T * K] = std::array::from_fn(|i| KIND_N[i].load(Relaxed));
    let walk: [[u64; 10]; T] = std::array::from_fn(|t| {
        [
            WALK_STEPS[t].load(Relaxed), WALK_TOUCHES[t].load(Relaxed), WALK_REFRESH[t].load(Relaxed),
            WALK_WRITE[t].load(Relaxed), WALK_TITLE[t].load(Relaxed), WALK_PARTS[t].load(Relaxed),
            WALK_PAIRS[t].load(Relaxed), WALK_NAMED[t].load(Relaxed), WALK_KEPT[t].load(Relaxed),
            WALK_CALLS[t].load(Relaxed),
        ]
    });
    let walk_largest: [u64; T] = std::array::from_fn(|i| WALK_LARGEST[i].load(Relaxed));
    let ask_holes_ns: [u64; T] = std::array::from_fn(|i| ASK_HOLES_NS[i].load(Relaxed));
    let ask_holes_n: [u64; T] = std::array::from_fn(|i| ASK_HOLES_N[i].load(Relaxed));
    format!(
        "submit timeline (VICTORY_SUBMIT_TIMELINE), since the last phase change:{}",
        text(&phases, &waits, subs, wall, sum, longest, &sub_ns, &kind_ns, &kind_n, &KIND_NAMES, &walk, &walk_largest, &ask_holes_ns, &ask_holes_n)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names and the indices agree, and every phase and cause is in `ALL` exactly once:
    /// a report that read a name from the wrong index would attribute a cost to the wrong
    /// phase, which is the whole thing this module exists to avoid.
    #[test]
    fn a_phase_is_named_at_its_own_index() {
        let expected = [
            (Phase::Lock, "lock"), (Phase::Passes, "passes"), (Phase::Deps, "deps"),
            (Phase::Sync, "sync"), (Phase::Sweep, "sweep"), (Phase::Refresh, "refresh"),
            (Phase::Ask, "ask"), (Phase::Lists, "lists"), (Phase::Flush, "flush"),
            (Phase::Snapshots, "snapshots"), (Phase::HeapJoin, "heap_join"),
            (Phase::Capacity, "capacity"), (Phase::CardBefore, "card_before"),
            (Phase::Send, "send"), (Phase::After, "after"),
        ];
        assert_eq!(expected.len(), Phase::ALL.len());
        for (p, name) in expected {
            assert_eq!(Phase::NAMES[p.index()], name);
            assert_eq!(Phase::ALL.iter().filter(|&&q| q == p).count(), 1, "{name} is in ALL once");
        }
        assert_eq!(Cause::ALL.len(), Cause::NAMES.len());
        for c in Cause::ALL {
            assert_eq!(Cause::ALL.iter().filter(|&&d| d == c).count(), 1);
        }
    }

    /// `WHY_*` numbers map to the causes they name.
    #[test]
    fn a_why_number_is_its_cause() {
        assert_eq!(Cause::of_why(2), Cause::Sync);
        assert_eq!(Cause::of_why(3), Cause::CardDone);
        assert_eq!(Cause::of_why(4), Cause::Value);
        assert_eq!(Cause::of_why(5), Cause::Stale);
        assert_eq!(Cause::of_why(6), Cause::Read);
        assert_eq!(Cause::of_why(8), Cause::Most);
        assert_eq!(Cause::of_why(9), Cause::Writes);
        assert_eq!(Cause::of_why(10), Cause::Fence);
    }

    /// Off by default in the test environment: a submission costs one clock read.
    #[test]
    fn nothing_is_measured_when_off() {
        // (The switch is read once per process; the test binary is not run with it.)
        if mode() == 0 {
            assert!(Submission::begin().is_none());
        }
    }
}
