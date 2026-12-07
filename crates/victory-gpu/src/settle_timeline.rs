//! `VICTORY_SETTLE_TIMELINE=1`: what a settle's wait was waiting FOR.
//!
//! Why. `relay_wait` (`crate::host`) is one `Condvar::wait` loop, and the
//! frame line reports its whole length as "waiting for the card": 32.7 ms a
//! frame on the submitting thread, the largest single blocked item in the
//! frame. That number has never been
//! split, so two very different waits have been read as one:
//!
//! - **the card had not run the line's last flight** — nothing to land yet, and
//!   no amount of landing work would shorten it;
//! - **the card had run it and the relay was still landing** — the fetch, the
//!   merge and the copy-back of what shaders wrote, which is the 46.27 ms of
//!   `card_back` on the relay's one thread.
//!
//! They need opposite fixes, so the split decides which lever exists.
//!
//! How. On every pass of the wait loop, before sleeping, the probe takes the
//! card's completed fence value and the line's state, and charges the time
//! since the previous pass to whichever held. The line is strictly ordered and
//! `landable` only ever takes a prefix, so "the card has reached the last
//! flight's fence value" means every flight is landable and the relay is the
//! only thing left.
//!
//! What it does not do: it does not change what the settle waits for, and with
//! the switch off `Probe::start` returns a probe whose every method is a
//! no-op on a `bool`.

use std::sync::Mutex;
use std::time::Instant;

/// `VICTORY_SETTLE_TIMELINE=1`.
pub(crate) fn on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_SETTLE_TIMELINE").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "a settle's wait is split by what it waited for: the card, or the relay landing what the card ran \
                 (VICTORY_SETTLE_TIMELINE=1)"
            );
        }
        on
    });
    *ON
}

/// What a settle's wait was spent on, since the last line.
#[derive(Default)]
struct Sums {
    /// Settles probed.
    waits: u64,
    /// Microseconds in all of them.
    total_us: u64,
    /// Microseconds with the card short of the line's last flight and nothing
    /// of ours queued: the card was idle.
    card_idle_us: u64,
    /// Microseconds with the card short of it and work of ours queued: the
    /// card was busy.
    card_busy_us: u64,
    /// Microseconds with the card done and the relay still landing.
    landing_us: u64,
    /// Microseconds with the line's flights all landed and something else
    /// still open (a signal behind them, `settling`).
    other_us: u64,
    /// Passes of the wait loop, and how many of them found the card done.
    passes: u64,
    passes_card_done: u64,
    /// Settles whose whole wait was the card idle.
    all_idle: u64,
    /// Settles whose whole wait was the card busy.
    all_busy: u64,
    /// Settles whose whole wait was the relay.
    all_landing: u64,
    /// Flights and host lists ahead of the wait's own when it began.
    backlog_flights: u64,
    backlog_lists: u64,
    /// The longest wait, and what it was.
    worst_us: u64,
    worst_idle_us: u64,
    worst_busy_us: u64,
    worst_landing_us: u64,
}

static SUMS: Mutex<Sums> = Mutex::new(Sums {
    waits: 0,
    total_us: 0,
    card_idle_us: 0,
    card_busy_us: 0,
    landing_us: 0,
    other_us: 0,
    passes: 0,
    passes_card_done: 0,
    all_idle: 0,
    all_busy: 0,
    all_landing: 0,
    backlog_flights: 0,
    backlog_lists: 0,
    worst_us: 0,
    worst_idle_us: 0,
    worst_busy_us: 0,
    worst_landing_us: 0,
});

/// What a pass of the wait loop found, for charging the time after it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    /// The card had not run the line's last flight, and had nothing of ours
    /// queued: the card was idle. Nothing we sent is being worked on.
    CardIdle,
    /// The card had not run the line's last flight, and had work of ours
    /// queued: the card is busy, with this submission's lists or with the
    /// flights ahead of it.
    CardBusy,
    /// The card had run it; the relay was still landing.
    Landing,
    /// Nothing left in the line to land.
    Other,
}

/// One settle's wait, sampled as it goes.
pub(crate) struct Probe {
    on: bool,
    last: Instant,
    /// What held at the last sample: the sleep that follows it is charged to
    /// this, including the final sleep, which ends the wait and is never
    /// sampled again.
    held: Held,
    card_idle_us: u64,
    card_busy_us: u64,
    landing_us: u64,
    other_us: u64,
    passes: u64,
    passes_card_done: u64,
    /// Flights ahead of the line's last one when the wait began, and the
    /// host lists in them: what the card has to get through first.
    backlog_flights: u64,
    backlog_lists: u64,
}

impl Probe {
    /// A probe for one wait; every method is a no-op with the switch off.
    pub(crate) fn start() -> Self {
        Self {
            on: on(),
            last: Instant::now(),
            held: Held::CardBusy,
            card_idle_us: 0,
            card_busy_us: 0,
            landing_us: 0,
            other_us: 0,
            passes: 0,
            passes_card_done: 0,
            backlog_flights: 0,
            backlog_lists: 0,
        }
    }

    /// Called before each sleep, with the line, what the card has completed,
    /// and what the card has of ours queued: charges the time since the
    /// previous pass to what held then, and notes what holds now.
    pub(crate) fn sample(&mut self, line: &crate::host::Line, completed: u64, queued: u64) {
        if !self.on {
            return;
        }
        let now = Instant::now();
        let us = now.saturating_duration_since(self.last).as_micros() as u64;
        self.last = now;
        self.charge(us, self.held);
        self.passes += 1;
        // The last flight in the line: what the card must reach before the
        // relay can land everything.
        let last_flight = line.line.iter().rev().find_map(|l| match l {
            crate::host::Late::Run(flight) => Some(flight.fence),
            _ => None,
        });
        let card_done = last_flight.is_none_or(|fence| completed >= fence);
        if card_done {
            self.passes_card_done += 1;
        }
        // Nothing left in the line to land: only a signal or a settle under
        // way is holding it.
        let nothing_to_land = !line.settling && line.line.iter().all(|l| !matches!(l, crate::host::Late::Run(_)));
        self.held = if nothing_to_land {
            Held::Other
        } else if card_done {
            Held::Landing
        } else if queued == 0 {
            Held::CardIdle
        } else {
            Held::CardBusy
        };
    }

    /// What the card had of ours queued when the wait began, and how many
    /// flights and host lists stood ahead of this wait's own.
    pub(crate) fn backlog(&mut self, flights: u64, lists: u64) {
        if self.on {
            self.backlog_flights = flights;
            self.backlog_lists = lists;
        }
    }

    fn charge(&mut self, us: u64, held: Held) {
        match held {
            Held::CardIdle => self.card_idle_us += us,
            Held::CardBusy => self.card_busy_us += us,
            Held::Landing => self.landing_us += us,
            Held::Other => self.other_us += us,
        }
    }

    /// The wait is over: `us` is what `relay_wait` measured for it. Charges
    /// the final sleep — the one whose wake ended the wait, which no
    /// `sample` follows — to what held when it began. Without this the last
    /// sleep is unattributed, and it is the longest one: 81 % of the wait
    /// in the first run of this probe.
    pub(crate) fn finish(mut self, us: u64) {
        if !self.on {
            return;
        }
        let now = Instant::now();
        let tail = now.saturating_duration_since(self.last).as_micros() as u64;
        self.charge(tail, self.held);
        let mut s = SUMS.lock().unwrap_or_else(|e| e.into_inner());
        s.waits += 1;
        s.total_us += us;
        s.card_idle_us += self.card_idle_us;
        s.card_busy_us += self.card_busy_us;
        s.landing_us += self.landing_us;
        s.other_us += self.other_us;
        s.passes += self.passes;
        s.passes_card_done += self.passes_card_done;
        s.backlog_flights += self.backlog_flights;
        s.backlog_lists += self.backlog_lists;
        if self.card_busy_us == 0 && self.landing_us == 0 && self.card_idle_us > 0 {
            s.all_idle += 1;
        }
        if self.card_idle_us == 0 && self.landing_us == 0 && self.card_busy_us > 0 {
            s.all_busy += 1;
        }
        if self.card_idle_us == 0 && self.card_busy_us == 0 && self.landing_us > 0 {
            s.all_landing += 1;
        }
        if us > s.worst_us {
            s.worst_us = us;
            s.worst_idle_us = self.card_idle_us;
            s.worst_busy_us = self.card_busy_us;
            s.worst_landing_us = self.landing_us;
        }
    }
}

/// Once a frame-rate line, with the switch on: per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let s = std::mem::take(&mut *SUMS.lock().unwrap_or_else(|e| e.into_inner()));
    if s.waits == 0 {
        return;
    }
    let frames = frames.max(1.0);
    let ms = |us: u64| us as f64 / 1000.0 / frames;
    let accounted = s.card_idle_us + s.card_busy_us + s.landing_us + s.other_us;
    tracing::info!(
        "what a settle's wait waited for (VICTORY_SETTLE_TIMELINE=1), per frame: {:.2} settles, {:.2} ms in them \
         ({:.2} ms the card had not run the line's last flight and had nothing of ours queued -- the card IDLE; \
         {:.2} ms it had not run it and had work of ours queued -- the card BUSY; {:.2} ms the card had run it and the \
         relay was still landing; {:.2} ms with nothing left to land; {:.2} ms of the {:.2} ms not attributed); \
         {:.1} passes of the wait loop, {:.0} % of them with the card done; {:.0} settles waited only on an idle card, \
         {:.0} only on a busy one, {:.0} only on the relay; {:.1} flights and {:.1} host lists stood ahead of the \
         wait's own when it began; the longest wait {:.2} ms ({:.2} ms idle, {:.2} ms busy, {:.2} ms landing)",
        s.waits as f64 / frames,
        ms(s.total_us),
        ms(s.card_idle_us),
        ms(s.card_busy_us),
        ms(s.landing_us),
        ms(s.other_us),
        ms(s.total_us.saturating_sub(accounted)),
        ms(s.total_us),
        s.passes as f64 / frames,
        if s.passes > 0 { 100.0 * s.passes_card_done as f64 / s.passes as f64 } else { 0.0 },
        s.all_idle as f64 / frames,
        s.all_busy as f64 / frames,
        s.all_landing as f64 / frames,
        s.backlog_flights as f64 / frames,
        s.backlog_lists as f64 / frames,
        s.worst_us as f64 / 1000.0,
        s.worst_idle_us as f64 / 1000.0,
        s.worst_busy_us as f64 / 1000.0,
        s.worst_landing_us as f64 / 1000.0,
    );
}
