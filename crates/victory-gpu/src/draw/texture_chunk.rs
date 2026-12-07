//! VIcky: the pass over textures picked by index (`State::heap_textures`)
//! makes its due slots a chunk at a time under one lock of the heap's slot
//! state (`VICTORY_TEXTURE_PASS_CHUNK=1|alt`; off by default).
//!
//! Under contention, the pass waited some 77 ms a
//! frame for `HostHeap::made`, one write lock for each due slot it made
//! (`HostHeap::mirror`), for about 1.5 ms of work under it, while the heap
//! sync and the pass over buffer views held the lock in chunks of 64.
//!
//! With the switch the pass takes its due slots [`CHUNK`] at a time, in the
//! order the queue gives them, as before. For each chunk:
//! 1. the looks that come before a slot is made, slot by slot as before
//!    (a texture uploaded whole and not changed since, memory not mapped or
//!    no more of it than before, a texture of the host's own, no room on
//!    the card): a slot they settle is not made;
//! 2. the others are made together, `made` locked once for all of them
//!    (`HostHeap::mirror_chunk`, as the pass over buffer views makes its
//!    slots): each slot's making is the one `HostHeap::mirror` does for a
//!    draw;
//! 3. their uploads, in order, as before.
//!
//! The bytes and the time of a pass are tested before each chunk, not
//! before each slot: a pass may go up to 63 slots past its budget. The card
//! asked again for room after 32 MiB of uploads tells the next chunk's
//! looks, not the rest of this chunk's. The same slots are made, from the
//! same records, in the same order; a slot's look and its making no longer
//! follow each other at once (the looks read the title's record and memory,
//! the making reads the record again under the lock, as it did).
//!
//! `VICTORY_TEXTURE_PASS_CHUNK=alt`: twenty seconds without, twenty with,
//! in turn from the first pass, each change said in the log with what the
//! passes took in the phase before.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// Due slots looked at, and those of them made under one lock.
pub(super) const CHUNK: usize = 64;

/// What the looks at a due slot before its making say
/// (`State::texture_look`).
pub(super) enum Look {
    /// Settled without a making (nothing to upload now, or held back).
    Skip,
    /// Made and uploaded, with the bytes of its placed texture mapped if
    /// not all of it is.
    Go(Option<u64>),
    /// The card has no room and the pass has refused enough: it ends.
    Stop,
}

/// What the switch asks for: 0 off, 1 on, 2 in turn.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_TEXTURE_PASS_CHUNK").as_deref() {
        Ok("1") => {
            tracing::info!(
                "the pass over textures picked by index makes its due slots {CHUNK} at a time, under one lock of the \
                 heap's slot state (VICTORY_TEXTURE_PASS_CHUNK=1)"
            );
            1
        }
        Ok("alt") => {
            tracing::info!(
                "the pass over textures picked by index makes its due slots {CHUNK} at a time in turn, twenty seconds \
                 without and twenty with (VICTORY_TEXTURE_PASS_CHUNK=alt)"
            );
            2
        }
        _ => 0,
    })
}

/// Whether this pass makes its slots a chunk at a time ([`mode`]; with
/// `alt`, as the phase says now).
pub(super) fn on() -> bool {
    match mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: AtomicU8 = AtomicU8::new(2);
            if LAST.swap(u8::from(on), Relaxed) != u8::from(on) {
                let [passes, us, chunks, made] = PHASE.each_ref().map(|c| c.swap(0, Relaxed));
                tracing::info!(
                    "the pass over textures picked by index makes its due slots a chunk at a time from now \
                     (VICTORY_TEXTURE_PASS_CHUNK=alt): {}; since the change before: {passes} passes, {:.2} ms a pass, \
                     {made} slots made, {chunks} chunks",
                    if on { "ON" } else { "off, one lock a slot as usual" },
                    us as f64 / 1000.0 / passes.max(1) as f64,
                );
            }
            on
        }
    }
}

/// With `alt`, since the last change: passes, their microseconds, chunks
/// made under one lock, and slots made.
static PHASE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A pass took `us` microseconds (with `alt`).
pub(super) fn pass(us: u64) {
    if mode() == 2 {
        PHASE[0].fetch_add(1, Relaxed);
        PHASE[1].fetch_add(us, Relaxed);
    }
}

/// `made` slots were made (one chunk under one lock, or one at a time).
pub(super) fn made(made: usize, chunk: bool) {
    if mode() == 2 && made > 0 {
        if chunk {
            PHASE[2].fetch_add(1, Relaxed);
        }
        PHASE[3].fetch_add(made as u64, Relaxed);
    }
}

// VIcky: the pass's phases (Fable 2026-11-28, step 0 of the wide pass),
// always counted and said on the queue's five-second line ([`clause`]).

/// A phase of the pass over textures picked by index (`State::heap_textures`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// What runs before the due slots are taken: part B's posts, the passes
    /// over memory events, the stale sweep, levels remade and waiting.
    Prelude,
    /// S1: the due slots and the queue's counts, under the queue's lock.
    Snapshot,
    /// The looks before a slot is made (`State::texture_look`), all of them;
    /// of that, the fingerprints read, the mapped bytes asked, and the
    /// DirectStorage writes asked (`VICTORY_DS_HOLD`, part D).
    Look,
    Print,
    Mapped,
    Pending,
    /// The slots made (`HostHeap::mirror` / `mirror_chunk`): the view, and
    /// the host texture if it had none.
    Mirror,
    /// The uploads (`State::texture_upload`), all of them; of that, the
    /// staging made and the copy recorded (`readable`).
    Apply,
    Copy,
}

/// The phases, in [`Phase`]'s order.
const PHASES: usize = 9;

/// Since the last line, per phase: microseconds, and how many times.
static PHASE_US: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static PHASE_N: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
/// Passes since the last line.
static PASSES: AtomicU64 = AtomicU64::new(0);

/// `phase` took `us` microseconds, `n` times.
pub(super) fn phase(phase: Phase, us: u64, n: u64) {
    PHASE_US[phase as usize].fetch_add(us, Relaxed);
    PHASE_N[phase as usize].fetch_add(n, Relaxed);
}

/// Times `f` as `phase` (once).
pub(super) fn timed<T>(p: Phase, f: impl FnOnce() -> T) -> T {
    let began = std::time::Instant::now();
    let out = f();
    phase(p, began.elapsed().as_micros() as u64, 1);
    out
}

/// A pass began.
pub(super) fn passed() {
    PASSES.fetch_add(1, Relaxed);
}

/// The phases since the last line, said in its words. Pure, for testing.
pub(crate) fn phases_text(passes: u64, us: [u64; PHASES], n: [u64; PHASES]) -> String {
    let ms = |p: Phase| us[p as usize] as f64 / 1e3;
    let count = |p: Phase| n[p as usize];
    let total = us[Phase::Prelude as usize] + us[Phase::Snapshot as usize] + us[Phase::Look as usize]
        + us[Phase::Mirror as usize]
        + us[Phase::Apply as usize];
    format!(
        "; the pass's phases since the last line: {passes} passes, {:.2} ms a pass: before the snapshot {:.1} ms, S1 \
         snapshot {:.1} ms; looks {:.1} ms over {} slots (fingerprints {} in {:.1} ms, mapped bytes asked {} times in \
         {:.1} ms, pending writes asked {} times in {:.1} ms); apply: making {} slots {:.1} ms (mirror, textures created), \
         {} uploads {:.1} ms ({:.1} ms of it staging and recording the copies)",
        total as f64 / 1e3 / passes.max(1) as f64,
        ms(Phase::Prelude),
        ms(Phase::Snapshot),
        ms(Phase::Look),
        count(Phase::Look),
        count(Phase::Print),
        ms(Phase::Print),
        count(Phase::Mapped),
        ms(Phase::Mapped),
        count(Phase::Pending),
        ms(Phase::Pending),
        count(Phase::Mirror),
        ms(Phase::Mirror),
        count(Phase::Apply),
        ms(Phase::Apply),
        ms(Phase::Copy),
    )
}

/// For the queue's five-second line (`crate::host`): the phases since the
/// last one, and they start again from zero.
pub(crate) fn clause() -> String {
    let passes = PASSES.swap(0, Relaxed);
    let us = PHASE_US.each_ref().map(|c| c.swap(0, Relaxed));
    let n = PHASE_N.each_ref().map(|c| c.swap(0, Relaxed));
    phases_text(passes, us, n)
}

#[cfg(test)]
mod tests {
    use super::{PHASES, Phase, phases_text};

    /// The phases' clause: per pass, and each phase's time and count.
    #[test]
    fn the_phase_clause_says_each_phase() {
        let mut us = [0u64; PHASES];
        let mut n = [0u64; PHASES];
        us[Phase::Prelude as usize] = 1000;
        us[Phase::Snapshot as usize] = 2000;
        us[Phase::Look as usize] = 3000;
        n[Phase::Look as usize] = 40;
        us[Phase::Mirror as usize] = 500;
        us[Phase::Apply as usize] = 3500;
        n[Phase::Apply as usize] = 7;
        let text = phases_text(2, us, n);
        assert!(text.contains("2 passes, 5.00 ms a pass"), "{text}");
        assert!(text.contains("looks 3.0 ms over 40 slots"), "{text}");
        assert!(text.contains("7 uploads 3.5 ms"), "{text}");
        assert!(phases_text(0, [0; PHASES], [0; PHASES]).contains("0 passes, 0.00 ms a pass"));
    }
}
