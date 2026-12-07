//! VIcky, structural stage 4's counter (`VICTORY_MADE_READ`; counted always,
//! no behaviour change; `VICTORY_MADE_READ=0` leaves its line out), and the
//! switch itself as structural stage 7 of the 2026-11-29 plan
//! (`VICTORY_MADE_READ=1|alt|check`; off by default, [`MADE_READ`]).
//!
//! The title's recording threads wait some 83.5 ms a frame, summed, for a
//! heap's slot state held alone (wall2, profile PB1): `HostHeap::mirror` >
//! `made_alone` > `held_alone`, 67 ms of it from `draw::State::bind_attempt`
//! and 16.8 from `descriptor::mirror` > `mirror_tried`. Stage 4
//! (`VICTORY_MADE_READ=1|alt|check`, not written yet) would take the slot
//! state shared first and return the view when the slot was made from the
//! record already, alone only to make it. This counts, per caller, how many
//! of the `mirror` calls took that path (the slot's host slot there without
//! taking a pool slot, its key the record's: `Count::Same`), so could have
//! been answered under a shared lock. Stage 4 goes ahead if that is 70 % or
//! more of the draws' calls.
//!
//! The callers are told apart by a mark on the thread ([`As`]), set in
//! `bind_attempt` and in `descriptor::mirror`; the heap sync's makings and
//! the slots made for textures that waited count as "other". Only
//! `HostHeap::mirror` is counted: the paths that hold the state for several
//! slots (`mirror_due`, `mirror_chunk`) or try it (`VICTORY_MIRROR_TRY`'s
//! free path) do not wait there one slot at a time.
//!
//! # Stage 7: the slot state read shared (`VICTORY_MADE_READ=1|alt|check`)
//!
//! Draws alone stayed under the 70 % bar (40.6 %-54.9 %),
//! but draws and the title's view calls together reach 60.2 %-66.2 %,
//! making the title's turn a wall across scenes (stage 7). With the switch on,
//! `HostHeap::mirror` first takes `made` shared and, when the title slot has
//! its host slot already and that slot's key is the record's, returns the
//! record's view there (`HostHeap::mirror_looked`); it takes `made` alone
//! only to make the slot, as before.
//!
//! Why a shared look is safe: every making of a slot holds `made` alone (the
//! heap sync's crew under the sync's one hold), so no shared reader overlaps
//! one; the look is not taken where a slot can be made with `made` shared
//! (`VICTORY_HEAP_PASS_THREADS` over 1: its threads set a slot's key before
//! they write the slot), on the heap sync's thread (its rule counts), with
//! `VICTORY_TABLES_LEFT=check` (its model is kept by every making) or with
//! `VICTORY_RECORD_STABLE` (a record read again may make the slot again).
//! The key is the record's (view index and generation), so the view looked
//! up is the one the making would have returned; what the making's looking
//! path counts is counted the same.
//!
//! `check`: the look is taken shared, then `made` alone as before; a look
//! that found the slot made and an alone pass that did not (another thread
//! made it between the two) are counted as answers that would differ, and
//! must stay at 0 or near it. `alt`: with `VICTORY_FRONT_WIDE`'s phases when
//! that one is `alt` too. The holders of `made` its waits stand behind are
//! said on the line before this one (`crate::lot4::locks::made_behind`).

use std::cell::Cell;
use std::sync::OnceLock;

/// Who calls `HostHeap::mirror`, for the counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Caller {
    /// The heap sync, the slots that waited for a texture, the rest (a
    /// thread without a mark).
    #[allow(dead_code)]
    Other = 0,
    /// A draw reading its tables (`draw::State::bind_attempt`).
    Draw = 1,
    /// The title's view calls and descriptor copies (`descriptor::mirror`,
    /// through `mirror_tried`).
    Call = 2,
}

thread_local! {
    /// The caller this thread's `mirror` calls count for.
    static CALLER: Cell<u8> = const { Cell::new(0) };
    /// Whether the making of the `mirror` call under way only looked.
    static SAME: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Tests: with `Some`, what this thread counts is added here too.
    static TEST_COUNTS: std::cell::RefCell<Option<[u64; 6]>> = const { std::cell::RefCell::new(None) };
}

/// `VICTORY_MADE_READ=1|alt|check` (structural stage 7).
pub(crate) static MADE_READ: crate::alt::Alt = crate::alt::Alt::following(
    "VICTORY_MADE_READ",
    "the heap's slot state taken shared for a slot made from its record already, alone only to make it (structural stage 7)",
    &crate::host::frontwide::FRONT_WIDE,
);

/// What `HostHeap::mirror` does first ([`read_now`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Read {
    /// As before: `made` alone.
    Alone,
    /// The shared look, and its answer if it has one.
    Shared,
    /// The shared look, then `made` alone as before, compared.
    Check,
}

#[cfg(test)]
thread_local! {
    /// Tests: [`read_now`] for this thread, whatever the switch.
    pub(crate) static TEST_READ: Cell<Option<Read>> = const { Cell::new(None) };
}

/// The switch now.
pub(crate) fn read_now() -> Read {
    #[cfg(test)]
    if let Some(read) = TEST_READ.get() {
        return read;
    }
    if MADE_READ.check() {
        Read::Check
    } else if MADE_READ.on() {
        Read::Shared
    } else {
        Read::Alone
    }
}

/// Stage 7's counts since the line before: calls answered by the shared
/// look, looks that sent the call on to `made` alone, nanoseconds waited for
/// `made` shared; `check`: looks compared, of them answers that would
/// differ, and looks that found nothing where the alone pass only looked.
static READS: crate::perthread::Counters<6> = crate::perthread::Counters::new();
const ANSWERED: usize = 0;
const PASSED_ON: usize = 1;
const WAIT_NS: usize = 2;
const CHECKED: usize = 3;
const DIFFER: usize = 4;
const MISSED: usize = 5;

/// A call was answered by the shared look (`true`) or sent on to `made`
/// alone.
#[inline]
pub(crate) fn looked(answered: bool) {
    READS.add(if answered { ANSWERED } else { PASSED_ON }, 1);
}

/// The shared look waited `ns` for `made`.
#[inline]
pub(crate) fn waited(ns: u64) {
    READS.add(WAIT_NS, ns);
}

/// `check`: the shared look `found` the slot made from the record or not,
/// and the alone pass after it only looked (`same`) or not.
#[inline]
pub(crate) fn checked(found: bool, same: bool) {
    READS.add(CHECKED, 1);
    if found && !same {
        READS.add(DIFFER, 1);
    }
    if !found && same {
        READS.add(MISSED, 1);
    }
}

/// Whether the making of the `mirror` call under way only looked
/// ([`same`]), read before [`end`].
#[inline]
pub(crate) fn was_same() -> bool {
    SAME.get()
}

/// While alive, this thread's `mirror` calls count as `caller`'s.
pub(crate) struct As(u8);

impl As {
    pub(crate) fn enter(caller: Caller) -> Self {
        As(CALLER.replace(caller as u8))
    }
}

impl Drop for As {
    fn drop(&mut self) {
        CALLER.set(self.0);
    }
}

/// Per caller: calls, and those that found the slot made from the record.
static COUNTS: crate::perthread::Counters<6> = crate::perthread::Counters::new();

/// Before a `mirror` call's making (the slot state held): the caller.
#[inline]
pub(crate) fn begin() -> u8 {
    SAME.set(false);
    CALLER.get()
}

/// In the making: the slot was made from the record already, and nothing
/// was done but looking (`HostHeap::mirror_view`'s `Count::Same`).
#[inline]
pub(crate) fn same() {
    SAME.set(true);
}

/// After the making: the call counted for `caller` ([`begin`]).
#[inline]
pub(crate) fn end(caller: u8) {
    let at = usize::from(caller.min(2)) * 2;
    let same = SAME.get();
    COUNTS.add(at, 1);
    if same {
        COUNTS.add(at + 1, 1);
    }
    #[cfg(test)]
    TEST_COUNTS.with_borrow_mut(|counts| {
        if let Some(counts) = counts {
            counts[at] += 1;
            counts[at + 1] += u64::from(same);
        }
    });
}

/// Whether the line is said (`VICTORY_MADE_READ=0`: not; `count`, `1` or
/// unset: said).
fn said() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MADE_READ").is_none_or(|v| v != "0"))
}

/// With the heap sync's line, once a frame-rate line: per frame over
/// `frames`, the calls by caller and the share that only looked.
pub(crate) fn line(frames: f64) {
    // VIcky (structural stage 0): with it, the waits for `made` by holder.
    if let Some(behind) = crate::lot4::locks::made_behind_line(frames) {
        tracing::info!("{behind}");
    }
    // VIcky (structural lever 1): `VICTORY_MADE_PIECES`'s line, when set.
    super::made_pieces::line(frames);
    // VIcky (structural stage 7): the switch's own line, when it is set.
    if MADE_READ.set() || MADE_READ.check() {
        tracing::info!("{}", reads_text(&READS.take(), frames, MADE_READ.said()));
    }
    let counts = COUNTS.take();
    if !said() || counts.iter().all(|&n| n == 0) {
        return;
    }
    tracing::info!("{}", text(&counts, frames));
}

/// Stage 7's line (see [`line`]).
fn reads_text(c: &[u64; 6], frames: f64, said: &str) -> String {
    let frames = frames.max(1.0);
    let looks = c[ANSWERED] + c[PASSED_ON];
    let check = if said == "check" {
        format!(
            "; check: {:.0} looks compared, {} answers that would differ (made by another thread between the look and the \
             alone pass), {:.0} looks that found nothing where the alone pass only looked",
            c[CHECKED] as f64 / frames,
            c[DIFFER],
            c[MISSED] as f64 / frames
        )
    } else {
        String::new()
    };
    format!(
        "the heap's slot state read shared first (VICTORY_MADE_READ {said}; structural stage 7), per frame: {:.0} calls \
         answered by the shared look ({:.1} % of {:.0} looks), {:.0} sent on to make the slot alone; {:.2} ms waited for \
         the shared look{check}",
        c[ANSWERED] as f64 / frames,
        if looks == 0 { 0.0 } else { 100.0 * c[ANSWERED] as f64 / looks as f64 },
        looks as f64 / frames,
        c[PASSED_ON] as f64 / frames,
        c[WAIT_NS] as f64 / 1e6 / frames,
    )
}

/// The line's text (see [`line`]).
fn text(c: &[u64; 6], frames: f64) -> String {
    let frames = frames.max(1.0);
    let share = |calls: u64, same: u64| if calls == 0 { 0.0 } else { 100.0 * same as f64 / calls as f64 };
    let part = |at: usize| format!("{:.0} calls, {:.1} %", c[at] as f64 / frames, share(c[at], c[at + 1]));
    format!(
        "the heap's slot state taken alone for one slot (HostHeap::mirror; stage 4's counter, VICTORY_MADE_READ): per \
         frame, draws (draw::State::bind_attempt) {} of them found their slot made from the record already, so could \
         have been answered under a shared lock; the title's view calls and copies (descriptor::mirror > mirror_tried) \
         {}; other callers (the heap sync, slots that waited for a texture) {}; draws and calls together {:.1} % \
         (stage 4 goes ahead if the draws' share is 70 % or more)",
        part(2),
        part(4),
        part(0),
        share(c[2] + c[4], c[3] + c[5]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A call counts for the caller marked on its thread, nested marks give
    /// back the outer one, and only a making that took the looking path
    /// counts as found.
    #[test]
    fn calls_count_by_caller_and_path() {
        let call = |same_path: bool| {
            let caller = begin();
            if same_path {
                same();
            }
            end(caller);
        };
        let c = std::thread::scope(|s| {
            s.spawn(|| {
                TEST_COUNTS.set(Some([0; 6]));
                call(true);
                {
                    let _draw = As::enter(Caller::Draw);
                    call(true);
                    call(true);
                    call(false);
                    {
                        let _call = As::enter(Caller::Call);
                        call(false);
                    }
                    call(true);
                }
                call(false);
                TEST_COUNTS.take().expect("set above")
            })
            .join()
            .expect("the counting thread")
        });
        assert_eq!(c, [2, 1, 4, 3, 1, 0], "other, draw, call: calls and found");
        let text = text(&c, 2.0);
        assert!(text.contains("draws (draw::State::bind_attempt) 2 calls, 75.0 %"), "{text}");
        assert!(text.contains("together 60.0 %"), "{text}");
    }

    /// Stage 7's line: the share answered shared, and the check's counts
    /// only in `check`.
    #[test]
    fn the_shared_reads_are_said() {
        let c = [600, 200, 4_000_000, 0, 0, 0];
        let text = reads_text(&c, 2.0, "alt, ON");
        assert!(text.contains("300 calls answered by the shared look (75.0 % of 400 looks), 100 sent on"), "{text}");
        assert!(text.contains("2.00 ms waited") && !text.contains("check:"), "{text}");
        let text = reads_text(&[0, 0, 0, 50, 1, 4], 1.0, "check");
        assert!(text.contains("check: 50 looks compared, 1 answers that would differ"), "{text}");
        assert!(text.contains("4 looks that found nothing"), "{text}");
        let differ = |found, same| {
            let before = READS.totals();
            checked(found, same);
            let after = READS.totals();
            (after[DIFFER] - before[DIFFER], after[MISSED] - before[MISSED])
        };
        assert_eq!(differ(true, true), (0, 0));
        assert_eq!(differ(true, false), (1, 0));
        assert_eq!(differ(false, true), (0, 1));
        assert_eq!(differ(false, false), (0, 0));
    }
}
