//! VIcky (`VICTORY_WHOLE_PAGES=1`; off by default): a refresh of a host copy
//! takes the whole 64 KiB pages it touches.
//!
//! A page only partly inside a refreshed range is copied in part and stays
//! changed (`Shadow::copy_stale`), so every later refresh that reaches it
//! copied it again: in the world about 80 % of the bytes copied per frame on
//! an RTX 4060 Ti there (400-550 of 550-690 MB; with the PR 73-120 MB, and
//! 700-730 -> 380-445 ms a frame); 240-250 MB a frame here (Fable
//! 2026-11-28). Taken whole, a page is current until the title writes it
//! again. Only for a copy whose memory is known watched (one copied whole at
//! every refresh would copy more), cut to the buffer; the ranges shaders of
//! submissions not yet copied back may write are still left out around it
//! (`Shadow::update`'s gaps). The PR's ranges of shaders' kept writes have no
//! counterpart in this tree: shaders' bytes go back into title memory here.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::watch::PAGE;

/// `VICTORY_WHOLE_PAGES=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_WHOLE_PAGES").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "host copies' refreshes take the whole 64 KiB pages they touch (VICTORY_WHOLE_PAGES=1, after \
                 Marvisak/VIctory #3289)"
            );
        }
        on
    })
}

/// `[from, to)` grown to the 64 KiB pages it touches, cut to the buffer
/// `[start, end)`. Pure, for testing.
pub(crate) fn widen(from: usize, to: usize, start: usize, end: usize) -> (usize, usize) {
    if from >= to {
        return (from, to);
    }
    let low = (from / PAGE * PAGE).max(start);
    let high = to.div_ceil(PAGE).saturating_mul(PAGE).min(end);
    (low.min(from), high.max(to))
}

/// Since the last line: refreshes widened, and the bytes the widening added;
/// bytes copied from pages taken whole, and from pages taken in part.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`widen`], counted.
pub(crate) fn widened(from: usize, to: usize, start: usize, end: usize) -> (usize, usize) {
    let (low, high) = widen(from, to, start, end);
    let added = (high - low) - (to - from);
    if added > 0 {
        COUNTS[0].fetch_add(1, Relaxed);
        COUNTS[1].fetch_add(added as u64, Relaxed);
    }
    (low, high)
}

/// A changed page's `bytes` were copied (`Shadow::copy_stale`): `whole`, all
/// of the page within the buffer (it is current now), or in part.
pub(crate) fn taken(whole: bool, bytes: usize) {
    if on() {
        COUNTS[2 + usize::from(!whole)].fetch_add(bytes as u64, Relaxed);
    }
}

/// Every five seconds (`crate::texbake::lines`), with the switch on.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let [widened, added, whole, part] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    tracing::info!(
        "whole pages (VICTORY_WHOLE_PAGES=1), since the last line: {widened} refreshes widened to whole 64 KiB pages ({:.1} \
         MB added); changed pages copied: {:.1} MB taken whole, {:.1} MB in part",
        added as f64 / 1e6,
        whole as f64 / 1e6,
        part as f64 / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::{PAGE, widen};

    /// The whole pages a range touches, cut to the buffer; a range on page
    /// lines stays; an empty one stays.
    #[test]
    fn a_refresh_is_rounded_to_the_pages_it_touches() {
        let start = 0x10_0000 + 0x100;
        let end = start + 3 * PAGE;
        // Inside the first page: the page, from the buffer's start.
        assert_eq!(widen(start + 0x40, start + 0x50, start, end), (start, 0x10_0000 + PAGE));
        // Across a page line: both pages (the first from the buffer's start).
        assert_eq!(widen(0x10_0000 + PAGE - 8, 0x10_0000 + PAGE + 8, start, end), (start, 0x10_0000 + 2 * PAGE));
        // In the last page: to the buffer's end, not the page's.
        assert_eq!(widen(end - 0x10, end - 0x8, start, end), (0x10_0000 + 3 * PAGE, end));
        // On page lines already.
        assert_eq!(widen(0x10_0000 + PAGE, 0x10_0000 + 2 * PAGE, start, end), (0x10_0000 + PAGE, 0x10_0000 + 2 * PAGE));
        // Empty.
        assert_eq!(widen(start + 5, start + 5, start, end), (start + 5, start + 5));
    }
}
