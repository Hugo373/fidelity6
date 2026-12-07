//! Experimental cross-frame absence proof for xmem's own placeholders.
//! Never infer ownership from `MEM_RESERVE`. A placeholder cannot be
//! committed in place. Its initial reservation and successful unmaps prove
//! absence; before any replacement or possible release we revoke that proof.

use std::collections::BTreeMap;
use std::sync::{LazyLock, OnceLock};

use super::{BLOCK, ask_uncommitted_end, owned_holes};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    Alternate,
}

pub(super) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(mode) = super::TEST_OWNED_PLACEHOLDERS.get() {
        return mode;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_GUARD_PLACEHOLDER_REUSE").as_deref() {
        Ok("1") => Mode::On,
        Ok("alt") => Mode::Alternate,
        _ => Mode::Off,
    })
}

pub(super) fn sparse_enabled() -> bool {
    #[cfg(test)]
    if let Some(mode) = super::TEST_OWNED_PLACEHOLDERS.get() {
        return mode == Mode::On;
    }
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_SPARSE_OWNED_HOLES").is_some_and(|v| v == "1"));
    *ON
}

pub(super) struct Holes {
    // Original reservations, keyed by first 64 KiB block. A raw release
    // can free a split placeholder at an interior base, so revoke the
    // whole original reservation rather than assuming an extent.
    owners: BTreeMap<usize, usize>,
    // Disjoint spans currently proven to be placeholders, within owners.
    holes: BTreeMap<usize, usize>,
    pub(super) disabled: bool,
    checks: u64,
}

impl Holes {
    pub(super) const fn new() -> Self {
        Self { owners: BTreeMap::new(), holes: BTreeMap::new(), disabled: false, checks: 0 }
    }

    fn disable(&mut self, why: &str) {
        if !self.disabled {
            self.disabled = true;
            self.owners.clear();
            self.holes.clear();
            tracing::warn!(why, "owned placeholder reuse disabled");
        }
    }

    fn remove_holes(&mut self, first: usize, end: usize) {
        if first >= end {
            return;
        }
        if let Some((&lo, &hi)) = self.holes.range(..first).next_back()
            && hi > first
        {
            self.holes.insert(lo, first);
            if hi > end {
                self.holes.insert(end, hi);
                return;
            }
        }
        while let Some((&lo, &hi)) = self.holes.range(first..end).next() {
            self.holes.remove(&lo);
            if hi > end {
                self.holes.insert(end, hi);
                break;
            }
        }
    }

    fn revoke(&mut self, first: usize, end: usize) {
        if let Some((&lo, &hi)) = self.owners.range(..first).next_back()
            && hi > first
        {
            self.owners.remove(&lo);
            self.remove_holes(lo, hi);
        }
        while let Some((&lo, &hi)) = self.owners.range(first..end).next() {
            self.owners.remove(&lo);
            self.remove_holes(lo, hi);
        }
    }

    fn restore(&mut self, start: usize, end: usize) {
        let Some((&lo, &hi)) = self.owners.range(..=start).next_back() else { return };
        if end > hi {
            return;
        }
        let first = self.holes.range(lo..=start).next_back()
            .filter(|&(_, &prior_end)| prior_end >= start)
            .map_or(start, |(&prior_start, _)| prior_start);
        let mut end = end;
        while let Some((&next, &tail)) = self.holes.range(first..=end.min(hi - 1)).next() {
            self.holes.remove(&next);
            end = end.max(tail);
        }
        self.holes.insert(first, end);
    }

    pub(super) fn answer(&mut self, block: usize, checks: &mut u64, wrong: &mut u64) -> Option<usize> {
        let (&first, &end) = self.holes.range(..=block).next_back()?;
        if block >= end {
            return None;
        }
        self.checks += 1;
        if self.checks.is_multiple_of(128) {
            // Rotate the checked block within skipped spans, including at
            // the tail; VirtualQuery may stop at internal placeholder splits.
            let checked = first + (self.checks / 128) as usize % (end - first);
            let mut facts = (0, 0);
            let next = ask_uncommitted_end(checked, &mut facts);
            *checks += 1;
            if next <= checked || facts.0 != windows_sys::Win32::System::Memory::MEM_RESERVE {
                *wrong += 1;
                tracing::error!(address = checked * BLOCK, state = facts.0, "owned placeholder proof disagreed with Windows");
                self.disable("commitment oracle disagreed");
                return None;
            }
        }
        Some(end)
    }

    pub(super) fn next(&self, block: usize) -> Option<usize> {
        self.holes.range(block..).next().map(|(&first, _)| first)
    }
}

/// A change made by xmem or a guest API that can invalidate its ownership.
/// The HLE must report mutations before they can expose different memory.
pub enum TitlePlaceholder<'a> {
    Reserved { at: usize, len: usize },
    Replacing { at: usize, len: usize },
    Restored { at: usize, len: usize },
    Releasing { at: usize, len: usize },
    Untracked(&'a str),
}

pub fn title_placeholder_change(change: TitlePlaceholder<'_>) {
    if mode() == Mode::Off && !sparse_enabled() {
        return;
    }
    use TitlePlaceholder::*;
    let mut h = owned_holes();
    let h = &mut *h;
    if h.disabled {
        return;
    }
    match change {
        Reserved { at, len } => {
            if at == 0 || len == 0 || at % BLOCK != 0 || len % BLOCK != 0 {
                return;
            }
            let Some(end) = at.checked_add(len) else { return };
            let (first, end) = (at / BLOCK, end / BLOCK);
            if h.owners.range(..end).next_back().is_some_and(|(_, &old_end)| old_end > first) {
                h.disable("new reservation overlapped a tracked reservation");
                return;
            }
            h.owners.insert(first, end);
            h.holes.insert(first, end);
        }
        Replacing { at, len } if len != 0 => {
            h.remove_holes(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        }
        Restored { at, len } if len != 0 && at % BLOCK == 0 && len % BLOCK == 0 => {
            if let Some(end) = at.checked_add(len) {
                h.restore(at / BLOCK, end / BLOCK);
            }
        }
        Releasing { at, len } if at != 0 => {
            h.revoke(at / BLOCK, at.saturating_add(len.max(1)).div_ceil(BLOCK));
        }
        Untracked(why) => h.disable(why),
        _ => {}
    }
}
