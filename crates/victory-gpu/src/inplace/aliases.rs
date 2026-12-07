//! VIcky (`VICTORY_ALIAS_NOTICES`, `VICTORY_ALIAS_FULL_PRINT_KB`,
//! `VICTORY_ALIAS_RECHECK_EVERY`, `crate::texalias`): the other addresses at
//! which the title shows the physical pages of a range, from the views the
//! runtime told of ([`super::title_memory_view`]).
//!
//! [`written_aliases`] is TaynanGT `03ecd2f876`'s `inplace::written_aliases`:
//! the exact bytes a write through one view changes at the other views of
//! those pages.

use std::collections::BTreeMap;

use super::K64;

/// The views by address (bytes, section, offset) and, by section and byte
/// offset of a 64 KiB page, the page's address in every view showing it.
type ViewMap = BTreeMap<usize, (usize, usize, u64)>;
type PageMap = BTreeMap<(usize, u64), Vec<usize>>;

/// [`written_aliases`] over `views` and `pages`. Pure, for testing.
pub(crate) fn aliases_in(views: &ViewMap, pages: &PageMap, start: usize, len: usize) -> Vec<(usize, usize)> {
    let end = start.saturating_add(len);
    let mut out = Vec::new();
    if start >= end || pages.is_empty() {
        return out;
    }
    let first = views.range(..=start).next_back().filter(|(base, view)| start - **base < view.0).map_or(start, |(&base, _)| base);
    for (&base, &(view_len, section, offset)) in views.range(first..end) {
        let from = start.max(base);
        let to = end.min(base.saturating_add(view_len));
        if from >= to {
            continue;
        }
        let first_page = base + (from - base) / K64 * K64;
        for page in (first_page..to).step_by(K64) {
            let Some(aliases) = pages.get(&(section, offset + (page - base) as u64)) else {
                continue;
            };
            if aliases.len() < 2 {
                continue;
            }
            let lo = from.saturating_sub(page);
            let hi = (to - page).min(K64);
            for &alias in aliases.iter().filter(|&&alias| alias != page) {
                let Some((&other, &(other_len, ..))) = views.range(..=alias).next_back() else {
                    continue;
                };
                let limit = other.saturating_add(other_len);
                let a = alias.saturating_add(lo);
                let b = alias.saturating_add(hi).min(limit);
                if a < b {
                    out.push((a, b - a));
                }
            }
        }
    }
    out
}

/// The exact bytes a write of title memory `[start, start + len)` through
/// the view there changes at other addresses: for each 64 KiB page of a
/// view in the range whose physical page other views show, the same bytes
/// of the page at each of those addresses, as (address, bytes).
pub(crate) fn written_aliases(start: usize, len: usize) -> Vec<(usize, usize)> {
    let v = super::views();
    aliases_in(&v.views, &v.pages, start, len)
}

/// Whether some 64 KiB page of a view in `[start, end)` is shown at another
/// address too, over `views` and `pages`. Pure, for testing.
pub(crate) fn shown_twice_in(views: &ViewMap, pages: &PageMap, start: usize, end: usize) -> bool {
    if start >= end || pages.is_empty() {
        return false;
    }
    let first = views.range(..=start).next_back().filter(|(base, view)| start - **base < view.0).map_or(start, |(&base, _)| base);
    for (&base, &(view_len, section, offset)) in views.range(first..end) {
        let from = start.max(base);
        let to = end.min(base.saturating_add(view_len));
        if from >= to {
            continue;
        }
        let mut k = (from - base) / K64;
        while base + k * K64 < to {
            if pages.get(&(section, offset + (k * K64) as u64)).is_some_and(|shown| shown.len() > 1) {
                return true;
            }
            k += 1;
        }
    }
    false
}

/// Whether the title shows some 64 KiB page of `[start, end)` at another
/// address too.
pub(crate) fn shown_twice(start: usize, end: usize) -> bool {
    let v = super::views();
    shown_twice_in(&v.views, &v.pages, start, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two views of one section: a 128 KiB view at A of pages 0-1, and a
    /// 64 KiB view at B of page 1. A write through A that crosses into page 1
    /// is told at B, its exact bytes; one in page 0 alone at no other
    /// address; one through B at A's page 1.
    #[test]
    fn a_write_through_one_view_is_projected_onto_the_others() {
        let (a, b, c) = (0x10_0000_0000usize, 0x20_0000_0000usize, 0x30_0000_0000usize);
        let section = 7usize;
        let mut views = ViewMap::new();
        views.insert(a, (2 * K64, section, 0));
        views.insert(b, (K64, section, K64 as u64));
        // A view of another section, shown once.
        views.insert(c, (K64, 9, 0));
        let mut pages = PageMap::new();
        pages.insert((section, 0), vec![a]);
        pages.insert((section, K64 as u64), vec![a + K64, b]);
        pages.insert((9, 0), vec![c]);
        // Through A, from 16 bytes before page 1 to 32 bytes into it.
        assert_eq!(aliases_in(&views, &pages, a + K64 - 16, 48), [(b, 32)]);
        // Page 0 alone: nowhere else.
        assert!(aliases_in(&views, &pages, a + 100, 200).is_empty());
        // Through B: at A's page 1.
        assert_eq!(aliases_in(&views, &pages, b + 17, 3), [(a + K64 + 17, 3)]);
        // Shown once, and nothing: nowhere.
        assert!(aliases_in(&views, &pages, c, K64).is_empty());
        assert!(aliases_in(&views, &pages, a, 0).is_empty());
        // Which ranges hold a page shown twice.
        assert!(shown_twice_in(&views, &pages, a, a + 2 * K64));
        assert!(shown_twice_in(&views, &pages, a + K64 + 5, a + K64 + 6));
        assert!(!shown_twice_in(&views, &pages, a, a + K64));
        assert!(shown_twice_in(&views, &pages, b, b + 1));
        assert!(!shown_twice_in(&views, &pages, c, c + K64));
        assert!(!shown_twice_in(&views, &pages, a, a));
    }
}
