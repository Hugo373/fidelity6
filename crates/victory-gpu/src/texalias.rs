//! VIcky: textures whose memory the title also shows at another address.
//! Every switch off by default; with all of them unset nothing here changes
//! what
//! runs and no line is printed.
//!
//! The audit at the decoration bake (`VICTORY_TEXTURE_AUDIT`) found 93-98 % of
//! the textures still differing after a drained pass "shown at another address
//! too": the title (or our own copies) wrote their pages through another view,
//! and no event named the texture (Fable 2026-11-28). Four ports:
//!
//! - **`VICTORY_ALIAS_NOTICES=1`** (TaynanGT `fbfdd3e909` and `03ecd2f876`):
//!   our own copy into title memory (`crate::host::copy_mapped`) opens the
//!   guards before it and tells the texture pass after it
//!   (`crate::watch::copying_to_title`): told before, a pass in between took
//!   the notice and read the old bytes, and nothing told again. And every
//!   write we tell of through one address (`crate::watch::writing`: the
//!   kernel's reads into title memory, our copies and copy-backs) is told at
//!   the other addresses showing the same pages too
//!   (`crate::inplace::written_aliases`), so the textures viewing those are
//!   made due.
//! - **`VICTORY_ALIAS_FULL_PRINT_KB=<KiB>`** (Kitty6 `ae3cce8`, its
//!   `K6_FULL_PRINT_KB`; unset or 0: off): the fingerprint of a texture of
//!   more than 48 KiB and at most that many KiB whose pages are shown at
//!   another address reads all of it, not three 16 KiB windows and the mips'
//!   starts: the title paints such textures a part at a time through the
//!   other view, and a part outside the windows went unseen (blocky stale
//!   tiles). Part B's prints of the bytes uploaded are taken the same way.
//! - **`VICTORY_ALIAS_RECHECK_EVERY=<frames>`** (Kitty6 `ae3cce8`, its
//!   `K6_ALIASED_RECHECK_EVERY`; unset or 0: off): such a texture is looked at
//!   again every so many frames for as long as its slot shows it, once the
//!   recheck schedule is through (when `VICTORY_HEAP_RECHECK_EVERY` is unset,
//!   as there).
//! - **`VICTORY_ALIAS_COPY_AFTER_CPU=1`** (Biskwit/VIctory-reloaded
//!   `d59b637cbb`): the copy that brings a view placed in the memory of a
//!   texture the host writes up to date (`crate::texture::alias`) is no longer
//!   left out because the list uploaded that view from title memory earlier:
//!   the list keeps the source each such view was last copied from, and a new
//!   source copies ("another colourway": the CPU's bytes kept over the GPU's).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A number from `name` (unset, empty or not a number: 0).
fn number(name: &str) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// `VICTORY_ALIAS_NOTICES=1`.
pub(crate) fn notices_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_ALIAS_NOTICES").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "texture notices of our own copies into title memory come after the copy, and writes told at one address \
                 are told at the other addresses showing the same pages (VICTORY_ALIAS_NOTICES=1, after TaynanGT \
                 fbfdd3e909 and 03ecd2f876)"
            );
        }
        on
    })
}

/// `VICTORY_ALIAS_FULL_PRINT_KB` in bytes (0: off).
pub(crate) fn full_print_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let kb = number("VICTORY_ALIAS_FULL_PRINT_KB");
        if kb > 0 {
            tracing::info!(
                "textures picked by index whose pages are shown at another address too get a fingerprint of all their \
                 bytes up to {kb} KiB (VICTORY_ALIAS_FULL_PRINT_KB, after Kitty6 ae3cce8)"
            );
        }
        kb << 10
    })
}

/// `VICTORY_ALIAS_RECHECK_EVERY` (0: off).
pub(crate) fn recheck_frames() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let every = number("VICTORY_ALIAS_RECHECK_EVERY");
        if every > 0 {
            tracing::info!(
                "uploaded textures picked by index whose pages are shown at another address too are looked at again \
                 every {every} frames once the recheck schedule is through (VICTORY_ALIAS_RECHECK_EVERY, after Kitty6 \
                 ae3cce8)"
            );
        }
        every
    })
}

/// `VICTORY_ALIAS_COPY_AFTER_CPU=1`.
pub(crate) fn copy_after_cpu() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_ALIAS_COPY_AFTER_CPU").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "a view placed in the memory of a texture the host writes is copied from it although the list uploaded \
                 the view from title memory before (VICTORY_ALIAS_COPY_AFTER_CPU=1, after Biskwit/VIctory-reloaded \
                 d59b637cbb)"
            );
        }
        on
    })
}

/// Since the start: writes told at other addresses too, and the ranges
/// told there; whole prints taken, and their bytes; looks scheduled by
/// [`recheck_every`]; alias copies made for a new source after the list's
/// own upload of the view.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Whether the title shows some 64 KiB page of `[at, at + len)` at another
/// address too (`crate::inplace::shown_twice`).
pub(crate) fn aliased(at: u64, len: u64) -> bool {
    crate::inplace::aliases::shown_twice(at as usize, at.saturating_add(len) as usize)
}

/// A write of title memory `[at, at + len)` we tell of (`crate::watch`): the
/// texture pass is told ([`crate::descriptor::host::remapped`]), and with
/// [`notices_on`] at the other addresses showing those pages too.
pub(crate) fn written(at: usize, len: usize) {
    crate::descriptor::host::remapped(at, len);
    if len == 0 || !notices_on() {
        return;
    }
    let aliases = crate::inplace::aliases::written_aliases(at, len);
    if aliases.is_empty() {
        return;
    }
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(aliases.len() as u64, Relaxed);
    for (other, bytes) in aliases {
        crate::descriptor::host::remapped(other, bytes);
    }
}

/// Whether [`whole_print`] reads all of a texture of `len` bytes at `at`
/// whose pages are shown elsewhere (`aliased`), up to `most` bytes (0: off).
/// Pure, for testing.
pub(crate) fn whole_wanted(len: u64, most: u64, aliased: impl FnOnce() -> bool) -> bool {
    most > 0 && len > 48 << 10 && len <= most && aliased()
}

/// The print of a whole texture's bytes (never 0, odd): told apart from
/// `crate::texture::fingerprint`'s by a tag of its own.
fn print_of(hasher: blake3::Hasher) -> u64 {
    let hash = hasher.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    u64::from_le_bytes(first) | 1
}

fn tagged() -> blake3::Hasher {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vicky-alias-whole-print");
    hasher
}

/// With `VICTORY_ALIAS_FULL_PRINT_KB`: the fingerprint of all of title memory
/// `[at, at + len)` (pages not mapped as zeros), for a texture it covers
/// ([`whole_wanted`]); `None` otherwise (the usual fingerprint).
pub(crate) fn whole_print(at: u64, len: u64) -> Option<u64> {
    if !whole_wanted(len, full_print_bytes(), || aliased(at, len)) {
        return None;
    }
    const WINDOW: usize = 64 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut hasher = tagged();
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(WINDOW, 0);
        let n = len as usize;
        let mut from = 0;
        while from < n {
            let bytes = WINDOW.min(n - from);
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            hasher.update(&read[..bytes]);
            from += bytes;
        }
    });
    COUNTS[2].fetch_add(1, Relaxed);
    COUNTS[3].fetch_add(len, Relaxed);
    Some(print_of(hasher))
}

/// [`whole_print`] of `bytes` in hand, the memory `[at, at + len)` as a
/// detiling took it (part B's print): the same value as `whole_print` gives
/// for memory that holds them.
pub(crate) fn whole_print_of(at: u64, bytes: &[u8]) -> Option<u64> {
    let len = bytes.len() as u64;
    if !whole_wanted(len, full_print_bytes(), || aliased(at, len)) {
        return None;
    }
    Some(whole_print_bytes(bytes))
}

/// The whole print of `bytes`. Pure, for testing.
pub(crate) fn whole_print_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = tagged();
    hasher.update(bytes);
    print_of(hasher)
}

/// With `VICTORY_ALIAS_RECHECK_EVERY`: the frames to the next look at an
/// uploaded texture at `[at, at + len)` whose pages are shown elsewhere, once
/// its schedule is through; `None` otherwise.
pub(crate) fn recheck_every(at: u64, len: u64) -> Option<u64> {
    let every = recheck_frames();
    if every == 0 || !aliased(at, len) {
        return None;
    }
    COUNTS[4].fetch_add(1, Relaxed);
    Some(every)
}

/// An alias copy was made for a new source after the list had the view
/// already (`VICTORY_ALIAS_COPY_AFTER_CPU`).
pub(crate) fn copied_after_cpu() {
    COUNTS[5].fetch_add(1, Relaxed);
}

/// Every five seconds (`crate::texbake::lines`): what the switches that are
/// on did since the start.
pub(crate) fn line() {
    if !notices_on() && full_print_bytes() == 0 && recheck_frames() == 0 && !copy_after_cpu() {
        return;
    }
    let [writes, ranges, prints, bytes, rechecks, copies] = COUNTS.each_ref().map(|c| c.load(Relaxed));
    tracing::info!(
        "alias ports, since the start: VICTORY_ALIAS_NOTICES {}: {writes} writes told at other addresses too ({ranges} \
         ranges); VICTORY_ALIAS_FULL_PRINT_KB {}: {prints} whole prints ({} MB); VICTORY_ALIAS_RECHECK_EVERY {}: \
         {rechecks} looks scheduled; VICTORY_ALIAS_COPY_AFTER_CPU {}: {copies} copies of a new source after the list's own \
         upload",
        if notices_on() { "on" } else { "off" },
        full_print_bytes() >> 10,
        bytes >> 20,
        recheck_frames(),
        if copy_after_cpu() { "on" } else { "off" },
    );
}

#[cfg(test)]
mod tests {
    use super::{whole_print_bytes, whole_wanted};

    /// The whole print: only past 48 KiB (smaller ones are read whole
    /// anyway), up to the switch's bytes, and only for a texture shown
    /// elsewhere; it changes with any byte and is never the usual print.
    #[test]
    fn the_whole_print_is_for_aliased_textures_in_its_size_range() {
        let most = 4 << 20;
        assert!(whole_wanted(1 << 20, most, || true));
        assert!(!whole_wanted(1 << 20, most, || false));
        assert!(!whole_wanted(48 << 10, most, || true));
        assert!(!whole_wanted(most + 1, most, || true));
        assert!(!whole_wanted(1 << 20, 0, || true));
        let mut bytes: Vec<u8> = (0..0x2_0000usize).map(|i| (i * 31) as u8).collect();
        let before = whole_print_bytes(&bytes);
        assert_eq!(before & 1, 1);
        bytes[0x1_7777] ^= 1;
        assert_ne!(whole_print_bytes(&bytes), before, "a byte outside the three windows changes it");
        assert_ne!(whole_print_bytes(&bytes), crate::texture::fingerprint_of(&bytes, &[]));
    }
}
