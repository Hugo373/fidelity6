//! VIcky (H2b stage 0, `VICTORY_WINDOW_CENSUS=1`): our host buffers by
//! maker, made since the start and alive now. Upload-heap buffers are
//! write-combined pages in the PC's memory: the memory map counted 14 GB of
//! write-combined regions at the peak, 405 of 32 MB, growing with the host
//! textures at world entry, and nothing said whose. Shared
//! buffers (write-back: host copies of title memory) and the card's own are
//! followed beside them, for comparison.
//!
//! What is alive is followed through the host's notice of each buffer's
//! end (`ID3DDestructionNotifier`), asked for every buffer made while the
//! census is on; the buffers the host would not follow are counted. The
//! counts of buffers made are kept always (an addition each).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// Who made a host buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Maker {
    /// A view heap's map of the title slots past its window.
    HeapMap = 0,
    /// The element strides by view heap slot.
    Strides,
    /// A host list's scratch chunks.
    ListScratch,
    /// A host list's scratch too big for a chunk.
    ListScratchBig,
    /// A host list's other uploads (`HostList::upload`).
    ListUpload,
    /// The zeros made textures are cleared from (`crate::pickown`).
    Zeros,
    /// Texture staging kept by size for reuse.
    Staging,
    /// Texture staging over the pool's size, made each time.
    StagingBig,
    /// Not told (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    Other,
    /// Shared buffers: write-back, for host copies of title memory.
    Shared,
    /// The card's own buffers.
    Card,
}

const MAKERS: usize = 11;

/// [`Maker`]'s names, in its order.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
const NAMES: [&str; MAKERS] = [
    "heap maps",
    "slot strides",
    "list scratch chunks",
    "list scratch over a chunk",
    "list uploads",
    "zeros",
    "texture staging (pooled)",
    "texture staging (big)",
    "other",
    "shared (write-back)",
    "the card's own",
];

/// The makers before this one make upload-heap buffers.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
const UPLOAD: usize = Maker::Shared as usize;

/// By maker: buffers made since the start and their bytes.
static MADE: [[AtomicU64; 2]; MAKERS] = [const { [const { AtomicU64::new(0) }; 2] }; MAKERS];

/// By maker: buffers alive and their bytes (of those followed).
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
static ALIVE: [[AtomicU64; 2]; MAKERS] = [const { [const { AtomicU64::new(0) }; 2] }; MAKERS];

/// Buffers the host would not follow (no notice of their end).
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

/// The bits of a followed buffer's word that hold its bytes; its maker
/// above them.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
const SIZE_BITS: u32 = 56;

/// `maker` made `buffer`, of `bytes`.
pub(crate) fn made(buffer: &ID3D12Resource, maker: Maker, bytes: u64) {
    let m = maker as usize;
    MADE[m][0].fetch_add(1, Relaxed);
    MADE[m][1].fetch_add(bytes, Relaxed);
    #[cfg(feature = "diagnostics")]
    if crate::shadow::wcensus::on() {
        follow(buffer, m, bytes);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = buffer;
}

/// The word a followed buffer's notice carries: its maker and bytes.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn word(m: usize, bytes: u64) -> usize {
    (m << SIZE_BITS) | bytes.min((1 << SIZE_BITS) - 1) as usize
}

/// A notice's word as (maker, bytes).
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn unword(word: usize) -> (usize, u64) {
    (word >> SIZE_BITS, (word & ((1 << SIZE_BITS) - 1)) as u64)
}

/// Counts `buffer` alive until the host tells of its end.
#[cfg(feature = "diagnostics")]
fn follow(buffer: &ID3D12Resource, m: usize, bytes: u64) {
    use windows::Win32::Graphics::Direct3D::ID3DDestructionNotifier;
    use windows::core::Interface;
    let word = word(m, bytes);
    let bytes = unword(word).1;
    ALIVE[m][0].fetch_add(1, Relaxed);
    ALIVE[m][1].fetch_add(bytes, Relaxed);
    let followed = buffer.cast::<ID3DDestructionNotifier>().and_then(|notifier| {
        // SAFETY: a live buffer's notifier; `gone` only reads the word.
        unsafe { notifier.RegisterDestructionCallback(Some(gone), std::ptr::without_provenance(word)) }
    });
    if followed.is_err() {
        ALIVE[m][0].fetch_sub(1, Relaxed);
        ALIVE[m][1].fetch_sub(bytes, Relaxed);
        UNFOLLOWED.fetch_add(1, Relaxed);
    }
}

/// The host's notice of a followed buffer's end, on whatever thread let
/// go of it last.
#[cfg(feature = "diagnostics")]
unsafe extern "system" fn gone(data: *mut std::ffi::c_void) {
    let (m, bytes) = unword(data.addr());
    if let Some(alive) = ALIVE.get(m) {
        alive[0].fetch_sub(1, Relaxed);
        alive[1].fetch_sub(bytes, Relaxed);
    }
}

/// The census's line of buffers by maker.
#[cfg(any(test, feature = "diagnostics"))]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn line() -> Option<String> {
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let part = |m: usize| {
        format!(
            "{} {} alive {:.0} MB ({} made {:.0} MB)",
            NAMES[m],
            ALIVE[m][0].load(Relaxed),
            mb(ALIVE[m][1].load(Relaxed)),
            MADE[m][0].load(Relaxed),
            mb(MADE[m][1].load(Relaxed))
        )
    };
    let upload: Vec<String> = (0..UPLOAD).filter(|&m| MADE[m][0].load(Relaxed) > 0).map(part).collect();
    let alive: u64 = (0..UPLOAD).map(|m| ALIVE[m][1].load(Relaxed)).sum();
    Some(format!(
        "memory, our host buffers by maker (VICTORY_WINDOW_CENSUS=1): in the upload heap (write-combined pages): {}; {:.0} MB of \
         them alive in all; beside them {}; {}; {} buffers the host would not follow",
        if upload.is_empty() { "none".to_owned() } else { upload.join(", ") },
        mb(alive),
        part(Maker::Shared as usize),
        part(Maker::Card as usize),
        UNFOLLOWED.load(Relaxed)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A notice's word gives back the maker and the bytes it was made of
    /// (bytes past its field cut, the same both ways).
    #[test]
    fn a_word_holds_maker_and_bytes() {
        for (m, bytes) in [(0usize, 0u64), (Maker::Card as usize, 32 << 20), (Maker::StagingBig as usize, (1 << 40) + 4096)] {
            assert_eq!(unword(word(m, bytes)), (m, bytes));
        }
        let huge = u64::MAX;
        assert_eq!(unword(word(3, huge)), (3, (1 << SIZE_BITS) - 1));
        assert!(line().is_some_and(|l| l.contains("the card's own")));
    }
}
