//! VIcky (`VICTORY_POOL_PIN=1`; off by default): the heap map pool's priority
//! rule for the decoration bake (stage 1,
//! option b). Not a pool manager: nothing is evicted here, and the
//! translations do not change (no shader-cache rewarm).
//!
//! - **Pins.** The real candidate source slots of each bake draw (those that
//!   name a texture, `crate::draw::slot_audit`), and those of the draws whose
//!   pixel shader is listed in `VICTORY_PIN_SHADERS=<hash16>,...` (none unless
//!   said), are pinned for `VICTORY_PIN_FRAMES` frames (600 unless said;
//!   `crate::frame::current`). The reclaim (`HostHeap::reclaim`, its dead
//!   slots and, with `VICTORY_POOL_RETRY`, its slots of unmapped memory) and
//!   POOL_RETRY's unmapping of stale and unmapped slots (`fix_unmap`) leave a
//!   pinned title slot its pool slot; an eviction (stage 3) must ask
//!   [`pinned`] too. A slot the title writes again is made as before: a pin
//!   keeps a pool slot, not a view.
//! - **Reserve.** The last `VICTORY_POOL_RESERVE` free pool slots (8,192 unless
//!   said) go only to makings for a draw (a draw's tables, the texture pass,
//!   the bake sync's makings): the heap sync's makings are refused while no
//!   more are free ([`crate::descriptor::slot_map::SlotMap::assign_with`]).
//! - **Bake uploads.** Before a bake draw is recorded, its real sources'
//!   uploads must have landed: recorded before the draw in its own list, or
//!   in a list already submitted (`crate::draw::bake_uploads`).
//! - **The line.** `pool pins:` every five seconds ([`line`]).
//!
//! Most bake sources lie in the identity window (title slots below 131,072
//! need no pool slot), so the pins matter for the few past it; the line
//! says how many.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS19, D3D12_FEATURE_DATA_D3D12_OPTIONS19, ID3D12Device,
};

use super::HostHeap;

/// `VICTORY_POOL_PIN=1`, said once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_POOL_PIN").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                frames = pin_frames(),
                reserve = reserve(),
                shaders = ?shaders(),
                "pool pins: the bake draws' real source slots (and those of the listed pixel shaders' draws) keep their \
                 heap map pool slots for the frames said; the last pool slots are left to makings for a draw; a bake draw \
                 waits for its sources' uploads (VICTORY_POOL_PIN=1, VICTORY_PIN_FRAMES, VICTORY_POOL_RESERVE, \
                 VICTORY_PIN_SHADERS; line 'pool pins:')"
            );
        }
        on
    })
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// `VICTORY_PIN_FRAMES` (600 unless said).
pub(crate) fn pin_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| number("VICTORY_PIN_FRAMES", 600))
}

/// `VICTORY_POOL_RESERVE` (8,192 unless said).
fn reserve() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| number("VICTORY_POOL_RESERVE", 8192).min(u64::from(u32::MAX)) as u32)
}

/// The reserve a making leaves free: 0 without the switch.
pub(super) fn reserve_now() -> u32 {
    if on() { reserve() } else { 0 }
}

/// `VICTORY_PIN_SHADERS=<hash16>,...` as lower-case prefixes. Pure parse
/// for testing: [`parse_shaders`].
fn shaders() -> &'static [String] {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| parse_shaders(std::env::var("VICTORY_PIN_SHADERS").ok().as_deref()))
}

/// The hashes of `v` (comma-separated, each its first 16 hex digits,
/// lower case); empty ones left out.
pub(crate) fn parse_shaders(v: Option<&str>) -> Vec<String> {
    v.unwrap_or_default()
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase().chars().take(16).collect::<String>())
        .filter(|h| !h.is_empty())
        .collect()
}

/// Whether one of `hashes` (a pipeline's stages' shader hashes) is listed
/// in `VICTORY_PIN_SHADERS`.
pub(crate) fn listed<'a>(hashes: impl Iterator<Item = &'a str>) -> bool {
    listed_in(shaders(), hashes)
}

/// Whether one of `hashes` starts with one of `list`'s prefixes (any case).
/// Pure, for testing.
pub(crate) fn listed_in<'a>(list: &[String], mut hashes: impl Iterator<Item = &'a str>) -> bool {
    !list.is_empty() && hashes.any(|h| list.iter().any(|l| h.get(..l.len()).is_some_and(|p| p.eq_ignore_ascii_case(l))))
}

/// Pinned title slots by host heap: until which frame. Pure, for testing.
#[derive(Debug, Default)]
pub(crate) struct Pins {
    until: HashMap<(u64, u32), u64>,
}

impl Pins {
    /// Pins `slot` of `heap` until frame `until` (a later pin extends it).
    /// Whether it was not pinned before.
    pub(crate) fn pin(&mut self, heap: u64, slot: u32, until: u64, frame: u64) -> bool {
        match self.until.get_mut(&(heap, slot)) {
            Some(at) => {
                let fresh = *at < frame;
                *at = (*at).max(until);
                fresh
            }
            None => {
                self.until.insert((heap, slot), until);
                true
            }
        }
    }

    /// Whether `slot` of `heap` is pinned at `frame`.
    pub(crate) fn pinned(&self, heap: u64, slot: u32, frame: u64) -> bool {
        self.until.get(&(heap, slot)).is_some_and(|&until| until >= frame)
    }

    /// Of `slots` (of `heap`), the pinned ones left out at `frame`; how many.
    pub(crate) fn spare(&self, heap: u64, frame: u64, slots: &mut Vec<u32>) -> usize {
        let before = slots.len();
        slots.retain(|&s| !self.pinned(heap, s, frame));
        before - slots.len()
    }

    /// The pins over at `frame` go; how many are left.
    pub(crate) fn purge(&mut self, frame: u64) -> usize {
        self.until.retain(|_, &mut until| until >= frame);
        self.until.len()
    }
}

static PINS: LazyLock<Mutex<Pins>> = LazyLock::new(Mutex::default);

fn pins() -> std::sync::MutexGuard<'static, Pins> {
    PINS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The counters of the `pool pins:` line, since the start.
#[derive(Clone, Copy)]
pub(crate) enum N {
    /// Pins made (fresh ones), by a bake draw, by a listed shader's draw.
    ByBake,
    ByShader,
    /// Of them, title slots past the identity window (needing a pool slot).
    Mapped,
    /// Give-backs the reclaim or POOL_RETRY's unmapping left for a pin.
    Spared,
    /// Bake draws whose sources' uploads were checked; of them those that
    /// waited, the microseconds waited, the longest wait.
    Checks,
    Waits,
    WaitUs,
    LongestUs,
    /// Sources made due and uploaded into the bake draw's list by the wait.
    Forced,
    /// Waits that ran out of time, and the sources then still not landed:
    /// pending in the queue, in another list not submitted yet.
    TimedOut,
    LeftPending,
    LeftOther,
    /// Microseconds of the pins' own work (scans, looks, pins).
    WorkUs,
}

const COUNTERS: usize = N::WorkUs as usize + 1;

/// The identity window of the heap pinned last (its `HostHeap::count`).
static WINDOW: AtomicU64 = AtomicU64::new(u64::MAX);
static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// Adds `n` to counter `which`.
pub(crate) fn count(which: N, n: u64) {
    COUNTS[which as usize].fetch_add(n, Relaxed);
}

/// Raises counter `which` to `n`, if higher.
pub(crate) fn count_max(which: N, n: u64) {
    COUNTS[which as usize].fetch_max(n, Relaxed);
}

fn get(which: N) -> u64 {
    COUNTS[which as usize].load(Relaxed)
}

/// The pool's reserve counts as last seen ([`HostHeap::pool_seen`]).
static RESERVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The reserve counts of the heap map's pool (`SlotMap::reserve_counts`).
pub(super) fn reserve_seen(counts: (u64, u64)) {
    RESERVE[0].store(counts.0, Relaxed);
    RESERVE[1].store(counts.1, Relaxed);
}

/// Whether title slot `slot` of the heap `heap` (its [`HostHeap::id`]) is
/// pinned now (none without the switch).
pub(super) fn pinned(heap: u64, slot: u32) -> bool {
    on() && pins().pinned(heap, slot, crate::frame::current())
}

/// Of `slots` (title slots of the heap `heap` the reclaim would give
/// back), the pinned ones left out (nothing without the switch).
pub(super) fn spare(heap: u64, slots: &mut Vec<u32>) {
    if !on() || slots.is_empty() {
        return;
    }
    let spared = pins().spare(heap, crate::frame::current(), slots);
    count(N::Spared, spared as u64);
}

impl HostHeap {
    /// `VICTORY_POOL_PIN=1`: title slots `slots` pinned for
    /// `VICTORY_PIN_FRAMES` frames, `by_bake` (else by a listed shader's
    /// draw).
    pub(crate) fn pin_slots(&self, slots: &[u32], by_bake: bool) {
        if !on() || slots.is_empty() {
            return;
        }
        let frame = crate::frame::current();
        let until = frame + pin_frames();
        let mut pins = pins();
        let (mut fresh, mut mapped) = (0, 0);
        for &s in slots {
            if pins.pin(self.id, s, until, frame) {
                fresh += 1;
                mapped += u64::from(s >= self.count);
            }
        }
        // Once a pin's frames are over, it goes (at most once a frame).
        static PURGED: AtomicU64 = AtomicU64::new(u64::MAX);
        if PURGED.swap(frame, Relaxed) != frame {
            pins.purge(frame);
        }
        WINDOW.store(u64::from(self.count), Relaxed);
        count(if by_bake { N::ByBake } else { N::ByShader }, fresh);
        count(N::Mapped, mapped);
    }
}

/// The `pool pins:` line, every five seconds with the switch.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let ms = |us: u64| us as f64 / 1000.0;
    let (live, past) = {
        let (pins, frame, window) = (pins(), crate::frame::current(), WINDOW.load(Relaxed));
        let live: Vec<u32> = pins.until.iter().filter(|&(_, &until)| until >= frame).map(|(&(_, s), _)| s).collect();
        (live.len(), live.iter().filter(|&&s| u64::from(s) >= window).count())
    };
    tracing::info!(
        "pool pins (VICTORY_PIN_FRAMES {}, VICTORY_POOL_RESERVE {}, {} pixel shaders listed), since the start: {} slots pinned \
         by bake draws, {} by the listed shaders' draws ({} of them past the identity window); {} pinned now ({} past the \
         window); {} give-backs of the reclaim or the unmapping left for pins; reserve: {} makings not for a draw refused \
         to keep it, {} makings for a draw took a slot of it; bake uploads: {} bake draws checked, {} waited ({:.1} ms in \
         all, the longest {:.1} ms), {} sources uploaded into the bake draw's list by the wait, {} waits ran out of time \
         ({} sources then still pending in the queue, {} in another list not submitted yet); {:.1} ms of the pins' own work",
        pin_frames(),
        reserve(),
        shaders().len(),
        get(N::ByBake),
        get(N::ByShader),
        get(N::Mapped),
        live,
        past,
        get(N::Spared),
        RESERVE[0].load(Relaxed),
        RESERVE[1].load(Relaxed),
        get(N::Checks),
        get(N::Waits),
        ms(get(N::WaitUs)),
        ms(get(N::LongestUs)),
        get(N::Forced),
        get(N::TimedOut),
        get(N::LeftPending),
        get(N::LeftOther),
        ms(get(N::WorkUs)),
    );
}

/// The device's largest shader-visible view heap
/// (`D3D12_FEATURE_D3D12_OPTIONS19`, `MaxViewDescriptorHeapSize`), logged
/// once at the view heap probe, for the record only: nothing is sized by it
/// (Fable 2026-11-28: a larger heap buys at most about 130,000 slots against
/// the title's demand, and every shader would be translated anew).
pub(super) fn log_view_heap_size(device: &ID3D12Device) {
    let mut o19 = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
    // SAFETY: a plain query into a structure of the size given.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS19, (&raw mut o19).cast(), size_of_val(&o19) as u32)
    };
    match asked {
        Ok(()) => tracing::info!(
            max_view_heap = o19.MaxViewDescriptorHeapSize,
            max_sampler_heap = o19.MaxSamplerDescriptorHeapSize,
            "the device's largest shader-visible view heap (D3D12_OPTIONS19 MaxViewDescriptorHeapSize; informational, \
             nothing is sized by it)"
        ),
        Err(e) => tracing::info!("the device does not answer D3D12_OPTIONS19 (MaxViewDescriptorHeapSize unknown): {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pinned slot is pinned until its frame and no longer; a later pin
    /// extends it; the reclaim's list leaves it out while it is; pins of
    /// another heap do not count; purged pins go.
    #[test]
    fn pinned_slots_are_left_out_of_the_reclaim_until_their_frames_are_over() {
        let mut p = Pins::default();
        assert!(p.pin(1, 200_000, 700, 100), "a fresh pin");
        assert!(!p.pin(1, 200_000, 650, 120), "pinned already; the later frame stays");
        assert!(p.pinned(1, 200_000, 700));
        assert!(!p.pinned(1, 200_000, 701));
        assert!(!p.pinned(2, 200_000, 300), "another heap's slot");
        let mut dead = vec![5, 200_000, 300_000];
        assert_eq!(p.spare(1, 400, &mut dead), 1);
        assert_eq!(dead, [5, 300_000]);
        let mut dead = vec![200_000];
        assert_eq!(p.spare(1, 701, &mut dead), 0, "its frames are over: given back");
        assert!(p.pin(1, 200_000, 1400, 800), "pinned again after it ran out: fresh");
        p.pin(1, 9, 750, 700);
        assert_eq!(p.purge(760), 1, "the pin until 750 goes");
        assert!(p.pinned(1, 200_000, 760));
    }

    /// The listed shaders: 16 hex digits each, any case, empty ones left
    /// out; a pipeline is listed if one of its stages' hashes starts so.
    #[test]
    fn listed_pixel_shaders_are_matched_by_their_first_16_hex_digits() {
        assert!(parse_shaders(None).is_empty());
        assert!(parse_shaders(Some("")).is_empty());
        let list = parse_shaders(Some(" C0A7FE77B1862E10ff, ,0d1575a396dfe513"));
        assert_eq!(list, ["c0a7fe77b1862e10", "0d1575a396dfe513"]);
        assert!(listed_in(&list, ["1111222233334444", "0D1575A396DFE513"].into_iter()));
        assert!(listed_in(&list, ["c0a7fe77b1862e10abcdef"].into_iter()), "a longer hash, the same first 16");
        assert!(!listed_in(&list, ["c0a7fe77b1862e11"].into_iter()));
        assert!(!listed_in(&list, ["c0a7fe77"].into_iter()), "too short to match");
        assert!(!listed_in(&[], ["c0a7fe77b1862e10"].into_iter()), "nothing listed");
    }
}
