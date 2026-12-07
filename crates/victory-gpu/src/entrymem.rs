//! `VICTORY_ENTRY_TRIM=1`: while Windows is short of commit or of physical
//! memory, the host lets go of the buffers it keeps spare at once, and keeps
//! none for a while, instead of waiting for them to go idle.
//!
//! Why (roadmap G3). Entering the world peaks at about 30 GB of commit on
//! this tree, and a PC with 32 GB ends the run with a low-memory kill. The
//! peak is not one allocation: it is every world-entry temporary alive at the
//! same moment —
//! - the title's own heaps (13.5 GiB of console memory for a Series X
//!   profile), which are its memory either way;
//! - the host copies of its buffers and of the textures it fills (4.3 GB and
//!   9.2 GB in the runs of `copystat`'s memory map);
//! - the staging buffers of the textures written while the world loads
//!   (7.3 GB written at the first world frame; 2.1 GB of staging were still
//!   held at the end of run 24), the snapshot buffers of the structure
//!   builder's writes (up to 1.4 GB, run 24), and the read-back, scratch and
//!   idle-list pools.
//!
//! The temporary ones are all released by an idle gate of 2 to 10 s
//! (`host::ram_idle_ms`) or by a pool's size cap. A new exe's first run is
//! the worst case for both: every shader is translated and every pipeline is
//! made by the driver during the load, so the frames around world entry take
//! seconds, and a gate measured in seconds and frames does not open while the
//! next burst of uploads is already asking for its own buffers. Held at once,
//! they are the extra tens of gigabytes.
//!
//! What the switch does: at the once-a-second moment before a submission
//! where nothing is in the air (`host::sweep`), it asks Windows what is left
//! and, below a floor, lets go of everything the host keeps spare —
//! `texture::let_go_now` and `texture::let_go_spare` (the staging buffers no
//! list holds and the frame in play has not used, and the spare ones),
//! `shadow::let_go_spare` (the snapshot pool, plain and sized),
//! `texback::let_go_spare`,
//! `host::let_go_spare_chunks` and `list::let_go_idle_lists` — and keeps the
//! pools empty for `VICTORY_ENTRY_TRIM_HOLD_S` seconds (20 by default), so
//! what a submission is done with is freed as soon as no list holds it: the
//! peak is one frame's temporaries, not the whole load's.
//!
//! Floors: `VICTORY_ENTRY_TRIM_COMMIT_MB` (6,144) of commit left and
//! `VICTORY_ENTRY_TRIM_RAM_MB` (2,048) of physical memory left; 0 turns one
//! of them off. Nothing is released while both are above their floor, so a PC
//! with room keeps the caches it had.
//!
//! What it does not touch: anything a list holds or a texture still names;
//! the host copies of title buffers and of the textures the title fills (a
//! copy let go is a texture uploaded again, which is the picture's business:
//! their levers are `VICTORY_TEXTURE_BUDGET_MB` and the idle sweep); the
//! shader table's containers and translations, which pipelines still need.

use std::sync::atomic::{AtomicU64, Ordering};

/// Whether the switch is on (`VICTORY_ENTRY_TRIM`, on by default unless `=0`).
pub(crate) fn on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_ENTRY_TRIM").is_none_or(|v| v != "0");
        if on {
            let (commit, ram) = floors();
            tracing::info!(
                commit_mb = commit >> 20,
                ram_mb = ram >> 20,
                hold_s = hold_ms() / 1000,
                "VICTORY_ENTRY_TRIM=1: under memory pressure the host's spare buffers are let go at once and kept by no pool for a while"
            );
        }
        on
    });
    *ON
}

/// A size in megabytes from a setting: `default` unless `value` says another.
fn floor_mb(value: Option<&str>, default: u64) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

/// The floors, in bytes: commit left, physical memory left.
fn floors() -> (u64, u64) {
    static FLOORS: std::sync::LazyLock<(u64, u64)> = std::sync::LazyLock::new(|| {
        let mb = |name: &str, default: u64| floor_mb(std::env::var(name).ok().as_deref(), default) << 20;
        (
            mb("VICTORY_ENTRY_TRIM_COMMIT_MB", 6144),
            mb("VICTORY_ENTRY_TRIM_RAM_MB", 4096),
        )
    });
    *FLOORS
}

/// Whether a PC with `commit_left` and `ram_left` bytes left is under
/// pressure: either is below its floor (a floor of 0 is not asked about).
fn pressed(commit_left: u64, ram_left: u64, floors: (u64, u64)) -> bool {
    (floors.0 != 0 && commit_left < floors.0) || (floors.1 != 0 && ram_left < floors.1)
}

/// How long the pools keep nothing after a release, in milliseconds
/// (`VICTORY_ENTRY_TRIM_HOLD_S`, 20 seconds).
fn hold_ms() -> u64 {
    static HOLD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *HOLD.get_or_init(|| floor_mb(std::env::var("VICTORY_ENTRY_TRIM_HOLD_S").ok().as_deref(), 20) * 1000)
}

/// What Windows says is left: commit (the page file) and physical memory, in
/// bytes.
pub(crate) fn memory_left() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some((m.ullAvailPageFile, m.ullAvailPhys))
}

/// The moment (`crate::host::now_ms`) the pools may keep buffers again.
static HOLD_UNTIL: AtomicU64 = AtomicU64::new(0);

/// The moment (`crate::host::now_ms`) a release may be made again.
static NEXT_RELEASE: AtomicU64 = AtomicU64::new(0);

/// The current gap between releases, in milliseconds; 0 until the first
/// release sets it to the minimum.
static GAP_MS: AtomicU64 = AtomicU64::new(0);

/// The least gap between two releases, in milliseconds
/// (`VICTORY_ENTRY_TRIM_EVERY_S`, 5 seconds).
fn every_ms() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| floor_mb(std::env::var("VICTORY_ENTRY_TRIM_EVERY_S").ok().as_deref(), 5).max(1) * 1000)
}

/// A release that frees less than this is one the host cannot do much for
/// (the pressure is memory it does not hold): the gap doubles.
const SMALL_RELEASE: u64 = 64 << 20;

/// The longest gap the doubling reaches, in milliseconds.
const MAX_GAP_MS: u64 = 60_000;

/// The gap after a release of `freed` bytes that was made after `gap` ms:
/// doubled (to at most `MAX_GAP_MS`, never under `min`) when it freed less
/// than `SMALL_RELEASE`, back to `min` when it freed more.
fn next_gap(gap: u64, freed: u64, min: u64) -> u64 {
    if freed < SMALL_RELEASE {
        gap.max(min).saturating_mul(2).min(MAX_GAP_MS.max(min))
    } else {
        min
    }
}

/// Releases made, and their bytes, since the start.
static RELEASES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the pools are to keep nothing they are given: a release of at least
/// [`SMALL_RELEASE`] was made less than `VICTORY_ENTRY_TRIM_HOLD_S` ago.
pub(crate) fn holding() -> bool {
    holds(crate::host::now_ms(), HOLD_UNTIL.load(Ordering::Relaxed))
}

/// Whether a hold set to run until `until` is still on at `now`.
fn holds(now: u64, until: u64) -> bool {
    until != 0 && now < until
}

fn hold_after_release(now: u64, freed: u64, duration_ms: u64) -> u64 {
    if freed < SMALL_RELEASE {
        0
    } else {
        now.saturating_add(duration_ms)
    }
}

/// Whether pressure warrants wiping bounded per-frame pools (`SIZED` snapshot
/// pool, `texture::SPARE`) and holding pools empty (`HOLD_UNTIL`): commit is
/// below its floor (world-entry commit peak), physical RAM is below `1.5 GiB`,
/// or un-pooled texture staging (`let_go_now`) just released a `>= 256 MiB`
/// cold-load burst. Soft RAM dips (`1.5..4.0 GiB` with `> 6 GiB` commit free)
/// still release un-pooled entry staging and unbounded `shadow::POOL` without
/// sawtooth-destroying the `256 MiB` per-frame pools (`40k` page faults/frame).
fn severe_pressure(commit_left: u64, ram_left: u64, floors: (u64, u64), staging_bytes: u64) -> bool {
    (floors.0 != 0 && commit_left < floors.0)
        || ram_left < (1536 << 20)
        || staging_bytes >= (256 << 20)
}

/// Asks Windows; under pressure, lets go of the host's spare buffers and
/// holds the pools empty for a while when a release actually freed substantial
/// pool memory. Called from [`crate::host::sweep`], by the thread that submits,
/// at a moment when nothing is in the air.
pub(crate) fn trim() {
    if !on() {
        return;
    }
    let Some((commit_left, ram_left)) = memory_left() else {
        return;
    };
    let fl = floors();
    if !pressed(commit_left, ram_left, fl) {
        return;
    }
    // Pressure the host cannot relieve would fire a release every second:
    // keep a gap between releases (it grows while they free little).
    let now = crate::host::now_ms();
    if now < NEXT_RELEASE.load(Ordering::Relaxed) {
        return;
    }
    let duration_ms = hold_ms();
    let (staging, staging_bytes) = crate::texture::let_go_now();
    let severe = severe_pressure(commit_left, ram_left, fl, staging_bytes);
    if severe {
        // Tell the pools before draining them so none keeps what is freed.
        HOLD_UNTIL.store(now.saturating_add(duration_ms), Ordering::Relaxed);
    }
    let spare = if severe { crate::texture::let_go_spare() } else { 0 };
    let snapshots = crate::shadow::let_go_spare(severe);
    let readback = if severe { crate::texback::let_go_spare() } else { 0 };
    let critical = ram_left < (1024 << 20);
    let scratch = if critical { crate::host::let_go_spare_chunks() } else { 0 };
    let lists = if critical { crate::list::let_go_idle_lists() } else { 0 };
    let bytes = staging_bytes + spare + snapshots + readback + scratch + lists;
    let until = if severe { hold_after_release(now, bytes, duration_ms) } else { 0 };
    HOLD_UNTIL.store(until, Ordering::Relaxed);
    let gap = next_gap(GAP_MS.load(Ordering::Relaxed), bytes, every_ms());
    GAP_MS.store(gap, Ordering::Relaxed);
    NEXT_RELEASE.store(now + gap, Ordering::Relaxed);
    let n = RELEASES[0].fetch_add(1, Ordering::Relaxed) + 1;
    let all = RELEASES[1].fetch_add(bytes, Ordering::Relaxed) + bytes;
    tracing::info!(
        commit_left_mb = commit_left >> 20,
        ram_left_mb = ram_left >> 20,
        staging_buffers = staging,
        staging_mb = staging_bytes >> 20,
        spare_staging_mb = spare >> 20,
        snapshots_mb = snapshots >> 20,
        readback_mb = readback >> 20,
        scratch_mb = scratch >> 20,
        idle_lists_mb = lists >> 20,
        let_go_mb = bytes >> 20,
        hold_s = if until == 0 { 0 } else { duration_ms / 1000 },
        next_in_s = gap / 1000,
        since_start_mb = all >> 20,
        "world entry memory (VICTORY_ENTRY_TRIM=1): the host's spare buffers let go; {n} release(s) so far"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_is_a_floor_of_either_memory() {
        let floors = (6144 << 20, 2048 << 20);
        assert!(pressed(1024 << 20, 8192 << 20, floors), "commit under its floor");
        assert!(pressed(8192 << 20, 512 << 20, floors), "physical memory under its floor");
        assert!(!pressed(8192 << 20, 8192 << 20, floors), "both above: nothing to do");
        assert!(!pressed(6144 << 20, 2048 << 20, floors), "at a floor is not under it");
        // A floor of 0 is off, the other's still asked.
        assert!(!pressed(1, 1, (0, 0)));
        assert!(pressed(1, 8192 << 20, (6144 << 20, 0)), "the commit floor alone");
        assert!(pressed(8192 << 20, 1, (0, 2048 << 20)), "the physical memory floor alone");
    }

    #[test]
    fn a_floor_is_its_setting_or_its_default() {
        assert_eq!(floor_mb(None, 6144), 6144);
        assert_eq!(floor_mb(Some("512"), 6144), 512);
        assert_eq!(floor_mb(Some(" 0 "), 6144), 0);
        assert_eq!(floor_mb(Some("megabytes"), 6144), 6144, "not a number: the default");
        assert_eq!(floor_mb(Some(""), 2048), 2048);
    }

    #[test]
    fn a_release_holds_the_pools_for_its_seconds() {
        // As `trim` sets it: this moment plus the hold.
        let now = 1_000u64;
        let until = now + hold_ms();
        assert!(holds(now, until), "just released: the pools keep nothing");
        assert!(holds(now + hold_ms() - 1, until), "the last moment of the hold");
        assert!(!holds(until, until), "the hold is over");
        assert!(!holds(now, 0), "no release yet");
        assert!(hold_ms() > 0, "a hold that holds nothing would keep no pool empty");
    }

    #[test]
    fn the_gap_doubles_while_releases_free_little_and_resets() {
        let min = 5_000;
        // The first release starts from 0 and so doubles the minimum: 10 s.
        let mut gap = next_gap(0, 0, min);
        assert_eq!(gap, 10_000);
        gap = next_gap(gap, SMALL_RELEASE - 1, min);
        assert_eq!(gap, 20_000);
        gap = next_gap(gap, 1 << 20, min);
        assert_eq!(gap, 40_000);
        // The cap.
        gap = next_gap(gap, 0, min);
        assert_eq!(gap, MAX_GAP_MS);
        assert_eq!(next_gap(gap, 0, min), MAX_GAP_MS, "stays at the cap");
        // A release that frees 64 MB or more resets it.
        assert_eq!(next_gap(gap, SMALL_RELEASE, min), min);
        assert_eq!(next_gap(20_000, 1 << 30, min), min);
        // A minimum above the cap is not cut under itself.
        assert_eq!(next_gap(0, 0, 90_000), 90_000);
    }

    #[test]
    fn small_releases_do_not_hold_pools_empty() {
        assert_eq!(hold_after_release(1_000, 0, 20_000), 0);
        assert_eq!(hold_after_release(1_000, SMALL_RELEASE - 1, 20_000), 0);
        assert_eq!(hold_after_release(1_000, SMALL_RELEASE, 20_000), 21_000);
    }

    #[test]
    fn soft_settled_pressure_does_not_sawtooth_bounded_pools() {
        let fl = (6144 << 20, 4096 << 20);
        // Settled play with 21 GiB commit free, 1.8 GiB RAM free, 5 MiB idle staging:
        assert!(pressed(21_500 << 20, 1800 << 20, fl));
        assert!(!severe_pressure(21_500 << 20, 1800 << 20, fl, 5 << 20));
        // Genuine entry pressure (commit < 6 GiB, RAM < 1.5 GiB, or >= 256 MiB entry staging):
        assert!(severe_pressure(5000 << 20, 3000 << 20, fl, 0));
        assert!(severe_pressure(21_500 << 20, 1400 << 20, fl, 0));
        assert!(severe_pressure(21_500 << 20, 3000 << 20, fl, 300 << 20));
    }
}
