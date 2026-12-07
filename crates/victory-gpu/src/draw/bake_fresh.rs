//! VIcky (`VICTORY_BAKE_FRESH=1`; off by default): a decoration bake draw's
//! real sources brought up to date with their memory just before the draw.
//!
//! With the view fixes and `VICTORY_POOL_PIN`, the repaired slot audit found
//! the sources' bindless views right (31/43, 71/79 and 66/72 bake lines
//! clean), and the printed shirt still wrong in 2 of 3 runs. The bake lines
//! still faulty said `ok/ok upload earlier (last at frame N) bytes differ`:
//! a source's view is right, its upload landed in a list submitted before,
//! and its memory is no longer what that upload's detiling took (written
//! since through a view no event names). `VICTORY_BAKE_VERIFY` finds those by
//! hashing every record, about 5 fps; this hashes the bake draw's own
//! sources only.
//!
//! At each bake draw (`BAKE_PIXEL_SHADERS`), after its texture pass, the
//! pins and the wait for its uploads, before the draw is recorded:
//!
//! 1. **Sources.** The draw's real candidate source slots
//!    (`State::bake_sources`, the scan the slot audit and
//!    `VICTORY_BAKE_SOURCES` use; `HostHeap::slot_textures`), each texture
//!    once. Noise (a candidate that names no title texture) and textures the
//!    card writes ([`gpu_written`]: a target, depth or unordered access
//!    texture, one the host copied into, or one that begins in the memory
//!    of a texture the host writes) are left out and counted apart.
//! 2. **Settle.** While a DirectStorage write noted pending
//!    (`crate::texstale::write_pending`) writes into any of them, it waits,
//!    at most `VICTORY_BAKE_FRESH_WAIT_MS` (100 unless said) for the draw.
//! 3. **Hash.** Each mapped source's memory is hashed whole
//!    (`crate::texexact::memory_hash`, on the wide threads), against the hash
//!    its last detiling took (`crate::texexact::Record`, which this switch
//!    keeps), or against the hash noted at a fresh upload of this very list
//!    not submitted yet ([`Noted`]).
//! 4. **Upload.** A source whose hash differs, or that has no last hash, is
//!    uploaded again into the bake draw's own list, before the draw
//!    (`crate::texture::upload_fresh`): its staging buffer is read again
//!    whole at the list's submission, before the list runs, and the copy
//!    takes those bytes. One whose upload this list records already is not
//!    copied again: its staging is read again whole (`texture::restage`).
//!    The hash is noted for the list's later bake draws until its submission,
//!    whose detiling records it. Memory all zeros and not what was detiled
//!    is left alone, as the verify leaves it.
//!
//! One line every five seconds: `bake fresh:` ([`line`]).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{SHADER_RESOURCE, State, bake_uploads};
use crate::descriptor::host::HostHeap;
use crate::host::HostList;
use crate::object::This;

/// `VICTORY_BAKE_FRESH=1`, said once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BAKE_FRESH").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                wait_ms = wait_ms(),
                "bake fresh: before each decoration bake draw, its real sources' memory hashed against what was last \
                 detiled, and a source that differs (or has no last hash) uploaded again into the draw's own list; noise \
                 and textures the card writes left out (VICTORY_BAKE_FRESH=1, VICTORY_BAKE_FRESH_WAIT_MS; line 'bake fresh:')"
            );
        }
        on
    })
}

/// `VICTORY_BAKE_FRESH_WAIT_MS` (100 unless said): the longest a bake draw
/// waits for DirectStorage writes into its sources.
fn wait_ms() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_BAKE_FRESH_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(100))
}

/// Whether title texture `resource` is one the card writes: a target, depth
/// or unordered access texture itself, one the host copied into or resolved
/// to, or one that begins in the memory of a texture the host writes
/// (`crate::resource::card_writes_memory`). Title memory does not have its
/// texels, so its bytes are no fault and nothing to upload. False for 0 (no
/// texture made yet).
pub(crate) fn gpu_written(resource: usize) -> bool {
    if resource == 0 {
        return false;
    }
    let this = resource as This;
    !crate::resource::title_fills(this) || crate::texture::host_wrote(resource) || crate::resource::card_writes_memory(this)
}

/// What the fresh look decides for a source ([`decide`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fresh {
    /// The card writes it: not looked at.
    GpuWritten,
    /// No byte of it mapped: nothing to take.
    Unmapped,
    /// Memory is what the last detiling took.
    Same,
    /// Memory all zeros, and not what was detiled: left alone.
    Zeros,
    /// Memory differs from what the last detiling took: uploaded again.
    Differs,
    /// No hash of a last detiling: uploaded again.
    Unknown,
}

impl Fresh {
    /// Whether the source is uploaded again.
    pub(crate) fn uploads(self) -> bool {
        matches!(self, Fresh::Differs | Fresh::Unknown)
    }
}

/// The decision for a source: `gpu_written` ([`gpu_written`]), `last` the
/// hash its last detiling took (or this list's fresh upload will take), and
/// `now` its memory's hash and whether that is all zeros (none: not
/// mapped). Pure, for testing.
pub(crate) fn decide(gpu_written: bool, last: Option<u64>, now: Option<(u64, bool)>) -> Fresh {
    if gpu_written {
        return Fresh::GpuWritten;
    }
    let Some((hash, zeros)) = now else {
        return Fresh::Unmapped;
    };
    match last {
        None => Fresh::Unknown,
        Some(h) if h == hash => Fresh::Same,
        Some(_) if zeros => Fresh::Zeros,
        Some(_) => Fresh::Differs,
    }
}

/// The hashes of memory that the fresh uploads of lists not submitted yet
/// take at least, by (list key, title texture), each with when it was
/// noted: a later bake draw of the same list compares with it, as its
/// list's copy takes what memory holds at the submission. Let go at the
/// list's submission (whose detiling records the hash), at its reset, when
/// the title releases the texture, or after [`STALE`]. Pure, for testing.
#[derive(Default)]
struct Noted {
    by: HashMap<(usize, usize), (u64, Instant)>,
}

/// A noted hash older than this is let go at the next submission.
const STALE: Duration = Duration::from_secs(10);

impl Noted {
    fn note(&mut self, key: usize, resource: usize, hash: u64, at: Instant) {
        self.by.insert((key, resource), (hash, at));
    }

    fn get(&self, key: usize, resource: usize) -> Option<u64> {
        self.by.get(&(key, resource)).map(|n| n.0)
    }

    fn submitted(&mut self, keys: &[usize], now: Instant) {
        self.by.retain(|&(k, _), (_, at)| !keys.contains(&k) && now.saturating_duration_since(*at) < STALE);
    }

    fn reset(&mut self, key: usize) {
        self.by.retain(|&(k, _), _| k != key);
    }

    fn forget(&mut self, resource: usize) {
        self.by.retain(|&(_, r), _| r != resource);
    }
}

static NOTED: LazyLock<Mutex<Noted>> = LazyLock::new(Mutex::default);

fn noted() -> std::sync::MutexGuard<'static, Noted> {
    NOTED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The lists `keys` were submitted (`crate::draw::bake_uploads::submitted`).
pub(crate) fn submitted(keys: &[usize]) {
    if on() {
        noted().submitted(keys, Instant::now());
    }
}

/// The list of key `key` was reset without having been submitted.
pub(crate) fn reset(key: usize) {
    if on() {
        noted().reset(key);
    }
}

/// The title released `resource`.
pub(crate) fn forget(resource: usize) {
    if on() {
        noted().forget(resource);
    }
}

/// Waits while `pending` says a DirectStorage write is under way into any
/// of `ranges` (start, end), at most `limit`: whether it waited, how long,
/// and whether it ran out of time.
fn settle(ranges: &[(u64, u64)], limit: Duration, pending: impl Fn(u64, u64) -> bool) -> (bool, Duration, bool) {
    let any = || ranges.iter().any(|&(s, e)| pending(s, e));
    if !any() {
        return (false, Duration::ZERO, false);
    }
    let began = Instant::now();
    loop {
        if began.elapsed() >= limit {
            return (true, began.elapsed(), true);
        }
        std::thread::sleep(Duration::from_millis(1));
        if !any() {
            return (true, began.elapsed(), false);
        }
    }
}

/// `hash` of each of `ranges` (address, bytes), in order: on this thread
/// for one, else one job each on the wide threads (`crate::shadow::wide_run`).
fn hash_all(ranges: &[(u64, u64)], hash: fn(u64, u64) -> (u64, bool)) -> Vec<(u64, bool)> {
    if ranges.len() < 2 {
        return ranges.iter().map(|&(at, len)| hash(at, len)).collect();
    }
    let out: Arc<Mutex<Vec<(u64, bool)>>> = Arc::new(Mutex::new(vec![(0, false); ranges.len()]));
    let jobs: Vec<Box<dyn FnOnce() + Send>> = ranges
        .iter()
        .enumerate()
        .map(|(k, &(at, len))| {
            let out = out.clone();
            Box::new(move || {
                let h = hash(at, len);
                out.lock().unwrap_or_else(|e| e.into_inner())[k] = h;
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    crate::shadow::wide_run(jobs);
    std::mem::take(&mut *out.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The title memory of texture `this` (address, bytes as its staging takes
/// them), for a source without a record.
fn memory_range(this: This) -> Option<(u64, u64)> {
    let (at, desc) = crate::resource::texture_memory(this)?;
    let t = crate::resource::texture_layout(&desc)?;
    Some((at as u64, t.planes.first()?.layout.size))
}

/// The counts of the line.
#[derive(Clone, Copy)]
enum N {
    Draws,
    Checked,
    Same,
    Differs,
    Unknown,
    Zeros,
    Unmapped,
    Uploaded,
    InList,
    Failed,
    Noise,
    Gpu,
    Unmade,
    Waits,
    WaitUs,
    TimedOut,
    Bytes,
    HashUs,
    WorkUs,
}

const COUNTS_N: usize = N::WorkUs as usize + 1;
static COUNTS: [AtomicU64; COUNTS_N] = [const { AtomicU64::new(0) }; COUNTS_N];
/// Since the last line: the longest wait and the longest bake draw's work,
/// in microseconds.
static LONGEST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The counts at the last line.
static AT_LINE: Mutex<[u64; COUNTS_N]> = Mutex::new([0; COUNTS_N]);

fn count(n: N, by: u64) {
    if by != 0 {
        COUNTS[n as usize].fetch_add(by, Relaxed);
    }
}

/// A source the fresh look hashes.
struct Source {
    resource: usize,
    at: u64,
    len: u64,
    last: Option<u64>,
}

impl State {
    /// `VICTORY_BAKE_FRESH=1`, at a bake draw about to be recorded in `list`:
    /// of its candidate slots `slots` (title slot, handle), the real sources
    /// brought up to date (see the module's note).
    pub(super) fn fresh_sources(&self, list: &HostList, host: &HostHeap, slots: &[(u32, u64)]) {
        let began = Instant::now();
        count(N::Draws, 1);
        let real = host.slot_textures(slots);
        count(N::Noise, slots.len().saturating_sub(real.len()) as u64);
        let mut seen = HashSet::new();
        let mut sources: Vec<Source> = Vec::new();
        for (_, resource) in real {
            if resource == 0 {
                count(N::Unmade, 1);
                continue;
            }
            if !seen.insert(resource) {
                continue;
            }
            if gpu_written(resource) {
                count(N::Gpu, 1);
                continue;
            }
            let rec = crate::texexact::record(resource);
            let range = rec.map(|r| (r.at, r.len)).or_else(|| memory_range(resource as This)).filter(|r| r.1 > 0);
            let Some((at, len)) = range else {
                count(N::Unmade, 1);
                continue;
            };
            sources.push(Source { resource, at, len, last: rec.map(|r| r.hash) });
        }
        if !sources.is_empty() {
            self.freshen(list, &sources);
        }
        let us = began.elapsed().as_micros() as u64;
        count(N::WorkUs, us);
        LONGEST[1].fetch_max(us, Relaxed);
    }

    /// [`State::fresh_sources`]' settle, hash and uploads of `sources`.
    fn freshen(&self, list: &HostList, sources: &[Source]) {
        count(N::Checked, sources.len() as u64);
        let key = bake_uploads::list_key(list);
        // What this list's own fresh uploads take already.
        let last: Vec<Option<u64>> = {
            let noted = noted();
            sources.iter().map(|s| noted.get(key, s.resource).or(s.last)).collect()
        };
        let ranges: Vec<(u64, u64)> = sources.iter().map(|s| (s.at, s.at.saturating_add(s.len))).collect();
        let (waited, took, timed_out) = settle(&ranges, Duration::from_millis(wait_ms()), crate::texstale::write_pending);
        if waited {
            let us = took.as_micros() as u64;
            count(N::Waits, 1);
            count(N::WaitUs, us);
            count(N::TimedOut, u64::from(timed_out));
            LONGEST[0].fetch_max(us, Relaxed);
        }
        let mapped: Vec<bool> =
            sources.iter().map(|s| crate::texture::mapped_bytes(s.at as *const u8, s.len as usize) > 0).collect();
        let jobs: Vec<(u64, u64)> = sources.iter().zip(&mapped).filter(|(_, m)| **m).map(|(s, _)| (s.at, s.len)).collect();
        let hashing = Instant::now();
        let mut hashes = hash_all(&jobs, crate::texexact::memory_hash).into_iter();
        count(N::HashUs, hashing.elapsed().as_micros() as u64);
        count(N::Bytes, jobs.iter().map(|j| j.1).sum());
        for ((s, &m), &last) in sources.iter().zip(&mapped).zip(&last) {
            let now = if m { hashes.next() } else { None };
            let d = decide(false, last, now);
            count(
                match d {
                    Fresh::GpuWritten => N::Gpu,
                    Fresh::Unmapped => N::Unmapped,
                    Fresh::Same => N::Same,
                    Fresh::Zeros => N::Zeros,
                    Fresh::Differs => N::Differs,
                    Fresh::Unknown => N::Unknown,
                },
                1,
            );
            if !d.uploads() {
                continue;
            }
            let this = s.resource as This;
            if bake_uploads::in_list(list, s.resource) {
                // Its copy is in this list already: what its staging takes
                // at the submission is read whole.
                crate::texture::restage(this);
                count(N::InList, 1);
            } else if let Some(texture) =
                crate::resource::with_bake_fallback(|| crate::resource::host_resource(this))
                    .filter(|t| crate::texture::title_written(t))
                && crate::texture::upload_fresh(list, this, texture)
            {
                crate::list::ensure_state(list, this, SHADER_RESOURCE);
            } else {
                count(N::Failed, 1);
                continue;
            }
            count(N::Uploaded, 1);
            if let Some((hash, _)) = now {
                noted().note(key, s.resource, hash, Instant::now());
            }
        }
    }
}

/// The `bake fresh:` line, every five seconds while the switch is on
/// (`crate::descriptor::host::view_fixes::lines`).
pub(crate) fn line() {
    if !on() {
        return;
    }
    let now: [u64; COUNTS_N] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    let before = std::mem::replace(&mut *AT_LINE.lock().unwrap_or_else(|e| e.into_inner()), now);
    let d: [u64; COUNTS_N] = std::array::from_fn(|i| now[i].saturating_sub(before[i]));
    let g = |n: N| d[n as usize];
    let t = |n: N| now[n as usize];
    let ms = |us: u64| us as f64 / 1000.0;
    let [longest_wait, longest_work] = LONGEST.each_ref().map(|c| c.swap(0, Relaxed));
    tracing::info!(
        "bake fresh: since the last line, {} bake draws: {} sources checked ({} same, {} differing, {} with no last hash, {} \
         with all-zero memory left alone, {} unmapped), {} re-uploaded into the bake draw's list ({} of them uploaded by it \
         already: read again whole at its submission), {} could not be (no host copy, or the host's own); skipped: {} noise \
         candidates, {} gpu-written, {} with no title texture made yet; waits for DirectStorage writes: {} bake draws waited \
         ({:.1} ms in all, the longest {:.1} ms), {} ran out of time (VICTORY_BAKE_FRESH_WAIT_MS {}); {:.1} MB hashed in \
         {:.1} ms; {:.1} ms in all (the longest bake draw {:.1} ms); since the start: {} bake draws, {} sources checked, {} \
         differing, {} with no last hash, {} re-uploaded, {} gpu-written skipped",
        g(N::Draws),
        g(N::Checked),
        g(N::Same),
        g(N::Differs),
        g(N::Unknown),
        g(N::Zeros),
        g(N::Unmapped),
        g(N::Uploaded),
        g(N::InList),
        g(N::Failed),
        g(N::Noise),
        g(N::Gpu),
        g(N::Unmade),
        g(N::Waits),
        ms(g(N::WaitUs)),
        ms(longest_wait),
        g(N::TimedOut),
        wait_ms(),
        g(N::Bytes) as f64 / f64::from(1u32 << 20),
        ms(g(N::HashUs)),
        ms(g(N::WorkUs)),
        ms(longest_work),
        t(N::Draws),
        t(N::Checked),
        t(N::Differs),
        t(N::Unknown),
        t(N::Uploaded),
        t(N::Gpu),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decision: memory equal to the last hash is skipped; a hash that
    /// differs, or no last hash, uploads again; a texture the card writes is
    /// skipped whatever its bytes; memory not mapped, or all zeros and not
    /// what was detiled, is left alone.
    #[test]
    fn same_hash_skips_differing_or_unknown_uploads_and_gpu_written_skips() {
        let (now, zeros) = (Some((0xabcd, false)), Some((0x1234, true)));
        assert_eq!(decide(false, Some(0xabcd), now), Fresh::Same);
        assert!(!Fresh::Same.uploads());
        assert_eq!(decide(false, Some(0x9999), now), Fresh::Differs);
        assert!(Fresh::Differs.uploads());
        assert_eq!(decide(false, None, now), Fresh::Unknown);
        assert!(Fresh::Unknown.uploads());
        assert_eq!(decide(false, None, zeros), Fresh::Unknown, "no last hash: uploaded, zeros or not");
        for (last, now) in [(Some(0xabcd), now), (Some(0x9999), now), (None, now), (None, None)] {
            assert_eq!(decide(true, last, now), Fresh::GpuWritten);
        }
        assert!(!Fresh::GpuWritten.uploads());
        assert_eq!(decide(false, Some(0xabcd), None), Fresh::Unmapped);
        assert!(!Fresh::Unmapped.uploads());
        assert_eq!(decide(false, Some(0xabcd), zeros), Fresh::Zeros);
        assert_eq!(decide(false, Some(0x1234), zeros), Fresh::Same, "zeros detiled: the same");
        assert!(!Fresh::Zeros.uploads());
    }

    /// A fresh upload's hash stands for the bake draws of its own list until
    /// the list is submitted or reset (or the texture released, or it is
    /// stale); another list compares with the record.
    #[test]
    fn a_lists_fresh_hash_stands_until_its_submission() {
        let t0 = Instant::now();
        let mut n = Noted::default();
        n.note(1, 100, 0xaa, t0);
        n.note(1, 200, 0xbb, t0);
        n.note(2, 100, 0xcc, t0 + Duration::from_secs(9));
        assert_eq!(n.get(1, 100), Some(0xaa));
        assert_eq!(n.get(3, 100), None, "another list: the record");
        n.submitted(&[1], t0 + Duration::from_millis(5));
        assert_eq!((n.get(1, 100), n.get(1, 200), n.get(2, 100)), (None, None, Some(0xcc)));
        n.note(4, 300, 0xdd, t0);
        n.reset(4);
        assert_eq!(n.get(4, 300), None);
        n.note(5, 100, 0xee, t0);
        n.forget(100);
        assert_eq!((n.get(2, 100), n.get(5, 100)), (None, None));
        n.note(6, 1, 0x11, t0);
        n.submitted(&[], t0 + STALE);
        assert_eq!(n.get(6, 1), None, "stale");
    }

    fn fake_hash(at: u64, len: u64) -> (u64, bool) {
        (at.wrapping_mul(31) ^ len, len == 0)
    }

    /// The hashes come back in the ranges' order, on this thread and on the
    /// wide threads alike, and real memory hashes as a detiling would.
    #[test]
    fn hashes_come_back_in_order_on_the_wide_threads() {
        let ranges: Vec<(u64, u64)> = (0..17u64).map(|i| (0x1000 * i + 7, i * 3)).collect();
        let want: Vec<(u64, bool)> = ranges.iter().map(|&(a, l)| fake_hash(a, l)).collect();
        assert_eq!(hash_all(&ranges, fake_hash), want);
        assert_eq!(hash_all(&ranges[..1], fake_hash), want[..1]);
        assert!(hash_all(&[], fake_hash).is_empty());
        let a: Vec<u8> = (0..0x4000usize).map(|i| (i * 5 + 1) as u8).collect();
        let b = vec![0u8; 0x2000];
        let real = [(a.as_ptr() as u64, a.len() as u64), (b.as_ptr() as u64, b.len() as u64)];
        let got = hash_all(&real, crate::texexact::memory_hash);
        let blake = |bytes: &[u8]| crate::texexact::h64(&blake3::hash(bytes));
        assert_eq!(got, [(blake(&a), false), (blake(&b), true)]);
    }

    /// The settle waits only while a write is pending, and no longer than
    /// its limit.
    #[test]
    fn the_settle_waits_only_while_a_write_is_pending() {
        let ranges = [(0x1000, 0x2000), (0x8000, 0x9000)];
        assert_eq!(settle(&ranges, Duration::from_millis(50), |_, _| false), (false, Duration::ZERO, false));
        let (waited, took, out) = settle(&ranges, Duration::from_millis(5), |s, e| s < 0x8800 && 0x8400 < e);
        assert!(waited && out && took >= Duration::from_millis(5));
        let left = Instant::now() + Duration::from_millis(3);
        let (waited, _, out) = settle(&ranges, Duration::from_secs(5), |s, _| s == 0x1000 && Instant::now() < left);
        assert!(waited && !out);
    }
}
