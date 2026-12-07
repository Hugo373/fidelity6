//! VIcky (`VICTORY_SLOT_AUDIT=<presented frame>,<presented frame>,...`; off
//! by default): the bindless slots a decoration bake draw, or a draw of a
//! listed frame, may pick its textures through, each said as one kind
//! (`crate::descriptor::host::slot_audit` says the kinds) at record time and
//! again after the heap sync of the submission that sends its list; for a
//! bake draw's real sources also where their uploads stand and whether the
//! bytes uploaded are what memory holds.
//!
//! When a character's baked clothing texture renders with the wrong palette or
//! as a mosaic across a cutscene and texel fixes do not help, the hypothesis is
//! that the bytes are right while the slot's host view is null or another
//! texture's. Four paths: A, the heap map's pool refuses a slot and nothing
//! retries it; B, the bake's texture pass runs before the heap sync, which
//! then makes a placed view's slot null; C, a torn 12-byte record; D, filler
//! words that defeat the keep-old-view rule. This audit says which, or that
//! none holds (stage 0).
//!
//! - **Which slots.** Every 32-bit word of the draw's small buffers and
//!   constants that names a texture view in the view heap (the bake's
//!   candidate sources, [`State::bake_sources`], shared with
//!   `VICTORY_BAKE_SOURCES` and the slot listing's `slot_words`). A candidate
//!   that names no title texture at either look (the small words 1-4) is
//!   noise: counted, listed by index, and left out of the kinds and the
//!   verdict ([`split_real`]).
//! - **When.** At each bake draw (`BAKE_PIXEL_SHADERS`; any value of the
//!   switch), right after the draw's own texture pass (and with
//!   `VICTORY_POOL_PIN=1` after its wait for the uploads), and at each draw
//!   of the windows of the listed frames: presented frames, as the bake
//!   lines' "presented frame N" counts them (a window is
//!   `VICTORY_SLOT_AUDIT_WINDOW` presented frames, 1 unless said, from the
//!   listed one). Then again once the submission that sends the draw's list
//!   has joined its heap sync and run its lists' submission-time steps
//!   ([`submitted`]): what the card finds. The list is found by its command
//!   list's address ([`bake_uploads::list_key`]): the host list itself is
//!   moved before its submission, and keyed by its own address every look
//!   came 10 s late.
//! - **Uploads** (bake draws, real sources; `crate::draw::bake_uploads`): at
//!   the draw, recorded in its own list, in a list submitted already, the
//!   card's own, pending in the queue, in another list not submitted yet, or
//!   never seen; and the frame of the last upload recorded. After the
//!   submission: the bytes the texture's last detiling took (its
//!   `crate::texexact::Record`, kept while this audit is on; else part B's
//!   hash with `VICTORY_TEXTURE_EXACT`) against memory now, and whether its
//!   staging buffer holds bytes its host copy has not had.
//! - **Lines.** `slot audit at bake draw N:` (one per bake draw, at its
//!   submission, with a verdict: `clean`, or how many real sources are not
//!   ok after the submission, not landed, or with other bytes) and
//!   `slot audit at frame N:` (one per listed frame, after its window), with
//!   the counts by kind both times, the slots (up to 32, the faulty ones
//!   first) and for a frame the pixel shaders of its draws with their slot
//!   counts and the real slots sampled by index per frame. The `view fixes:`
//!   line counts the lines and the late ones. A bake line counts apart the
//!   real sources whose texture the card writes (`bake_fresh::gpu_written`:
//!   gpu-written, never faulty, out of the verdict).
//!
//! The same place runs fixes at the bake draws
//! (`crate::descriptor::host::view_fixes`, `pool_pin`): `VICTORY_BAKE_SYNC=1`
//! syncs the heaps before the draw's texture pass and makes its candidate
//! source slots; `VICTORY_POOL_RETRY=1` lets that pass reclaim pool slots at
//! once; `VICTORY_POOL_PIN=1` pins the real sources and waits for their
//! uploads.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::bake_uploads::{self, Upload};
use super::{BAKE_PIXEL_SHADERS, State};
use crate::descriptor::host::HostHeap;
use crate::descriptor::host::pool_pin;
use crate::descriptor::host::slot_audit::{Kind, Seen, split_real};
use crate::descriptor::host::view_fixes::{self, N};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// What `VICTORY_SLOT_AUDIT` says: the listed presented frames, and whether
/// it is set at all (the bake draws' lines).
fn asked() -> &'static (Vec<u64>, bool) {
    static ASKED: OnceLock<(Vec<u64>, bool)> = OnceLock::new();
    ASKED.get_or_init(|| {
        let asked = crate::texexact::audit::parse(std::env::var("VICTORY_SLOT_AUDIT").ok().as_deref());
        if asked.1 {
            tracing::info!(
                frames = ?asked.0,
                window = window_frames(),
                "slot audit at every decoration bake draw and at the draws of these presented frames' windows (the bake \
                 lines' 'presented frame N'): each bindless slot the draw may pick a texture through, as one kind, at record \
                 time and after its submission's heap sync; a bake draw's real sources' uploads and bytes (VICTORY_SLOT_AUDIT; \
                 lines 'slot audit at bake draw N:' and 'slot audit at frame N:')"
            );
        }
        asked
    })
}

/// Whether the audit is on.
pub(crate) fn on() -> bool {
    asked().1
}

/// The presented frames a listed frame's window spans
/// (`VICTORY_SLOT_AUDIT_WINDOW`, 1 to 16; 1 unless said).
fn window_frames() -> u64 {
    static WINDOW: OnceLock<u64> = OnceLock::new();
    *WINDOW.get_or_init(|| {
        std::env::var("VICTORY_SLOT_AUDIT_WINDOW").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1).clamp(1, 16)
    })
}

/// Whether a draw goes through [`State::audited_draw`]: the audit, or a fix
/// that acts at the bake draws.
pub(super) fn wanted() -> bool {
    on() || view_fixes::bake_sync() || view_fixes::pool_retry() || pool_pin::on() || super::bake_fresh::on()
}

thread_local! {
    /// The bake draw number the texture pass just gave (0: none).
    static NUMBERED: Cell<u64> = const { Cell::new(0) };
}

/// The texture pass of a bake draw is the `n`-th since the start
/// (`State::early_textures_pass`).
pub(super) fn numbered(n: u64) {
    NUMBERED.set(n);
}

/// Bake draws seen since the start (with the audit or a bake fix on).
static BAKES: AtomicU64 = AtomicU64::new(0);

/// Lines since the start: bake draws', of them looked at late (their list
/// not submitted within [`STALE`]), frames'.
static LINES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A listed frame's window and what its draws found.
struct Window {
    /// The listed frame, and the first and last presented frames drawn in
    /// the window.
    frame: u64,
    from: u64,
    until: u64,
    /// Once closed: the presented frame its line is due at.
    print_at: Option<u64>,
    draws: u64,
    bakes: u64,
    /// By pixel shader (16 hex digits): its draws, their candidate slots and
    /// their real slots (as first seen in the window).
    shaders: BTreeMap<String, (u64, u64, u64)>,
    /// Each slot once: as seen at record time, and after the sync.
    slots: HashMap<u32, (Seen, Option<Seen>)>,
}

/// The windows open or waiting for their line.
static WINDOWS: Mutex<Vec<Window>> = Mutex::new(Vec::new());
/// A window takes draws now.
static OPEN: AtomicBool = AtomicBool::new(false);
/// The first presented frame of 500 draws or more (said once, for reading
/// the frames against the world's start).
static WORLD: AtomicU64 = AtomicU64::new(u64::MAX);
/// The listed frames whose window was opened (a bit each).
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// What a draw's audit waits for at its submission.
enum Label {
    Bake { n: u64, pass: u64, frame: u64, presented: u64, shader: String, waited: bool },
    Frame(u64),
}

struct Entry {
    label: Label,
    slots: Vec<(u32, u64)>,
    /// At record time (for a bake draw: each of `slots`).
    seen: Vec<Seen>,
    /// For a bake draw, each of `slots` that was real at record time: where
    /// its upload stood, and the frame of its last upload recorded.
    uploads: Vec<Option<(Upload, Option<u64>)>>,
    /// For a bake draw, each of `slots` whose title texture at record time
    /// is one the card writes (`bake_fresh::gpu_written`): counted apart,
    /// and left out of the verdict.
    gpu: Vec<bool>,
}

/// The audits waiting for their list's submission, by list key
/// ([`bake_uploads::list_key`]), each with when it was recorded. Pure, for
/// testing.
struct Pending<E> {
    by_list: HashMap<usize, Vec<(Instant, E)>>,
}

impl<E> Default for Pending<E> {
    fn default() -> Self {
        Pending { by_list: HashMap::new() }
    }
}

impl<E> Pending<E> {
    fn add(&mut self, key: usize, at: Instant, entries: impl IntoIterator<Item = E>) {
        self.by_list.entry(key).or_default().extend(entries.into_iter().map(|e| (at, e)));
    }

    fn is_empty(&self) -> bool {
        self.by_list.is_empty()
    }

    /// The entries of the lists `keys` (submitted now), each with the time
    /// it waited, not late; then those of every list whose entries all
    /// waited `stale` or more by `now`, late.
    fn take(&mut self, keys: &[usize], now: Instant, stale: Duration) -> Vec<(E, Duration, bool)> {
        let mut taken = Vec::new();
        let from = |v: Vec<(Instant, E)>, late: bool, taken: &mut Vec<(E, Duration, bool)>| {
            taken.extend(v.into_iter().map(|(at, e)| (e, now.saturating_duration_since(at), late)));
        };
        for k in keys {
            if let Some(v) = self.by_list.remove(k) {
                from(v, false, &mut taken);
            }
        }
        let stale_keys: Vec<usize> = self
            .by_list
            .iter()
            .filter(|(_, v)| v.iter().all(|(at, _)| now.saturating_duration_since(*at) >= stale))
            .map(|(&k, _)| k)
            .collect();
        for k in stale_keys {
            if let Some(v) = self.by_list.remove(&k) {
                from(v, true, &mut taken);
            }
        }
        taken
    }
}

static PENDING: LazyLock<Mutex<Pending<Entry>>> = LazyLock::new(Mutex::default);

/// An entry whose list was not submitted within this long is looked at at
/// the next submission all the same.
const STALE: Duration = Duration::from_secs(10);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The pixel shader of `p` (16 hex digits).
fn pixel_shader(p: &HostPipeline) -> String {
    p.stages.get(1).or(p.stages.last()).map(|s| s.shader.hash.chars().take(16).collect()).unwrap_or_default()
}

impl State {
    /// [`State::early_textures`] with the audit or a bake fix on: `pass`
    /// (the texture pass) between the bake draw's fixes before it and the
    /// pins, the uploads' wait and the audit's look after it.
    pub(super) fn audited_draw(&self, list: &HostList, p: &HostPipeline, pass: impl FnOnce()) {
        let bake = p.stages.iter().any(|s| BAKE_PIXEL_SHADERS.contains(&s.shader.base_hash()));
        let window = on() && OPEN.load(Relaxed);
        let pin = pool_pin::on() && (bake || pool_pin::listed(p.stages.iter().map(|s| s.shader.base_hash())));
        if !bake && !window && !pin {
            return pass();
        }
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return pass();
        };
        let Some(host) = heap.host() else {
            return pass();
        };
        let (audit, sync) = (on(), bake && view_fixes::bake_sync());
        let fresh = bake && super::bake_fresh::on();
        let slots: Vec<(u32, u64)> = if window || pin || (bake && (audit || sync)) || fresh {
            let began = Instant::now();
            let slots = self.bake_sources(p, heap).into_iter().filter_map(|s| Some((s, heap.handle(s)?))).collect();
            if pin {
                pool_pin::count(pool_pin::N::WorkUs, began.elapsed().as_micros() as u64);
            }
            slots
        } else {
            Vec::new()
        };
        // `VICTORY_POOL_RETRY=1`: the bake draw's pass (and the making
        // below) may reclaim pool slots at once.
        let retry = (bake && view_fixes::pool_retry()).then(view_fixes::BakePass::enter);
        if sync {
            bake_sync(host, &slots);
        }
        NUMBERED.set(0);
        pass();
        let pass_n = NUMBERED.replace(0);
        // `VICTORY_POOL_PIN=1` (`pool_pin`): the real sources pinned, and a
        // bake draw's uploads waited for (`bake_uploads`).
        if pin {
            let began = Instant::now();
            let real = host.slot_textures(&slots);
            host.pin_slots(&real.iter().map(|r| r.0).collect::<Vec<_>>(), bake);
            pool_pin::count(pool_pin::N::WorkUs, began.elapsed().as_micros() as u64);
            if bake {
                self.wait_for_uploads(list, heap, host, &slots);
            }
        }
        // `VICTORY_BAKE_FRESH=1` (`bake_fresh`): the real sources whose memory
        // is no longer what was last detiled, uploaded again into this list.
        if fresh {
            self.fresh_sources(list, host, &slots);
        }
        drop(retry);
        if !audit {
            return;
        }
        let shader = pixel_shader(p);
        let mut entries = Vec::new();
        let now = Instant::now();
        if bake {
            let seen = host.slot_audit(&slots);
            let real: Vec<usize> = (0..slots.len()).filter(|&i| seen[i].real()).collect();
            let found =
                bake_uploads::sources(host, list, &real.iter().map(|&i| (slots[i].0, seen[i].resource)).collect::<Vec<_>>());
            let mut uploads = vec![None; slots.len()];
            for (&i, u) in real.iter().zip(found) {
                uploads[i] = Some(u);
            }
            // Textures the card writes: apart, out of the verdict.
            let gpu: Vec<bool> = seen.iter().map(|s| s.real() && super::bake_fresh::gpu_written(s.resource)).collect();
            let n = BAKES.fetch_add(1, Relaxed) + 1;
            let label = Label::Bake {
                n,
                pass: pass_n,
                frame: crate::frame::current(),
                presented: crate::queue::presented(),
                shader: shader.clone(),
                waited: pin,
            };
            if window {
                // (Its slots were looked at already: as seen above.)
                let by_slot: HashMap<u32, Seen> = slots.iter().map(|s| s.0).zip(seen.iter().copied()).collect();
                let look = |fresh: &[(u32, u64)]| -> Vec<(u32, Seen)> {
                    fresh.iter().filter_map(|s| Some((s.0, *by_slot.get(&s.0)?))).collect()
                };
                into_window(bake, &shader, &slots, look, &mut entries);
            }
            entries.push(Entry { label, slots, seen, uploads, gpu });
        } else if window {
            let look = |fresh: &[(u32, u64)]| -> Vec<(u32, Seen)> { fresh.iter().map(|s| s.0).zip(host.slot_audit(fresh)).collect() };
            into_window(bake, &shader, &slots, look, &mut entries);
        }
        if !entries.is_empty() {
            lock(&PENDING).add(bake_uploads::list_key(list), now, entries);
        }
    }
}

/// A draw in the open window: counted with its pixel shader, and its slots
/// not seen in the window yet looked at with `look` (title slot, as seen)
/// and left for the submission.
fn into_window(
    bake: bool,
    shader: &str,
    slots: &[(u32, u64)],
    look: impl FnOnce(&[(u32, u64)]) -> Vec<(u32, Seen)>,
    entries: &mut Vec<Entry>,
) {
    let fresh: Vec<(u32, u64)> = {
        let mut windows = lock(&WINDOWS);
        let Some(w) = windows.iter_mut().find(|w| w.print_at.is_none()) else {
            return;
        };
        w.draws += 1;
        w.bakes += u64::from(bake);
        slots.iter().copied().filter(|s| !w.slots.contains_key(&s.0)).collect()
    };
    let seen = if fresh.is_empty() { Vec::new() } else { look(&fresh) };
    let mut windows = lock(&WINDOWS);
    let Some(w) = windows.iter_mut().find(|w| w.print_at.is_none()) else {
        return;
    };
    for (index, s) in seen {
        w.slots.entry(index).or_insert((s, None));
    }
    let real = slots.iter().filter(|s| w.slots.get(&s.0).is_some_and(|x| x.0.real())).count() as u64;
    let counts = w.shaders.entry(shader.to_owned()).or_default();
    *counts = (counts.0 + 1, counts.1 + slots.len() as u64, counts.2 + real);
    if !fresh.is_empty() {
        entries.push(Entry { label: Label::Frame(w.frame), slots: fresh, seen: Vec::new(), uploads: Vec::new(), gpu: Vec::new() });
    }
}

/// `VICTORY_BAKE_SYNC=1`: the heap sync now, before the bake draw's texture
/// pass (which then uploads what it made due), and each candidate source
/// slot made as a draw makes it.
fn bake_sync(host: &HostHeap, slots: &[(u32, u64)]) {
    let began = Instant::now();
    crate::descriptor::sync_heaps();
    let mut anew = 0;
    for &(index, handle) in slots {
        let before = host.slot_key(index);
        let _ = host.mirror(index, handle, true);
        anew += u64::from(host.slot_key(index) != before);
    }
    view_fixes::count(N::Syncs, 1);
    view_fixes::count(N::SyncUs, began.elapsed().as_micros() as u64);
    view_fixes::count(N::Made, slots.len() as u64);
    view_fixes::count(N::MadeAnew, anew);
}

/// After the heap sync of a submission and its lists' submission-time steps
/// (`crate::host`, where the host heaps are as `runs` will find them and
/// their staging buffers hold what their copies take): the audits of those
/// lists, looked at again and said; then the lists' uploads let go
/// (`bake_uploads`). Nothing without the audit or the pins.
pub(crate) fn submitted(runs: &[&HostList]) {
    if !bake_uploads::tracking() {
        return;
    }
    let keys: Vec<usize> = runs.iter().map(|l| bake_uploads::list_key(l)).collect();
    if on() {
        look_again(&keys);
    }
    bake_uploads::submitted(&keys);
}

/// What a real source's bytes come to after the submission ([`bytes_now`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Bytes {
    /// Memory now differs from what the texture's last detiling took.
    Differ,
    /// Its staging buffer holds bytes its host copy has not had.
    Lags,
    /// Nothing to compare with (no record, no part B hash).
    Unknown,
    /// Memory now is what the last detiling took.
    Match,
}

impl Bytes {
    const ALL: [Bytes; 4] = [Bytes::Differ, Bytes::Lags, Bytes::Unknown, Bytes::Match];

    fn name(self) -> &'static str {
        match self {
            Bytes::Differ => "differ",
            Bytes::Lags => "lags",
            Bytes::Unknown => "unknown",
            Bytes::Match => "match",
        }
    }
}

/// Title slot `index`'s title texture `resource` (0: none made): its last
/// detiling's hash (the record, else part B's) against memory now, each
/// texture hashed once a submission (`cache`; `hashed`: bytes and time).
/// `in_list`: its upload is in the list looked at, whose copy takes what its
/// staging buffer holds when it runs.
fn bytes_now(
    host: &HostHeap,
    (index, resource, in_list): (u32, usize, bool),
    cache: &mut HashMap<usize, Bytes>,
    hashed: &mut (u64, Duration),
) -> Bytes {
    if !in_list && resource != 0 && crate::texture::staging_newer(resource) == Some(true) {
        return Bytes::Lags;
    }
    if let Some(&b) = cache.get(&resource).filter(|_| resource != 0) {
        return b;
    }
    let (range, hash) = match (resource != 0).then(|| crate::texexact::record(resource)).flatten() {
        Some(rec) => (Some((rec.at, rec.len)), Some(rec.hash)),
        None if crate::texexact::part(crate::texexact::Part::B) => {
            let q = host.queued_upload(index);
            (q.checked, crate::texexact::posted_hash(index).or((q.exact != 0).then_some(q.exact)))
        }
        None => (None, None),
    };
    let b = match (range, hash) {
        (Some((at, len)), Some(hash)) => {
            let began = Instant::now();
            let now = crate::texexact::memory_hash(at, len).0;
            hashed.0 += len;
            hashed.1 += began.elapsed();
            if now == hash { Bytes::Match } else { Bytes::Differ }
        }
        _ => Bytes::Unknown,
    };
    if resource != 0 {
        cache.insert(resource, b);
    }
    b
}

/// The audits of the lists `keys`, looked at again and said.
fn look_again(keys: &[usize]) {
    let taken = {
        let mut pending = lock(&PENDING);
        if pending.is_empty() {
            return;
        }
        pending.take(keys, Instant::now(), STALE)
    };
    let mut cache = HashMap::new();
    for (entry, waited, late) in taken {
        let Some(host) = entry.slots.first().and_then(|&(_, handle)| crate::descriptor::host_heap_at(handle)) else {
            continue;
        };
        let after = host.slot_audit(&entry.slots);
        match &entry.label {
            Label::Bake { n, pass, frame, presented, shader, waited: pinned } => {
                let mut hashed = (0, Duration::ZERO);
                let bytes: Vec<Option<Bytes>> = (0..entry.slots.len())
                    .map(|i| {
                        let (s, a) = (&entry.seen[i], &after[i]);
                        let resource = if a.resource != 0 { a.resource } else { s.resource };
                        let in_list = entry.uploads[i].is_some_and(|u| u.0 == Upload::List);
                        // (A texture the card writes: its bytes are not title memory's.)
                        ((s.real() || a.real()) && !entry.gpu[i])
                            .then(|| bytes_now(host, (entry.slots[i].0, resource, in_list), &mut cache, &mut hashed))
                    })
                    .collect();
                LINES[0].fetch_add(1, Relaxed);
                LINES[1].fetch_add(u64::from(late), Relaxed);
                let (n, pass, frame, presented, pinned) = (*n, *pass, *frame, *presented, *pinned);
                let line = BakeLine { n, pass, frame, presented, shader, pinned, waited, late, hashed };
                bake_line(&line, &entry, &after, &bytes);
            }
            Label::Frame(listed) => {
                let mut windows = lock(&WINDOWS);
                if let Some(w) = windows.iter_mut().find(|w| w.frame == *listed) {
                    for (&(index, _), s) in entry.slots.iter().zip(&after) {
                        if let Some(slot) = w.slots.get_mut(&index) {
                            slot.1.get_or_insert(*s);
                        }
                    }
                }
            }
        }
    }
}

/// The counts of `items` by `name`, in `order`: `ok 10, unmade 2`; `none`
/// for no items.
fn counts_by<T: Ord + Copy>(items: impl Iterator<Item = T>, order: &[T], name: fn(T) -> &'static str) -> String {
    let mut by: BTreeMap<T, u64> = BTreeMap::new();
    for k in items {
        *by.entry(k).or_default() += 1;
    }
    if by.is_empty() {
        return "none".into();
    }
    order.iter().filter_map(|&k| Some(format!("{} {}", name(k), by.get(&k)?))).collect::<Vec<_>>().join(", ")
}

/// The counts by kind, in order: `ok 10, unmade 2`; `none` for no slots.
fn counts(kinds: impl Iterator<Item = Kind>) -> String {
    counts_by(kinds, &Kind::ALL, Kind::name)
}

/// One slot for a line: `S @0x... FORMAT WxH record/after`.
fn slot_text(index: u32, s: &Seen, after: Option<Kind>) -> String {
    let after = after.map_or("not looked at", Kind::name);
    if !s.real() {
        return format!("{index} (no texture) {}/{after}", s.kind.name());
    }
    format!(
        "{index} @{:#x} {} {}x{} {}/{after}",
        s.address,
        crate::texexact::audit::format_name(s.format),
        s.width,
        s.height,
        s.kind.name()
    )
}

/// Up to this many slots on a line.
const LISTED: usize = 32;

/// What a bake draw's line says besides its slots.
struct BakeLine<'a> {
    n: u64,
    pass: u64,
    frame: u64,
    presented: u64,
    shader: &'a str,
    /// `VICTORY_POOL_PIN=1`: the wait for the uploads ran before the look.
    pinned: bool,
    /// From the draw to the look after its submission, and whether that was
    /// late (its list not submitted within [`STALE`]).
    waited: Duration,
    late: bool,
    /// Bytes hashed for the line, and the time.
    hashed: (u64, Duration),
}

/// Whether a real source is faulty for the card: its kind after the
/// submission is not ok, its upload had not landed at the draw, or the
/// bytes differ or lag. Pure, for testing.
fn faulty(after: Kind, upload: Option<Upload>, bytes: Option<Bytes>) -> bool {
    after != Kind::Ok || upload.is_none_or(|u| !u.landed()) || matches!(bytes, Some(Bytes::Differ | Bytes::Lags))
}

/// Of a bake draw's real sources `real` (places), those whose texture the
/// card writes (`gpu`, by place) apart: (title-filled, gpu-written), and how
/// many of the title-filled ones `bad` says are faulty. The gpu-written ones
/// are never faulty: title memory does not have their texels, so neither
/// their upload nor their bytes can be held against them. Pure, for testing.
fn verdict(real: Vec<usize>, gpu: &[bool], bad: impl Fn(usize) -> bool) -> (Vec<usize>, Vec<usize>, usize) {
    let (gpu_written, filled): (Vec<usize>, Vec<usize>) = real.into_iter().partition(|&i| gpu.get(i).copied().unwrap_or(false));
    let faults = filled.iter().filter(|&&i| bad(i)).count();
    (filled, gpu_written, faults)
}

/// The line of a bake draw.
fn bake_line(l: &BakeLine, e: &Entry, after: &[Seen], bytes: &[Option<Bytes>]) {
    let (real, noise) = split_real(&e.seen, after);
    let upload = |i: usize| e.uploads[i].map(|u| u.0);
    let bad = |i: usize| faulty(after[i].kind, upload(i), bytes[i]);
    // (Textures the card writes: apart, out of the verdict.)
    let (real, gpu, faults) = verdict(real, &e.gpu, bad);
    let text_of = |i: usize| {
        let index = e.slots[i].0;
        let mut text = slot_text(index, &e.seen[i], Some(after[i].kind));
        match e.uploads[i] {
            Some((u, last)) => {
                let _ = write!(text, " upload {}", u.name());
                if let Some(f) = last {
                    let _ = write!(text, " (last at frame {f})");
                }
            }
            None => text.push_str(" upload not looked at (no texture at the draw)"),
        }
        text
    };
    // The title-filled ones (faulty first), then the gpu-written ones.
    let mut listed: Vec<((u8, u32), String)> = real
        .iter()
        .map(|&i| {
            let text = format!("{} bytes {}", text_of(i), bytes[i].map_or("unknown", Bytes::name));
            ((u8::from(!bad(i)), e.slots[i].0), text)
        })
        .chain(gpu.iter().map(|&i| ((2, e.slots[i].0), format!("{} gpu-written", text_of(i)))))
        .collect();
    listed.sort_unstable_by_key(|l| l.0);
    let shown: Vec<String> = listed.into_iter().take(LISTED).map(|l| l.1).collect();
    let noise_slots: Vec<String> = noise.iter().take(8).map(|&i| e.slots[i].0.to_string()).collect();
    let gpu_slots: Vec<String> = gpu.iter().take(8).map(|&i| e.slots[i].0.to_string()).collect();
    let pass = if l.pass == 0 {
        "no texture pass of its own (the frame's bake budget spent)".to_owned()
    } else {
        format!("its texture pass is bake draw {} of the texture audit", l.pass)
    };
    let verdict = if real.is_empty() {
        "no real source".to_owned()
    } else if faults == 0 {
        "clean".to_owned()
    } else {
        format!("{faults} of {} real sources faulty", real.len())
    };
    let looked = if l.late {
        " (its list was not submitted within 10 s: looked at then)".to_owned()
    } else {
        format!(" ({:.0} ms after the draw)", l.waited.as_secs_f64() * 1e3)
    };
    tracing::info!(
        "slot audit at bake draw {}: verdict {verdict}; frame {} (presented frame {}), pixel shader {}, {pass}, {} candidate \
         slots: {} real (naming a title texture), {} noise (no texture: {}), {} gpu-written (the card writes them: {}; left \
         out of the counts below and of the verdict); the real ones at record time (after its pass{}): {}; after the \
         submission's heap sync{looked}: {}; their uploads at the draw: {}; their bytes after the submission: {} ({:.1} MB \
         hashed in {:.1} ms); real slots (faulty first, gpu-written last): {}",
        l.n,
        l.frame,
        l.presented,
        l.shader,
        e.slots.len(),
        real.len(),
        noise.len(),
        if noise_slots.is_empty() {
            "none".to_owned()
        } else {
            format!("slots {}{}", noise_slots.join(", "), if noise.len() > 8 { ", ..." } else { "" })
        },
        gpu.len(),
        if gpu_slots.is_empty() {
            "none".to_owned()
        } else {
            format!("slots {}{}", gpu_slots.join(", "), if gpu.len() > 8 { ", ..." } else { "" })
        },
        if l.pinned { " and the wait for its uploads" } else { "" },
        counts(real.iter().map(|&i| e.seen[i].kind)),
        counts(real.iter().map(|&i| after[i].kind)),
        counts_by(real.iter().filter_map(|&i| upload(i)), &Upload::ALL, Upload::name),
        counts_by(real.iter().filter_map(|&i| bytes[i]), &Bytes::ALL, Bytes::name),
        l.hashed.0 as f64 / f64::from(1u32 << 20),
        l.hashed.1.as_secs_f64() * 1e3,
        if shown.is_empty() { "none".into() } else { shown.join(", ") },
    );
}

/// For the `view fixes:` line: the audit's lines so far, and the late ones.
pub(crate) fn clause() -> String {
    if !on() {
        return String::new();
    }
    let [bakes, late, frames] = LINES.each_ref().map(|c| c.load(Relaxed));
    format!(
        "; slot audit: {bakes} bake draw lines, {late} of them late ({:.1} %: their list not submitted within 10 s), {frames} \
         frame lines",
        if bakes == 0 { 0.0 } else { late as f64 * 100.0 / bakes as f64 }
    )
}

/// At the present of presented frame `frame` (`crate::queue`), the draws
/// run on the host so far: windows open, close and say their line. Nothing
/// without frames listed.
pub(crate) fn presented(frame: u64, drawn: u64) {
    if asked().0.is_empty() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let before = LAST.swap(drawn, Relaxed);
    if drawn.saturating_sub(before) >= 500 && WORLD.compare_exchange(u64::MAX, frame, Relaxed, Relaxed).is_ok() {
        tracing::info!(
            frame,
            "slot audit: the world's first frame (500 draws or more) is presented frame {frame} (the listed frames are \
             presented frames, not counted from it)"
        );
    }
    // The frame drawn from now on.
    let next = frame + 1;
    let mut windows = lock(&WINDOWS);
    for w in windows.iter_mut() {
        if w.print_at.is_none() && frame >= w.until {
            w.print_at = Some(frame + 1);
        }
    }
    windows.retain(|w| match w.print_at {
        Some(at) if frame >= at => {
            frame_line(w);
            false
        }
        _ => true,
    });
    if !windows.iter().any(|w| w.print_at.is_none()) {
        let taken = TAKEN.load(Relaxed);
        if let Some((i, &f)) = asked().0.iter().enumerate().find(|&(i, &f)| f <= next && i < 64 && taken & (1 << i) == 0) {
            TAKEN.fetch_or(1 << i, Relaxed);
            windows.push(Window {
                frame: f,
                from: next,
                until: next + window_frames() - 1,
                print_at: None,
                draws: 0,
                bakes: 0,
                shaders: BTreeMap::new(),
                slots: HashMap::new(),
            });
        }
    }
    OPEN.store(windows.iter().any(|w| w.print_at.is_none()), Relaxed);
}

/// The line of a listed frame's window.
fn frame_line(w: &Window) {
    LINES[2].fetch_add(1, Relaxed);
    let frames = w.until - w.from + 1;
    let real: Vec<(u32, &(Seen, Option<Seen>))> =
        w.slots.iter().filter(|(_, (s, a))| s.real() || a.is_some_and(|a| a.real())).map(|(&i, x)| (i, x)).collect();
    let noise = w.slots.len() - real.len();
    let unseen = real.iter().filter(|(_, (_, a))| a.is_none()).count();
    let mut faulty: Vec<(u32, String)> = real
        .iter()
        .filter(|(_, (s, a))| s.kind != Kind::Ok || a.is_some_and(|a| a.kind != Kind::Ok))
        .map(|&(index, (s, a))| (index, slot_text(index, s, a.map(|a| a.kind))))
        .collect();
    faulty.sort_unstable_by_key(|f| f.0);
    let faults = faulty.len();
    let mut shaders = String::new();
    for (hash, (draws, slots, real)) in &w.shaders {
        let _ = write!(shaders, "{}{hash} {draws}/{slots}/{real}", if shaders.is_empty() { "" } else { ", " });
    }
    tracing::info!(
        "slot audit at frame {}: {} draws ({} bake draws) in the window of {frames} presented frames from presented frame {}, \
         {} distinct candidate slots: {} real (naming a title texture), {noise} noise; sampled by index: {:.0} real slots a \
         frame (the draws' candidate words; slots read through tables not counted); the real ones at record time: {}; after \
         the submission's heap sync: {}{}; pixel shaders (draws/candidate slots/real slots): {}; real slots not ok ({faults}, \
         up to {LISTED}): {}",
        w.frame,
        w.draws,
        w.bakes,
        w.from,
        w.slots.len(),
        real.len(),
        real.len() as f64 / frames as f64,
        counts(real.iter().map(|(_, (s, _))| s.kind)),
        counts(real.iter().filter_map(|(_, (_, a))| a.map(|a| a.kind))),
        if unseen > 0 { format!(" ({unseen} not looked at: their lists not submitted yet)") } else { String::new() },
        if shaders.is_empty() { "none".into() } else { shaders },
        if faulty.is_empty() { "none".into() } else { faulty.into_iter().take(LISTED).map(|f| f.1).collect::<Vec<_>>().join(", ") },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The audit of a bake draw is found at the submission of its list,
    /// although the host list moved meanwhile: the key is its command
    /// list's address (here a boxed value's), which a move of the holder
    /// keeps. Keyed by the holder's own address (as before), it never
    /// matched, and every look came 10 s late. Another list's audit waits
    /// for its own submission, or is taken late once stale.
    #[test]
    fn an_audit_is_found_at_its_lists_submission_after_the_list_moved() {
        struct Holder {
            list: Box<u64>,
        }
        let key_of = |h: &Holder| std::ptr::from_ref(&*h.list) as usize;
        let recorded = Holder { list: Box::new(7) };
        let (key, holder_at) = (key_of(&recorded), std::ptr::from_ref(&recorded) as usize);
        let t0 = Instant::now();
        let mut p: Pending<&str> = Pending::default();
        p.add(key, t0, ["bake 1", "bake 2"]);
        p.add(0xdead_0000, t0, ["other list"]);
        // At its submission the holder was moved (as `Detached` takes the host list).
        let moved = [recorded];
        assert_ne!(std::ptr::from_ref(&moved[0]) as usize, holder_at, "the holder's address changed");
        let now = t0 + Duration::from_millis(40);
        let taken = p.take(&[key_of(&moved[0])], now, STALE);
        let got: Vec<(&str, u128, bool)> = taken.iter().map(|t| (t.0, t.1.as_millis(), t.2)).collect();
        assert_eq!(got, [("bake 1", 40, false), ("bake 2", 40, false)]);
        assert!(p.take(&[], t0 + Duration::from_secs(2), STALE).is_empty(), "the other list is not submitted yet");
        let late = p.take(&[], t0 + STALE, STALE);
        assert_eq!(late.iter().map(|t| (t.0, t.2)).collect::<Vec<_>>(), [("other list", true)]);
        assert!(p.is_empty());
    }

    /// A real source is clean for the card only if its kind after the
    /// submission is ok, its upload had landed at the draw, and its bytes do
    /// not differ or lag (unknown bytes do not make it faulty).
    #[test]
    fn a_real_source_is_faulty_unless_ok_landed_and_its_bytes_hold() {
        assert!(!faulty(Kind::Ok, Some(Upload::List), Some(Bytes::Match)));
        assert!(!faulty(Kind::Ok, Some(Upload::Earlier), Some(Bytes::Unknown)));
        assert!(!faulty(Kind::Ok, Some(Upload::Card), None));
        assert!(faulty(Kind::Unmade, Some(Upload::List), Some(Bytes::Match)));
        assert!(faulty(Kind::Ok, Some(Upload::Pending), Some(Bytes::Match)));
        assert!(faulty(Kind::Ok, Some(Upload::Other), Some(Bytes::Match)));
        assert!(faulty(Kind::Ok, None, Some(Bytes::Match)), "no texture at the draw: not looked at");
        assert!(faulty(Kind::Ok, Some(Upload::Earlier), Some(Bytes::Differ)));
        assert!(faulty(Kind::Ok, Some(Upload::Earlier), Some(Bytes::Lags)));
    }

    /// A source whose texture the card writes (a 1280x720 target read as a
    /// source, upload `unseen`, bytes unknown) is apart: not faulty, and not
    /// one of the real sources the verdict counts.
    #[test]
    fn a_gpu_written_source_is_apart_and_never_faulty() {
        let gpu = [false, true, false, false];
        // Place 1 (the target) would be faulty as a title-filled source.
        let bad = |i: usize| matches!(i, 1 | 3);
        let (filled, gpu_written, faults) = verdict(vec![0, 1, 2, 3], &gpu, bad);
        assert_eq!((filled, gpu_written, faults), (vec![0, 2, 3], vec![1], 1));
        let (filled, gpu_written, faults) = verdict(vec![0, 1, 2], &gpu, bad);
        assert_eq!((filled.len(), gpu_written.len(), faults), (2, 1, 0), "clean: the target left out");
        let (filled, _, faults) = verdict(vec![1], &gpu, bad);
        assert!(filled.is_empty() && faults == 0, "no real source");
        assert_eq!(verdict(vec![0, 1], &[], bad).2, 1, "no flags (a frame window's entry): all title-filled");
    }
}
