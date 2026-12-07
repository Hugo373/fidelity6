//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod at_submit;
#[cfg(windows)]
pub(crate) mod beside;
#[cfg(all(windows, any(test, feature = "diagnostics")))]
pub(crate) mod burst;
#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
mod kept;
#[cfg(windows)]
pub(crate) mod left;
#[cfg(windows)]
pub(crate) mod mirror_try;
#[cfg(windows)]
mod slot_map;
// (Our `slot_owners` diagnostics module went with the allocator it instrumented:
// this tree now takes VIcky's `descriptor::host`.)

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
///
/// Read by every lookup and by [`sync_heaps`], written only when a heap is
/// made or dropped. It was a mutex, and [`sync_heaps`] holds it for its
/// whole pass (15 ms a frame on the submitting thread): the profile of run
/// 225 has the title's six recording threads waiting 48.5 ms a frame in
/// [`shader_slot`] for it, each lookup itself a few nanoseconds. Readers no
/// longer wait for each other. Nothing a holder calls takes it again.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// One [`sync_heaps`] at a time, as when the list above was a mutex.
#[cfg(windows)]
static SYNCING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The shader-visible heap holding `handle`, and the descriptor's index.
#[cfg(windows)]
fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let &(_, _, at) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))?;
    // SAFETY: registered heaps are live (removed when dropped).
    let heap = unsafe { &*(at as *const Heap) };
    Some((heap, heap.index(handle)?))
}

/// VIcky (`VICTORY_SLOT_AUDIT`, `crate::draw::slot_audit`): the host heap
/// behind the shader-visible heap holding `handle`, while that heap lives.
#[cfg(windows)]
pub(crate) fn host_heap_at<'a>(handle: u64) -> Option<&'a host::HostHeap> {
    shader_slot(handle)?.0.host()
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. `copied`: the title copied it there
/// ([`copy_simple`]); VIcky's `VICTORY_MIRROR_TRY` may then leave it to the
/// next heap sync ([`mirror_try`], `host::HostHeap::mirror_copy`). Else a
/// view made by a call ([`record`]): with `VICTORY_MIRROR_TRY=2` the same
/// (`host::HostHeap::mirror_created`).
#[cfg(windows)]
fn mirror(handle: u64, copied: bool) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                // (VIcky, stage 4's counter: the title's calls and copies.)
                let _caller = host::made_read::As::enter(host::made_read::Caller::Call);
                // (VIcky, `VICTORY_LOT4_PROBE`: not the sync's slots, P2.)
                crate::lot4::in_call(|| {
                    if copied {
                        host.mirror_copy(index, handle);
                    } else if mirror_try::created() {
                        host.mirror_created(index, handle);
                    } else {
                        host.mirror(index, handle, false);
                    }
                });
            }
        }
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    sync_heaps_told(None);
}

/// Whether [`sync_heaps`] runs at all (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
pub(crate) fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// `VICTORY_TEXTURES_AT_ONCE=1` (ReVIctory `4461933e`): wakes one bounded
/// intra-frame texture upload pass when a `sync_heaps` round mirrors fresh
/// non-table waiting texture slots.
pub(crate) fn textures_at_once() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("VICTORY_TEXTURES_AT_ONCE").is_some_and(|v| v == "1"));
    *ON
}

static FRESH_PASS_DUE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static FRESH_ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn finish_sync_round_textures(wrote: u64, on: bool) -> bool {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed};
    if on && wrote > 0 && !FRESH_PASS_DUE.swap(true, AcqRel) {
        FRESH_ASKED.fetch_add(1, Relaxed);
        return true;
    }
    false
}

pub(crate) fn take_textures_at_once() -> bool {
    FRESH_PASS_DUE.swap(false, std::sync::atomic::Ordering::AcqRel)
}

pub(crate) fn clear_textures_at_once() {
    FRESH_PASS_DUE.store(false, std::sync::atomic::Ordering::Release);
}

/// [`sync_heaps`]. VIcky ([`beside`]): with `asked`, the changed pages of
/// every heap are asked for first, and `asked` is called before the first
/// of them is read: the caller, waiting for that, goes on to its own asking
/// of title memory while the pages are read and mirrored here. Without it
/// each heap is asked for and walked in turn, as before. `asked` is called
/// also when the sync is off.
#[cfg(windows)]
pub(crate) fn sync_heaps_told(asked: Option<&dyn Fn()>) {
    if !sync_on() {
        if let Some(asked) = asked {
            asked();
        }
        return;
    }
    let started = std::time::Instant::now();
    let one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
    // VIcky: the phases of the `alt` switches of the heap sync's slots.
    host::note_kind::tick();
    host::sync_lean::tick();
    host::par_mirror::tick();
    // (VIcky, `VICTORY_TABLE_BOUND=alt`: the phase of the tables' marks; a
    // flip to off is swept in each heap's walk, `walk_heap`.)
    left::tick();
    #[cfg(feature = "diagnostics")]
    host::note_kind::syncing(true);
    sync_held(asked, started);
    #[cfg(feature = "diagnostics")]
    host::note_kind::syncing(false);
    drop(one);
}

/// [`sync_heaps_told`], with [`SYNCING`] held by the caller since
/// `started`.
#[cfg(windows)]
fn sync_held(asked: Option<&dyn Fn()>, started: std::time::Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut counts = [0u64; 3];
    let mut page_bytes: Vec<u8> = Vec::new();
    let fresh_before = host::fresh_texture_writes();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // VIcky (`VICTORY_MIRROR_TRY`): the slots copied while the heap's lock
    // was held, ahead of the walk (with `asked`, once the pages are asked
    // for, below).
    let mut drained = 0;
    if asked.is_none() {
        drained += drain_deferred(&heaps);
    }
    // With `asked`: each heap's changed pages, walked once all are asked for.
    let mut later: Vec<(&host::HostHeap, Vec<(usize, usize)>, (u64, u64), u32)> = Vec::new();
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored. (With
        // a heap map the title slots past the identity window have: pool
        // slots, `host::HostHeap::mirrored`.)
        let mirrored_count = heap.desc.count.min(host.mirrored());
        // (VIcky, `VICTORY_HEAP_SYNC_NEED=check`: the take noted as this
        // sync's, `at_submit::ledger`.)
        let ranges = at_submit::ledger::took(|| written.take(start as usize, end as usize));
        if asked.is_some() {
            later.push((host, ranges, (start, step), mirrored_count));
            continue;
        }
        host.reclaim_proactive();
        let done = walk_heap(host, &ranges, (start, step), mirrored_count, &mut page_bytes);
        for (count, n) in counts.iter_mut().zip(done) {
            *count += n;
        }
    }
    if let Some(asked) = asked {
        asked();
        drained += drain_deferred(&heaps);
    }
    for (host, ranges, at, mirrored_count) in later {
        host.reclaim_proactive();
        let done = walk_heap(host, &ranges, at, mirrored_count, &mut page_bytes);
        for (count, n) in counts.iter_mut().zip(done) {
            *count += n;
        }
    }
    drop(heaps);
    finish_sync_round_textures(
        host::fresh_texture_writes().saturating_sub(fresh_before),
        textures_at_once(),
    );
    let [pages, looked, mirrored] = counts;
    let us = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, us]) {
        count.fetch_add(n, Relaxed);
    }
    host::note_kind::synced(us, mirrored + drained);
    // VIcky (`VICTORY_TABLES_LEFT`): the sync's records and time by phase.
    left::add2_timed(left::K::Syncs, left::K::SyncUs, started.elapsed());
    left::add2(left::K::Mirrored, mirrored + drained);
    host::sync_lean::synced(us, mirrored + drained);
    host::par_mirror::synced(us, mirrored + drained);
    // VIcky (`VICTORY_MADE_PASS_FIRST`): the sync's own time by its phase.
    host::made_first::synced(us);
    // VIcky: for the line by place in the burst.
    #[cfg(feature = "diagnostics")]
    burst::synced(us, mirrored + drained);
    #[cfg(not(feature = "diagnostics"))]
    let _ = drained;
}

/// VIcky (`VICTORY_MIRROR_TRY`, [`mirror_try`]): for every heap, the
/// copied slots its mirror left to the sync, made now
/// (`host::HostHeap::drain_deferred`). Whatever the mode: a heap with
/// nothing left costs a load. Returns how many were made.
#[cfg(windows)]
fn drain_deferred(heaps: &[(u64, u64, usize)]) -> u64 {
    let mut made = 0;
    for &(_, _, at) in heaps {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let Some(Some(host)) = heap.host.get() {
            made += host.drain_deferred(true) as u64;
        }
    }
    made
}

/// [`sync_heaps`]' walk over one heap's changed `ranges` (title slot `i`
/// at `start + i * step`, the first `mirrored_count` slots mirrored): each
/// page read, and the slots whose record changed mirrored. Returns the
/// pages read, the records looked at, and the slots mirrored.
#[cfg(windows)]
fn walk_heap(
    host: &host::HostHeap,
    ranges: &[(usize, usize)],
    (start, step): (u64, u64),
    mirrored_count: u32,
    page_bytes: &mut Vec<u8>,
) -> [u64; 3] {
    // VIcky (`VICTORY_TABLE_BOUND=alt`, [`left`]; nothing otherwise): at a
    // flip of its phase to off, the slots with a live mark of a table,
    // mirrored as this sync would have mirrored them.
    host.table_bound_flip((start, step));
    // VIcky (`VICTORY_TABLES_LEFT`, stage 2, [`left`]; nothing without it):
    // at a flip of `alt` to off, what it left mirrored and its holds let go;
    // else the records whose grace is over, and in ON phases the heal.
    host.tables_left_walk((start, step));
    let threads = sync_threads();
    // VIcky (`VICTORY_PARALLEL_MIRROR`, `host::par_mirror`): the pages read
    // first (here on this thread alone without `VICTORY_HEAP_SYNC_THREADS`),
    // then their slots made together.
    if threads > 0 || host::par_mirror::now() {
        return sync_wide(host, ranges, (start, step), mirrored_count, threads.max(1));
    }
    let (mut pages, mut looked, mut mirrored) = (0u64, 0u64, 0u64);
    for &(range_from, range_end) in ranges {
        let mut page = range_from & !(crate::watch::PAGE - 1);
        while page < range_end {
            let from = page.max(range_from);
            let to = (page + crate::watch::PAGE).min(range_end);
            // The page's records are read through the kernel, into a
            // copy: a page the title unmaps meanwhile fails the read
            // where 2,048 reads in place would fault.
            page_bytes.resize(to - from, 0);
            if crate::host::read_into(from as *const u8, page_bytes) {
                pages += 1;
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                // The page's records in one go, under one lock
                // (`HostHeap::mirror_copied_page`); one by one below
                // with `VICTORY_HEAP_SYNC_PAGE=0`.
                let slots = if page_at_once() {
                    let (seen, made) = host.mirror_copied_page(slots, (start, step), from, page_bytes);
                    looked += seen;
                    mirrored += made;
                    0..0
                } else {
                    slots
                };
                for index in slots {
                    let handle = start + index * step;
                    // A record that straddles the range's ends is left
                    // to the range that holds its first byte.
                    let Some(at) = (handle as usize).checked_sub(from) else {
                        continue;
                    };
                    let Some(record) = page_bytes.get(at..at + step as usize) else {
                        continue;
                    };
                    looked += 1;
                    // Only a record that is not the one last seen there
                    // (`HostHeap::mirror_copied`).
                    if host.mirror_copied(index as u32, handle, record) {
                        mirrored += 1;
                    }
                }
            }
            page += crate::watch::PAGE;
        }
    }
    [pages, looked, mirrored]
}

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen (mirrored), and the microseconds it took.
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// VIcky: `VICTORY_HEAP_SYNC_THREADS=<n>` walks the changed pages of
/// [`sync_heaps`] in two parts ([`sync_wide`]); 0 or unset: as before.
#[cfg(windows)]
fn sync_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_HEAP_SYNC_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
            .min(16)
    })
}

/// Since the last frame line, of [`sync_wide`]: the microseconds of its
/// first part (pages read and their records' prints compared, on `n`
/// threads) and of its second (the slots mirrored), and the threads.
#[cfg(windows)]
static WIDE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`sync_heaps`]' walk over one heap's changed `ranges` with
/// `VICTORY_HEAP_SYNC_THREADS=<threads>`, in two parts:
/// 1. each page read and its records' prints compared with the ones last
///    seen (`HostHeap::copied_due`), the pages shared among `threads`
///    threads (the wide workers of `crate::shadow` and this one);
/// 2. on this thread, page by page and in slot order as before, each slot
///    whose record changed mirrored (`HostHeap::mirror_due`, under one lock
///    for several slots).
///
/// The same slots are mirrored, in the same order, as by the walk page by
/// page: nothing in the second part changes what the first looks at (the
/// prints are this walk's alone; whether a slot was a table's lately is
/// the draws' to change). Only the moments differ: every page is read
/// before the first slot is mirrored, and each slot's record is read
/// again when it is mirrored, as before (VIcky, `VICTORY_HEAP_SYNC_LEAN`,
/// `host::sync_lean`: not; each is made from the record its page's copy
/// held). Returns the pages read, the records looked at, and the slots
/// mirrored.
#[cfg(windows)]
fn sync_wide(
    host: &host::HostHeap,
    ranges: &[(usize, usize)],
    (start, step): (u64, u64),
    mirrored_count: u32,
    threads: usize,
) -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Mutex};
    let mut pages: Vec<(usize, usize)> = Vec::new();
    for &(range_from, range_end) in ranges {
        let mut page = range_from & !(crate::watch::PAGE - 1);
        while page < range_end {
            pages.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end)));
            page += crate::watch::PAGE;
        }
    }
    if pages.is_empty() {
        return [0; 3];
    }
    let started = std::time::Instant::now();
    // VIcky (`VICTORY_HEAP_SYNC_LEAN`, `host::sync_lean`): the slots
    // mirrored in lean chunks, each from its record as the page held it.
    let lean = host::sync_lean::now();
    type Found = Option<(u64, Vec<(u32, u64)>, Vec<[u32; 3]>)>;
    let pages = Arc::new(pages);
    let found: Arc<Vec<Mutex<Found>>> = Arc::new((0..pages.len()).map(|_| Mutex::new(None)).collect());
    // VIcky (`VICTORY_SYNC_FINE`, [`SYNC_FINE`]): with the walk spread,
    // jobs of [`SYNC_PAGES_FINE`] pages each, which the wide threads share,
    // instead of one job per thread.
    let fine = threads > 1 && SYNC_FINE.on();
    let groups = if fine { pages.len().div_ceil(SYNC_PAGES_FINE) } else { threads.clamp(1, pages.len()) };
    let per = pages.len().div_ceil(groups);
    let heap_at = std::ptr::from_ref(host) as usize;
    let jobs: Vec<Box<dyn FnOnce() + Send>> = (0..groups)
        .map(|g| {
            let (pages, found) = (pages.clone(), found.clone());
            Box::new(move || {
                // SAFETY: the heap outlives the walk: `sync_heaps` holds the
                // list of heaps (a heap leaves it before it is dropped)
                // until this returns, which is after every job is done.
                let host = unsafe { &*(heap_at as *const host::HostHeap) };
                let mut bytes: Vec<u8> = Vec::new();
                for i in g * per..((g + 1) * per).min(pages.len()) {
                    let (from, to) = pages[i];
                    // Read through the kernel, as one by one.
                    bytes.resize(to - from, 0);
                    if crate::host::read_into(from as *const u8, &mut bytes) {
                        let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                        let mut records = Vec::new();
                        let (seen, due) =
                            host.copied_due_with(slots, (start, step), from, &bytes, lean.is_some().then_some(&mut records));
                        *found[i].lock().unwrap_or_else(|e| e.into_inner()) = Some((seen, due, records));
                    }
                }
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    if jobs.len() == 1 {
        for job in jobs {
            job();
        }
    } else {
        crate::shadow::wide_run(jobs);
    }
    let read = started.elapsed();
    let (mut pages_read, mut looked, mut mirrored) = (0, 0, 0);
    // VIcky (`VICTORY_PARALLEL_MIRROR`, `host::par_mirror`): every page's
    // slots, in the same order, made together on several threads.
    let wide = host::par_mirror::now();
    // (VIcky, [`left`]'s line: the slots made here are the sync's, counted by
    // rule; `host::par_mirror`'s threads say so themselves.)
    let _making = left::SyncMaking::enter();
    let (mut all_due, mut all_records) = (Vec::new(), Vec::new());
    for page in found.iter() {
        let Some((seen, due, records)) = page.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            continue;
        };
        pages_read += 1;
        looked += seen;
        mirrored += due.len() as u64;
        if wide {
            all_due.extend(due);
            all_records.extend(records);
            continue;
        }
        // (VIcky, `VICTORY_MADE_PIECES`, `host::made_pieces`: with it on,
        // `made` shared and each slot under its piece; else as before.)
        host.mirror_due_sync(&due, &records, lean);
    }
    if wide {
        host.mirror_due_par(&all_due, &all_records, lean);
    }
    WIDE[0].fetch_add(read.as_micros() as u64, Relaxed);
    WIDE[1].fetch_add((started.elapsed() - read).as_micros() as u64, Relaxed);
    WIDE[2].store(groups as u64, Relaxed);
    [pages_read, looked, mirrored]
}

/// VIcky: finer jobs for the heap sync's threads (`VICTORY_SYNC_FINE=1|alt`;
/// off by default). Port of Belobug a284ca74 (there 2 pages and 64 records
/// a job, against 8 and 256): a round for a submission finds a dozen pages
/// or so, and by eight a job that was two jobs on two of six threads while
/// the submission waited for the round (2 to 3.4 ms at a time, run city4).
/// Here, with the walk spread (`VICTORY_HEAP_SYNC_THREADS` of 2 or more),
/// the pages are read in jobs of [`SYNC_PAGES_FINE`] that the wide threads
/// share, not in one job per thread; and with `VICTORY_PARALLEL_MIRROR` a
/// round's slots are made in chunks of [`SYNC_SLOTS_FINE`], not one chunk
/// per thread (`host::par_mirror`). What is read and made is the same;
/// only the cut differs.
#[cfg(windows)]
pub(crate) static SYNC_FINE: crate::alt::Alt =
    crate::alt::Alt::new("VICTORY_SYNC_FINE", "the heap sync's threads take finer jobs (2 pages, 64 slots)");

/// Pages a job of the spread walk with [`SYNC_FINE`].
#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;

/// Slots a chunk of the parallel mirroring with [`SYNC_FINE`].
#[cfg(windows)]
pub(crate) const SYNC_SLOTS_FINE: usize = 64;

/// VIcky: the sync line's part for `VICTORY_SYNC_FINE` and
/// `VICTORY_SPANS_QUICK` (empty while neither is set).
#[cfg(windows)]
fn fine_part(frames: f64) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let [quick, locked] = [0, 1].map(|i| host::SPANS_QUICK_COUNTS[i].swap(0, Relaxed) as f64 / frames);
    let mut out = String::new();
    if SYNC_FINE.set() {
        out += &format!(" (VICTORY_SYNC_FINE {}: jobs of {SYNC_PAGES_FINE} pages, chunks of {SYNC_SLOTS_FINE} slots)", SYNC_FINE.said());
    }
    if host::SPANS_QUICK.set() {
        out += &format!(
            " (VICTORY_SPANS_QUICK {}: per frame {quick:.0} writes of slots left the spans of placed textures alone,              {locked:.0} took their lock)",
            host::SPANS_QUICK.said()
        );
    }
    out
}

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    let [pages, looked, mirrored, micros] = [0, 1, 2, 3].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    fast_line(frames);
    // (Taken with the others, whether the line is said or not. VIcky,
    // `VICTORY_HEAP_SYNC_AT_SUBMIT`: its part after the beside one.)
    let beside = beside::part(frames) + &at_submit::part(frames);
    // (VIcky, `VICTORY_MIRROR_TRY`: said with the switch on even when no
    // heap page changed.)
    let tried = mirror_try::part(frames);
    // (VIcky: the sync's slots by kind, and the switches of its notes.)
    let kinds = host::note_kind::part(frames) + &host::sync_lean::part(frames) + &host::par_mirror::part(frames);
    let tabled_left = host::COPIED_TABLED.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames;
    if pages > 0 || !tried.is_empty() {
        tracing::info!(
            "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
             {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.0} left to the \n         draws that read them through tables (VICTORY_HEAP_SYNC_TABLES=1 mirrors those too), {:.2} ms{}{}{}{}",
            pages as f64 / frames,
            looked as f64 / frames,
            mirrored as f64 / frames,
            tabled_left,
            micros as f64 / 1000.0 / frames,
            wide_part(frames),
            beside,
            tried,
            kinds + &fine_part(frames),
        );
    }
    {
        let asked = FRESH_ASKED.swap(0, std::sync::atomic::Ordering::Relaxed);
        if asked > 0 || textures_at_once() {
            tracing::info!(
                "intra-frame texture pass wakes (VICTORY_TEXTURES_AT_ONCE=1): {:.2}/frame ({asked} since the last line)",
                asked as f64 / frames.max(1.0)
            );
        }
    }
    // (Our R3/R5 engagement lines went with the allocator they measured: this
    // tree now takes VIcky's `descriptor::host`, whose mirror path has neither
    // the deferred wait nor the `made`-lock counters. Re-measure before
    // re-adding either.)
    // VIcky (`VICTORY_TABLE_BOUND`, [`left`]): where the tables made afresh
    // lie, the sync's records by rule, the pass's marked slots (said without
    // the switch too, so that a run without it says where its tables lie).
    left::line(frames, mirrored as f64 / frames, tabled_left);
    // VIcky (stage 4's counter): the heap mirror's calls that only looked.
    host::made_read::line(frames);
    // VIcky (diagnostics): the sync and its join by the submission's place
    // in the burst, next to it.
    #[cfg(feature = "diagnostics")]
    burst::line(frames);
}

/// The sync line's part for `VICTORY_HEAP_SYNC_THREADS` (empty without it).
#[cfg(windows)]
fn wide_part(frames: f64) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    if sync_threads() == 0 {
        return String::new();
    }
    let [read, mirror] = [0, 1].map(|i| WIDE[i].swap(0, Relaxed) as f64 / 1000.0 / frames);
    format!(
        " (VICTORY_HEAP_SYNC_THREADS: {} threads; of it {read:.2} ms reading pages and comparing prints, {mirror:.2} ms mirroring)",
        WIDE[2].load(Relaxed)
    )
}

/// VIcky: per frame over `frames`, what the switches of the passes over the
/// heap's records did (`VICTORY_HEAP_SYNC_CACHE`,
/// `VICTORY_HEAP_BUFFERS_SKIP_SAME`, `VICTORY_HEAP_SYNC_CHECK`): one line,
/// with the sync line, while any is set.
#[cfg(windows)]
fn fast_line(frames: f64) {
    use host::{CHECKS, FAST, Fast};
    use std::sync::atomic::Ordering::Relaxed;
    if host::cache_size() == 0 && !host::skip_same() && !host::sync_check() {
        return;
    }
    let fast = FAST.take();
    let per = |f: Fast| fast[f as usize] as f64 / frames;
    let [hits, misses, stale, unmade, other, skipped] =
        [Fast::Hits, Fast::Misses, Fast::Stale, Fast::Unmade, Fast::NotCacheable, Fast::NotesSkipped].map(per);
    let checks = [host::Check::Cache, host::Check::Lookups, host::Check::Notes]
        .map(|c| [0, 1].map(|i| CHECKS[c as usize][i].swap(0, Relaxed)));
    let pass = crate::draw::HEAP_PASS_FAST.take().map(|c| c as f64 / frames);
    tracing::info!(
        "heap records, fast ways per frame: VICTORY_HEAP_SYNC_CACHE: {hits:.0} buffer views copied from the cache, \
         {misses:.0} made and kept, {stale:.0} kept ones whose copies had changed, {unmade:.0} the slow way made nothing of, \
         {other:.0} views of other kinds made as before; the pass over buffer views {:.0} slots with lookups shared, \
         {:.0} copies looked up there; VICTORY_HEAP_BUFFERS_SKIP_SAME: {skipped:.0} notes of buffer slots skipped; \
         VICTORY_HEAP_SYNC_CHECK (one in {}, since the last line): cache {}/{} differed, lookups {}/{} differed, \
         notes {}/{} differed",
        pass[0],
        pass[1],
        host::CHECK_EVERY,
        checks[0][1],
        checks[0][0],
        checks[1][1],
        checks[1][0],
        checks[2][1],
        checks[2][0],
    );
}

/// Whether [`sync_heaps`] hands a changed page's records to the host heap
/// in one go (`host::HostHeap::mirror_copied_page`). On by default: the
/// same records are mirrored either way. `VICTORY_HEAP_SYNC_PAGE=0`: one
/// by one, as before.
#[cfg(windows)]
fn page_at_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_PAGE").is_none_or(|v| v != "0"))
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists and is the host heap `id` that gave
/// them ([`host::HostHeap::release`]).
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, id: u64, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(id, first, n);
    }
}

/// Batched counterpart of [`release_dynamic`]: acquires `SHADER_HEAPS.read()`
/// once and `HostHeap::next` once per distinct heap.
#[cfg(windows)]
pub(crate) fn release_dynamic_many(entries: &[(usize, u64, u32, u32)]) {
    if entries.is_empty() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let first_heap = entries[0].0;
    if entries.iter().all(|e| e.0 == first_heap) {
        if heaps.iter().any(|&(_, _, h)| h == first_heap)
            // SAFETY: registered heaps are live (removed when dropped).
            && let Some(Some(host)) = unsafe { &*(first_heap as *const Heap) }.host.get()
        {
            host.release_quads(first_heap, entries);
        }
        return;
    }
    let mut seen: [usize; 8] = [0; 8];
    let mut seen_len = 0usize;
    for &(heap, id, first, n) in entries {
        if seen[..seen_len].contains(&heap) {
            continue;
        }
        if seen_len < seen.len() {
            seen[seen_len] = heap;
            seen_len += 1;
            if heaps.iter().any(|&(_, _, h)| h == heap)
                // SAFETY: registered heaps are live (removed when dropped).
                && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
            {
                host.release_quads(heap, entries);
            }
        } else if heaps.iter().any(|&(_, _, h)| h == heap)
            // SAFETY: `SHADER_HEAPS` holds the read lock and `Heap::drop` removes entries under the write lock, so `heap` is live.
            && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
        {
            host.release(id, first, n);
        }
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// An explicitly unbound constant-buffer descriptor.
    NullConstant,
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::NullConstant | View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
});
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    // VIcky (`VICTORY_SHAPE_BLANK=1`, `host::view_fixes`): the filler words 1
    // and 13 of the description blank, as `crate::resource::texture_at`
    // keys it; else as the title left them.
    (
        (unordered, host::view_fixes::shape_resource(resource, host::view_fixes::shape_blank()), rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| views_write().shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    crate::lot4::locks::read(crate::lot4::locks::Lock::Views, &VIEWS)
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    crate::lot4::locks::write(crate::lot4::locks::Lock::ViewsWrite, &VIEWS)
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            let Some((heap, index)) = shader_slot(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle, false);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// VIcky (`VICTORY_PARALLEL_MIRROR`, `host::par_mirror`): [`view_at`] of
/// each of `records` (tag, index, generation; `None` for a tag that is not
/// ours), the table of views read once for all of them: the threads that
/// make a heap sync's slots together took its lock in turn for every slot.
pub(crate) fn views_of(records: &[[u32; 3]]) -> Vec<Option<View>> {
    let mut out = Vec::with_capacity(records.len());
    views_into(records, &mut out);
    out
}

/// Resolves `records` into `out` under at most one shared `VIEWS` lock,
/// reusing `out`'s allocation across per-draw dynamic table builds.
pub(crate) fn views_into(records: &[[u32; 3]], out: &mut Vec<Option<View>>) {
    out.clear();
    out.reserve(records.len());
    let mut views = None;
    out.extend(records.iter().map(|&[tag, i, generation]| {
        if tag != VIEW_TAG {
            return None;
        }
        match generation >> KIND_SHIFT {
            0 => {
                let views = views.get_or_insert_with(views_read);
                let (view, current) = views.list.get(i as usize)?;
                (*current == generation).then(|| view.clone())
            }
            CONSTANT => Some(constant_of(i, generation)),
            PLACED => views.get_or_insert_with(views_read).placed_of(i, generation),
            _ => None,
        }
    }));
}

/// Fast lock-free decode for inline `View::Constant` records (`VIEW_TAG` +
/// `CONSTANT` kind), avoiding `VIEWS` lock acquisition and 128-byte `Option<View>` copies.
#[inline]
pub(crate) fn inline_constant([tag, i, generation]: [u32; 3]) -> Option<(u64, u32)> {
    if tag == VIEW_TAG && (generation >> KIND_SHIFT) == CONSTANT {
        let View::Constant(address, size) = constant_of(i, generation) else {
            unreachable!();
        };
        Some((address, size))
    } else {
        None
    }
}

/// Resolves non-inline-CBV records into `out` under at most one shared `VIEWS`
/// lock (0 locks when a table contains only inline CBVs and null slots).
pub(crate) fn views_into_non_cbv(records: &[[u32; 3]], out: &mut Vec<Option<View>>) {
    out.clear();
    out.reserve(records.len());
    let mut views = None;
    out.extend(records.iter().map(|&[tag, i, generation]| {
        if tag != VIEW_TAG {
            return None;
        }
        match generation >> KIND_SHIFT {
            0 => {
                let views = views.get_or_insert_with(views_read);
                let (view, current) = views.list.get(i as usize)?;
                (*current == generation).then(|| view.clone())
            }
            CONSTANT => None,
            PLACED => views.get_or_insert_with(views_read).placed_of(i, generation),
            _ => None,
        }
    }));
}

/// VIcky (`crate::draw::heap_pass`): the three words of the record at
/// `handle`, read in place, as `host::HostHeap::mirror` reads them.
pub(crate) fn record_words(handle: u64) -> [u32; 3] {
    // SAFETY: the handle is a descriptor slot in title memory, of a heap the
    // caller holds.
    unsafe { (handle as *const [u32; 3]).read_unaligned() }
}

/// VIcky (`crate::draw::heap_pass`): the view the record `words` names, as
/// `host::HostHeap::mirror` finds it: none for a record that is not ours or
/// whose view went with its resource.
pub(crate) fn record_view([tag, i, generation]: [u32; 3]) -> Option<View> {
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// VIcky (`VICTORY_TABLES_LEFT`, [`left`]): whether the record `words` names
/// a buffer or constant view: a constant buffer view, a buffer view of a
/// resource (shader or unordered access), or a view of placed memory that
/// is a buffer. False for textures, samplers and records of no view (or of
/// a view that went). Stage 2 leaves only these to the draws; texture slots
/// keep stage 1's rules.
#[cfg(windows)]
pub(crate) fn record_is_buffer([tag, i, generation]: [u32; 3]) -> bool {
    if tag != VIEW_TAG {
        return false;
    }
    match generation >> KIND_SHIFT {
        CONSTANT => true,
        PLACED => placed_is_buffer(i, generation),
        0 => {
            let views = views_read();
            views.list.get(i as usize).is_some_and(|(view, current)| {
                *current == generation
                    && match view {
                        View::Constant(..) => true,
                        View::Shader(r, _) | View::Unordered(r, _, _) => crate::resource::buffer_bytes(*r as This).is_some(),
                        // (Placed memory above 1 TiB, or `VICTORY_VIEW_INLINE=0`:
                        // an entry of the table.)
                        View::Placed(_, resource, _) => resource[0] == 1,
                        _ => false,
                    }
            })
        }
        _ => false,
    }
}

/// VIcky (`VICTORY_TABLES_LEFT_GRACE=1`, [`left`]): whether the record
/// `words` is one stage 2's grace holds: a constant buffer view or a view of
/// placed memory that is a buffer, named whole in the record.
#[cfg(windows)]
pub(crate) fn record_held_kind([tag, i, generation]: [u32; 3]) -> bool {
    tag == VIEW_TAG
        && match generation >> KIND_SHIFT {
            CONSTANT => true,
            PLACED => placed_is_buffer(i, generation),
            _ => false,
        }
}

/// Whether the placed view record words `i`, `generation` name is of a buffer
/// (its shape's resource description, dimension 1).
#[cfg(windows)]
fn placed_is_buffer(i: u32, generation: u32) -> bool {
    let shape = (payload(i, generation) >> PLACED_ADDRESS_BITS) as usize;
    views_read().shapes.get(shape).is_some_and(|(_, resource, _)| resource[0] == 1)
}

/// Tests: writes the record of `view` (none: zeros) at `handle` as bytes,
/// as a title that copies records into its heap does: nothing is mirrored
/// (the heap sync finds it).
#[cfg(test)]
pub(crate) fn copy_view(handle: u64, view: Option<View>) {
    let words = match view {
        Some(view) => {
            let [i, generation] = words_for(view);
            [VIEW_TAG, i, generation, 0, 0, 0, 0, 0]
        }
        None => [0; 8],
    };
    // SAFETY: a descriptor slot of a title heap, 32 bytes.
    unsafe { (handle as *mut [u32; 8]).write_unaligned(words) };
}

/// Tests: writes the record of `view` at `handle` and mirrors it, as a
/// title's call that makes a view there does.
#[cfg(test)]
pub(crate) fn write_view(handle: u64, view: View) {
    record(handle, view);
}

/// VIcky (`crate::draw::heap_pass`): `f` given the title heap at `at` (its
/// address) if it is still there with its first descriptor at `start`, with
/// the list of heaps held for reading while `f` runs. The title's release
/// of the heap (`Heap`'s `Drop`, which takes the list for writing) waits
/// for it, as for [`sync_heaps`], and nothing `f` may call takes the list
/// again. `None` if the heap went.
#[cfg(windows)]
pub(crate) fn with_heap<R>(at: usize, start: u64, f: impl FnOnce(&Heap) -> R) -> Option<R> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if !heaps.iter().any(|&(first, _, h)| h == at && first == start) {
        return None;
    }
    // SAFETY: registered heaps are live (removed when dropped), and this
    // one stays registered while the list is held.
    let heap = unsafe { &*(at as *const Heap) };
    let out = f(heap);
    drop(heaps);
    Some(out)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    } else {
        record(handle, View::NullConstant);
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step, true);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    /// A table made afresh for a draw holds the descriptors its shader
    /// moves halves through (`HostShader::half_views`), also past the range
    /// starts its used-resource entries give: with one entry for a range
    /// from dword 0 and a 16-bit float buffer view at dword 8, the table
    /// takes two dynamic slots, so the next allocation does not land on the
    /// view's. (The case found in review on fork pull request #927.)
    #[cfg(windows)]
    #[test]
    fn a_fresh_table_holds_the_half_views_past_its_range_starts() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let list = device.new_list().expect("a host list");
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 2,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let title = heap(h);
        let host_heap = title.host().expect("a host view heap");
        let (first, second) = (title.handle(0).unwrap(), title.handle(1).unwrap());
        // An R16G16B16A16_FLOAT buffer view of memory in the second slot.
        let memory = [0u64; 64];
        let address = memory.as_ptr() as u64;
        let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut words = [0u32; 16];
        words[..10].copy_from_slice(&[10, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
        words[10] = address as u32;
        words[11] = (address >> 32) as u32;
        create_placed_srv(std::ptr::null(), &resource, &words, second);
        assert!(view(second).as_ref().and_then(host::half_view).is_some());
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        state.set_table(true, 1, first);
        let range = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 8,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let made = state.tables(&list, &[range], &[], &[(1, 8)], true);
        let [(1, offset)] = made[..] else {
            panic!("one fresh table for root parameter 1, not {made:?}");
        };
        assert_ne!(offset, u32::MAX, "the table found no dynamic slots");
        let next = state
            .alloc_dynamic(h as usize, host_heap, 1)
            .expect("a dynamic slot");
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        assert_eq!(
            next,
            offset / 32 + 2,
            "the next allocation took the table's second slot"
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: allocates a fresh write-watched page in the process address space, freed via `VirtualFree` at the end of the test.
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// A placed, write-watched sampler heap of 64 slots with a sampler
    /// record copied into slot 5 as bytes (no descriptor method saw it):
    /// `f` is given its host heap, if the host makes one, with [`SYNCING`]
    /// held from before the heap was made. Every sync walks every heap,
    /// and other tests' submissions sync too: while it is held, none but
    /// the caller's looks at this one.
    #[cfg(windows)]
    fn with_a_record_copied_as_bytes(f: impl FnOnce(&host::HostHeap, std::sync::MutexGuard<'static, ()>)) {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a fresh allocation of the test's own.
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe { std::ptr::copy_nonoverlapping(source as *const u8, memory.cast::<u8>().add(5 * 16), 16) };
            assert!(!host.made(5));
            f(host, one);
        } else {
            drop(one);
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// VIcky (`beside`): told, the sync asks for every heap's pages before
    /// it reads the first one (nothing is mirrored yet when it says so),
    /// and mirrors after.
    #[cfg(windows)]
    #[test]
    fn a_sync_told_asks_for_every_heap_before_it_reads_one() {
        with_a_record_copied_as_bytes(|host, _one| {
            let at_the_asking = std::cell::Cell::new(None);
            sync_held(Some(&|| at_the_asking.set(Some(host.made(5)))), std::time::Instant::now());
            assert_eq!(at_the_asking.get(), Some(false));
            assert!(host.made(5));
        });
    }

    /// VIcky (`beside`): a record copied as bytes is made by the sync on
    /// a thread of its own once it is joined.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_by_a_sync_beside() {
        with_a_record_copied_as_bytes(|host, one| {
            drop(one);
            let lane = beside::Lane::new("victory-heap-sync-test").expect("a thread");
            let started = beside::begin(&lane, |asked| sync_heaps_told(Some(asked)));
            let _ = started.join();
            assert!(host.made(5));
        });
    }

    /// VIcky (`VICTORY_MIRROR_TRY=1`): a descriptor copied while the host
    /// heap's lock is held is left to the next sync, which makes it ahead
    /// of its walk (in a heap that is not placed, which it does not walk);
    /// one copied with the lock free is made at the call. A pass's drain
    /// makes what was left since.
    #[cfg(windows)]
    #[test]
    fn a_copy_that_finds_the_lock_held_is_made_by_the_next_drain() {
        let one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let none = Placement { address: 0, size: 0 };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            mirror_try::TEST_MODE.set(Some(mirror_try::Mode::Try));
            // Two samplers' records, side by side.
            let mut elsewhere = [0u64; 4];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            create_sampler(std::ptr::null(), &sampler, source + 16);
            let at = |i: u64| heap(h).start + i * 16;
            host.with_made_held(|| copy_simple(std::ptr::null(), 2, at(5), source, SAMPLERS));
            assert!(!host.made(5) && !host.made(6), "made while the lock was held");
            copy_simple(std::ptr::null(), 1, at(9), source, SAMPLERS);
            assert!(host.made(9), "the lock free: made at the call");
            sync_held(None, std::time::Instant::now());
            assert!(host.made(5) && host.made(6), "not made by the sync");
            host.with_made_held(|| copy_simple(std::ptr::null(), 1, at(7), source, SAMPLERS));
            assert!(!host.made(7));
            host.drain_deferred(false);
            assert!(host.made(7), "not made by a pass's drain");
            mirror_try::TEST_MODE.set(None);
        }
        drop(one);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
    }

    /// VIcky (`VICTORY_MIRROR_TRY=2`): a view made by a call while the host
    /// heap's lock is held is left to the next drain, as a copy is; one
    /// made with the lock free is made at the call.
    #[cfg(windows)]
    #[test]
    fn with_2_a_view_made_while_the_lock_is_held_is_made_by_the_next_drain() {
        let one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let none = Placement { address: 0, size: 0 };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            mirror_try::TEST_MODE.set(Some(mirror_try::Mode::Try));
            mirror_try::TEST_CREATED.set(Some(true));
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            let at = |i: u64| heap(h).start + i * 16;
            host.with_made_held(|| create_sampler(std::ptr::null(), &sampler, at(3)));
            assert!(!host.made(3), "made while the lock was held");
            create_sampler(std::ptr::null(), &sampler, at(4));
            assert!(host.made(4), "the lock free: made at the call");
            sync_held(None, std::time::Instant::now());
            assert!(host.made(3), "not made by the sync");
            host.with_made_held(|| create_sampler(std::ptr::null(), &sampler, at(8)));
            assert!(!host.made(8));
            host.drain_deferred(false);
            assert!(host.made(8), "not made by a pass's drain");
            mirror_try::TEST_CREATED.set(None);
            mirror_try::TEST_MODE.set(None);
        }
        drop(one);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
    }

    #[test]
    fn a_null_cbv_replaces_a_live_descriptor_and_survives_a_copy() {
        let mut slots = [0u64; 8];
        let first = slots.as_mut_ptr() as u64;
        let second = first + 32;
        let device = std::ptr::null();
        create_cbv(device, &[0x1000, 1, 256, 0], first);
        copy_simple(device, 1, second, first, VIEWS_KIND);
        let live = view(second).expect("copied constant buffer");
        assert_eq!(live, View::Constant(0x1_0000_1000, 256));

        create_cbv(device, std::ptr::null(), first);
        let cleared = view(first).expect("an explicit null descriptor can be copied");
        assert_eq!(cleared, View::NullConstant);
        assert_eq!(view(second), Some(live));
        copy_simple(device, 1, second, first, VIEWS_KIND);
        assert_eq!(view(second), Some(cleared));
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: `s1` points to slot 1 inside `heap` (32 bytes, 8-byte aligned).
        let w1 = unsafe { *(s1 as *const [u32; 3]) };
        // SAFETY: `s2` points to slot 2 inside `heap` (32 bytes, 8-byte aligned).
        let w2 = unsafe { *(s2 as *const [u32; 3]) };
        assert_eq!(w1, w2);
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    #[test]
    fn a_round_that_wrote_textures_asks_for_one_pass() {
        use std::sync::atomic::Ordering::Relaxed;
        clear_textures_at_once();
        let before = FRESH_ASKED.load(Relaxed);
        assert!(!finish_sync_round_textures(0, true), "empty round asks nothing");
        assert!(!take_textures_at_once());
        assert!(finish_sync_round_textures(3, true), "first writing round asks once");
        assert_eq!(FRESH_ASKED.load(Relaxed), before + 1);
        assert!(!finish_sync_round_textures(5, true), "pending pass coalesces second round");
        assert_eq!(FRESH_ASKED.load(Relaxed), before + 1);
        assert!(take_textures_at_once());
        assert!(!take_textures_at_once());
        assert!(finish_sync_round_textures(1, true), "after pass runs, next writing round asks again");
        assert_eq!(FRESH_ASKED.load(Relaxed), before + 2);
        clear_textures_at_once();
    }
}
