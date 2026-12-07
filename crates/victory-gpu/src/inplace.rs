//! Title memory as the card's own memory: a host heap opened on memory
//! the title already has, and a buffer placed in it, so that shaders read
//! and write the title's bytes themselves and no host copy stands between
//! (the console's one memory). This file holds the two openings Direct3D
//! has, a probe that says what this PC's driver makes of them
//! (`VICTORY_INPLACE_PROBE`), and a census of which title memory could be
//! opened.
//!
//! What the Direct3D runtime and the kernel answer, measured on this PC
//! with the software adapter (the rules are theirs, not the adapter's;
//! what the card's driver adds is what the probe is for):
//!
//! - `OpenExistingHeapFromAddress` takes the base address of a whole
//!   `VirtualAlloc` allocation and nothing inside it; every page must be
//!   committed and have one protection. Opening locks every page into the
//!   PC's memory at once (256 MiB never touched: 70 ms and 256 MB of
//!   working set).
//! - `OpenExistingHeapFromAddress1` (`ID3D12Device13`) takes any committed
//!   part of an allocation, with the same rule for its pages; parts may
//!   overlap, and the whole may be opened beside them. It also takes a
//!   committed view of a section.
//! - `OpenExistingHeapFromFileMapping` takes a section made with
//!   `SEC_COMMIT` and refuses one made with `SEC_RESERVE` (how `xmem`
//!   makes the title's page pool today). The heap is the section, not a
//!   view of it: views may be unmapped, mapped elsewhere or made
//!   read-only, and the section's handle closed, with the heap alive.
//!   Opening it locks nothing (256 MiB: 0.2 ms, no working set).
//! - The heap is a custom heap in the PC's memory (write-back pages, pool
//!   L0), shared and cross-adapter shared, 64 KiB aligned. A buffer in it
//!   must have `ALLOW_CROSS_ADAPTER`; unordered access beside it is taken.
//!   A texture must be row-major with one level. Tile mappings into such
//!   a heap are refused and REMOVE THE DEVICE: never call them.
//! - While a heap opened from an address stands, the title cannot
//!   decommit, release or protect the pages in it (`VirtualFree` and
//!   `VirtualProtect` fail with error 87), nor unmap a view in it. Pages
//!   outside the opened part are free to change.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};
use windows_sys::Win32::System::Memory as mem;

/// VIcky: lot 4's probes P4 and P5 (`crate::lot4`).
pub(crate) mod lot4;
/// VIcky: the other addresses showing a range's pages (`crate::texalias`).
pub(crate) mod aliases;

/// The unit heaps and placed buffers are cut on, and the console's page.
const K64: usize = 64 << 10;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// `VICTORY_INPLACE_PROBE`: 0 (unset) nothing; 1 the probe on memory of
/// its own at the first sweep, and the census 30 and 150 seconds later;
/// 2 also opens one part of the title's own memory for a moment at the
/// first census.
pub(crate) fn probe_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_INPLACE_PROBE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `VICTORY_INPLACE`: 0 (unset) off. 1: a window of title memory outside
/// buffers that lies in private memory committed whole is not copied: a
/// part of the title's allocation is opened as a host heap and the window
/// is a buffer placed over it ([`place_for`]). 2: title buffers too,
/// except the big ones in the card's memory.
///
/// What stage 1 covers is private memory (`XMemVirtualAlloc`'s). View
/// memory (the page pool) is turned down here: its section is made
/// reserved, which the host refuses, and what a view shows changes when
/// the title maps pages.
///
/// What it assumes, for 2: nothing reads title memory that a submission
/// not yet run writes through such a buffer. With every submission waited
/// for (the default) that holds; with `VICTORY_LATE_WAIT` it does not,
/// since the flights' rules know shader writes only by the ranges copies
/// declare. Do not combine 2 with late wait.
///
/// shortcut: while a window is in place the title cannot decommit, free
/// or protect its pages (the call fails with error 87; the probe shows
/// it). The title's heaps are allocated once and kept, and nothing of the
/// kind was seen; [`title_memory_freeing`] is there for the runtime to
/// call before such a call once it takes them over.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_INPLACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// The most title memory in place at once, in bytes
/// (`VICTORY_INPLACE_MB`, 4096): opening locks the pages into the PC's
/// memory, also those the title never touched.
fn most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_INPLACE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4096) << 20)
}

/// In place now: windows and their bytes, title buffers and their bytes;
/// then, since the start: asks turned down because the memory is a view
/// or not private memory committed whole, because the host refused,
/// because of [`most`]; and what was let go because its memory changed.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// A buffer placed over title memory, and its heap.
pub(crate) struct Placed {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
    /// The host GPU address of the title memory's first byte.
    pub(crate) gpu: u64,
    /// Bytes from the buffer's first byte to the title memory's first.
    pub(crate) bias: u64,
}

/// Opens the 64 KiB pages that hold title memory `[start, start + len)`
/// as a heap of their own and places one buffer over all of them. `Err`
/// with nothing if the memory is not private memory committed whole
/// (nothing was asked of the host), with the host's error if it refused.
pub(crate) fn place_part(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, Option<windows::core::Error>> {
    let at = start & !(K64 as u64 - 1);
    let bytes = (start + len.max(1)).next_multiple_of(K64 as u64) - at;
    if !private_whole(at as usize, bytes as usize) {
        return Err(None);
    }
    let heap = open(device, From::Part(at as usize, bytes as usize)).map_err(Some)?;
    let buffer = place(device, &heap, 0, bytes).map_err(Some)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap, gpu, bias: start - at })
}

/// Title memory `[start, start + len)` in place, for a window outside
/// buffers or a title buffer, if [`level`] asks for it and the memory can
/// be opened; `None` leaves the caller to make a copy, as before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    if level() < if window { 1 } else { 2 } {
        return None;
    }
    // View memory: known from the runtime without asking Windows.
    if cover(start as usize, len as usize) != Cover::None {
        STATS[4].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + len > most() {
        STATS[6].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    match place_part(&host.device, start, len) {
        Ok(placed) => {
            let at = if window { 0 } else { 2 };
            STATS[at].fetch_add(1, Ordering::Relaxed);
            STATS[at + 1].fetch_add(len, Ordering::Relaxed);
            Some(placed)
        }
        Err(None) => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            None
        }
        Err(Some(e)) => {
            if STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "title memory not opened in place: a copy instead");
            }
            None
        }
    }
}

/// What [`place_for`] gave is gone.
pub(crate) fn gone(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_sub(1, Ordering::Relaxed);
    STATS[at + 1].fetch_sub(bytes, Ordering::Relaxed);
}

/// Title memory `[at, at + len)` is about to show something else, or the
/// title is about to decommit, free or protect it: what is in place there
/// is let go (the tables forget it; its heap goes when the last list and
/// slot that hold it do). Called for memory the runtime maps anew; for
/// the runtime to call before the title's own `VirtualFree` once it takes
/// that call over.
pub fn title_memory_freeing(at: usize, len: usize) {
    crate::shadow::gpu_readonly_freed(at, len);
    // A region of the constants heap over it shows the pages the title had
    // there, not those it maps now: the next ask opens the memory anew.
    constants_forget(at as u64, len as u64);
    if STATS[0].load(Ordering::Relaxed) + STATS[2].load(Ordering::Relaxed) == 0 {
        return;
    }
    let gone = crate::shadow::in_place_let_go(at as u64, len as u64);
    STATS[7].fetch_add(gone, Ordering::Relaxed);
}

/// The line of what is in place, every ten seconds while [`level`] is on.
fn say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    tracing::info!(
        "title memory in place: {} windows {} MB, {} title buffers {} MB (no copy, no refresh, no copy-back); turned down: {} view memory or not private memory committed whole, \
         {} refused by the host, {} over VICTORY_INPLACE_MB; {} let go because their memory changed",
        s[0],
        s[1] >> 20,
        s[2],
        s[3] >> 20,
        s[4],
        s[5],
        s[6],
        s[7]
    );
}

// The title's constants heap in place (`VICTORY_INPLACE_CONSTANTS`).

/// `VICTORY_INPLACE_CONSTANTS`: 0 (unset) off; 1 on. (`alt` is turned
/// down and runs as off, said in the log: see below.)
///
/// With it a title buffer below 4 GiB (the title's graphics memory for
/// 32-bit addresses) that is view memory, one run of a section, and
/// `VICTORY_INPLACE_CONSTANTS_MIN_MB` (64) or more, and every title buffer
/// that lies inside such a one, are buffers placed in a host heap opened
/// on the title's own pages: the card reads and writes the bytes where the
/// title writes them (for example, a 174 MB heap in the 185 MB section of
/// 32-bit graphics memory, which holds per-draw constants that the skinning
/// passes write through one unordered view of all of it. Nothing is
/// refreshed, asked of the write watch, sent up, hashed, compared,
/// fetched, merged under flights or patched for it, and no copy of it
/// takes the card's memory (by default it is a copy in the card's memory,
/// `crate::shadow::cards`).
///
/// Why [`place_for`] does not take it: view memory is turned down there,
/// because the page pool's section is made reserved (`SEC_RESERVE`), which
/// `OpenExistingHeapFromFileMapping` refuses, and a heap opened on the
/// title's own view would pin its pages there. Here the heap is opened
/// with `OpenExistingHeapFromAddress1` on a view of OUR own of the same
/// section pages ([`constants_open`]): the title's views stay free to be
/// unmapped, remapped or guarded.
///
/// The order of things is the console's: the card reads the constants
/// when it runs a list, not when the list is submitted; the title writes
/// its ring again only after its fence says the card is done, and its
/// fences are told only when the card has really run the work (`host.rs`,
/// `late`). What the flights' shaders may write in it still goes into the
/// flights' account of title memory (`Shadow::gpu_writes`), so whatever
/// reads or writes it on the CPU at a later submission (a title copy into
/// it, a texture's memory, a step of ours) waits for them as before.
/// Indirect executions whose arguments or count lie in it are clamped
/// alone, right before they run, never ahead in a window or a list's
/// prelude (`crate::draw`'s `in_place_order`,
/// `VICTORY_INPLACE_CONSTANTS_ORDER`).
///
/// Not with `VICTORY_FENCE_SENT=1` while submissions are sent ahead
/// (`crate::host::late`): the frame-begin value is then told to the title
/// before the frame before's lists have run (`crate::fence::sent`, point
/// 3 of what the title may do early), and the title may rewrite constants
/// those lists still read in place; a copy in the card's memory is
/// refreshed behind them on the queue. The switch is turned down then,
/// said in the log.
///
/// One memory, one form: a region is opened only while no title buffer in
/// it has a copy yet (the caller says so: `fresh`), and nothing ever
/// changes form while the title runs. A descriptor slot keeps the copy it
/// was made with (a static slot of the title's heap, such as its view of
/// the whole 174 MB, is never made again), and a copy is not told what the
/// card writes in place (write watching and the guards see only the CPU):
/// a buffer let go for the other form would leave such slots reading
/// stale bytes. That is why `alt` (twenty seconds each way) is turned
/// down: compare a launch with 1 against one without, at equal draws.
///
/// What it costs the card: its reads of the heap cross the bus (e.g. a
/// skinning list taking 4.5 ms in card memory vs. 50.5 ms over the
/// bus); what it saves: our refreshes, sends, hash and compare passes and
/// fetches for it (in diagnostics builds the big title buffers' line,
/// `ground_line`, says how much they are, with the switch or without).
///
/// shortcut: another host copy of bytes in the heap that is not a title
/// buffer (a window, a texture placed in it) is not told what the card
/// wrote there (as for every copy in place, `Shadow::gpu_writes`).
pub(crate) fn constants_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match mode_of(std::env::var("VICTORY_INPLACE_CONSTANTS").ok().as_deref()) {
        1 if crate::host::late() && crate::fence::sent::on() => {
            tracing::warn!(
                "VICTORY_INPLACE_CONSTANTS=1 turned down: with VICTORY_FENCE_SENT=1 the title is told a frame begins before the frame \
                 before's lists have run, and may rewrite constants they still read in place; the constants heap stays a copy. Measure it \
                 without VICTORY_FENCE_SENT"
            );
            false
        }
        1 => {
            tracing::info!(
                "the constants heap is read and written by the card in place (VICTORY_INPLACE_CONSTANTS=1): a title buffer of {} MB or more \
                 below 4 GiB that is view memory, one run of a section, and the title buffers inside it",
                constants_min() >> 20
            );
            true
        }
        2 => {
            tracing::warn!(
                "VICTORY_INPLACE_CONSTANTS=alt turned down: a title buffer cannot change form while the title runs (descriptor slots keep the copy \
                 they were made with); the constants heap stays a copy. Compare a launch with =1 against one without, at equal draws"
            );
            false
        }
        _ => false,
    })
}

/// The switch's value: 0 off, 1 on, 2 `alt`.
fn mode_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("alt") => 2,
        _ => 0,
    }
}

/// The least size of a title buffer that opens a region
/// (`VICTORY_INPLACE_CONSTANTS_MIN_MB`, 64), in bytes.
fn constants_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| std::env::var("VICTORY_INPLACE_CONSTANTS_MIN_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64) << 20)
}

/// The title's graphics memory for 32-bit addresses lies below this.
const LOW: u64 = 1 << 32;

/// A region: the 64 KiB pages of a title buffer, opened as a heap through
/// a view of ours of the same section pages.
struct Region {
    start: u64,
    end: u64,
    heap: ID3D12Heap,
}

static REGIONS: Mutex<Vec<Region>> = Mutex::new(Vec::new());

/// How many regions there are, for a look without the lock (every mapping
/// the runtime changes asks [`constants_forget`]).
static ALIVE: AtomicU64 = AtomicU64::new(0);

/// Since the start: regions opened, their bytes; title buffers placed in
/// them; asks turned down because the memory is not view memory below
/// 4 GiB that is one run of a section, because no view of ours could be
/// made or committed, because the host refused, because a title buffer in
/// it had a copy already; regions forgotten because the title mapped
/// other pages there.
static CSTATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The last big title buffer turned down, and why (the placement's line,
/// [`title_memory_placement`]).
static LAST_WHY: Mutex<String> = Mutex::new(String::new());

/// Whether the 64 KiB pages `[at, at + bytes)` can open a region: below
/// 4 GiB and view memory that is one run of a section; else why not.
fn constants_wanted(at: u64, bytes: u64) -> Result<(), String> {
    if at.checked_add(bytes).is_none_or(|end| end > LOW) {
        return Err("above 4 GiB, not the title's graphics memory for 32-bit addresses".to_owned());
    }
    match cover(at as usize, bytes as usize) {
        Cover::Run(..) => Ok(()),
        Cover::None => Err("not view memory (private memory: VICTORY_INPLACE=2 is for that)".to_owned()),
        Cover::Holes => Err("view memory with holes".to_owned()),
        Cover::Scattered => Err(
            "view memory from several places or sections, not one run of a section (VICTORY_SECTION_MB cuts the title's allocations into \
             sections of that many MiB; VICTORY_PAGE_PLACE=1 places each page at its address when first mapped)"
                .to_owned(),
        ),
    }
}

/// The 64 KiB pages `[at, end)` that hold `[start, start + len)`.
pub(crate) fn pages_of_range(start: u64, len: u64) -> (u64, u64) {
    (start & !(K64 as u64 - 1), (start + len.max(1)).next_multiple_of(K64 as u64))
}

/// A title buffer `[start, start + len)` that has no copy yet, in place in
/// a region: one that holds it, or one it opens if it is wanted and
/// `fresh` (no title buffer in its pages has a copy). `None` leaves the
/// caller to make a copy, as before. Counted with [`place_for`]'s title
/// buffers ([`gone`] takes them off).
pub(crate) fn place_constants(start: u64, len: u64, fresh: bool) -> Option<Placed> {
    if !constants_on() {
        return None;
    }
    let host = crate::host::host()?;
    match constants_place(&host.device, start, len, constants_min(), fresh) {
        Ok(Some(placed)) => {
            STATS[2].fetch_add(1, Ordering::Relaxed);
            STATS[3].fetch_add(len, Ordering::Relaxed);
            CSTATS[2].fetch_add(1, Ordering::Relaxed);
            Some(placed)
        }
        Ok(None) => None,
        Err((stat, why)) => {
            if let Ok(mut last) = LAST_WHY.lock() {
                *last = format!("{start:#x}+{} MB: {why}", len >> 20);
            }
            if CSTATS[stat].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    start = format_args!("{start:#x}"),
                    mb = len >> 20,
                    why,
                    "a big title buffer not in place: a copy as before (VICTORY_INPLACE_CONSTANTS)"
                );
            }
            None
        }
    }
}

/// [`place_constants`]' work on `device`: `Ok(None)` if no region holds the
/// buffer and it is under `min` bytes (nothing asked of the host), `Err`
/// with the statistic to count and why.
fn constants_place(device: &ID3D12Device, start: u64, len: u64, min: u64, fresh: bool) -> Result<Option<Placed>, (usize, String)> {
    let (at, end) = pages_of_range(start, len);
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let i = match regions.iter().position(|r| r.start <= at && end <= r.end) {
        Some(i) => i,
        None => {
            if end - at < min.max(1) {
                return Ok(None);
            }
            constants_wanted(at, end - at).map_err(|why| (3, why))?;
            if !fresh {
                return Err((6, "a title buffer in its pages has a copy already".to_owned()));
            }
            let region = constants_open(device, at, end)?;
            CSTATS[0].fetch_add(1, Ordering::Relaxed);
            CSTATS[1].fetch_add(end - at, Ordering::Relaxed);
            tracing::info!(
                start = format_args!("{at:#x}"),
                bytes = end - at,
                mb = (end - at) >> 20,
                "a title buffer of the constants heap in place: the card reads and writes the title's pages through a view of ours \
                 (VICTORY_INPLACE_CONSTANTS)"
            );
            regions.push(region);
            ALIVE.store(regions.len() as u64, Ordering::Relaxed);
            regions.len() - 1
        }
    };
    let region = &regions[i];
    let buffer = place(device, &region.heap, at - region.start, end - at).map_err(|e| (5, format!("no buffer placed in the region: {e}")))?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Some(Placed { buffer, heap: region.heap.clone(), gpu, bias: start - at }))
}

/// Opens `[at, end)` (64 KiB aligned title view memory, one run of a
/// section) as a heap through a view of ours of the same section pages.
/// Opening locks the pages into the PC's memory (the title's views have
/// committed them all already): some tens of ms for the 174 MB, once.
///
/// shortcut: the view of ours is never unmapped (a view a heap stands on
/// cannot be, and the heap goes only when the last placed buffer does): a
/// region's bytes of address space each time the title maps other pages
/// over one, which it was not seen to do. While the heap stands its pages
/// stay locked in the PC's memory, and the view keeps the section alive.
fn constants_open(device: &ID3D12Device, at: u64, end: u64) -> Result<Region, (usize, String)> {
    let bytes = (end - at) as usize;
    let Cover::Run(section, offset) = cover(at as usize, bytes) else {
        return Err((3, format!("not one run of a section: {:?}", cover(at as usize, bytes))));
    };
    if !offset.is_multiple_of(K64 as u64) {
        return Err((3, format!("the run starts at {offset:#x} of its section")));
    }
    // SAFETY: the section of a view the title has (the runtime keeps its
    // handle while views of it are mapped; a view keeps the section alive
    // after that); the range lies in the run.
    let view = unsafe { mem::MapViewOfFile(section as *mut c_void, mem::FILE_MAP_WRITE, (offset >> 32) as u32, offset as u32, bytes) }.Value;
    if view.is_null() {
        return Err((4, format!("no view of ours: {}", std::io::Error::last_os_error())));
    }
    let unmap = || {
        // SAFETY: our own view, nothing opened on it.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: view }) };
    };
    // The title's views committed these section pages when they were
    // mapped; asked once more through ours (a reserved section's pages are
    // committed through a view), which changes nothing if they are.
    // SAFETY: inside our own view.
    if unsafe { mem::VirtualAlloc(view, bytes, mem::MEM_COMMIT, mem::PAGE_READWRITE) }.is_null() {
        let error = std::io::Error::last_os_error();
        unmap();
        return Err((4, format!("the view of ours not committed: {error}")));
    }
    match open(device, From::Part(view as usize, bytes)) {
        Ok(heap) => Ok(Region { start: at, end, heap }),
        Err(e) => {
            unmap();
            Err((5, format!("refused by the host: {e}")))
        }
    }
}

/// The title maps other pages at `[at, at + len)`: the regions over it are
/// forgotten (what is placed in them is let go by [`title_memory_freeing`]).
fn constants_forget(at: u64, len: u64) {
    if ALIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let before = regions.len();
    regions.retain(|r| r.end <= at || r.start >= end);
    ALIVE.store(regions.len() as u64, Ordering::Relaxed);
    CSTATS[7].fetch_add((before - regions.len()) as u64, Ordering::Relaxed);
}

/// The line of the constants heap in place, every ten seconds while the
/// switch is on (called by [`tick`]).
fn constants_say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s: Vec<u64> = CSTATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let (alive, bytes) = {
        let regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        (regions.len(), regions.iter().map(|r| r.end - r.start).sum::<u64>())
    };
    tracing::info!(
        "the constants heap in place (VICTORY_INPLACE_CONSTANTS=1): {alive} regions {} MB (opened so far {}, {} MB), {} title buffers placed in them so far \
         (no copy, no refresh, nothing sent up, hashed, compared or fetched for them); turned down: {} not view memory below 4 GiB that is one run of \
         a section, {} no view of ours, {} refused by the host, {} a title buffer in its pages had a copy already; {} regions forgotten because the \
         title mapped other pages there",
        bytes >> 20,
        s[0],
        s[1] >> 20,
        s[2],
        s[3],
        s[4],
        s[5],
        s[6],
        s[7]
    );
}

/// VIcky: the runtime places physical pages at their first mapping
/// (`VICTORY_PAGE_PLACE=1`, `victory_hle`'s `xmem`), and `text` says what
/// is placed (`None` while the page table is busy: asked again at the
/// next tick). From then on [`tick`] says it every ten seconds, on one line
/// with the constants heap's state in place ([`constants_result`]): the
/// placement is there to make that heap one run of a section.
pub fn title_memory_placement(text: fn() -> Option<String>) {
    let _ = PLACEMENT.set(text);
}

static PLACEMENT: std::sync::OnceLock<fn() -> Option<String>> = std::sync::OnceLock::new();

/// The placement's line ([`title_memory_placement`]), every ten seconds.
fn placement_say(text: fn() -> Option<String>) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 {
        return;
    }
    // One lock after the other, never both: the page table's (only if
    // free), then the regions'.
    let Some(placed) = text() else {
        return;
    };
    if LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        tracing::info!("{placed}; the constants heap: {}", constants_result());
    }
}

/// The constants heap's state in place, in words: a copy (the switch off
/// or turned down at start), in place (the regions, the title buffers
/// placed in them), or not yet (the refusals by cause, and the last).
fn constants_result() -> String {
    if !constants_on() {
        return match mode_of(std::env::var("VICTORY_INPLACE_CONSTANTS").ok().as_deref()) {
            0 => "a copy (VICTORY_INPLACE_CONSTANTS off)".to_owned(),
            1 => "a copy (VICTORY_INPLACE_CONSTANTS=1 turned down at start: VICTORY_FENCE_SENT=1 with submissions sent ahead)".to_owned(),
            _ => "a copy (VICTORY_INPLACE_CONSTANTS=alt turned down at start)".to_owned(),
        };
    }
    let s: Vec<u64> = CSTATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let regions: Vec<String> = REGIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|r| format!("{:#x}+{} MB", r.start, (r.end - r.start) >> 20))
        .collect();
    let last = LAST_WHY.lock().map(|w| w.clone()).unwrap_or_default();
    format!(
        "{} (VICTORY_INPLACE_CONSTANTS=1), {} title buffers placed in regions so far; turned down {} ({} not one run of a section below \
         4 GiB, {} no view of ours, {} refused by the host, {} a copy first){}; {} regions forgotten",
        if regions.is_empty() { "NOT in place".to_owned() } else { format!("IN PLACE: {}", regions.join(", ")) },
        s[2],
        s[3] + s[4] + s[5] + s[6],
        s[3],
        s[4],
        s[5],
        s[6],
        if last.is_empty() { String::new() } else { format!(", the last {last}") },
        s[7],
    )
}

// What our copies spend on the big title buffers (diagnostics, always on):
// the ground `VICTORY_INPLACE_CONSTANTS` takes away, and what is left of it
// with the switch on. One line a frame-rate line ([`ground_line`]).

/// Per big title buffer, since the last line: refreshes
/// (`Shadow::update` from the submissions' batch), their microseconds and
/// the bytes they copied in from title memory; bytes sent up to the card
/// side and in how many ranges; 64 KiB pieces of declared shader-write
/// ranges compared on the card (counted per range, as the copies line
/// does); bytes fetched back and merged into title memory; for a copy in
/// the PC's memory, bytes taken into snapshots, compared after a
/// submission and merged into title memory.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum G {
    Updates,
    UpdateUs,
    Copied,
    Sent,
    SentRanges,
    Compared,
    Fetched,
    Merged,
    Snapshot,
    PcCompared,
    PcMerged,
}

#[cfg(feature = "diagnostics")]
const GS: usize = 11;

/// A big title buffer the line follows: start, bytes, its form when last
/// refreshed, and its counts ([`G`]).
#[cfg(feature = "diagnostics")]
struct Ground {
    start: u64,
    len: u64,
    form: &'static str,
    n: [u64; GS],
}

/// The big title buffers seen so far (sixteen at most), by start.
#[cfg(feature = "diagnostics")]
static GROUND: Mutex<Vec<Ground>> = Mutex::new(Vec::new());

/// Whether copy `which` is one of the big title buffers: a title buffer
/// (not a window) of `VICTORY_INPLACE_CONSTANTS_MIN_MB` (64) or more,
/// whether or not the switch is on.
#[cfg(feature = "diagnostics")]
fn ground_of(which: &crate::census::Which) -> bool {
    !which.window && which.len >= constants_min()
}

/// Adds `counts` to big title buffer `which` (and notes its `form`).
#[cfg(feature = "diagnostics")]
fn ground_add(which: &crate::census::Which, form: Option<&'static str>, counts: &[(G, u64)]) {
    if !ground_of(which) {
        return;
    }
    let mut all = GROUND.lock().unwrap_or_else(|e| e.into_inner());
    let i = match all.iter().position(|g| g.start == which.start && g.len == which.len) {
        Some(i) => i,
        None if all.len() < 16 => {
            all.push(Ground { start: which.start, len: which.len, form: "", n: [0; GS] });
            all.len() - 1
        }
        None => return,
    };
    if let Some(form) = form {
        all[i].form = form;
    }
    for &(g, n) in counts {
        all[i].n[g as usize] += n;
    }
}

/// A refresh of `shadow` copied `copied` bytes in `us` (`Batch::update`).
#[cfg(feature = "diagnostics")]
pub(crate) fn ground_update(shadow: &crate::shadow::Shadow, copied: usize, us: u64) {
    let which = shadow.census();
    if !ground_of(&which) {
        return;
    }
    let form = if shadow.in_place() {
        "in place"
    } else if shadow.carded() {
        "a copy in the card's memory"
    } else {
        "a copy in the PC's memory"
    };
    ground_add(&which, Some(form), &[(G::Updates, 1), (G::UpdateUs, us), (G::Copied, copied as u64)]);
}

/// `bytes` of copy `which` were sent up to the card in `ranges` ranges.
#[cfg(feature = "diagnostics")]
pub(crate) fn ground_sent(which: &crate::census::Which, bytes: u64, ranges: u64) {
    ground_add(which, None, &[(G::Sent, bytes), (G::SentRanges, ranges)]);
}

/// `pieces` 64 KiB pieces of copy `which` were compared on the card.
#[cfg(feature = "diagnostics")]
pub(crate) fn ground_compared(which: &crate::census::Which, pieces: u64) {
    ground_add(which, None, &[(G::Compared, pieces)]);
}

/// `fetched` bytes of copy `which` came back from the card and `written`
/// of them went into title memory.
#[cfg(feature = "diagnostics")]
pub(crate) fn ground_merged(which: &crate::census::Which, fetched: u64, written: u64) {
    ground_add(which, None, &[(G::Fetched, fetched), (G::Merged, written)]);
}

/// A copy in the PC's memory: `snapshot` bytes taken before a submission,
/// `compared` bytes compared after one, `written` bytes merged into title
/// memory.
#[cfg(feature = "diagnostics")]
pub(crate) fn ground_pc(which: &crate::census::Which, snapshot: u64, compared: u64, written: u64) {
    ground_add(which, None, &[(G::Snapshot, snapshot), (G::PcCompared, compared), (G::PcMerged, written)]);
}

/// The line of the big title buffers, per frame over `frames` frames
/// (`crate::copystat::log`, with the frame-rate line); the counts start
/// again.
#[cfg(feature = "diagnostics")]
pub(crate) fn ground_line(frames: f64) {
    let frames = frames.max(1.0);
    let mut all = GROUND.lock().unwrap_or_else(|e| e.into_inner());
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let text: Vec<String> = all
        .iter_mut()
        .map(|g| {
            let n = std::mem::replace(&mut g.n, [0; GS]);
            let at = |c: G| n[c as usize];
            format!(
                "{:#x}+{} MB {}: {:.0} refreshes {:.2} ms, {:.2} MB copied in from title memory; {:.2} MB sent up to the card in {:.0} \
                 ranges, {:.0} pieces of 64 KiB compared on the card, {:.2} MB fetched back, {:.2} MB merged into title memory; in the PC's \
                 memory {:.2} MB into snapshots, {:.2} MB compared, {:.2} MB merged",
                g.start,
                g.len >> 20,
                if g.form.is_empty() { "not refreshed yet" } else { g.form },
                at(G::Updates) as f64 / frames,
                at(G::UpdateUs) as f64 / 1e3 / frames,
                mb(at(G::Copied)),
                mb(at(G::Sent)),
                at(G::SentRanges) as f64 / frames,
                at(G::Compared) as f64 / frames,
                mb(at(G::Fetched)),
                mb(at(G::Merged)),
                mb(at(G::Snapshot)),
                mb(at(G::PcCompared)),
                mb(at(G::PcMerged)),
            )
        })
        .collect();
    drop(all);
    if text.is_empty() {
        return;
    }
    tracing::info!(
        "  the big title buffers per frame ({} MB or more, VICTORY_INPLACE_CONSTANTS' ground; {}): {}",
        constants_min() >> 20,
        if constants_on() { "the switch on" } else { "the switch off" },
        text.join("; ")
    );
}

/// What a heap is opened on.
pub(crate) enum From {
    /// A whole `VirtualAlloc` allocation, by its base address.
    Region(usize),
    /// A committed part of one: address and bytes.
    Part(usize, usize),
    /// A section made with `SEC_COMMIT`, by its handle.
    Section(usize),
}

/// Opens a heap on memory the process has.
pub(crate) fn open(device: &ID3D12Device, from: From) -> windows::core::Result<ID3D12Heap> {
    // SAFETY: the calls take an address or a handle and check both
    // themselves; a refusal is an error code.
    unsafe {
        match from {
            From::Region(at) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromAddress(at as *const c_void),
            From::Part(at, bytes) => device.cast::<ID3D12Device13>()?.OpenExistingHeapFromAddress1(at as *const c_void, bytes),
            From::Section(handle) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromFileMapping(HANDLE(handle as *mut c_void)),
        }
    }
}

pub(crate) fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// A buffer of `size` bytes at `offset` (a multiple of 64 KiB) of an
/// opened heap, which shaders may read and write, in the common state.
pub(crate) fn place(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    crate::census::made(7, size);
    let mut placed: Option<ID3D12Resource> = None;
    // The heap is cross-adapter shared, so the buffer must say so too.
    let flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(heap, offset, &buffer_desc(size, flags), D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    placed.ok_or_else(windows::core::Error::empty)
}

// The title's views of its physical pages, as the runtime maps them: the
// census needs them to say which view memory is one run of a section (one
// placed buffer could show it) and which is scattered pages.

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// By section and byte offset of a 64 KiB page: the address of that
    /// page in every view that shows it. A write through one view of a
    /// page is a write of the bytes every other view shows
    /// (`crate::watch` guards them all).
    pages: BTreeMap<(usize, u64), Vec<usize>>,
    /// Sections by handle: bytes, and whether made committed. Thousands
    /// with `VICTORY_SECTION_MB` (the runtime's small sections), and looked
    /// up at every store through a view of ours ([`write_own`]).
    sections: BTreeMap<usize, (u64, bool)>,
}

static VIEWS: Mutex<Views> =
    Mutex::new(Views { views: BTreeMap::new(), pages: BTreeMap::new(), sections: BTreeMap::new() });

fn views() -> std::sync::MutexGuard<'static, Views> {
    VIEWS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The runtime made a section of `bytes` for physical pages; `committed`
/// if with `SEC_COMMIT` (only such a section can be opened as a heap).
pub fn title_memory_section(section: usize, bytes: u64, committed: bool) {
    views().sections.insert(section, (bytes, committed));
    // A view of our own made on an earlier section that had this handle's
    // number shows that section's pages, not this one's: it is forgotten
    // (left mapped: nothing reads it any more) and the next store through
    // a view of ours maps this section.
    let gone = OWN.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|own| own.remove(&section)).flatten();
    if gone.is_some() {
        tracing::info!(section, "a section handle's number came round again: our own view of the earlier section is forgotten");
    }
}

/// The runtime is about to close `section`'s handle, which no title view
/// shows any more, and the handle's number may then come round again for
/// another section: the section is forgotten and our own view of it
/// ([`write_own`]) unmapped, which also lets its pages go (a view keeps a
/// section alive). The runtime calls it when it cuts allocations into
/// small sections (`VICTORY_SECTION_MB`, sections that come and go with
/// the title's allocations); without, it keeps to [`title_memory_section`]'s
/// forgetting, as before.
pub fn title_memory_section_closed(section: usize) {
    lot4::section_closed(section);
    views().sections.remove(&section);
    let own = OWN.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|own| own.remove(&section)).flatten();
    if let Some(own) = own {
        // SAFETY: our own view, out of `OWN`: `write_own` stores through
        // it only while it holds that lock and finds it there.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: own.base as *mut c_void }) };
    }
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    // VIcky (`VICTORY_LOT4_PROBE`, P4): the page's simulated place.
    lot4::mapped(at, len, section, offset);
    {
        let mut v = views();
        v.views.insert(at, (len, section, offset));
        for k in 0..len.div_ceil(K64) {
            v.pages.entry((section, offset + (k * K64) as u64)).or_default().push(at + k * K64);
        }
    }
    // VIcky (`VICTORY_WINDOW_RUNS`): windows ending right where this begins
    // (or inside it) are outgrown, before the title can write here.
    crate::shadow::runs::mapped(at, len);
    // This view is writable from now on: a guard over the same bytes at
    // another view must look at them again, and the pages are noted written
    // there (`crate::watch`).
    crate::watch::views_mapped(section, offset, len);
}

/// For the census (`crate::census`): how many bytes of `[at, at + len)` are
/// physical-page views, and how many of those show a page that has more
/// than one address. Logging only.
pub(crate) fn view_census(at: usize, len: usize) -> (usize, usize) {
    let v = views();
    let end = at.saturating_add(len);
    let (mut in_views, mut multi) = (0, 0);
    // Views lie apart from one another: from the last one below `end` down
    // to the first that ends at or before `at`.
    for (&base, &(vlen, section, offset)) in v.views.range(..end).rev() {
        let (lo, hi) = (base.max(at), (base + vlen).min(end));
        if base + vlen <= at {
            break;
        }
        if lo >= hi {
            continue;
        }
        in_views += hi - lo;
        let first = (lo - base) / K64;
        let last = (hi - base).div_ceil(K64);
        for k in first..last {
            if v.pages.get(&(section, offset + (k * K64) as u64)).is_some_and(|l| l.len() > 1) {
                multi += (base + (k + 1) * K64).min(hi) - (base + k * K64).max(lo);
            }
        }
    }
    (in_views, multi)
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    let mut v = views();
    if v.views.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let gone: Vec<usize> = first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    for base in gone {
        let Some((bytes, section, offset)) = v.views.remove(&base) else {
            continue;
        };
        for k in 0..bytes.div_ceil(K64) {
            let key = (section, offset + (k * K64) as u64);
            if let Some(pages) = v.pages.get_mut(&key) {
                let page = base + k * K64;
                pages.retain(|&shown| shown != page);
                if pages.is_empty() {
                    v.pages.remove(&key);
                }
            }
        }
    }
}

/// The title views that overlap `[start, end)`, as `(address, bytes)`.
pub(crate) fn views_between(start: usize, end: usize) -> Vec<(usize, usize)> {
    if start >= end {
        return Vec::new();
    }
    let v = views();
    let mut out = Vec::new();
    if let Some((&base, &(bytes, _, _))) = v.views.range(..=start).next_back()
        && base + bytes > start
    {
        out.push((base, bytes));
    }
    for (&base, &(bytes, _, _)) in v.views.range(start.saturating_add(1)..end) {
        out.push((base, bytes));
    }
    out
}

/// The address of the 64 KiB page shown at `page` in every title view that
/// shows it, `page`'s own address included; empty if `page` is not a view.
pub(crate) fn pages_of(page: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(bytes, section, offset))) = v.views.range(..=page).next_back() else {
        return Vec::new();
    };
    let within = page.wrapping_sub(base);
    if within >= bytes || !within.is_multiple_of(K64) {
        return Vec::new();
    }
    v.pages.get(&(section, offset + within as u64)).cloned().unwrap_or_default()
}

/// The 64 KiB pages of `[start, end)` that title views show elsewhere too:
/// for each page of a view there whose physical page is shown in 2 to
/// `most` views in all, its address and the address of the page in every
/// view that shows it (its own included). What [`views_between`] and then
/// [`pages_of`] for each page of those views say, under one taking of the
/// lock and with no list made for a page shown once (`crate::watch`'s
/// guards, for a run of blocks they guard again).
pub(crate) fn shared_between(start: usize, end: usize, most: usize) -> Vec<(usize, Vec<usize>)> {
    let mut out = Vec::new();
    if start >= end {
        return out;
    }
    let v = views();
    let first = v.views.range(..=start).next_back().filter(|&(&base, view)| base + view.0 > start);
    for (&base, &(bytes, section, offset)) in first.into_iter().chain(v.views.range(start.saturating_add(1)..end)) {
        let mut page = base + start.saturating_sub(base).div_ceil(K64) * K64;
        let stop = base.saturating_add(bytes).min(end);
        while page < stop {
            if let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64))
                && (2..=most).contains(&shown.len())
            {
                out.push((page, shown.clone()));
            }
            page += K64;
        }
    }
    out
}

/// Like [`shared_between`], but walks only the dirty `(from_block, to_block)`
/// sub-ranges in `runs` under a single taking of `VIEWS`, skipping clean gap
/// blocks inside a 16 MiB shard chunk.
pub(crate) fn shared_runs(runs: &[(usize, usize)], most: usize) -> Vec<(usize, Vec<usize>)> {
    let mut out = Vec::new();
    if runs.is_empty() {
        return out;
    }
    let v = views();
    for &(from_block, to_block) in runs {
        let start = from_block.saturating_mul(K64);
        let end = to_block.saturating_mul(K64);
        if start >= end {
            continue;
        }
        let first = v.views.range(..=start).next_back().filter(|&(&base, view)| base + view.0 > start);
        for (&base, &(bytes, section, offset)) in first.into_iter().chain(v.views.range(start.saturating_add(1)..end)) {
            let mut page = base + start.saturating_sub(base).div_ceil(K64) * K64;
            let stop = base.saturating_add(bytes).min(end);
            while page < stop {
                if let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64))
                    && (2..=most).contains(&shown.len())
                {
                    out.push((page, shown.clone()));
                }
                page += K64;
            }
        }
    }
    out
}

/// The title views that show any of the physical bytes `[offset, offset +
/// len)` of `section`, as `(address, bytes)` ranges in address order; not
/// those of a page shown in very many views (`MANY_VIEWS`).
pub(crate) fn views_of_section(section: usize, offset: u64, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let v = views();
    let end = offset.saturating_add(len as u64);
    let mut pages: Vec<usize> = Vec::new();
    let mut at = offset - offset % K64 as u64;
    while at < end {
        if let Some(shown) = v.pages.get(&(section, at))
            && shown.len() <= crate::watch::MANY_VIEWS
        {
            pages.extend(shown.iter().copied());
        }
        match at.checked_add(K64 as u64) {
            Some(next) => at = next,
            None => break,
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for page in pages {
        match runs.last_mut() {
            Some((first, bytes)) if *first + *bytes == page => *bytes += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

/// Whether what shaders wrote goes back into title view memory through a
/// view of our own (`VICTORY_BACK_OWN_VIEW=1`; off by default).
///
/// The copy-back writes title memory at the title's address, so it opens
/// the guard on the 64 KiB block first (and on every other view of the
/// page), and the block then counts as written by the title: the host
/// copy that just put the bytes there copies all 64 KiB of it back in at
/// its next refresh, and sends them up to the card again if it lives
/// there. In runs 218-222 the bytes copied in went with the bytes copied
/// back, 0.83 MB for each MB (78 readings), some 50 MB of 142 MB a frame.
///
/// With the switch the bytes are stored through a view of our own on the
/// same section, which no guard covers: the title's views stay read-only
/// (a title write still faults and is seen), the write-watch journal is
/// told the page was written (`crate::watch::wrote_own`) so that every
/// other copy of it takes it again, and the copy that wrote it notes the
/// page current (`put_back_own` in `crate::shadow`).
///
/// `VICTORY_BACK_OWN_VIEW=alt`: twenty seconds with, twenty without, in
/// turn, each change said in the log, for measuring it in one scene.
pub(crate) fn back_own() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_BACK_OWN_VIEW").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "copy-back through views of our own from now (VICTORY_BACK_OWN_VIEW=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// A view of our own on a whole section of the title's physical pages:
/// where it is, its bytes, and which of its 64 KiB blocks we have asked
/// to be committed through it (a bit each).
struct Own {
    base: usize,
    bytes: u64,
    committed: Vec<u64>,
}

/// Our own views by section handle; `None` in a section's place if the
/// host refused the view (not asked again).
static OWN: Mutex<Option<std::collections::HashMap<usize, Option<Own>>>> = Mutex::new(None);

/// Stores `bytes` at title address `at` through a view of our own
/// ([`back_own`]), if `[at, at + bytes.len())` lies in one 64 KiB page of
/// a title view of a section. Gives the page numbers of its other title
/// aliases (excluding the page of `at`), or `None` with nothing written:
/// not view memory, a page of very many views, the runtime changing
/// mappings at this moment, or the host refusing.
///
/// Only the runs `runs` of `bytes` are stored ((offset in `bytes`,
/// length); `[(0, bytes.len())]` for all of it): the bytes between them
/// are not, so a title write that lands there meanwhile stays
/// (`crate::fence::sent`, `VICTORY_FENCE_SENT_KEEP_TITLE=1`).
pub(crate) fn write_own(at: usize, bytes: &[u8], runs: &[(usize, usize)]) -> Option<Vec<usize>> {
    if bytes.is_empty() || at / K64 != (at + bytes.len() - 1) / K64 || runs.iter().any(|&(a, n)| a + n > bytes.len()) {
        return None;
    }
    // No mapping changes until the bytes are in: the view found below
    // shows these pages for as long as this is held.
    let _still = crate::watch::title_memory_reading_now()?;
    let (section, offset, other_pages, section_bytes) = {
        let v = views();
        let (&base, &(len, section, offset)) = v.views.range(..=at).next_back()?;
        if at + bytes.len() > base + len {
            return None;
        }
        let offset = offset + (at - base) as u64;
        let shown = v.pages.get(&(section, offset - offset % K64 as u64))?;
        if shown.len() > crate::watch::MANY_VIEWS {
            return None;
        }
        let section_bytes = v.sections.get(&section)?.0;
        let page = at / K64;
        // A singly mapped page needs no allocation. For aliased pages,
        // collect only what the journal needs before releasing the lock.
        let other_pages = shown.iter().map(|&addr| addr / K64).filter(|&other| other != page).collect();
        (section, offset, other_pages, section_bytes)
    };
    if offset + bytes.len() as u64 > section_bytes {
        return None;
    }
    let mut own = OWN.lock().unwrap_or_else(|e| e.into_inner());
    let view = own
        .get_or_insert_with(Default::default)
        .entry(section)
        .or_insert_with(|| {
            // SAFETY: a section handle the runtime gave us, alive as long
            // as the title's views of it are; the view is ours and stays.
            let at = unsafe { mem::MapViewOfFile(section as *mut c_void, mem::FILE_MAP_WRITE, 0, 0, 0) };
            if at.Value.is_null() {
                tracing::warn!(
                    section,
                    error = %std::io::Error::last_os_error(),
                    "no view of our own on a section of title pages: what shaders wrote goes back the old way there"
                );
                return None;
            }
            // The first eight, then at every power of two: with
            // `VICTORY_SECTION_MB` there may be thousands.
            static MADE: AtomicU64 = AtomicU64::new(0);
            let made = MADE.fetch_add(1, Ordering::Relaxed) + 1;
            if made <= 8 || made.is_power_of_two() {
                tracing::info!(
                    section,
                    mb = section_bytes >> 20,
                    made,
                    "a view of our own on a section of title pages, for what shaders wrote (VICTORY_BACK_OWN_VIEW=1)"
                );
            }
            Some(Own {
                base: at.Value as usize,
                bytes: section_bytes,
                committed: vec![0; (section_bytes as usize).div_ceil(K64).div_ceil(64)],
            })
        })
        .as_mut()?;
    if offset + bytes.len() as u64 > view.bytes {
        return None;
    }
    let block = offset as usize / K64;
    if (view.committed[block / 64] & (1u64 << (block % 64))) == 0 {
        // The title's view committed these pages of the section; asked
        // once more through ours, which changes nothing if they are.
        // SAFETY: a block inside our own view.
        let there = unsafe {
            mem::VirtualAlloc((view.base + block * K64) as *const c_void, K64, mem::MEM_COMMIT, mem::PAGE_READWRITE)
        };
        if there.is_null() {
            return None;
        }
        view.committed[block / 64] |= 1u64 << (block % 64);
    }
    for &(a, n) in runs {
        // SAFETY: committed bytes inside our own view (the run lies in
        // `bytes`, checked above); the source is the caller's slice.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().add(a), (view.base + offset as usize + a) as *mut u8, n) };
    }
    Some(other_pages)
}

/// How the views cover `[at, at + len)`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Cover {
    /// No view holds its first byte.
    None,
    /// Views hold a part of it only.
    Holes,
    /// Views hold all of it, from more than one place.
    Scattered,
    /// All of it is one run of one section: the section and the offset of
    /// `at` in it.
    Run(usize, u64),
}

fn cover_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> Cover {
    let end = at + len.max(1);
    let Some((&base, &(bytes, section, offset))) = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at) else {
        return Cover::None;
    };
    let first = (section, offset + (at - base) as u64);
    let (mut reached, mut one) = (base + bytes, true);
    while reached < end {
        let Some(&(bytes, s, o)) = views.get(&reached) else {
            return Cover::Holes;
        };
        one &= s == first.0 && o == first.1 + (reached - at) as u64;
        reached += bytes;
    }
    if one { Cover::Run(first.0, first.1) } else { Cover::Scattered }
}

/// [`Cover`] of `[at, at + len)` by the title's views as they are now.
pub(crate) fn cover(at: usize, len: usize) -> Cover {
    cover_in(&views().views, at, len)
}

/// VIcky (`VICTORY_WINDOW_CENSUS`): for each window (start, bytes), the
/// bytes of it the title's views hold, and of those the bytes in pieces
/// (cut at the holes) that are each one run of one section. The views'
/// lock is taken once.
#[cfg(any(test, feature = "diagnostics"))]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn window_views(windows: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let v = views();
    windows.iter().map(|&(start, len)| pieces_in(&v.views, start as usize, (start + len) as usize)).collect()
}

/// Of `[at, end)`: the bytes `views` hold, and the bytes of its mapped
/// pieces (views side by side, cut where none is) that each show one run
/// of one section.
#[cfg(any(test, feature = "diagnostics"))]
fn pieces_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, end: usize) -> (u64, u64) {
    let first = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at);
    let (mut in_views, mut one_run) = (0u64, 0u64);
    // The piece being walked: its end, its section and the offset its next
    // byte would have in one run, its bytes, whether one run so far.
    let mut piece: Option<(usize, usize, u64, u64, bool)> = None;
    let finish = |piece: Option<(usize, usize, u64, u64, bool)>, one_run: &mut u64| {
        if let Some((_, _, _, bytes, true)) = piece {
            *one_run += bytes;
        }
    };
    for (&base, &(bytes, section, offset)) in first.into_iter().chain(views.range(at.saturating_add(1)..end)) {
        let (lo, hi) = (base.max(at), (base + bytes).min(end));
        if lo >= hi {
            continue;
        }
        in_views += (hi - lo) as u64;
        let from = offset + (lo - base) as u64;
        piece = match piece {
            Some((reached, s, next, n, one)) if reached == lo => {
                Some((hi, s, from + (hi - lo) as u64, n + (hi - lo) as u64, one && s == section && next == from))
            }
            other => {
                finish(other, &mut one_run);
                Some((hi, section, from + (hi - lo) as u64, (hi - lo) as u64, true))
            }
        };
    }
    finish(piece, &mut one_run);
    (in_views, one_run)
}

/// VIcky (`VICTORY_WINDOW_RUNS`): the run of title views side by side that
/// holds `at`, cut to `[lo, hi)`; `None` if no view holds `at`.
pub(crate) fn mapped_run(at: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
    run_in(&views().views, at as usize, lo as usize, hi as usize).map(|(s, e)| (s as u64, e as u64))
}

/// [`mapped_run`] over `views` (by address: bytes, section, offset).
pub(crate) fn run_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, lo: usize, hi: usize) -> Option<(usize, usize)> {
    let (&base, &(bytes, ..)) = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at)?;
    let (mut start, mut end) = (base, base + bytes);
    // Down: a view that reaches where this run begins.
    while start > lo {
        match views.range(..start).next_back() {
            Some((&b, &(n, ..))) if b + n >= start => start = b,
            _ => break,
        }
    }
    // Up: a view that begins at (or before) where this run ends and goes on.
    while end < hi {
        match views.range(..=end).next_back() {
            Some((&b, &(n, ..))) if b + n > end => end = b + n,
            _ => break,
        }
    }
    Some((start.max(lo), end.min(hi)))
}

/// Whether `[at, at + len)` is private memory, all committed and
/// read-write: what [`From::Part`] takes. One question to Windows (it
/// walks the page tables to the end of the pages that share the first
/// one's state: a millisecond in the title's big blocks, so ask when a
/// copy is made, not when it is used).
pub(crate) fn private_whole(at: usize, len: usize) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == mem::MEM_COMMIT
        && info.Type == mem::MEM_PRIVATE
        && info.Protect == mem::PAGE_READWRITE
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= at.saturating_add(len)
}

fn hr<T>(result: &windows::core::Result<T>) -> String {
    match result {
        Ok(_) => "ok".to_owned(),
        Err(e) => format!("REFUSED {:#010x} ({})", e.code().0, e.message().trim()),
    }
}

/// A queue, a list and a fence of the probe's own on `device`: nothing of
/// the host's submissions is touched. (Also `crate::lot4`'s probes'.)
pub(crate) struct Rig {
    pub(crate) device: ID3D12Device,
    pub(crate) queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    done: u64,
    event: HANDLE,
}

impl Drop for Rig {
    fn drop(&mut self) {
        // SAFETY: our event.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.event);
        }
    }
}

impl Rig {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Rig> {
        // SAFETY: plain creation of objects of our own.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Rig { device: device.clone(), queue, allocator, list, fence, done: 0, event })
        }
    }

    /// Records with `record`, runs it and waits (ten seconds at most).
    fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> windows::core::Result<()> {
        // SAFETY: our own list and queue, one run at a time.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            record(&self.list);
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.done += 1;
            self.queue.Signal(&self.fence, self.done)?;
            self.fence.SetEventOnCompletion(self.done, self.event)?;
            if WaitForSingleObject(self.event, 10_000).0 != 0 {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            self.device.GetDeviceRemovedReason()
        }
    }

    /// Waits (ten seconds at most) until the queue has done all it was
    /// given, with no list of ours: what queue-only calls such as
    /// `UpdateTileMappings` put on it.
    pub(crate) fn settle(&mut self) -> windows::core::Result<()> {
        // SAFETY: our own queue, fence and event.
        unsafe {
            self.done += 1;
            self.queue.Signal(&self.fence, self.done)?;
            self.fence.SetEventOnCompletion(self.done, self.event)?;
            if WaitForSingleObject(self.event, 10_000).0 != 0 {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            self.device.GetDeviceRemovedReason()
        }
    }

    fn committed(&self, kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE), state, None, &mut buffer)?
        };
        buffer.ok_or_else(windows::core::Error::empty)
    }

    /// What the GPU reads of `size` bytes of `resource` from `offset`.
    pub(crate) fn fetch(&mut self, resource: &ID3D12Resource, offset: u64, size: usize) -> windows::core::Result<Vec<u8>> {
        let back = self.committed(D3D12_HEAP_TYPE_READBACK, size as u64, D3D12_RESOURCE_STATE_COPY_DEST)?;
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(&back, 0, resource, offset, size as u64) })?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds `size` bytes until unmapped.
        unsafe {
            back.Map(0, None, Some(&mut data))?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), size).to_vec();
            back.Unmap(0, None);
            Ok(bytes)
        }
    }

    /// The GPU writes `bytes` at `offset` of `resource` (a copy).
    pub(crate) fn store(&mut self, resource: &ID3D12Resource, offset: u64, bytes: &[u8]) -> windows::core::Result<()> {
        let up = self.committed(D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds the buffer's bytes until unmapped.
        unsafe {
            up.Map(0, None, Some(&mut data))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
            up.Unmap(0, None);
        }
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(resource, offset, &up, 0, bytes.len() as u64) })
    }

    /// A compute shader stores, through a root unordered-access view at
    /// `gpu`, the sum of the buffer's first two words in its third.
    pub(crate) fn shade(&mut self, gpu: u64) -> windows::core::Result<()> {
        const SOURCE: &str = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b : register(u0);\n[RootSignature(RS)]\n[numthreads(1, 1, 1)]\nvoid main() { b.Store(8, b.Load(0) + b.Load(4)); }\n";
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; then the
        // blob's own bytes, which hold the root signature too.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("inplace"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None)?;
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        // SAFETY: an open list of ours; the view names a live buffer.
        self.run(|list| unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, gpu);
            list.Dispatch(1, 1, 1);
        })
    }

    /// Milliseconds the card takes to copy `bytes` of `from` into its own
    /// memory, the best of three.
    fn copy_ms(&mut self, from: &ID3D12Resource, bytes: u64) -> windows::core::Result<f64> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut to: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None, &mut to)?
        };
        let to = to.ok_or_else(windows::core::Error::empty)?;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            // SAFETY: two live buffers of `bytes` bytes or more.
            self.run(|list| unsafe { list.CopyBufferRegion(&to, 0, from, 0, bytes) })?;
            best = best.min(started.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(best)
    }
}

fn fill(at: *mut u8, len: usize, seed: u8) {
    for i in 0..len {
        // SAFETY: the caller's own committed memory of `len` bytes.
        unsafe { at.add(i).write((i as u8).wrapping_mul(31).wrapping_add(seed)) };
    }
}

fn same(at: *const u8, bytes: &[u8]) -> bool {
    // SAFETY: the caller's own committed memory of that length.
    unsafe { std::slice::from_raw_parts(at, bytes.len()) == bytes }
}

/// The process's working set in MB.
fn working_set_mb() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut counters, counters.cb) };
    counters.WorkingSetSize as u64 >> 20
}

/// What the probe found. The lines are the whole account; the flags are
/// what the stages build on.
#[derive(Default)]
pub(crate) struct Probe {
    pub(crate) lines: Vec<String>,
    /// A part of private, write-watched memory opens, a buffer in it shows
    /// the memory's bytes to the GPU, also those the CPU wrote afterwards.
    pub(crate) part_reads: bool,
    /// What the GPU writes there (a copy, and a shader through unordered
    /// access) the CPU reads at the memory's address.
    pub(crate) part_writes: bool,
    /// The same two for a committed section, through a view of it.
    pub(crate) section_reads: bool,
    pub(crate) section_writes: bool,
    /// The section's heap outlives the view: the GPU's write with no view
    /// mapped shows in a view mapped afterwards.
    pub(crate) section_outlives_views: bool,
    /// A section made with `SEC_RESERVE` (as `xmem` makes the page pool)
    /// was refused.
    pub(crate) reserved_section_refused: bool,
}

/// Tries the openings on memory of the probe's own, made the way `xmem`
/// makes title memory, with a queue of its own on `device`; `memory`
/// gives the card's memory account (`Host::video_memory`) where there is
/// one. Nothing of the title's is touched. `mb` is the size of the cost
/// measurement (0 leaves it out).
pub(crate) fn probe(device: &ID3D12Device, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) -> Probe {
    let mut p = Probe::default();
    let mut rig = match Rig::new(device) {
        Ok(rig) => rig,
        Err(e) => {
            p.lines.push(format!("no queue of its own: {e}"));
            return p;
        }
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query that fills our structure.
    let _ = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) };
    p.lines.push(format!(
        "the device: ID3D12Device3 {}, ID3D12Device13 {} (parts of an allocation); cross-adapter row-major textures {}; heap tier {}",
        device.cast::<ID3D12Device3>().is_ok(),
        device.cast::<ID3D12Device13>().is_ok(),
        options.CrossAdapterRowMajorTextureSupported.as_bool(),
        options.ResourceHeapTier.0
    ));
    // SAFETY: memory of the probe's own, made and released here; every
    // address used lies inside it.
    unsafe {
        private(&mut p, &mut rig);
        section(&mut p, &mut rig);
        if mb > 0 {
            cost(&mut p, &mut rig, memory, mb);
        }
    }
    p.lines.push(format!(
        "VERDICT: private memory in place: reads {}, writes {}; the page pool's section in place: reads {}, writes {}, whatever the views do {}; \
         a reserved section is refused {} (the pool must be made committed to be opened)",
        p.part_reads, p.part_writes, p.section_reads, p.section_writes, p.section_outlives_views, p.reserved_section_refused
    ));
    p
}

pub(crate) fn describe(heap: &ID3D12Heap) -> String {
    // SAFETY: a plain query.
    let d = unsafe { heap.GetDesc() };
    format!(
        "heap of {} KiB: type {} (4 = custom), CPU pages {} (3 = write-back), pool {} (1 = the PC's memory), alignment {}, flags {:#x} (0x1 shared, 0x20 cross-adapter, 0x200 write watch, 0x400 shader atomics)",
        d.SizeInBytes >> 10,
        d.Properties.Type.0,
        d.Properties.CPUPageProperty.0,
        d.Properties.MemoryPoolPreference.0,
        d.Alignment,
        d.Flags.0
    )
}

/// Private memory, reserved as `xmem` reserves the title's heaps
/// (committed, read-write, write-watched): a part of it opened.
unsafe fn private(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 64 * K64;
    // SAFETY: the allocation below is `SIZE` committed read-write bytes and freed before return.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if base.is_null() {
            p.lines.push("private memory: none to try with".to_owned());
            return;
        }
        // The part: 16 pages from the 16th on.
        let (at, bytes) = (base.add(16 * K64), 16 * K64);
        let whole = open(&rig.device, From::Region(base as usize));
        p.lines.push(format!("private memory, the whole allocation (OpenExistingHeapFromAddress): {}", hr(&whole)));
        drop(whole);
        let opened = open(&rig.device, From::Part(at as usize, bytes));
        p.lines.push(format!("private memory, a part of it (OpenExistingHeapFromAddress1): {}", hr(&opened)));
        if let Ok(heap) = &opened {
            p.lines.push(format!("  {}", describe(heap)));
            let placed = place(&rig.device, heap, K64 as u64, 4 * K64 as u64);
            p.lines.push(format!("  a buffer placed in it (cross-adapter, unordered access): {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = at.add(K64);
                fill(memory, 4 * K64, 1);
                let first = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                fill(memory, 4 * K64, 77);
                let second = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                p.part_reads = first && second;
                p.lines.push(format!("  the GPU reads the memory's bytes: {first}; and those the CPU wrote afterwards, with no call in between: {second}"));
                mem::ResetWriteWatch(base.cast(), SIZE);
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x5a).collect();
                let copied = rig.store(buffer, 4096, &new).is_ok() && same(memory.add(4096), &new);
                let (mut found, mut count, mut granularity) = ([0usize; 64], 64usize, 0u32);
                let watched = mem::GetWriteWatch(0, base.cast(), SIZE, found.as_mut_ptr().cast(), &mut count, &mut granularity) == 0;
                memory.cast::<[u32; 3]>().write([40, 2, 0]);
                let shaded = rig.shade(buffer.GetGPUVirtualAddress());
                let shader = shaded.is_ok() && memory.cast::<[u32; 3]>().read()[2] == 42;
                p.part_writes = copied && shader;
                p.lines.push(format!(
                    "  the CPU reads at the memory's address what the GPU wrote: by a copy {copied}; by a shader through unordered access {shader} ({}); \
                     write watching saw {} of the copy's 16 pages{}",
                    hr(&shaded),
                    if watched { count } else { 0 },
                    if watched { "" } else { " (the asking failed)" }
                ));
            }
            // What the title can still do with the pages while the heap stands.
            let mut old = 0;
            let protect_in = mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
            if protect_in {
                mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READWRITE, &mut old);
            }
            let decommit_in = mem::VirtualFree(at.add(9 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            let decommit_out = mem::VirtualFree(base.add(40 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            p.lines.push(format!(
                "  with the heap standing, the title's own calls: read-only inside the part {protect_in}, decommit inside {decommit_in}, decommit outside {decommit_out} \
                 (false inside means the heap must go before the title frees or guards those pages)"
            ));
            drop(placed);
        }
        drop(opened);
        let freed = mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0;
        p.lines.push(format!("  released after the heap went: {freed}"));
    }
}

/// A section and a view of it in a placeholder, as `xmem` maps physical
/// pages: reserved (as it is made today) and committed.
unsafe fn section(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 32 * K64;
    // SAFETY: the sections, placeholder, and mapped views created below are closed/unmapped in scope.
    unsafe {
        let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let reserved = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE, 0, SIZE as u32, std::ptr::null());
        if !reserved.is_null() {
            let opened = open(&rig.device, From::Section(reserved as usize));
            p.reserved_section_refused = opened.is_err();
            p.lines.push(format!("a section made reserved, as the page pool is today (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
            drop(opened);
            windows_sys::Win32::Foundation::CloseHandle(reserved);
        }
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, SIZE as u32, std::ptr::null());
        let hole = mem::VirtualAlloc2(process, std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
        if handle.is_null() || hole.is_null() {
            p.lines.push("a committed section: none to try with".to_owned());
            return;
        }
        // Pages 4..12 of the section at the placeholder's start.
        mem::VirtualFree(hole.cast(), 8 * K64, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
        let view = mem::MapViewOfFile3(handle, process, hole.cast(), (4 * K64) as u64, 8 * K64, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
        let opened = open(&rig.device, From::Section(handle as usize));
        p.lines.push(format!("a section made committed (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
        let mut unmapped = false;
        if let (Ok(heap), false) = (&opened, view.Value.is_null()) {
            p.lines.push(format!("  {}", describe(heap)));
            // The section's page 5 is the view's second page.
            let placed = place(&rig.device, heap, 5 * K64 as u64, 2 * K64 as u64);
            p.lines.push(format!("  a buffer placed at the section's offset of a view's pages: {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = hole.add(K64);
                fill(memory, 2 * K64, 3);
                p.section_reads = rig.fetch(buffer, 0, 2 * K64).is_ok_and(|got| same(memory, &got));
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x33).collect();
                p.section_writes = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The guard of `watch.rs`: the view read-only.
                let mut old = 0;
                let guarded = mem::VirtualProtect(memory.cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x44).collect();
                let through = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The view goes; the GPU writes; another view shows it.
                unmapped = mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x55).collect();
                let stored = rig.store(buffer, 0, &new).is_ok();
                let other = mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, (5 * K64) as u32, K64);
                p.section_outlives_views = unmapped && stored && !other.Value.is_null() && same(other.Value.cast(), &new);
                p.lines.push(format!(
                    "  the GPU reads the view's bytes {}; the CPU reads through the view what the GPU wrote {}; the view made read-only under the heap {guarded}, \
                     and the GPU writes it all the same {through}; the view unmapped under the heap {unmapped}, the GPU's write then shows in a view mapped afterwards {}",
                    p.section_reads, p.section_writes, p.section_outlives_views
                ));
                if !other.Value.is_null() {
                    mem::UnmapViewOfFile(other);
                }
            }
        }
        drop(opened);
        if !unmapped && !view.Value.is_null() {
            mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER);
        }
        windows_sys::Win32::Foundation::CloseHandle(handle);
        // The placeholder was split in two: each half is released.
        mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
        mem::VirtualFree(hole.add(8 * K64).cast(), 0, mem::MEM_RELEASE);
    }
}

/// What opening costs, on `mb` MB each of private memory never touched
/// and of a committed section never touched: the time, the working set,
/// the card's account of the PC's memory shared with it; and how fast the
/// card copies out of such a heap against a shared buffer of today's kind.
unsafe fn cost(p: &mut Probe, rig: &mut Rig, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) {
    let bytes = mb << 20;
    let shared = || memory().map_or(0, |m| m[3] >> 20);
    let ms = |speed: Option<f64>| speed.map_or("?".to_owned(), |ms| format!("{ms:.1}"));
    // SAFETY: the allocation and section below stay valid for the duration of the probe and are released before return.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), bytes, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if !base.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Part(base as usize, bytes));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of private memory never touched: {}; opened in {took:.1} ms; working set {set} -> {} MB; shared with the card {account} -> {} MB; \
                 the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, (bytes as u64 >> 32) as u32, bytes as u32, std::ptr::null());
        if !handle.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Section(handle as usize));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let (set_opened, account_opened) = (working_set_mb(), shared());
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of a committed section never touched: {}; opened in {took:.1} ms; working set {set} -> {set_opened} -> after the card read all of it {} MB; \
                 shared with the card {account} -> {account_opened} -> {} MB; the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            windows_sys::Win32::Foundation::CloseHandle(handle);
        }
        // Today's kind of host copy, for the comparison.
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let made = rig.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(bytes as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        );
        if let (Ok(()), Some(buffer)) = (made, buffer) {
            let speed = rig.copy_ms(&buffer, bytes as u64).ok();
            p.lines.push(format!("cost, for comparison: the card copies {mb} MB out of a shared buffer of today's kind in {} ms", ms(speed)));
        }
    }
}

// The census: which of the title memory that has host copies today could
// be opened, and by which opening.

/// Counts and bytes by kind, in the order of [`KINDS`].
#[derive(Default, Clone, Copy)]
struct Tally([(u64, u64); 6]);

const KINDS: [&str; 6] = [
    "private, committed whole (a part can be opened)",
    "view memory, one run of a section (one placed buffer)",
    "view memory, scattered pages",
    "view memory with unmapped pages",
    "private but not committed whole, or guarded",
    "other",
];

fn kind_of(at: usize, len: usize, known: &mut Vec<(usize, usize)>) -> usize {
    match cover(at, len) {
        Cover::Run(..) => return 1,
        Cover::Scattered => return 2,
        Cover::Holes => return 3,
        Cover::None => {}
    }
    let end = at + len;
    if known.iter().any(|&(from, to)| from <= at && end <= to) {
        return 0;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    if n == 0 {
        return 5;
    }
    let reach = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    if info.Type == mem::MEM_PRIVATE && info.State == mem::MEM_COMMIT && info.Protect == mem::PAGE_READWRITE {
        known.push((info.BaseAddress as usize, reach));
        return if reach >= end { 0 } else { 4 };
    }
    match info.Type {
        mem::MEM_PRIVATE => 4,
        mem::MEM_MAPPED => 3,
        _ => 5,
    }
}

/// The census lines for `spans` (start, bytes, whether a window outside
/// buffers).
fn census_of(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let mut known = Vec::new();
    let (mut buffers, mut windows) = (Tally::default(), Tally::default());
    for &(start, len, window) in spans {
        let kind = kind_of(start as usize, len as usize, &mut known);
        let tally = if window { &mut windows } else { &mut buffers };
        tally.0[kind].0 += 1;
        tally.0[kind].1 += len;
    }
    let mut lines = Vec::new();
    for (name, tally) in [("title buffers", buffers), ("windows outside buffers", windows)] {
        let all = tally.0.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        lines.push(format!("census, {name}: {} of {} MB", all.0, all.1 >> 20));
        for (kind, &(n, bytes)) in KINDS.iter().zip(&tally.0) {
            if n > 0 {
                lines.push(format!("census,   {kind}: {n} of {} MB", bytes >> 20));
            }
        }
    }
    let v = views();
    let (count, bytes) = (v.views.len(), v.views.values().map(|view| view.0 as u64).sum::<u64>());
    let pages = v.views.values().filter(|view| view.0 == K64).count();
    let big = v.views.values().map(|view| view.0).max().unwrap_or(0);
    lines.push(format!(
        "census, the title's views of physical pages: {count} of {} MB; {pages} of them one 64 KiB page; the longest {} MB",
        bytes >> 20,
        big >> 20
    ));
    // Sections alike are counted on one line (thousands of them with
    // `VICTORY_SECTION_MB`).
    let mut alike: BTreeMap<(u64, bool), usize> = BTreeMap::new();
    for &section in v.sections.values() {
        *alike.entry(section).or_default() += 1;
    }
    for ((bytes, committed), n) in alike {
        let how = if committed { "committed: it can be opened as one heap" } else { "reserved: refused as a heap until it is made with SEC_COMMIT" };
        lines.push(match n {
            1 => format!("census, a section of {} MB, {how}", bytes >> 20),
            n => format!("census, {n} sections of {} MB each, {how}", bytes >> 20),
        });
    }
    lines
}

/// With [`probe_level`] 2: one part of the title's own private memory
/// (the start of the biggest such title buffer, 4 MiB at most) is opened
/// for a moment, a buffer placed, 64 KiB read by the GPU and compared
/// with what the CPU reads there (the title may be writing it meanwhile:
/// the count of equal bytes is given), and all of it released. While the
/// heap stands (milliseconds) a `VirtualFree` of the title's on those
/// pages would fail.
fn real_part(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let Some(host) = crate::host::host() else {
        return Vec::new();
    };
    let mut known = Vec::new();
    let found = spans
        .iter()
        .filter(|s| !s.2 && s.1 >= 2 * K64 as u64)
        .filter(|s| kind_of(s.0 as usize, s.1 as usize, &mut known) == 0)
        .max_by_key(|s| s.1);
    let Some(&(start, len, _)) = found else {
        return vec!["the title's memory: no title buffer in private, committed memory to try".to_owned()];
    };
    let at = (start as usize).next_multiple_of(K64);
    let bytes = ((start + len) as usize).saturating_sub(at).min(4 << 20) & !(K64 - 1);
    if bytes == 0 || !private_whole(at, bytes) {
        return vec!["the title's memory: the buffer found holds no whole 64 KiB page that is still committed".to_owned()];
    }
    let mut lines = Vec::new();
    let (set, started) = (working_set_mb(), std::time::Instant::now());
    let opened = open(&host.device, From::Part(at, bytes));
    lines.push(format!(
        "the title's memory, {} KiB at {at:#x} (of the title buffer {start:#x}+{len:#x}): {}; in {:.1} ms; working set {set} -> {} MB",
        bytes >> 10,
        hr(&opened),
        started.elapsed().as_secs_f64() * 1000.0,
        working_set_mb()
    ));
    if let Ok(heap) = &opened {
        let placed = place(&host.device, heap, 0, bytes as u64);
        lines.push(format!("  a buffer placed over it: {}", hr(&placed)));
        if let (Ok(buffer), Ok(mut rig)) = (&placed, Rig::new(&host.device)) {
            let mut before = vec![0u8; K64];
            crate::host::copy_mapped(before.as_mut_ptr(), at as *const u8, K64, false);
            let got = rig.fetch(buffer, 0, K64);
            let mut after = vec![0u8; K64];
            crate::host::copy_mapped(after.as_mut_ptr(), at as *const u8, K64, false);
            match got {
                Ok(got) => {
                    let equal = (0..K64).filter(|&i| got[i] == before[i] || got[i] == after[i]).count();
                    let zeros = got.iter().filter(|&&b| b == 0).count();
                    lines.push(format!(
                        "  the GPU read 64 KiB of the title's own bytes: {equal} of {K64} equal to what the CPU read just before or just after ({zeros} of them zero)"
                    ));
                }
                Err(e) => lines.push(format!("  the GPU's read failed: {e}")),
            }
        }
    }
    lines
}

/// Called once a second by the thread that submits, before a submission
/// (`host::sweep`): with [`probe_level`], the probe at the first call, the
/// census (on a thread of its own: it asks Windows about every copy) 30
/// and 150 seconds later.
pub(crate) fn tick() {
    if level() > 0 {
        say();
    }
    if constants_on() {
        constants_say();
    }
    if let Some(&text) = PLACEMENT.get() {
        placement_say(text);
    }
    if probe_level() == 0 {
        return;
    }
    static STARTED: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms().max(1);
    let started = match STARTED.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            let Some(host) = crate::host::host() else {
                return;
            };
            let mb = std::env::var("VICTORY_INPLACE_PROBE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64usize);
            let took = std::time::Instant::now();
            let probe = probe(&host.device, &|| host.video_memory(), mb.min(1024));
            for line in &probe.lines {
                tracing::info!("in place probe: {line}");
            }
            tracing::info!("in place probe: took {:.0} ms", took.elapsed().as_secs_f64() * 1000.0);
            now
        }
        Err(started) => started,
    };
    let due = match DONE.load(Ordering::Relaxed) {
        0 => now >= started + 30_000,
        1 => now >= started + 150_000,
        _ => false,
    };
    if due {
        let which = DONE.fetch_add(1, Ordering::Relaxed);
        std::thread::spawn(move || {
            let spans = crate::shadow::spans();
            for line in census_of(&spans) {
                tracing::info!("in place {line}");
            }
            if which == 0 && probe_level() >= 2 {
                for line in real_part(&spans) {
                    tracing::info!("in place probe: {line}");
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Views as the runtime tells them: a range inside one view, or over
    /// views that continue each other in one section, is one run; over
    /// views from elsewhere it is scattered; over a gap it has holes.
    #[test]
    fn views_say_what_one_placed_buffer_could_show() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        views.insert(at, (4 * K64, 9, 16 * K64 as u64));
        // Continues the first in the section.
        views.insert(at + 4 * K64, (2 * K64, 9, 20 * K64 as u64));
        // Follows in address, from elsewhere in the section.
        views.insert(at + 6 * K64, (K64, 9, 3 * K64 as u64));
        // After a gap of one page.
        views.insert(at + 8 * K64, (K64, 9, 4 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 2 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 5 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at, 7 * K64), Cover::Scattered);
        assert_eq!(cover_in(&views, at + 6 * K64, 3 * K64), Cover::Holes);
        assert_eq!(cover_in(&views, at + 7 * K64, K64), Cover::None);
        assert_eq!(cover_in(&views, at - K64, 2 * K64), Cover::None);
    }

    /// VIcky (`VICTORY_WINDOW_RUNS`): the run of views side by side around
    /// an address, cut to the cell; none for an address in no view.
    #[test]
    fn the_run_of_views_around_an_address() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        // Two views side by side (from different sections: a run all the
        // same), a hole, one view; one below the cell reaching into it.
        views.insert(at - 2 * K64, (3 * K64, 5, 0));
        views.insert(at + K64, (2 * K64, 9, 40 * K64 as u64));
        views.insert(at + 5 * K64, (K64, 9, 3 * K64 as u64));
        let (lo, hi) = (at, at + 64 * K64);
        assert_eq!(run_in(&views, at + 2 * K64 + 7, lo, hi), Some((at, at + 3 * K64)), "joined, cut at the cell");
        assert_eq!(run_in(&views, at - K64, lo - 4 * K64, hi), Some((at - 2 * K64, at + 3 * K64)), "uncut below");
        assert_eq!(run_in(&views, at + 5 * K64, lo, hi), Some((at + 5 * K64, at + 6 * K64)), "alone");
        assert_eq!(run_in(&views, at + 4 * K64, lo, hi), None, "the hole");
        assert_eq!(run_in(&views, at + 2 * K64, lo, at + 2 * K64 + 8), Some((at, at + 2 * K64 + 8)), "cut above");
    }

    /// VIcky (`VICTORY_WINDOW_CENSUS`): a window's bytes in views, and the
    /// bytes of its pieces (cut at the holes) that are one run each.
    #[test]
    fn a_window_s_pieces_cut_at_the_holes() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        // One run of two views, then a view from elsewhere side by side
        // (the piece is scattered), a hole, then one page alone (one run).
        views.insert(at, (4 * K64, 9, 16 * K64 as u64));
        views.insert(at + 4 * K64, (2 * K64, 9, 20 * K64 as u64));
        views.insert(at + 6 * K64, (K64, 9, 3 * K64 as u64));
        views.insert(at + 8 * K64, (K64, 9, 4 * K64 as u64));
        let k = |n: usize| (n * K64) as u64;
        // The first six pages alone: one run.
        assert_eq!(pieces_in(&views, at, at + 6 * K64), (k(6), k(6)));
        // Seven pages: the third view makes the piece scattered.
        assert_eq!(pieces_in(&views, at, at + 7 * K64), (k(7), 0));
        // The whole 16 pages: 8 in views; only the lone page is one run.
        assert_eq!(pieces_in(&views, at, at + 16 * K64), (k(8), k(1)));
        // From the middle of the first view: still one run up to page 6.
        assert_eq!(pieces_in(&views, at + K64, at + 6 * K64), (k(5), k(5)));
        // Over no view.
        assert_eq!(pieces_in(&views, at + 10 * K64, at + 12 * K64), (0, 0));
    }

    /// What the runtime forgets when memory is mapped anew.
    #[test]
    fn remapped_memory_forgets_its_views() {
        let at = 0x7_4000_0000usize;
        title_memory_view(at, 4 * K64, 77, 0);
        title_memory_view(at + 4 * K64, K64, 77, 4 * K64 as u64);
        assert_eq!(cover(at, 5 * K64), Cover::Run(77, 0));
        // One page inside the first view goes: the whole view is forgotten
        // (the runtime maps and tells again what stays of it).
        views_gone(at + K64, K64);
        assert_eq!(cover(at, K64), Cover::None);
        assert_eq!(cover(at + 4 * K64, K64), Cover::Run(77, 4 * K64 as u64));
        views_gone(at + 4 * K64, K64);
        assert_eq!(cover(at + 4 * K64, K64), Cover::None);
    }

    /// Only private memory committed whole, read-write, is taken for a part.
    #[test]
    fn only_private_memory_committed_whole_is_a_part() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE, mem::PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert!(!private_whole(base as usize, K64), "reserved only");
            mem::VirtualAlloc(base.cast(), 4 * K64, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(private_whole(base as usize, 4 * K64));
            assert!(private_whole(base as usize + K64, 2 * K64));
            assert!(!private_whole(base as usize, 5 * K64), "reaches into the reserved half");
            let mut old = 0;
            mem::VirtualProtect(base.cast(), K64, mem::PAGE_READONLY, &mut old);
            assert!(!private_whole(base as usize, 2 * K64), "a guarded page");
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    pub(crate) fn warp() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: plain DXGI queries and device creation on the software
        // adapter; a card is never opened.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                return None;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    /// The probe, whole, on the software adapter: the same calls the card
    /// gets. The runtime's and the kernel's rules hold there; the card's
    /// driver is what a run with `VICTORY_INPLACE_PROBE=1` adds.
    #[test]
    fn warp_probe_opens_title_like_memory_and_the_gpu_sees_its_bytes() {
        let _warp = crate::test_warp::hold();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            eprintln!("no ID3D12Device13 here: parts of an allocation cannot be opened");
            return;
        }
        let probe = probe(&device, &|| None, 4);
        for line in &probe.lines {
            eprintln!("in place probe: {line}");
        }
        assert!(probe.part_reads, "the GPU reads private memory in place");
        assert!(probe.part_writes, "GPU writes land in private memory");
        assert!(probe.section_reads && probe.section_writes, "a committed section in place");
        assert!(probe.section_outlives_views, "the section's heap does not depend on views");
        assert!(probe.reserved_section_refused, "a reserved section is refused");
    }

    /// Stage 1's own call on the software adapter: a title buffer that
    /// begins and ends off the 64 KiB lines is placed over its pages, the
    /// GPU reads the buffer's bytes at the offset the views use, and its
    /// write lands at the title's address. Memory that is not committed
    /// whole is turned down without asking the host.
    #[test]
    fn warp_a_title_buffer_in_place_shows_its_bytes_at_its_offset() {
        let _warp = crate::test_warp::hold();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
            let (start, len) = (base as u64 + K64 as u64 + 0x1230, 2 * K64 as u64 + 5);
            let placed = place_part(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x1230);
            assert_eq!(placed.gpu, placed.buffer.GetGPUVirtualAddress() + 0x1230);
            assert_eq!(placed.buffer.GetDesc().Width, 3 * K64 as u64, "the pages that hold the buffer");
            let mut rig = Rig::new(&device).unwrap();
            fill(start as *mut u8, len as usize, 7);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(same(start as *const u8, &got), "the GPU reads the title buffer's bytes");
            rig.store(&placed.buffer, placed.bias + 16, &[0xa5; 64]).unwrap();
            assert!(same((start + 16) as *const u8, &[0xa5; 64]), "the GPU's write is at the title's address");
            drop(placed);
            drop(rig);
            // Half of it decommitted: turned down, the host not asked. (The
            // software adapter can let go of the dropped heap's pages a
            // little later when other tests keep it busy: the decommit is
            // tried again for up to 5 s.)
            let waited = std::time::Instant::now();
            while mem::VirtualFree(base.add(2 * K64).cast(), K64, mem::MEM_DECOMMIT) == 0 {
                let error = std::io::Error::last_os_error();
                assert!(waited.elapsed().as_secs() < 5, "the decommit is refused: {error}");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(matches!(place_part(&device, start, len), Err(None)));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    /// `VICTORY_INPLACE_CONSTANTS`' values (`alt`, 2, is turned down by
    /// `constants_on`).
    #[test]
    fn the_constants_switch_reads_off_on_and_alt() {
        assert_eq!(mode_of(None), 0);
        assert_eq!(mode_of(Some("0")), 0);
        assert_eq!(mode_of(Some("1")), 1);
        assert_eq!(mode_of(Some(" 1 ")), 1);
        assert_eq!(mode_of(Some("alt")), 2);
        assert_eq!(mode_of(Some("yes")), 0);
    }

    /// The pages of a range, and why memory opens no region.
    #[test]
    fn the_constants_heap_wants_one_run_of_a_section_below_4_gib() {
        assert_eq!(pages_of_range(0x3de0_0040, 0x100), (0x3de0_0000, 0x3de1_0000));
        assert_eq!(pages_of_range(0x3de0_0000, 0x1_0000), (0x3de0_0000, 0x3de1_0000));
        assert_eq!(pages_of_range(0x3de0_0000, 0), (0x3de0_0000, 0x3de1_0000));
        assert!(constants_wanted(LOW - K64 as u64, 2 * K64 as u64).unwrap_err().contains("above 4 GiB"));
        // Views of the test's own below 4 GiB, only noted, in address space
        // reserved for it (no other test's views land there).
        let hole = reserve_low(16 * K64, mem::MEM_RESERVE);
        let at = hole as usize;
        title_memory_view(at, 2 * K64, 91, 0);
        title_memory_view(at + 2 * K64, 2 * K64, 91, 2 * K64 as u64);
        title_memory_view(at + 4 * K64, K64, 92, 0);
        assert_eq!(constants_wanted(at as u64, 4 * K64 as u64), Ok(()));
        assert!(constants_wanted(at as u64, 5 * K64 as u64).unwrap_err().contains("several places or sections"));
        assert!(constants_wanted(at as u64, 6 * K64 as u64).unwrap_err().contains("holes"));
        assert!(constants_wanted((at + 8 * K64) as u64, K64 as u64).unwrap_err().contains("not view memory"));
        views_gone(at, 5 * K64);
        // SAFETY: the reservation above.
        unsafe { mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE) };
    }

    /// `bytes` of address space below 4 GiB, reserved with `flags`
    /// (`MEM_RESERVE`, and `MEM_RESERVE_PLACEHOLDER` for views).
    fn reserve_low(bytes: usize, flags: u32) -> *mut u8 {
        let mut low = mem::MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: std::ptr::null_mut(),
            HighestEndingAddress: (LOW - 1) as *mut c_void,
            Alignment: 0,
        };
        let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut low).cast();
        // SAFETY: a reservation of the caller's; the parameter lives
        // through the call.
        let hole = unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            mem::VirtualAlloc2(process, std::ptr::null(), bytes, flags, mem::PAGE_NOACCESS, &mut parameter, 1)
        }
        .cast::<u8>();
        assert!(!hole.is_null(), "{}", std::io::Error::last_os_error());
        assert!((hole as u64) + bytes as u64 <= LOW);
        hole
    }

    /// The tests that count the constants heap's regions, one at a time.
    static CONSTANTS_TESTS: Mutex<()> = Mutex::new(());

    /// The constants heap's own call on the software adapter: a reserved
    /// section below 4 GiB, mapped as `xmem` maps physical pages (two views
    /// of consecutive pages in turn, committed), and a title buffer in it
    /// that begins off the 64 KiB lines. It is placed in a heap opened on a
    /// view of ours: the card reads the title's bytes across both views,
    /// also those the CPU writes afterwards with no call between; a copy
    /// and a shader's store through a root unordered view land at the
    /// title's address; a second buffer inside is placed in the same
    /// region; the title can unmap its own views while the heap stands;
    /// private memory opens nothing; a remap forgets the region.
    #[test]
    fn warp_the_constants_heap_is_read_and_written_in_place_through_a_view_of_ours() {
        let _alone = CONSTANTS_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _warp = crate::test_warp::hold();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        // SAFETY: all handles, placeholders, views, and private allocations
        // below are created, bounded, and cleaned up within this test.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
            let section = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE, 0, 8 * K64 as u32, std::ptr::null());
            assert!(!section.is_null());
            let hole = reserve_low(8 * K64, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER);
            mem::VirtualFree(hole.cast(), 3 * K64, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
            let mut views = Vec::new();
            for (page, n) in [(0usize, 3usize), (3, 5)] {
                let view = mem::MapViewOfFile3(section, process, hole.add(page * K64).cast(), (page * K64) as u64, n * K64, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
                assert!(!mem::VirtualAlloc(view.Value, n * K64, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
                title_memory_view(view.Value as usize, n * K64, section as usize, (page * K64) as u64);
                views.push(view);
            }
            let base = hole as u64;
            assert_eq!(cover(base as usize, 8 * K64), Cover::Run(section as usize, 0));
            let (start, len) = (base + K64 as u64 + 0x40, 5 * K64 as u64);
            let regions = || REGIONS.lock().unwrap().len();
            let before = regions();
            // Under the least size: nothing opened, the host not asked.
            assert!(constants_place(&device, start, len, 64 << 20, true).unwrap().is_none());
            assert_eq!(regions(), before);
            // A title buffer in its pages has a copy already: turned down.
            assert_eq!(constants_place(&device, start, len, K64 as u64, false).err().map(|e| e.0), Some(6));
            assert_eq!(regions(), before);
            let placed = constants_place(&device, start, len, K64 as u64, true).unwrap_or_else(|e| panic!("not placed: {e:?}")).expect("placed");
            assert_eq!(regions(), before + 1);
            assert_eq!(placed.bias, 0x40);
            assert_eq!(placed.gpu, placed.buffer.GetGPUVirtualAddress() + 0x40);
            let mut rig = Rig::new(&device).unwrap();
            fill(start as *mut u8, len as usize, 11);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(same(start as *const u8, &got), "the card reads the title's bytes across both views");
            fill(start as *mut u8, len as usize, 97);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(same(start as *const u8, &got), "and what the CPU wrote afterwards, with no call between");
            rig.store(&placed.buffer, placed.bias + 3 * K64 as u64, &[0x5a; 256]).unwrap();
            assert!(same((start + 3 * K64 as u64) as *const u8, &[0x5a; 256]), "the card's copy lands at the title's address");
            (start as *mut [u32; 3]).write_unaligned([40, 2, 0]);
            rig.shade(placed.gpu).unwrap();
            assert_eq!((start as *const [u32; 3]).read_unaligned()[2], 42, "a shader's store lands at the title's address");
            // A buffer inside: the same region, whatever its size.
            let inside = constants_place(&device, base + 6 * K64 as u64, 100, u64::MAX, false).unwrap().expect("placed in the region");
            assert_eq!(regions(), before + 1, "one region");
            assert_eq!(inside.bias, 0);
            // Private memory: turned down, nothing opened.
            let private = mem::VirtualAlloc(std::ptr::null(), 4 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert_eq!(constants_place(&device, private as u64, 4 * K64 as u64, K64 as u64, true).err().map(|e| e.0), Some(3));
            assert_eq!(regions(), before + 1);
            mem::VirtualFree(private, 0, mem::MEM_RELEASE);
            // The title's own views are free while the heap stands.
            for view in views {
                assert!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0, "the title's view unmapped under the heap");
            }
            views_gone(base as usize, 8 * K64);
            // The card still writes the section's pages: a view mapped
            // afterwards shows it.
            rig.store(&placed.buffer, placed.bias, &[0xc3; 64]).unwrap();
            let other = mem::MapViewOfFile(section, mem::FILE_MAP_READ, 0, 0, 2 * K64);
            assert!(!other.Value.is_null());
            assert!(same((other.Value as usize + K64 + 0x40) as *const u8, &[0xc3; 64]), "the heap is the section's pages, not the title's view");
            mem::UnmapViewOfFile(other);
            // The title maps other pages there: the region is forgotten.
            constants_forget(base, 8 * K64 as u64);
            assert_eq!(regions(), before);
            drop((placed, inside));
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            mem::VirtualFree(hole.add(3 * K64).cast(), 0, mem::MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// VIcky: the constants heap as `VICTORY_PAGE_PLACE=1` lays it out, on
    /// the software adapter. The title maps a buffer's pages one call each,
    /// in an order of its own. As allocated (`xmem`'s `make_pages`), the
    /// pages' places in their section follow the allocation, not the
    /// addresses: scattered, turned down. Placed at their first mapping,
    /// each page lies in the one section of placement below 4 GiB at the
    /// offset its address names: whatever the order of the calls, the
    /// buffer is one run of that section, its region opens on a view of
    /// ours, and the card reads and writes the title's bytes in place.
    #[test]
    fn warp_the_constants_heap_placed_at_its_addresses_is_one_run_in_place() {
        let _alone = CONSTANTS_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _warp = crate::test_warp::hold();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        const N: usize = 8;
        // The order of the title's calls, and the allocation's places.
        let order = [5usize, 2, 7, 0, 3, 6, 1, 4];
        // SAFETY: all file mappings, placeholders, and views below are
        // created, bounded, and cleaned up within this test.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
            // `xmem`'s section of placement below 4 GiB: 4 GiB, reserved.
            let low = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE, 1, 0, std::ptr::null());
            assert!(!low.is_null(), "{}", std::io::Error::last_os_error());
            // An allocation's own section, as without the placement.
            let allocated = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE, 0, (N * K64) as u32, std::ptr::null());
            assert!(!allocated.is_null());
            // One page a call, as `xmem`'s `map`: split the placeholder,
            // map the page's section there, commit, tell the census.
            let map = |hole: *mut u8, k: usize, section: windows_sys::Win32::Foundation::HANDLE, offset: usize| {
                let at = hole.add(k * K64);
                mem::VirtualFree(at.cast(), K64, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
                let view = mem::MapViewOfFile3(section, process, at.cast(), offset as u64, K64, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert_eq!(view.Value, at.cast(), "{}", std::io::Error::last_os_error());
                assert!(!mem::VirtualAlloc(view.Value, K64, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
                title_memory_view(at as usize, K64, section as usize, offset as u64);
                view
            };
            let regions = || REGIONS.lock().unwrap().len();
            let before = regions();

            // As allocated: page k of the buffer is the allocation's page
            // `order[k]`, mapped in the calls' order.
            let scattered = reserve_low(N * K64, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER);
            let mut views = Vec::new();
            for &k in &order {
                views.push(map(scattered, k, allocated, order[k] * K64));
            }
            assert_eq!(cover(scattered as usize, N * K64), Cover::Scattered);
            let refused = constants_place(&device, scattered as u64, (N * K64) as u64, K64 as u64, true).err();
            assert_eq!(refused.as_ref().map(|e| e.0), Some(3));
            assert!(refused.unwrap().1.contains("several places"), "turned down as scattered");
            assert_eq!(regions(), before);

            // Placed: the same calls, each page at the offset its address
            // names in the section below 4 GiB.
            let hole = reserve_low(N * K64, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER);
            for &k in &order {
                views.push(map(hole, k, low, hole as usize + k * K64));
            }
            let base = hole as u64;
            assert_eq!(cover(hole as usize, N * K64), Cover::Run(low as usize, base), "one run of the section");
            let (start, len) = (base + 0x100, (N * K64) as u64 - 0x100);
            let placed = constants_place(&device, start, len, K64 as u64, true).unwrap_or_else(|e| panic!("not placed: {e:?}")).expect("placed");
            assert_eq!(regions(), before + 1);
            assert_eq!(placed.bias, 0x100);
            let mut rig = Rig::new(&device).unwrap();
            fill(start as *mut u8, len as usize, 23);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(same(start as *const u8, &got), "the card reads the title's bytes across the eight calls' views");
            rig.store(&placed.buffer, placed.bias + 5 * K64 as u64 - 64, &[0x3c; 128]).unwrap();
            assert!(same((start + 5 * K64 as u64 - 64) as *const u8, &[0x3c; 128]), "the card's copy over two views lands at the title's address");
            (start as *mut [u32; 3]).write_unaligned([40, 2, 0]);
            rig.shade(placed.gpu).unwrap();
            assert_eq!((start as *const [u32; 3]).read_unaligned()[2], 42, "a shader's store lands at the title's address");
            // A title buffer inside it: the same region.
            let inside = constants_place(&device, base + 3 * K64 as u64, 4096, u64::MAX, false).unwrap().expect("placed in the region");
            assert_eq!(regions(), before + 1);

            // The title maps other pages there: the region is forgotten.
            drop(rig);
            constants_forget(base, (N * K64) as u64);
            assert_eq!(regions(), before);
            drop((placed, inside));
            for view in views {
                mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER);
            }
            for hole in [scattered, hole] {
                views_gone(hole as usize, N * K64);
                for k in 0..N {
                    mem::VirtualFree(hole.add(k * K64).cast(), 0, mem::MEM_RELEASE);
                }
            }
            windows_sys::Win32::Foundation::CloseHandle(allocated);
            windows_sys::Win32::Foundation::CloseHandle(low);
        }
    }

    /// The placement's line names the constants heap's state: a copy with
    /// the switch off.
    #[test]
    fn the_placement_line_names_the_constants_heap() {
        if std::env::var_os("VICTORY_INPLACE_CONSTANTS").is_none() {
            assert_eq!(constants_result(), "a copy (VICTORY_INPLACE_CONSTANTS off)");
        }
    }

    /// The census names each kind of memory.
    #[test]
    fn census_tells_private_memory_from_views() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as u64;
            let view = 0x7_8000_0000u64;
            title_memory_view(view as usize, 2 * K64, 5, 0);
            title_memory_view(view as usize + 2 * K64, K64, 5, 9 * K64 as u64);
            let lines = census_of(&[(base, 2 * K64 as u64, false), (base + 4 * K64 as u64, K64 as u64, true), (view, K64 as u64, true), (view, 3 * K64 as u64, false)]);
            let text = lines.join("\n");
            assert!(text.contains("census, title buffers: 2 of"), "{text}");
            assert!(text.contains("census,   private, committed whole (a part can be opened): 1 of"), "{text}");
            assert!(text.contains("census,   view memory, scattered pages: 1 of"), "{text}");
            assert!(text.contains("census,   view memory, one run of a section (one placed buffer): 1 of"), "{text}");
            views_gone(view as usize, 3 * K64);
            mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }

    /// Sections alike are one census line, a lone one keeps its own words,
    /// and a closed section leaves the census.
    #[test]
    fn census_counts_sections_alike() {
        // Handles no section has: numbers of the test's own, never opened.
        let small = [0x5EC0_0001usize, 0x5EC0_0005, 0x5EC0_0009];
        for &section in &small {
            title_memory_section(section, 2 << 20, false);
        }
        title_memory_section(0x5EC0_000D, 6000 << 20, false);
        let text = census_of(&[]).join("\n");
        assert!(text.contains("census, 3 sections of 2 MB each, reserved: refused as a heap"), "{text}");
        assert!(text.contains("census, a section of 6000 MB, reserved"), "{text}");
        for section in small.into_iter().chain([0x5EC0_000D]) {
            title_memory_section_closed(section);
        }
        let text = census_of(&[]).join("\n");
        assert!(!text.contains("sections of 2 MB each") && !text.contains("6000 MB"), "{text}");
    }

    /// A section the runtime closes takes our own view of it along: the
    /// view is unmapped (it would keep the section's pages alive) and the
    /// section forgotten, before its handle's number can come round again.
    #[test]
    fn a_closed_section_lets_our_own_view_of_it_go() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        let bytes = 4 * K64;
        // SAFETY: a section and a view of the test's own; the title's view
        // is told gone before it is unmapped.
        unsafe {
            let handle = mem::CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, bytes as u32, std::ptr::null());
            assert!(!handle.is_null());
            let section = handle as usize;
            title_memory_section(section, bytes as u64, true);
            let title = mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(title, 0);
            title_memory_view(title, bytes, section, 0);
            let alias = mem::MapViewOfFile(handle, mem::FILE_MAP_READ, 0, K64 as u32, K64).Value as usize;
            assert_ne!(alias, 0);
            title_memory_view(alias, K64, section, K64 as u64);
            let page = title + K64;
            std::ptr::write_bytes(page as *mut u8, 0x91, K64);
            let mut old = 0;
            assert_ne!(mem::VirtualProtect(page as *mut c_void, K64, mem::PAGE_READONLY, &mut old), 0);

            // Only the supplied runs may change, and both views must see
            // those writes even though the title address is read-only.
            let data: Vec<u8> = (0..48 * 1024u32).map(|i| (i * 7 + 3) as u8).collect();
            let runs = [(1, 40 * 1024 + 9), (42 * 1024 + 2, 127)];
            let other_pages = (0..1000).find_map(|_| write_own(page + 13, &data, &runs)).expect("stored through our own view");
            assert_eq!(other_pages, vec![alias / K64]);
            let mut expected = vec![0x91; K64];
            for (a, n) in runs {
                expected[13 + a..13 + a + n].copy_from_slice(&data[a..a + n]);
            }
            assert_eq!(std::slice::from_raw_parts(page as *const u8, K64), expected);
            assert_eq!(std::slice::from_raw_parts(alias as *const u8, K64), expected);
            let own = OWN.lock().unwrap().as_ref().and_then(|own| own.get(&section)?.as_ref().map(|view| view.base));
            let own = own.expect("our own view of the section");
            views_gone(alias, K64);
            mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: alias as *mut c_void });
            views_gone(title, bytes);
            mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: title as *mut c_void });
            title_memory_section_closed(section);
            assert!(!views().sections.contains_key(&section));
            assert!(OWN.lock().unwrap().as_ref().is_none_or(|own| !own.contains_key(&section)));
            let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(mem::VirtualQuery(own as *const c_void, &mut info, size_of_val(&info)), 0);
            assert_eq!(info.State, mem::MEM_FREE, "our own view is unmapped");
            CloseHandle(handle);
        }
    }
}
