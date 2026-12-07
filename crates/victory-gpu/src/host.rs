//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

// 4.21 (PR #1302): the benchmark's stage counters. `benchstage`, not `framelog` -- in this
// tree `framelog` is VIcky's structural-stage-0 module, which the merge brought in.
use crate::benchstage::{self, GpuTiming, Stage};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// The float-scene-target resolve pass into the 8-bit swap chain
    /// ([`crate::hdrpresent`]), made on first use. `None` if the device refused it.
    hdr: OnceLock<Option<crate::hdrpresent::HdrPresent>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<Vec<(u64, Retired)>> = Mutex::new(Vec::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
struct Retired(#[allow(dead_code)] Box<dyn std::any::Any>);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((now_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 6 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `VICTORY_SWEEP=0` keeps everything, as before.
fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    // Lot 4's copy-queue pull, if asked for (`VICTORY_LOT4_PROBE`).
    crate::lot4::device::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let began = std::time::Instant::now();
    // Under memory pressure, the host's spare buffers go at once and the
    // pools keep none for a while (`VICTORY_ENTRY_TRIM`, world entry).
    crate::entrymem::trim();
    let trimmed = began.elapsed();
    crate::pipeline::trim_library();
    let libraries = began.elapsed();
    crate::shadow::let_go_idle();
    let shadows = began.elapsed();
    crate::texture::let_go_idle();
    let stagings = began.elapsed();
    crate::resource::let_go_idle();
    let all = began.elapsed();
    let all_us = all.as_micros() as u64;
    SWEEP_STATS[0].fetch_add(1, Ordering::Relaxed);
    SWEEP_STATS[1].fetch_add(all_us, Ordering::Relaxed);
    SWEEP_STATS[2].fetch_max(all_us, Ordering::Relaxed);
    if all.as_millis() >= 10 {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        tracing::info!(
            "the 1 Hz sweep held a submission {:.1} ms (frame {}): {:.1} entry-trim, {:.1} library, {:.1} windows, {:.1} stagings, {:.1} textures",
            ms(all),
            crate::frame::current(),
            ms(trimmed),
            ms(libraries - trimmed),
            ms(shadows - libraries),
            ms(stagings - shadows),
            ms(all - stagings),
        );
    }
}

static SWEEP_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(crate) fn sweep_line(frames: f64) {
    let calls = SWEEP_STATS[0].swap(0, Ordering::Relaxed);
    let total_us = SWEEP_STATS[1].swap(0, Ordering::Relaxed);
    let max_us = SWEEP_STATS[2].swap(0, Ordering::Relaxed);
    #[cfg(windows)]
    let [looked, went] = [
        crate::resource::SWEEP_LOOKED[0].swap(0, Ordering::Relaxed),
        crate::resource::SWEEP_LOOKED[1].swap(0, Ordering::Relaxed),
    ];
    #[cfg(not(windows))]
    let [looked, went] = [0u64, 0u64];
    if calls > 0 {
        tracing::info!(
            "the 1 Hz sweep, since the last line: {calls} sweeps, {:.2} ms in all ({:.2} ms/frame, longest {:.2} ms); \
             texture walk looked at {looked} ({went} let go)",
            total_us as f64 / 1e3,
            total_us as f64 / 1e3 / frames.max(1.0),
            max_us as f64 / 1e3,
        );
    }
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    let started = STARTED.load(Ordering::Acquire);
    if started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        // VIcky (`VICTORY_SUBMIT_LANES`): to the reaper after the next send.
        if lanes::drops_later() {
            lanes::hold(Retired(Box::new(object)));
            return;
        }
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((started, Retired(Box::new(object))));
}

/// Submissions started and finished so far ([`STARTED`], [`FINISHED`]): a
/// heap map's pool slot given back while submission n may run is handed
/// out again once n has finished (`descriptor::slot_map`), as [`retire`]
/// drops objects.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// Drops what waited for submissions up to `finished`.
fn bury(finished: u64) {
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            return;
        }
        let (done, keep) = std::mem::take(&mut *retired)
            .into_iter()
            .partition(|(at, _)| *at <= finished);
        *retired = keep;
        done
    };
    crate::reaper::dispose(done);
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    // Sweeps also go to the log as they happen: the trail is only said at
    // a loss, and the driver's errors in the system's event log (run 224's
    // first fell inside a sweep of 4,711 host textures) need the sweeps of
    // clean runs beside them.
    if entry.2.starts_with("sweep:") {
        tracing::info!("{}", entry.2);
    }
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
fn format_submission_phase(doing: u64, started: u64, finished: u64) -> String {
    let on_card = started.saturating_sub(finished);
    let flight = match on_card {
        0 => "nothing of ours was running on the card".to_owned(),
        1 => "1 submission running on the card".to_owned(),
        n => format!("{n} submissions running on the card"),
    };
    match doing {
        0 => format!("between submissions ({flight})"),
        1 => format!("preparing a submission ({flight})"),
        2 => format!("waiting for the card to run a submission ({flight})"),
        _ => format!("copying back what a submission wrote ({flight})"),
    }
}

pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let started = STARTED.load(Ordering::Relaxed);
    let finished = FINISHED.load(Ordering::Relaxed);
    let phase = format_submission_phase(SUBMITTING[0].load(Ordering::Relaxed), started, finished);
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {started} finished {finished}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !trail_on() || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Adds to [`SUBMISSION_US`] and to the frame log's totals.
fn submission_us(i: usize, us: u64) {
    SUBMISSION_US[i].fetch_add(us, Ordering::Relaxed);
    crate::framelog::add([crate::framelog::T::PrepareUs, crate::framelog::T::CardWaitUs][i], us);
    if i == 0 {
        crate::framelog::add(crate::framelog::T::Submissions, 1);
        lanes::prepared(us);
    }
}

/// Adds to [`PREPARING`]'s copies (time, bytes) and to the frame log's totals.
fn preparing(i: usize, n: u64) {
    PREPARING[i].fetch_add(n, Ordering::Relaxed);
    // VIcky (`VICTORY_TABLES_LEFT`): the copies' time by its phase.
    if i == 0 {
        crate::descriptor::left::copies_us(n as i64);
    }
    crate::framelog::add([crate::framelog::T::CopyUs, crate::framelog::T::CopyBytes][i], n);
}

/// Phase 4.3: microseconds inside the copy-back timer, by step. Counting only --
/// the timer at the two `copy_back(0, ...)` sites wraps `declared_writes`,
/// `card_back` and `hand_back` together, and nothing else says which step
/// dominates the total latency.
/// 0 declared_writes, 1 card_back, 2 hand_back,
/// 3 select (pieces chosen before the fetch),
/// 4 merge (the loop after the fetch landed),
/// 5 unassigned,
/// 6 fetch_build (building and sending the copy list),
/// 7 fetch_wait (the card wait, which now also calls `stood()`).
pub(crate) static BACK_SPLIT: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Adds to [`BACK_SPLIT`]: 0 declared_writes, 1 card_back, 2 hand_back, 3 steps.
pub(crate) fn back_split(i: usize, n: u64) {
    BACK_SPLIT[i].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`BACK_SPLIT`] per frame over `frames`, logged with the frame account.
/// Counting only: says which step of the copy-back timer costs what.
#[cfg(feature = "diagnostics")]
pub(crate) fn back_split_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let s: Vec<u64> = BACK_SPLIT.iter().map(|c| c.swap(0, Relaxed)).collect();
    // Logged even when all are zero: "never called" and "called and
    // free" must be told apart, or a missing attribution looks like a cheap one.
    let per = frames.max(1.0);
    let ms = |i: usize| s[i] as f64 / 1000.0 / per;
    // Phase 4.3d: the merge's stretches, from `shadow::merge_stats()`.
    let m = crate::shadow::merge_stats();
    let mper = frames.max(1.0);
    tracing::info!(
        "copy-back split per frame (Phase 4.3/4.3b): declared_writes {:.2} ms, card_back {:.2} ms, \
         hand_back {:.2} ms | card_back inside: select {:.2} ms, fetch_build {:.2} ms, fetch_wait {:.2} ms, merge {:.2} ms",
        ms(0),
        ms(1),
        ms(2),
        ms(3),
        ms(6),
        ms(7),
        ms(4),
    );
    tracing::info!(
        "merge stretches per frame (Phase 4.3d): {:.0} stretches, {:.1} MB in them, {:.2} ms in merge_piece, \
         {:.2} ms in both_runs, {:.1} MB in stretches that differed; {:.2} us per stretch, {:.0} bytes per stretch; \
         per piece: first_difference {:.2} ms, last_difference {:.2} ms, skip search {:.2} ms, \
         read_into {:.2} ms, card_merge_relay_as total {:.2} ms",
        m[0] as f64 / mper,
        m[1] as f64 / 1e6 / mper,
        m[2] as f64 / 1000.0 / mper,
        m[4] as f64 / 1000.0 / mper,
        m[3] as f64 / 1e6 / mper,
        m[2] as f64 / m[0].max(1) as f64,
        m[1] as f64 / m[0].max(1) as f64,
        m[5] as f64 / 1000.0 / mper,
        m[6] as f64 / 1000.0 / mper,
        m[7] as f64 / 1000.0 / mper,
        m[8] as f64 / 1000.0 / mper,
        m[9] as f64 / 1000.0 / mper,
    );
    crate::shadow::writeback_line(frames);
}

/// Adds to [`COPY_BACK`] and to the frame log's totals.
fn copy_back(i: usize, n: u64) {
    COPY_BACK[i].fetch_add(n, Ordering::Relaxed);
    crate::framelog::add([crate::framelog::T::CopyBackUs, crate::framelog::T::CopyBackBytes][i], n);
    // VIcky (`crate::fence::sent`): bytes the title could have read stale,
    // told that the frame was done before they were back.
    #[cfg(feature = "diagnostics")]
    if i == 1 && n > 0 && crate::fence::ahead() {
        crate::fence::pace::landed_ahead(n, 0);
    }
}

/// A bottom-of-pipe write of a flight that has landed. VIcky
/// (`crate::fence::sent`): counted if a fence's value was published ahead
/// meanwhile (the title could have read the value before it).
fn landed_write(at: usize, what: crate::queue::Written, bytes: usize, #[cfg(feature = "diagnostics")] submission: u64) {
    #[cfg(feature = "diagnostics")]
    if crate::fence::ahead() {
        crate::fence::pace::landed_ahead(0, 1);
    }
    what.write(at as *mut u8, bytes);
    #[cfg(feature = "diagnostics")]
    crate::wait_trace::write("landed", submission, 0, at, what, bytes);
}

/// Adds to [`CARD_CLOCK_US`] and, for the card's idle times, to the frame
/// log's totals.
fn card_clock_us(i: usize, us: u64) {
    CARD_CLOCK_US[i].fetch_add(us, Ordering::Relaxed);
    match i {
        0 => crate::framelog::add(crate::framelog::T::CardIdleUs, us),
        1 => crate::framelog::add(crate::framelog::T::CardIdleBehindUs, us),
        _ => {}
    }
}

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// [`worked`] for the panel ([`host::panel`], diagnostics).
#[cfg(feature = "diagnostics")]
pub(super) fn draw_worked() -> u64 {
    worked()
}

/// Draws and dispatches dropped, read without taking, for the panel
/// ([`host::panel`], diagnostics).
#[cfg(feature = "diagnostics")]
pub(super) fn draw_dropped() -> u64 {
    crate::draw::dropped_total()
}

/// The recording threads' time in list calls so far, for the panel
/// ([`host::panel`], diagnostics).
#[cfg(feature = "diagnostics")]
pub(super) fn draw_recorded() -> u64 {
    crate::copystat::total(crate::copystat::C::RecordNs)
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    card_clock_us(2, since.elapsed().as_micros() as u64);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] = [0, 1, 2].map(|i| {
        let stage = (i == 0).then_some(Stage::CardIdle);
        benchstage::reset_interval(&CARD_CLOCK_US[i], stage) as f64 / 1000.0 / frames
    });
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Unretired portion of the counters mirrored into the benchmark totals.
pub(crate) fn bench_interval(stage: Stage) -> u64 {
    let counter = match stage {
        Stage::Prepare => &SUBMISSION_US[0],
        Stage::CardWait => &SUBMISSION_US[1],
        Stage::CardIdle => &CARD_CLOCK_US[0],
        Stage::Copy => &PREPARING[0],
        Stage::CopyBack => &COPY_BACK[0],
        _ => return 0,
    };
    counter.load(Ordering::Relaxed)
}

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            crate::bench::on_device_removed();
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// Returns the existing host without opening the device for shader translation.
pub(crate) fn host_if_made() -> Option<&'static Host> {
    HOST.get().and_then(Option::as_ref)
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

fn create() -> windows::core::Result<Host> {
    crate::drvwatch::start();
    crate::spread::start();
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug =
            cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DEBUG").is_some();
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if std::env::var_os("VICTORY_D3D12_GBV").is_some()
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_on() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_WARP").is_some() {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        // Prime static samplers before anything else can populate the driver's table.
        crate::pipeline::samplers::prime(&device);
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host wave lanes");
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        tracing::info!("host D3D12 device ready");
        let host = Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            hdr: OnceLock::new(),
            adapter,
        };
        // Lot 4's device probe, once, if asked for (`VICTORY_LOT4_PROBE`):
        // queues, heaps and children of its own; it never calls `host()`.
        if crate::lot4::device::on() {
            crate::lot4::device::p0(&host.device, host.video_memory_groups());
        }
        Ok(host)
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 8 << 20;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    // Commit an island inside the long hole skipped by the first copy.
                    let middle = N / 2;
                    let at = base.add(middle);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[middle..middle + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                #[cfg(feature = "diagnostics")]
                {
                    let mut routes = crate::shadow::population::Mapped::default();
                    super::copy_mapped_measured(out.as_mut_ptr().add(27), base.add(27), N - 54, &mut routes);
                    let zero = expected[27..N - 27].iter().filter(|&&v| v == 0).count();
                    assert_eq!(routes.sparse_zero_bytes, zero);
                    assert_eq!(routes.kernel_bytes + routes.sparse_bytes, N - 54);
                    assert_eq!((routes.direct_bytes, routes.kernel_failed, routes.sparse_calls), (0, 1, 1));
                    assert!(routes.sparse_reads_failed < (N / 4096 / 2) as u64,
                            "long holes should not need page-by-page reads: {routes:?}");
                }
                #[cfg(not(feature = "diagnostics"))]
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    allocator: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
    list6: Option<ID3D12GraphicsCommandList6>,
    #[cfg(feature = "diagnostics")]
    pub(crate) wait_timing: crate::wait_trace::ListTiming,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse, std::hash::BuildHasherDefault<FastListHasher>>>,
    /// Fast flag set whenever any [`TwinUse`] in `twins` has `writing == true`.
    twins_writing: AtomicBool,
    /// The list that runs those transitions just before this one, made
    /// when the list first has such transitions ([`lazy_prelude`]).
    prelude: OnceLock<Option<Prelude>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: Mutex<std::collections::BTreeSet<String>>,
    /// Host PSO raw pointers already retained and named in this recording.
    seen_psos: Mutex<std::collections::HashSet<usize, std::hash::BuildHasherDefault<FastListHasher>>>,
    /// Monotonic epoch bumped whenever texture states, twins, or refreshed
    /// buffer barriers change in this list (`VICTORY_READY_ONCE`).
    epoch: AtomicU64,
    /// Bumped only when `deferred.refreshed` is cleared (`reset`, `defer_copy`, `defer`).
    refresh_epoch: AtomicU64,
    /// Bumped only when `states` inserts or transitions a texture (`reset`, `transition_copy`, `settle`).
    state_epoch: AtomicU64,
    /// Unique monotonic identifier of this open recording of the list.
    recording_id: AtomicU64,
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// The buffers of `crate::indirect::window_check`, made at its first use.
    window_check: OnceLock<Option<crate::indirect::WindowCheck>>,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The pair of timestamps its run is timed with since its last reset
    /// (`crate::cardmeter`), or none.
    meter: AtomicU32,
    /// With `crate::cardmeter::pipelines`: the pair of the pipeline bound
    /// last, open until the next one is bound or the list closes.
    pipeline_meter: AtomicU32,
    /// Whether the title needs this list's BVH size results on the CPU.
    bvh_sizes: AtomicBool,
    /// Fast flag mirroring `gather.lock().closed` so post-dispatch indirect
    /// draws do not lock `gather` 6k+ times/frame only to find it closed.
    gather_closed: AtomicBool,
    heap_buffers_used: AtomicBool,
    is_closed: AtomicBool,
    cleared_after_run: AtomicBool,
    /// The records its draws read from slots that its prelude fills
    /// (`crate::indirect::gather`).
    gather: Mutex<Gather>,
    /// VIcky (`VICTORY_HEAP_SYNC_AT_SUBMIT`, `crate::descriptor::at_submit`):
    /// the stamp of the title's last hand-over of the list, raised by the
    /// waits its queue passed before it was taken; 0 for a list of ours.
    pub(crate) handed: std::sync::atomic::AtomicU64,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: Mutex<Vec<Note>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// What a list gathers for its prelude to clamp (`crate::indirect::gather`).
#[derive(Default)]
struct Gather {
    /// Something recorded in the list may write arguments: no record is
    /// gathered from here on (the ones gathered before are read before
    /// the list runs, which is before that).
    closed: bool,
    /// One set per argument buffer, kind and stride.
    sets: Vec<crate::indirect::GatherSet>,
    /// The budget words the gathered records are charged to.
    budget: Option<ID3D12Resource>,
    /// Scratch buffers of earlier recordings, kept for the next sets.
    spare: Vec<ID3D12Resource>,
}

/// The most argument buffers a list gathers from.
const GATHER_SETS: usize = 8;

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

#[derive(Default, Clone, Copy)]
pub(crate) struct FastListHasher(u64);
pub(crate) type FxHashMap<K, V> =
    std::collections::HashMap<K, V, std::hash::BuildHasherDefault<FastListHasher>>;
pub(crate) type FxHashSet<K> =
    std::collections::HashSet<K, std::hash::BuildHasherDefault<FastListHasher>>;
impl std::hash::Hasher for FastListHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

fn next_list_epoch() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn next_recording_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn next_refresh_epoch() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn next_state_epoch() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy)]
struct TlsRefreshed {
    ref_ep: u64,
    shadow_ptr: usize,
    address: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct TlsTexState {
    state_ep: u64,
    tex_ep: u64,
    resource: usize,
    wanted: u32,
}

thread_local! {
    static TLS_REFRESHED: std::cell::Cell<[TlsRefreshed; 256]> =
        const { std::cell::Cell::new([TlsRefreshed {
            ref_ep: 0,
            shadow_ptr: 0,
            address: 0,
            len: 0,
        }; 256]) };
    static TLS_TEX_STATE: std::cell::Cell<[TlsTexState; 256]> =
        const { std::cell::Cell::new([TlsTexState {
            state_ep: 0,
            tex_ep: 0,
            resource: 0,
            wanted: 0,
        }; 256]) };
}
type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
    std::hash::BuildHasherDefault<FastListHasher>,
>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("a shader of ours: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: it is for a list that
/// records nothing of the title's after it.
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some()
    })
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The words of a list's budget buffer the clamp writes: the budget, the
/// mesh records' notes (2), the dispatch records' (13: counts and the
/// programs noted, `crate::indirect::note_budget_words`).
const BUDGET_WORDS: usize = 3 + crate::indirect::DISPATCH_WORDS;

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CARD_BUDGET").is_none_or(|v| v != "0"))
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_TIMING").is_some())
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if dred_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping and its host GPU address.
struct Chunk {
    _buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }

    /// Takes everything kept and returns `(bytes, items)` so callers may dispose off-thread.
    fn take_all(&mut self) -> (u64, Vec<(T, u64)>) {
        let bytes = self.bytes;
        self.bytes = 0;
        (bytes, std::mem::take(&mut self.kept))
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data) = host.upload_buffer(size, upmakers::Maker::ListScratch)?;
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        _buffer: buffer,
        data: data as usize,
        gpu,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let allow_pool = scratch_pool();
        for (chunk, size) in chunks {
            let back = if allow_pool {
                spare.give(chunk, size, SPARE_MOST)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    if !freed.is_empty() {
        crate::reaper::dispose_away(freed, |_| {});
    }
}

/// Lets go of the scratch chunks no list holds (`VICTORY_ENTRY_TRIM`, under
/// memory pressure at world entry), disposing of their D3D12 upload buffers on
/// the reaper thread so `victory-submit` never stalls in WDDM teardown.
pub(crate) fn let_go_spare_chunks() -> u64 {
    let (n, bytes, taken) = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let n = spare.kept.len() as u64;
        let (bytes, taken) = spare.take_all();
        (n, bytes, taken)
    };
    ALIVE[1].fetch_sub(n, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(n, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    if !taken.is_empty() {
        crate::reaper::dispose_away(taken, |_| {});
    }
    bytes
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
    /// The fetch inside flights ([`inflight_fetch`]), if it is on and was
    /// made.
    inflight: Option<CardInflight>,
    /// VIcky: [`CARD_PATCH`]'s root signature and pipeline, with
    /// `crate::shadow::dense_patch_asked`, if they were made.
    patch: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
}

/// What the fetch inside flights needs ([`inflight_fetch`], [`CARD_FETCH`]).
struct CardInflight {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// PC memory, mapped (buffer, mapping, bytes): dword 0 the counter of
    /// tickets, then one dword per dword of `CardWork::differs`, the entry
    /// of that piece.
    table: (ID3D12Resource, usize, u64),
    /// PC memory, mapped (buffer, mapping, slots of [`INFLIGHT_SLOT`]
    /// bytes): where the pieces come down.
    fetched: (ID3D12Resource, usize, u32),
    /// Every ticket below it belongs to a landed flight: its slot may be
    /// written over. Raised by the thread that lands flights; read when a
    /// compare's list is recorded (an older value only gives fewer slots).
    landed: u32,
    /// What fetches the old way brought (copy, offsets, and the highest
    /// send whose lists were surely on the queue ahead of the fetch: its
    /// order of the queue less one). A flight sent at or before that ran
    /// ahead of the fetch, so the CPU's side holds those bytes as the card
    /// had them after the flight, or newer: the flight's own slot is older
    /// there and is not merged there. Dropped once every flight sent up to
    /// it has landed.
    brought: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one thread per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, 1 where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pieces) return;
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu);
    [loop]
    for (uint at = lo; at < hi; at += 16u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        differs.Store(out_at + id.x * 4u, any(h != hashes.Load4(piece * 16u)) ? 1u : 0u);
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// VIcky (`crate::shadow::dense_patch`): a page's masked patch on a copy in
/// the card's memory, one thread per 4-byte word of its window: where the
/// mask has bytes, `copy = (copy & ~mask) | (title & mask)`; words with
/// none are left alone. `src` holds the window's title words, then its
/// mask words (`crate::shadow::PatchPage::fill`).
pub(crate) const CARD_PATCH: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Window : register(b0) {
    uint first;  // the window's first byte in the copy (a multiple of 4)
    uint words;  // its words
};
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer copy : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= words) return;
    uint mask = src.Load((words + id.x) * 4u);
    if (mask == 0u) return;
    uint at = first + id.x * 4u;
    copy.Store(at, (copy.Load(at) & ~mask) | (src.Load(id.x * 4u) & mask));
}
"#;

/// Whether the host made [`CARD_PATCH`]'s pipeline (`Host::make_card_work`,
/// with `crate::shadow::dense_patch_asked`).
static CARD_PATCH_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// [`CARD_PATCH_READY`].
pub(crate) fn card_patch_ready() -> bool {
    CARD_PATCH_READY.load(Ordering::Relaxed)
}

/// [`CARD_PATCH`]'s root signature and pipeline on `device`.
fn make_card_patch(device: &ID3D12Device) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    let code = compile(CARD_PATCH, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
    // SAFETY: the shader's own bytes; the root signature is inside it.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        Ok((root, pso))
    }
}

/// One page's patch ([`CARD_PATCH`]) as recorded: the card's address of
/// what it reads (the title words; the mask words follow them), its
/// window (first byte in the copy, words) and, with the check
/// ([`patch_check`]), the buffer in the PC's memory the window comes down
/// to, as it was before the patch (first half) and after it.
struct PatchPass {
    src: u64,
    first: u32,
    words: u32,
    check: Option<ID3D12Resource>,
}

/// Records `passes` on `buffer`, a copy's card side that nothing of `list`
/// touched yet (in the common state, as at the start of every list: a
/// buffer's state decays to it), and leaves it in the copy destination
/// state, for the copies of changed ranges that follow. With checks, the
/// windows come down before and after the patches.
///
/// # Safety
/// An open list; live buffers; `src` addresses whose words outlive the
/// list's run; windows inside `buffer`.
unsafe fn record_card_patches(
    list: &ID3D12GraphicsCommandList,
    root: &ID3D12RootSignature,
    pso: &ID3D12PipelineState,
    buffer: &ID3D12Resource,
    passes: &[PatchPass],
) {
    let uav_barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    let checked = passes.iter().any(|p| p.check.is_some());
    let down = |half: u64| {
        for p in passes {
            if let Some(check) = &p.check {
                let bytes = u64::from(p.words) * 4;
                // SAFETY: as the function's.
                unsafe { list.CopyBufferRegion(check, half * bytes, buffer, u64::from(p.first), bytes) };
            }
        }
    };
    // SAFETY: as the function's.
    unsafe {
        if checked {
            list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            down(0);
            list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        } else {
            list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        list.SetComputeRootSignature(root);
        list.SetPipelineState(pso);
        list.SetComputeRootUnorderedAccessView(2, buffer.GetGPUVirtualAddress());
        // Two windows may share a word (pages next to each other in a copy
        // not on a 4-byte line, two parts of a page): the later pass reads
        // it after the earlier one wrote it.
        let mut open: Vec<(u32, u32)> = Vec::new();
        for p in passes {
            let window = (p.first, p.first + 4 * p.words);
            if open.iter().any(|w| w.0 < window.1 && window.0 < w.1) {
                list.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                open.clear();
            }
            open.push(window);
            let constants = [p.first, p.words];
            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, p.src);
            list.Dispatch(p.words.div_ceil(64), 1, 1);
        }
        list.ResourceBarrier(std::slice::from_ref(&uav_barrier));
        if checked {
            list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            down(1);
            list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
        } else {
            list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
    }
}

/// Diagnostics: whether one patched page in 16 ([`CARD_PATCH`]) comes down
/// before and after its patch, to be compared when its submission has run
/// (`VICTORY_DENSE_PAGE_PATCH_CHECK=1`): the masked bytes must be the
/// title's as `merge_under_writes` read them, the others as they were.
fn patch_check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var("VICTORY_DENSE_PAGE_PATCH_CHECK").is_ok_and(|v| v.trim() == "1")
    })
}

/// A page [`patch_check`] looks at once its submission has run: the copy
/// (for the line), the window's first byte, what went up (title words,
/// then mask words) and where the window came down to ([`PatchPass`]).
struct PatchCheck {
    copy: (u64, u64),
    first: usize,
    up: Vec<u8>,
    down: (ID3D12Resource, usize),
}

/// [`patch_check`], since the last frame-rate line: pages looked at, masked
/// bytes that were not the title's, other bytes the patch changed.
static PATCH_CHECKED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`patch_check`], since the start: wrong bytes, and pages with any.
static PATCH_WRONG_ALL: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`CARD_PATCH`] in `Host::card_before`, since the last frame-rate line:
/// passes recorded, and bytes of title words and masks put up for them.
static PATCH_SENT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compares `check`'s window as it came down before and after the patch
/// with what went up: (masked bytes not the title's, other bytes changed).
fn patch_compared(check: &PatchCheck) -> (u64, u64) {
    let bytes = check.up.len() / 2;
    // SAFETY: the mapping holds both halves; the list that wrote them has
    // run (its submission was waited for or landed).
    let down = unsafe { std::slice::from_raw_parts(check.down.1 as *const u8, 2 * bytes) };
    let (before, after) = down.split_at(bytes);
    let (title, mask) = check.up.split_at(bytes);
    let mut wrong = (0, 0);
    for i in 0..bytes {
        if mask[i] != 0 {
            wrong.0 += u64::from(after[i] != title[i]);
        } else {
            wrong.1 += u64::from(after[i] != before[i]);
        }
    }
    wrong
}

/// [`patch_compared`] for the checks of a plan whose submission has run:
/// counted, and said where a byte is wrong (the first 16 pages, then one in
/// 256).
fn patch_checks_done(checks: Vec<PatchCheck>) {
    for check in checks {
        let (masked, other) = patch_compared(&check);
        PATCH_CHECKED[0].fetch_add(1, Ordering::Relaxed);
        PATCH_CHECKED[1].fetch_add(masked, Ordering::Relaxed);
        PATCH_CHECKED[2].fetch_add(other, Ordering::Relaxed);
        if masked + other == 0 {
            continue;
        }
        PATCH_WRONG_ALL[0].fetch_add(masked + other, Ordering::Relaxed);
        let n = PATCH_WRONG_ALL[1].fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_multiple_of(256) {
            tracing::warn!(
                "a page patched on the card (VICTORY_DENSE_PAGE_PATCH_CHECK) came down wrong: copy at {:#x}+{:#x}, window at offset \
                 {:#x} ({} bytes), {masked} masked bytes not the title's, {other} other bytes changed; {n} such pages since the start",
                check.copy.0,
                check.copy.1,
                check.first,
                check.up.len() / 2,
            );
        }
    }
}

/// Whether the pieces a flight's compare flags come down to the PC inside
/// the flight itself (`VICTORY_CARD_FETCH_INFLIGHT=1`; off by default, and
/// only with [`relay`]).
///
/// With the relay the thread that lands flights fetched the flagged pieces
/// with a list of its own on the host's queue, the one the submitting
/// thread keeps filling: the fetch ran behind every flight sent meanwhile.
/// Measured on an RTX 3070 Laptop: 140.9 ms a frame of that thread waiting
/// for fetches, for 63 pieces (3.2 MB) in about five fetches, some 28 ms a
/// fetch spent queued behind newer flights; and the submitting thread
/// waited 81.7 ms a frame in "title memory read" settles for that thread.
///
/// With the switch the compare's list does the fetch: right behind the
/// compare, [`CARD_FETCH`] copies each piece it flagged into a slot of a
/// buffer in the PC's memory ([`CardInflight`]), so when the flight's fence
/// is reached its bytes are there, and the landing merges them
/// (`Shadow::card_merge_relay`) with no list, signal or wait of its own.
/// The merge's "fetched after" is the flight's own send number
/// (`CardPlan::sent_as`): see [`Host::relay_card_back`] for why that is
/// exact and when a landing falls back to the old fetch.
fn inflight_fetch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_CARD_FETCH_INFLIGHT").is_some_and(|v| v == "1"))
}

/// The bytes of the PC's memory pieces fetched inside flights go to
/// ([`inflight_fetch`]; `VICTORY_CARD_FETCH_INFLIGHT_MB`, 64): 1,024 slots
/// ([`inflight_slots`]). A flight whose flagged pieces find no free slot
/// lands the old way.
fn inflight_fetch_bytes() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_FETCH_INFLIGHT_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64).max(1) << 20
    })
}

/// A slot of [`CARD_FETCH`]: a 64 KiB piece as the compare cuts it, widened
/// to 16 bytes at both ends (one more 16-byte step where the copy does not
/// start at a multiple of 16 in its piece).
pub(crate) const INFLIGHT_SLOT: u64 = (64 << 10) + 16;

/// The slots for `bytes` asked of [`inflight_fetch_bytes`]: one per 64 KiB,
/// rounded down to a power of two (at least 1, at most 2^15: the shader's
/// byte offsets into the slots are 32-bit), so that
/// `ticket % slots` runs on without a jump when the 32-bit ticket wraps
/// (2^32 is a multiple of it; with 1,023 slots it would jump by 4 and two
/// tickets in the air could share a slot). The buffer is `slots` times
/// [`INFLIGHT_SLOT`], a little over `bytes`.
pub(crate) fn inflight_slots(bytes: u64) -> u32 {
    let wanted = (bytes >> 16).clamp(1, 1 << 15);
    1u32 << (63 - wanted.leading_zeros())
}

/// [`CARD_FETCH`]'s table entry for a piece the compare did not flag.
pub(crate) const INFLIGHT_NONE: u32 = 0xffff_ffff;

/// Where piece `i` of `span` starts in its [`CARD_FETCH`] slot, as an
/// offset of the copy: the compare's lower bound of the piece, widened down
/// to 16 bytes (`CARD_COMPARE`, before clamping to the declared range).
/// What `Shadow::card_piece` gives for the piece lies at or above it, and
/// within [`INFLIGHT_SLOT`] of it.
pub(crate) fn inflight_piece_from(span: &crate::shadow::CardSpan, i: u32) -> usize {
    let lo = (span.first + i) as usize * 65536;
    let lo = lo.saturating_sub(span.skew as usize);
    lo & !15
}

/// Whether the ticket `k` of [`CARD_FETCH`]'s counter gets a slot, with
/// every ticket below `floor` landed and `slots` slots: the slot is
/// `k % slots`. The tickets of flights still in the air are at or above
/// `floor` (they are taken in the queue's order and flights land in that
/// order), so two that get a slot are fewer than `slots` apart and never
/// share one. The arithmetic of the shader, for the tests.
pub(crate) fn inflight_gets_slot(k: u32, floor: u32, slots: u32) -> bool {
    k.wrapping_sub(floor) < slots
}

/// The fetch inside a flight ([`inflight_fetch`]), run in the compare's list
/// right behind the compare of a declared range (a UAV barrier between):
/// one group per piece (looping where a range has more than 65,535); where
/// `differs` flags the piece, its first thread takes a ticket of the
/// counter (`table`'s dword 0) and, if [`inflight_gets_slot`], the group
/// copies the piece, cut and widened as the compare hashes it, into slot
/// `ticket % slots` of `fetched`. Every piece's entry in `table` (dword 1 +
/// its dword in `differs`) is written: the ticket, also one that got no
/// slot (the landing repeats the test with the plan's `landed`), or
/// [`INFLIGHT_NONE`].
pub(crate) const CARD_FETCH: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2)"
#define SLOT 65552u
#define NONE 0xffffffffu
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint landed;   // every ticket below it is landed
    uint slots;    // slots of `fetched`
    uint groups;   // groups dispatched
};
ByteAddressBuffer now : register(t0);
RWByteAddressBuffer differs : register(u0);
RWByteAddressBuffer table : register(u1);
RWByteAddressBuffer fetched : register(u2);
groupshared uint ticket;
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    [loop]
    for (uint i = group.x; i < pieces; i += groups) {
        if (t == 0u) {
            uint entry = NONE;
            if (differs.Load(out_at + i * 4u) != 0u) {
                uint k;
                table.InterlockedAdd(0, 1u, k);
                entry = k;
            }
            table.Store(4u + out_at + i * 4u, entry);
            ticket = entry;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = ticket;
        GroupMemoryBarrierWithGroupSync();
        if (k != NONE && (k - landed) < slots) {
            uint piece = first + i;
            uint lo = piece * 65536u;
            lo = lo > skew ? lo - skew : 0u;
            uint hi = min((piece + 1u) * 65536u - skew, size);
            lo = lo & ~15u;
            hi = (hi + 15u) & ~15u;
            uint into = (k % slots) * SLOT;
            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                fetched.Store4(into + (at - lo), now.Load4(at));
            }
        }
    }
}
"#;

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists, and no timing so far names them: each walks its 64 KiB pieces
/// 16 bytes at a time, 4,096 steps one after the other, so a pass takes
/// the time of one piece however few its pieces are. Run 102 sent up 514
/// ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
///
/// `VICTORY_CARD_REHASH_RUNS=alt`: twenty seconds with, twenty without, in
/// turn, each change said in the log: one run then measures both on the
/// same scene (the card meter's "send-and-hash lists" in the frame log).
/// Runs 105-110 found no change in the frame, but the card was not the
/// frame's limit then.
fn rehash_runs() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: OnceLock<u8> = OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_CARD_REHASH_RUNS").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            let joined = (now_us() / 20_000_000) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(joined), Ordering::Relaxed) != u8::from(joined) {
                tracing::info!(
                    "card rehash passes from now (VICTORY_CARD_REHASH_RUNS=alt): {}",
                    if joined { "JOINED, one pass a run of touching pieces" } else { "one pass a range sent up, as usual" }
                );
            }
            joined
        }
    }
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each.
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`], the number of this plan's send of changed ranges
    /// (`QUEUE_ORDER`); else 0.
    sent_as: u64,
    /// Whether the compare's list fetches the flagged pieces itself
    /// ([`inflight_fetch`]): every compared range has its [`CARD_FETCH`].
    inflight: bool,
    /// The `CardInflight::landed` its [`CARD_FETCH`] was told: which of its
    /// tickets got a slot ([`inflight_gets_slot`]).
    inflight_landed: u32,
    /// VIcky ([`CARD_PATCH`]): the upload chunks its patches read, given
    /// back by `Host::card_done`, and the patches to look at then
    /// ([`patch_check`]).
    patch_chunks: Vec<(Chunk, u64)>,
    // Kept until the flight's fence has completed.
    _owned_upload: Option<OwnedUpload>,
    patch_checks: Vec<PatchCheck>,
    /// VIcky (`VICTORY_CARD_SYNC_BATCH=check`, [`cardsync`]): the order its
    /// send-and-hash list was recorded in (true: three steps), for the
    /// check's counts of its compare.
    order: Option<bool>,
}

fn gpu_readonly_found(plan: &CardPlan, differs: &[u32]) {
    if !crate::shadow::gpu_ro_looked_at() {
        return;
    }
    let checking = crate::shadow::gpu_ro_check();
    static WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    for r in plan.ranges.iter().filter(|r| r.compared) {
        let (base, len) = r.shadow.span();
        for p in 0..r.span.pieces {
            if !differs.get((r.at + p) as usize).is_some_and(|&d| d != 0) {
                continue;
            }
            let (from, to) = r.shadow.card_piece(&r.span, p);
            let at = base + from as u64;
            let n = (to - from) as u64;
            if crate::shadow::overlaps_gpu_readonly(at, n) {
                if !checking {
                    if !crate::shadow::within_gpu_readonly(at, n) {
                        crate::shadow::gpu_ro_guard_straddle();
                        continue;
                    }
                    if crate::shadow::gpu_ro_guard_trip() {
                        tracing::warn!(
                            piece = format_args!("{at:#x}..{:#x}", at + n),
                            declared = format_args!("{:#x}..{:#x}", r.declared.0, r.declared.1),
                            copy = format_args!("{base:#x}+{len:#x}"),
                            "VICTORY_GPU_RO_GUARD: a range kept whole changed wholly inside read-only GPU memory: \
                             the skip of such memory is off for the rest of the run"
                        );
                    }
                    return;
                }
                crate::shadow::GPU_RO_CHECK_STATS[2].fetch_add(1, Ordering::Relaxed);
                let hit = WARNED.fetch_add(1, Ordering::Relaxed) + 1;
                if hit <= 16 || hit.is_power_of_two() {
                    tracing::warn!(
                        hit,
                        piece = format_args!("{at:#x}..{:#x}", at + n),
                        declared = format_args!("{:#x}..{:#x}", r.declared.0, r.declared.1),
                        copy = format_args!("{base:#x}+{len:#x}"),
                        "VICTORY_GPU_RO_CHECK: the compare found changed bytes in memory with a read-only GPU protection"
                    );
                }
            }
        }
    }
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory.
    Fill(usize, usize, usize),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// VIcky: [`Step::Host`] work on the state of one staging buffer (by
    /// address), after its refresh ([`lanes`]).
    TextureHost(usize, Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
    /// VIcky (`VICTORY_HEAP_PASS_BESIDE=1`): where the pass over the heap's
    /// buffer views, running beside (`crate::draw::heap_pass`), recorded
    /// its refreshes in place. They take its place once it has ended,
    /// before anything reads the steps ([`HostList::join_heap_passes`]).
    HeapPass(std::sync::Arc<crate::draw::heap_pass::Pending>),
    /// Diagnostics (`VICTORY_BVH_INPUT_CHECK=1`, [`inspect`]): work that
    /// reads a copy once its refresh is done and writes nothing.
    #[cfg(feature = "diagnostics")]
    Inspect(std::sync::Arc<crate::shadow::Shadow>, Box<dyn Fn() + Send>),
}

#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, Debug)]
enum DeferredKind {
    Copy, Fill, RefreshQueue, TitleWork, HostWork, GpuWrite, Texture, HeapPass, Prelude,
    TextureHost, Inspect,
}

#[cfg(feature = "diagnostics")]
impl DeferredKind {
    const ALL: [Self; 11] = [
        Self::Copy, Self::Fill, Self::RefreshQueue, Self::TitleWork, Self::HostWork,
        Self::GpuWrite, Self::Texture, Self::HeapPass, Self::Prelude, Self::TextureHost,
        Self::Inspect,
    ];

    fn of(step: &Step) -> Self {
        match step {
            Step::Copy(..) => Self::Copy,
            Step::Fill(..) => Self::Fill,
            Step::Refresh(..) => Self::RefreshQueue,
            Step::Run(..) => Self::TitleWork,
            Step::Host(..) => Self::HostWork,
            Step::GpuWrite(..) => Self::GpuWrite,
            Step::Texture(..) => Self::Texture,
            Step::HeapPass(..) => Self::HeapPass,
            Step::TextureHost(..) => Self::TextureHost,
            Step::Inspect(..) => Self::Inspect,
        }
    }
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct StepCost {
    count: u64,
    total_ns: u64,
    max_ns: u64,
    max_start_ns: u64,
    max_list: usize,
}

/// 4.20: records one deferred step's time and kind on the submit timeline when it goes.
#[cfg(feature = "diagnostics")]
struct StepMark<'a> {
    tl: &'a mut crate::timeline::Submission,
    kind: usize,
    start: std::time::Instant,
}

#[cfg(feature = "diagnostics")]
impl Drop for StepMark<'_> {
    fn drop(&mut self) {
        let ns = self.start.elapsed().as_nanos() as u64;
        self.tl.step(self.kind, ns);
    }
}

#[cfg(feature = "diagnostics")]
struct StepTimer<'a> {
    cost: &'a mut StepCost,
    start: std::time::Instant,
    list: usize,
}

#[cfg(feature = "diagnostics")]
impl Drop for StepTimer<'_> {
    fn drop(&mut self) {
        let ns = self.start.elapsed().as_nanos() as u64;
        self.cost.count += 1;
        self.cost.total_ns += ns;
        if ns > self.cost.max_ns {
            self.cost.max_ns = ns;
            self.cost.max_start_ns = crate::wait_trace::stamp_at(self.start);
            self.cost.max_list = self.list;
        }
    }
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<ID3D12Resource>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<FastListHasher>>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize, std::hash::BuildHasherDefault<FastListHasher>>,
    /// each placed alias view was last copied from in this list.
    texture_aliases: std::collections::HashMap<usize, usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    indirect_readable: usize,
    /// VIcky (`VICTORY_HEAP_PASS_BESIDE=1`): the passes over the heap's
    /// buffer views that must have ended before the list runs: the one
    /// whose step it holds, or the one of the frame its shaders pick from
    /// ([`HostList::after_heap_pass`]).
    heap_passes: Vec<std::sync::Arc<crate::draw::heap_pass::Pending>>,
    /// VIcky (`VICTORY_TABLES_LEFT=check`, `crate::descriptor::left`): the
    /// title slots the list's draws read by an index they compute through
    /// tables read in place (title heap, its first descriptor, slot), and
    /// whether its shaders pick buffers from the whole heap; checked at its
    /// submission (`left::check_submission`).
    left_reads: Vec<(usize, u64, u32)>,
    left_picks: bool,
    /// Pre-compacted summary of `copies` built outside `host.submitted`.
    pub(crate) prep: DeferredPrep,
}

pub(crate) struct DeferredPrep {
    built_for_len: usize,
    last_copy_len: usize,
    pub(crate) refresh_spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(crate) gpu_writes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(crate) blocking_indices: Vec<u32>,
    pub(crate) touches: Vec<front::Touch>,
    pub(crate) part0_unwatched: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(crate) has_title_barrier: bool,
    #[cfg(feature = "diagnostics")]
    pub(crate) walked: front::Walked,
}

impl Default for DeferredPrep {
    fn default() -> Self {
        Self {
            built_for_len: usize::MAX,
            last_copy_len: 0,
            refresh_spans: Vec::new(),
            gpu_writes: Vec::new(),
            blocking_indices: Vec::new(),
            touches: Vec::new(),
            part0_unwatched: Vec::new(),
            has_title_barrier: false,
            #[cfg(feature = "diagnostics")]
            walked: front::Walked::default(),
        }
    }
}

fn last_step_copy_len(copies: &[Step]) -> usize {
    match copies.last() {
        Some(&Step::Copy(_, _, len)) => len,
        _ => 0,
    }
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// Resets `Deferred` in place while retaining its heap capacities across
    /// pooled `HostList` resets.
    fn clear(&mut self) {
        self.copies.clear();
        if !self.uploads.is_empty() || self.upload_bytes != 0 {
            ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
            ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
            self.uploads.clear();
            self.upload_bytes = 0;
        }
        self.kept.clear();
        self.refreshed.clear();
        self.textures.clear();
        self.texture_aliases.clear();
        self.writes.clear();
        self.backs.clear();
        self.back_wanted.clear();
        self.texture_backs.clear();
        self.budget_zeroed = false;
        self.indirect_readable = 0;
        self.heap_passes.clear();
        self.left_reads.clear();
        self.left_picks = false;
        self.prep.built_for_len = usize::MAX;
        self.prep.last_copy_len = 0;
        self.prep.refresh_spans.clear();
        self.prep.gpu_writes.clear();
        self.prep.blocking_indices.clear();
        self.prep.touches.clear();
        self.prep.part0_unwatched.clear();
        self.prep.has_title_barrier = false;
    }

    pub(crate) fn ensure_prep(&mut self) {
        let cur_last = last_step_copy_len(&self.copies);
        if self.prep.built_for_len == self.copies.len() && self.prep.last_copy_len == cur_last {
            return;
        }
        let mut compacted = front::CompactedSteps {
            refresh_spans: std::mem::take(&mut self.prep.refresh_spans),
            gpu_writes: std::mem::take(&mut self.prep.gpu_writes),
            blocking_indices: std::mem::take(&mut self.prep.blocking_indices),
            touches: std::mem::take(&mut self.prep.touches),
            part0_unwatched: std::mem::take(&mut self.prep.part0_unwatched),
            has_title_barrier: false,
            #[cfg(feature = "diagnostics")]
            walked: front::Walked::default(),
        };
        front::compact_steps(&self.copies, &mut compacted);
        self.prep.refresh_spans = compacted.refresh_spans;
        self.prep.gpu_writes = compacted.gpu_writes;
        self.prep.blocking_indices = compacted.blocking_indices;
        self.prep.touches = compacted.touches;
        self.prep.part0_unwatched = compacted.part0_unwatched;
        self.prep.has_title_barrier = compacted.has_title_barrier;
        #[cfg(feature = "diagnostics")]
        {
            self.prep.walked = compacted.walked;
        }
        self.prep.built_for_len = self.copies.len();
        self.prep.last_copy_len = cur_last;
    }
}
impl Drop for Deferred {
    fn drop(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too. (VIcky: with `crate::fence::sent`, a byte put in while
/// a frame-begin value is published ahead stays the title's in title
/// memory either way, the title having been told the flights were done:
/// `crate::shadow`'s `Both::Put`.)
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// Phase 4.1 Stage 1 (`VICTORY_SEND_OWN=1`): snapshots dirty card-copy byte runs
/// into per-submission owned upload chunks during preparation so a later
/// submission's refreshes cannot overwrite them before the send runs.
pub(crate) fn send_own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_some_and(|v| v == "1"))
}

/// Phase 4.1 Stage 2 (`VICTORY_RELAY_COPY=1`): routes relay piece fetches onto
/// `queue2`'s copy queue (`Second::order_done`) so `LINE` flights never depend on
/// direct-queue `QUEUE_ORDER` lock scope.
pub(crate) fn relay_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_COPY").is_some_and(|v| v == "1"))
}

fn split_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_SPLIT").is_some_and(|v| v == "1"))
}

/// Phase 4.1 Stage 3 (`VICTORY_SUBMIT_SPLIT=1`): whether a `late` submission may
/// publish to `LINE` + `SENDS` for `victory-sender` while `victory-submit`
/// prepares the next submission. Requires `relay_exact`, `relay_copy`, `send_own`,
/// and a live `queue2` fetch copy queue.
fn split_send() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !split_asked() {
            return false;
        }
        let ready = relay_exact() && relay_copy() && send_own() && refetch()
            && !inflight_fetch() && crate::queue2::second().is_some_and(|s| s.fetches());
        if !ready {
            tracing::warn!("VICTORY_SUBMIT_SPLIT needs relay stage 2, owned uploads and a live copy-queue fetch lane with refetch");
        }
        ready
    })
}

/// `VICTORY_SEND_OWN`: [takes, bytes, ranges, copy_us].
static SEND_OWN_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// `VICTORY_SUBMIT_SPLIT`: [published, sender_us, sender_low_wait_us, waited_sent_us, inline_fallbacks].
static SPLIT_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(crate) fn split_line(frames: f64) {
    let frames = frames.max(1.0);
    let [takes, bytes, ranges, copy_us] = SEND_OWN_STATS.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    if takes > 0 {
        tracing::info!(
            "owned card-copy sends per frame (VICTORY_SEND_OWN=1): {:.1} takes, {:.2} MB in {:.0} ranges, {:.2} ms copying out",
            takes as f64 / frames,
            bytes as f64 / 1e6 / frames,
            ranges as f64 / frames,
            copy_us as f64 / 1000.0 / frames,
        );
    }
    let [published, sender_us, low_us, waited_us, fallbacks] = SPLIT_STATS.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    if published > 0 || fallbacks > 0 {
        tracing::info!(
            "split submissions per frame (VICTORY_SUBMIT_SPLIT=1): {:.1} published ({:.1} inline), sender {:.2} ms ({:.2} ms waiting on compare ring), sync paths stood {:.2} ms in wait_sent",
            published as f64 / frames,
            fallbacks as f64 / frames,
            sender_us as f64 / 1000.0 / frames,
            low_us as f64 / 1000.0 / frames,
            waited_us as f64 / 1000.0 / frames,
        );
    }
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// [`QUEUE_ORDER`] now: the number of the last send of changed ranges to
/// copies in the card's memory; the next `Host::card_before` takes the
/// number after it.
pub(crate) fn queue_order() -> u64 {
    *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last frame-rate line, with [`inflight_fetch`]: pieces merged
/// from the slots their flights fetched them to, their bytes, landings that
/// went the old way because a plan's pieces overflowed the slots, and
/// landings that fetched the old way (for any reason, overflow too).
static INFLIGHT_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// After a fetch the old way taken with the queue's count at `after`, for
/// plans whose highest send is `landed`: up to which send the notes of
/// sends to card copies may go (`crate::shadow::relay_fetched`).
///
/// Without [`inflight_fetch`] every later merge is of a later fetch, whose
/// count is `after` or more: notes up to `after` are of no use, as before.
/// With it, a flight still in the air, sent before the fetch, merges its
/// own slot with "fetched after" its own send, which may be below `after`:
/// it needs the notes of the sends between, or it takes the title's bytes
/// that went up in them for its shaders' writes and puts its older card
/// bytes over them. (Flights 5, 6, 7 in the air; 5 lands the old way with
/// the count at 7; a title byte went up in send 7 into a piece 6's shaders
/// write; 6 lands from its slot, which holds that byte from before send 7.)
/// So the mark goes only to the landed plans' highest send: every flight
/// still to land was sent after it, and every later fetch the old way
/// takes a count at least that high. (`CardInflight::brought` is another
/// matter: the card's bytes the fetch put in the CPU's side, not the
/// title's.)
pub(crate) fn fallback_fetched_mark(inflight: bool, after: u64, landed: Option<u64>) -> u64 {
    match (inflight, landed) {
        (false, _) => after,
        (true, Some(landed)) => landed.min(after),
        (true, None) => 0,
    }
}

/// The landed mark of [`CARD_FETCH`]'s tickets after ticket `k` landed: one
/// past `k` if that is ahead of `landed`, in wrapping order (tickets in the
/// air are always within 2^31 of the mark), else `landed`.
pub(crate) fn inflight_raise(landed: u32, k: u32) -> u32 {
    let next = k.wrapping_add(1);
    if (next.wrapping_sub(landed) as i32) > 0 { next } else { landed }
}

/// With [`inflight_fetch`], after a landing merged (either way): the tickets
/// these plans' fetches took are landed, and their slots may be written
/// over. Plans land in the line's order and tickets are taken in the
/// queue's (a UAV barrier opens every compare's list), so every ticket of a
/// plan in the air is ahead of these.
///
/// The counter is never reset and wraps after 2^32 tickets: the mark is
/// raised in wrapping order ([`inflight_raise`]), and the slots are a power
/// of two, so `k % slots` runs on across the wrap. shortcut: ticket
/// 0xffff_ffff reads as [`INFLIGHT_NONE`]; a flagged piece that draws it
/// copies nothing and its landing goes the old way, once every 2^32.
fn inflight_tickets_landed(plans: &[&CardPlan]) {
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = work.as_mut() else {
        return;
    };
    let dwords = (work.differs.2 / 4) as usize;
    let Some(inflight) = work.inflight.as_mut() else {
        return;
    };
    // SAFETY: the mapping of the tickets; these plans' fetches have run.
    let table = unsafe { std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords) };
    for plan in plans.iter().filter(|p| p.inflight) {
        for r in plan.ranges.iter().filter(|r| r.compared) {
            for p in 0..r.span.pieces {
                if let Some(&k) = table.get((r.at + p) as usize)
                    && k != INFLIGHT_NONE
                {
                    inflight.landed = inflight_raise(inflight.landed, k);
                }
            }
        }
    }
    // Every flight still to land was sent after these: what fetches the old
    // way brought up to them concerns none of them.
    if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
        inflight.brought.retain(|b| b.3 > last);
    }
}

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<u64>], completed: u64) -> usize {
    line.iter().position(|f| f.is_some_and(|f| f > completed)).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range: all of them
/// flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: impl IntoIterator<Item = ((usize, u32), bool)>) -> std::collections::HashSet<(usize, u32)> {
    flags.into_iter().filter_map(|(piece, flagged)| flagged.then_some(piece)).collect()
}

/// [`relay`], as flights land (`Host::relay_land`, before their pieces are
/// fetched): the pieces their compares flagged (all of a range the card
/// did not compare) are noted on their copies as written by shaders in
/// this frame (`Shadow::card_flagged`, kept with
/// `crate::shadow::dense_tracked`).
///
/// With `crate::shadow::dense_whole`: those the card did compare and
/// found changed, each once, with its plan's send, for the look whether a
/// page sent up whole went over them (`crate::shadow::whole_overwritten`).
fn card_flags_noted(plans: &[(u64, &CardPlan)]) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, u32, u64)> {
    let mut compared = Vec::new();
    let guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = guard.as_ref() else {
        return compared;
    };
    let whole = crate::shadow::dense_whole().is_some();
    // SAFETY: the mapping of the results. The compares of these plans have
    // run, and their dwords are given to no other plan before these are
    // done with (`card_done`).
    let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
    for (_, plan) in plans {
        for r in &plan.ranges {
            for p in 0..r.span.pieces {
                let flag = differs.get((r.at + p) as usize).is_none_or(|&d| d != 0);
                if !r.compared || flag {
                    r.shadow.card_flagged(r.span.first + p);
                }
                if whole && r.compared && flag {
                    compared.push((r.shadow.clone(), r.span.first + p, plan.sent_as));
                }
            }
        }
    }
    drop(guard);
    // A piece under two ranges of a plan, once.
    compared.sort_unstable_by_key(|c| (std::sync::Arc::as_ptr(&c.0) as usize, c.1, c.2));
    compared.dedup_by_key(|c| (std::sync::Arc::as_ptr(&c.0) as usize, c.1, c.2));
    compared
}

/// Whether pieces fetched on a copy queue beside later flights are fetched
/// again when those flights land (`VICTORY_QUEUE2_REFETCH=0`: not, as
/// before; on by default with `VICTORY_QUEUE2` bit 1).
fn refetch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE2_REFETCH").is_none_or(|v| v != "0"))
}

/// With fetches on a copy queue (`crate::queue2`, bit 1): the pieces (copy,
/// piece number) a fetch brought down while later submissions may have been
/// running, each with the number of the last submission started when the
/// fetch had run ([`STARTED`]).
///
/// Such a fetch stands behind the flights being landed and nothing else,
/// so it runs beside whatever was sent after them. A later flight that
/// writes the piece (a buffer cleared and filled again) may be half way
/// through it: the bytes that come down are neither the earlier flight's
/// nor the later one's, and they go into title memory. If the later flight
/// leaves the piece as the earlier one left it (a still scene does, every
/// frame), its own compare finds the stored hash unchanged and flags
/// nothing: title memory kept the half-written bytes until the piece next
/// changed. On the direct queue a fetch only ever sees whole flights.
///
/// So a flight that declared such a piece and had started before the fetch
/// had run fetches it at its own landing whatever its compare says
/// ([`fetched_beside`]); that fetch stands behind the flight, and is noted
/// here in turn if still later flights were in the air. Between the two
/// landings title memory may hold the half-written bytes, as it does on
/// the console, where the title reads the memory the card is writing: what
/// the title is promised is the piece as the flight left it once that
/// flight's fence is signalled, and the landing comes before the signal.
static BESIDE: Mutex<Option<std::collections::HashMap<(usize, u32), u64>>> = Mutex::new(None);

/// Since the last frame-rate line: pieces fetched because an earlier fetch
/// of them ran beside their flight ([`BESIDE`]), and pieces noted there.
static BESIDE_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`BESIDE`]: whether the flight numbered `number` (among the submissions
/// started) must fetch a piece that an earlier landing's fetch brought
/// down when submissions up to `started` had been started: it had started
/// by then, so it may have been writing the piece under that fetch.
fn fetched_beside(started: Option<u64>, number: u64) -> bool {
    started.is_some_and(|started| started >= number)
}

/// [`BESIDE`], after a landing of flights up to number `landed` whose
/// fetch brought `fetched` down while submissions up to `started` had
/// been started: what is noted of the pieces afterwards, and how many were
/// noted now. A note is done with once every submission it names has
/// landed (each fetched the piece again if it declared it); the pieces
/// just fetched are noted if anything later than the flights landed had
/// started.
fn note_beside(noted: &mut std::collections::HashMap<(usize, u32), u64>, fetched: &[(usize, u32)], landed: u64, started: u64) -> u64 {
    noted.retain(|_, upto| *upto > landed);
    if started <= landed {
        return 0;
    }
    for piece in fetched {
        noted.insert(*piece, started);
    }
    fetched.len() as u64
}

#[cfg(test)]
mod relay_tests {
    use super::{fetched_beside, flagged_pieces, landable, note_beside};

    /// A piece fetched on the copy queue while a later flight was in the
    /// air is fetched again by that flight, and by no flight sent after
    /// the fetch had run; the note goes when its flights have landed.
    #[test]
    fn a_piece_fetched_beside_a_later_flight_is_fetched_again_by_it() {
        let mut noted = std::collections::HashMap::new();
        let (a, p) = (0x1000usize, 7u32);
        // Flight 5 lands; its fetch ran while 6 and 7 had started.
        assert_eq!(note_beside(&mut noted, &[(a, p)], 5, 7), 1);
        assert!(fetched_beside(noted.get(&(a, p)).copied(), 6));
        assert!(fetched_beside(noted.get(&(a, p)).copied(), 7));
        // Flight 8 was sent after the fetch had run: its compare decides.
        assert!(!fetched_beside(noted.get(&(a, p)).copied(), 8));
        // Another piece was never noted.
        assert!(!fetched_beside(noted.get(&(a, p + 1)).copied(), 6));
        // Flight 6 lands and fetches it again, with 7 still in the air and
        // nothing newer: the note stays for 7.
        assert_eq!(note_beside(&mut noted, &[(a, p)], 6, 7), 1);
        assert!(fetched_beside(noted.get(&(a, p)).copied(), 7));
        // Flight 7 lands with nothing behind it: nothing is noted any more.
        assert_eq!(note_beside(&mut noted, &[(a, p)], 7, 7), 0);
        assert!(noted.is_empty());
        // A fetch with nothing later in the air notes nothing.
        assert_eq!(note_beside(&mut noted, &[(a, p)], 9, 9), 0);
        assert!(noted.is_empty());
    }

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(&line, 4), 0);
        assert_eq!(landable(&line, 5), 3);
        assert_eq!(landable(&line, 6), 5);
        assert_eq!(landable(&line, u64::MAX), 5);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], 0), 2);
        assert_eq!(landable(&[None, Some(9), None], 8), 1);
        assert_eq!(landable(&[], 3), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], 5), 0);
        assert_eq!(landable(&line[3..], 6), 2);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [((a, 3), true), ((a, 4), false), ((a, 3), false), ((b, 3), false), ((b, 9), true)];
        let fetch = flagged_pieces(flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1)
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// `VICTORY_SIZES_SCOPED=1` waits only for a size-producing submission's own
/// flights; the default (`0`) drains the whole card queue, as before.
///
/// **Measured 2026-12-01 and OFF by default: this does not work.**
/// In comparative runs, the `WHY_WRITES` settle went from **29.6 to 51.4 ms a
/// frame** — longer, not shorter. The
/// drain was never waiting for *its own* flights; it waits for the card to
/// reach them, and the card's queue depth is what sets that wait. "Wait for
/// my flights" and "wait for the whole queue" are the same wait as long as
/// the queue is deep, which it is (9 flights in the air). Kept, switched off,
/// because the ordering argument below is sound and the cost model is not
/// what failed — the premise that the wait was about *whose* flights was.
///
/// Why it was tried. `Host::execute_late` drained every flight in the air on
/// the submitting thread whenever a submission ran `GetBVHCompactedSize`, once
/// a frame, and that was the largest single blocked interval in the frame:
/// 39.4 ms of the submitting thread's 135.8 ms of wall against 53.7 ms of CPU.
fn sizes_scoped() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_SIZES_SCOPED").is_some_and(|v| v == "1");
        tracing::info!(
            on,
            "a size-producing submission waits only for its own flights to land, not for the whole card queue \
             (VICTORY_SIZES_SCOPED=1; measured slower, off by default)"
        );
        on
    });
    *ON
}

/// `[SIZE_FLIGHTS, SIGNALS_ALREADY_LANDED, SIGNALS_DEFERRED_TO_RELAY]`.
static BVH_SIZES_DEFER_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BVH_SIZES_DEFER_LOGGED: AtomicBool = AtomicBool::new(false);

/// `VICTORY_BVH_SIZES_DEFER=1` defers early frame-begin fence publication until
/// `BVH_SIZE_SHADER` flights land on `victory-relay` instead of settling mid-frame
/// inside `Host::execute_late` (opt-in pending live multi-scene confirmation).
fn bvh_sizes_defer() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_BVH_SIZES_DEFER").is_some_and(|v| v == "1");
        if on {
            tracing::info!("BVH compacted-size deferred early fence publication enabled (VICTORY_BVH_SIZES_DEFER=1)");
        }
        on
    });
    *ON
}

pub(crate) fn bvh_sizes_unlanded() -> bool {
    let l = line();
    l.bvh_sizes_until > FINISHED.load(Ordering::Acquire)
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// State taken before later submissions can touch staging bytes or hashes.
#[derive(Default)]
struct CardTake {
    declared: Vec<Declared>,
    declared_had_before: Option<Vec<bool>>,
    sent_as: u64,
    dirty: Vec<Declared>,
    dirty_had_before: Option<Vec<bool>>,
    owned: Option<OwnedUpload>,
    borrows_staging: bool,
    whole: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    passes: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<PatchPass>, Vec<(usize, usize)>)>,
    patch_chunks: Vec<(Chunk, u64)>,
    patch_checks: Vec<PatchCheck>,
}

static OWNED_UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);

struct OwnedUpload {
    chunk: Option<Chunk>,
    size: u64,
}

impl Drop for OwnedUpload {
    fn drop(&mut self) {
        if let Some(chunk) = self.chunk.take() {
            give_chunks(vec![(chunk, self.size)]);
        }
        OWNED_UPLOAD_BYTES.fetch_sub(self.size, Ordering::Relaxed);
    }
}

fn owned_upload_cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_SNAPSHOT_POOL_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256).saturating_mul(1 << 20)
    })
}

struct Handoff {
    number: u64,
    fence: u64,
    flown: bool,
    lists: Vec<Option<ID3D12CommandList>>,
    take: Option<CardTake>,
    sync: Option<crate::descriptor::at_submit::SenderSync>,
}

struct Sent {
    /// Its number among the submissions started.
    number: u64,
    card: Option<CardPlan>,
    timing: Option<GpuTiming>,
    back: Vec<Declared>,
    /// Title-memory ranges written when its shader textures are copied back.
    texture_back_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Phase 4.1 (`VICTORY_SUBMIT_SPLIT=1`): deferred send work for `victory-sender`.
    handoff: Option<Handoff>,
    wait_staging: bool,
}

/// At most two packets waiting in addition to the one being sent.
const MAX_PENDING_SENDS: usize = 2;
static SENDS: Mutex<(std::collections::VecDeque<Handoff>, u64, u64)> =
    Mutex::new((std::collections::VecDeque::new(), 0, 0));
static SENDS_MOVED: std::sync::Condvar = std::sync::Condvar::new();
static EVER_PUBLISHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn publish(handoff: Handoff) {
    static STARTED_SENDER: std::sync::Once = std::sync::Once::new();
    STARTED_SENDER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-sender".into()).spawn(sender) {
            fail(format_args!("no thread to send prepared submissions (VICTORY_SUBMIT_SPLIT): {e}"));
        }
        tracing::info!(
            "submissions are sent by a thread of their own while the next is prepared (VICTORY_SUBMIT_SPLIT=1)"
        );
    });
    EVER_PUBLISHED.store(true, Ordering::Release);
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    while sends.0.len() >= MAX_PENDING_SENDS {
        let waiting = std::time::Instant::now();
        sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
        SPLIT_STATS[3].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    sends.0.push_back(handoff);
    sends.1 += 1;
    drop(sends);
    SENDS_MOVED.notify_all();
}

/// Waits until `victory-sender` has sent every submission published so far.
/// Called by every synchronous/inline queue path before touching `self.queue`.
pub(crate) fn wait_sent() {
    if !EVER_PUBLISHED.load(Ordering::Acquire) {
        return;
    }
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    if sends.1 == sends.2 {
        return;
    }
    let waiting = std::time::Instant::now();
    while sends.1 != sends.2 {
        sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
    }
    SPLIT_STATS[3].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
}

fn sender_wait(done: impl Fn(&Line) -> bool) {
    let mut line = line();
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
}

fn sender() {
    let Some(host) = host() else {
        return;
    };
    crate::framelog::keep_on_fast_cores("victory-sender");
    let mut priority = crate::helpers::Priority::new();
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loop {
            priority.keep();
            let handoff = {
                let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(handoff) = sends.0.pop_front() {
                        break handoff;
                    }
                    sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
                }
            };
            SENDS_MOVED.notify_all();
            host.send_published(handoff);
            SENDS.lock().unwrap_or_else(|e| e.into_inner()).2 += 1;
            SENDS_MOVED.notify_all();
        }
    }));
    if ended.is_err() {
        fail(format_args!("the thread that sends prepared submissions panicked (VICTORY_SUBMIT_SPLIT)"));
    }
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
pub(crate) struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    pub(crate) fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    timing: Option<GpuTiming>,
    back: Vec<Declared>,
    texture_back_ranges: Vec<(usize, usize)>,
}

/// One thing in the line of what waits for the card, in order.
pub(crate) enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

pub(crate) struct Line {
    pub(crate) line: Vec<Late>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined (the readbacks' unless
    /// `VICTORY_TEXTURE_BACK_AHEAD`).
    written: Vec<(usize, usize)>,
    /// The title memory the flights' texture readbacks write, the same way
    /// (`texture_back::reading`).
    texture_written: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    pub(crate) settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// VIcky: the flights in the air or being landed that copy textures
    /// back ([`late_water`]).
    backs: usize,
    /// Highest `Flight::number` among `bvh_sizes` flights queued into `LINE` (`VICTORY_BVH_SIZES_DEFER`).
    bvh_sizes_until: u64,
    /// Frame-begin `(need_number, fence, value)` signals waiting for `FINISHED >= need_number` before `set_early`.
    deferred_early_signals: Vec<(u64, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

impl Line {
    const EMPTY: Self = Self {
        line: Vec::new(),
        written: Vec::new(),
        texture_written: Vec::new(),
        lists: 0,
        target: 0,
        settling: false,
        poke: false,
        landed: Vec::new(),
        in_hand: Vec::new(),
        backs: 0,
        bvh_sizes_until: 0,
        deferred_early_signals: Vec::new(),
    };
}

static LINE: Mutex<Line> = Mutex::new(Line::EMPTY);
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a settle or `victory-relay` landing is currently in progress.
pub(crate) fn settling_now() -> bool {
    line().settling
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
pub(crate) const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    merge_ranges(ranges);
}

/// Joins valid ranges in place, so the next flight reuses their storage
/// (after ScarlettPort fbf382d1).
fn merge_ranges(ranges: &mut Vec<(usize, usize)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, previous| {
        if next.0 <= previous.1 {
            previous.1 = previous.1.max(next.1);
            true
        } else {
            false
        }
    });
}

/// What the flights among `items` may still write in title memory, into
/// `written` and `texture_written` in place (their storage reused): every
/// flight's shader and read-back ranges into `written`, its texture
/// copy-backs' too while `hold` ([`crate::texback::holding`], i.e. unless
/// `VICTORY_TEXTURE_BACK_AHEAD`), and the copy-backs' alone into
/// `texture_written`; both joined. Returns the host lists in the flights.
fn in_the_air(
    items: &[Late],
    hold: bool,
    written: &mut Vec<(usize, usize)>,
    texture_written: &mut Vec<(usize, usize)>,
) -> usize {
    written.clear();
    texture_written.clear();
    let mut lists = 0;
    for item in items {
        if let Late::Run(flight) = item {
            lists += flight.order.len().max(1);
            written.extend(
                flight
                    .back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(flight.texture_back_ranges.iter().copied().filter(|_| hold))
                    .filter(|&(from, to)| from < to),
            );
            texture_written.extend(
                flight
                    .texture_back_ranges
                    .iter()
                    .copied()
                    .filter(|&(from, to)| from < to),
            );
        }
    }
    merge_ranges(written);
    merge_ranges(texture_written);
    lists
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let written = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        line.written.clone()
    };
    let why = blocked_by(&written, runs, true);
    fill_ahead::passed(why.is_none());
    why
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(
    written: &[(usize, usize)],
    runs: &[&HostList],
    count: bool,
) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    for list in runs {
        let mut d = list.deferred();
        if frontwide::prestage_on() {
            d.ensure_prep();
            for &bi in &d.prep.blocking_indices {
                let step_idx = bi as usize;
                let step = &d.copies[step_idx];
                match step {
                    &Step::Copy(dst, src, len) => {
                        if touches(written, src, src + len) || touches(written, dst, dst + len) {
                            if !touches(written, dst, dst + len) && fill_ahead::ahead(src, len, count) {
                                continue;
                            }
                            if count {
                                LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                                #[cfg(feature = "diagnostics")]
                                fill_check::blocked_copy(written, dst, src, len);
                            }
                            return Some(WHY_READ);
                        }
                    }
                    &Step::Fill(_, src, len) => {
                        if touches(written, src, src + len) {
                            if fill_ahead::ahead(src, len, count) {
                                continue;
                            }
                            if count {
                                LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                                #[cfg(feature = "diagnostics")]
                                fill_check::blocked(written, src, len);
                            }
                            return Some(WHY_READ);
                        }
                    }
                    Step::Texture(staging) => {
                        let (at, len) = staging.memory();
                        if touches(written, at, at + len) {
                            if count {
                                LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            }
                            return Some(WHY_READ);
                        }
                    }
                    Step::Run(_) => return Some(WHY_RUN),
                    _ => {}
                }
            }
            continue;
        }
        for step in &d.copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    if touches(written, src, src + len) || touches(written, dst, dst + len) {
                        // A copy that only READS where flights may write is
                        // not waited for either, and checked like a fill
                        // (`fill_ahead`): run 210 looked at 197 such waits
                        // (20,480 bytes out of the 174 MB buffer into a small
                        // buffer of its own, four a frame, 43 to 60 ms a
                        // frame) and neither side had other bytes after
                        // one. A copy INTO such a range still waits.
                        if !touches(written, dst, dst + len) && fill_ahead::ahead(src, len, count) {
                            continue;
                        }
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            fill_check::blocked_copy(written, dst, src, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Fill(_, src, len) => {
                    if touches(written, src, src + len) {
                        // Not waited for, and checked when the flights land
                        // (`fill_ahead`).
                        if fill_ahead::ahead(src, len, count) {
                            continue;
                        }
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            // Which declared range a fill of upload memory
                            // runs into: a range declared wider than what
                            // shaders write makes every frame wait here.
                            #[cfg(feature = "diagnostics")]
                            {
                                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                                if SAID.fetch_add(1, Ordering::Relaxed) < 40
                                    && let Some(&(a, e)) = written.iter().find(|&&(a, e)| a < src + len && e > src)
                                {
                                    tracing::info!(
                                        fill = format_args!("{src:#x}+{len:#x}"),
                                        declared = format_args!("{a:#x}+{:#x}", e - a),
                                        ranges = written.len(),
                                        "late wait: a fill of upload memory reads title memory a flight's shaders may write"
                                    );
                                }
                            }
                            #[cfg(feature = "diagnostics")]
                            fill_check::blocked(written, src, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Run(_) => return Some(WHY_RUN),
                // (A pass beside stands for refreshes: put in their place
                // before this is asked, `HostList::join_heap_passes`.)
                Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(_) | Step::TextureHost(..) | Step::HeapPass(_) => {}
                #[cfg(feature = "diagnostics")]
                Step::Inspect(..) => {}
            }
        }
    }
    None
}

/// Fills of upload memory (a constant buffer a table names, copied into
/// the list's own memory when the list is submitted) that read title memory
/// flights "may write" are no longer waited for; what the flights then
/// write is checked against them, and the first fill that read bytes a
/// flight changed afterwards turns the waiting back on for good.
///
/// Why: a flight declares every range its shaders can store to, and the
/// title has an unordered view over the whole of its 174 MB buffer, whose
/// copy is in the card's memory. Its per-draw constants lie in the same
/// buffer, at new addresses every frame. So the first such fill of a frame
/// waited until those flights had landed: one wait a frame, 56 to 95 ms of
/// the submitting thread standing still (runs 202 and 206; 145 ms while
/// the world loaded in 208), the largest single wait of the frame. Run 208
/// looked at every one of them: 44 fills of 480 bytes, and after the wait
/// the bytes were the same 44 times.
///
/// What it risks, and how it is bounded: a fill that reads bytes a flight
/// in the air is about to change takes the old bytes, and the lists of
/// that one submission draw with them. `wrote` sees it when the flight
/// lands (the bytes going into title memory are compared with the ones
/// there, over every fill that read ahead of them) and from then on fills
/// wait as before. `VICTORY_FILL_WAIT=1`: they wait from the start.
///
/// VIcky (`VICTORY_FILL_LATCH_PIECE=1`; off by default): the latch is kept
/// per 64 KiB piece of title memory instead of for the whole run. A fill
/// that read bytes a flight then changed makes only the fills that read the
/// same piece wait for flights from then on; fills of other pieces go on
/// ahead and keep the check that latched this one, so each piece draws with
/// old bytes at most once, as the whole run did before. Why: the latch
/// tripped six times in the logs on disk, always on the same 8 bytes
/// (0xd6ab9c8c0, far from the title's 174 MB buffer), and from then on
/// every frame waited for the per-draw constants in that buffer (run RT78b:
/// one settle a frame, 27 to 39 ms of the submitting thread). Why 64 KiB:
/// it is the piece fills are already looked up by, a latched piece is one
/// key in a small map, and the waits that followed the latch in those runs
/// were all in other pieces; a narrower latch would let more neighbouring
/// bytes each draw old bytes once before they latch too.
/// `VICTORY_FILL_LATCH_DECAY=<frames>` (by piece only; unset or 0: never):
/// a piece lets go after that many frames in which no fill of it read, or
/// waiting would have read, bytes a flight changed (the fills that wait for
/// a latched piece are checked like the ones that go ahead). By piece, a
/// fill is noted as read ahead only once its submission is known to go
/// without waiting first: before, a fill ahead of a step that waited was
/// noted although it read after the wait, and a flight landed by that wait
/// could trip the latch for a race that never happened (whether the six
/// trips were such is not known).
mod fill_ahead {
    use std::collections::hash_map::Entry;
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};

    /// Fills are looked up by the 64 KiB of title memory they read.
    const PIECE: usize = 1 << 16;
    /// A fill is checked against flights that land this many frames after
    /// it at most (flights are settled at 256 lists in the air, and by
    /// every present that waits).
    const KEEP: u64 = 16;

    /// A flight changed bytes a fill had read ahead of it: fills wait.
    static WAIT: AtomicBool = AtomicBool::new(false);
    /// Since the last frame line: fills that read ahead; landings' writes
    /// that touched one's piece. Since the start: fills that read bytes a
    /// flight then changed. By piece: since the last frame line, fills that
    /// waited for a latched piece and the microseconds those waits took;
    /// since the start, such fills whose bytes a flight then changed (the
    /// wait was needed), pieces let go, latches (a piece latching again
    /// after it was let go counts again), and fills that waited.
    static COUNT: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

    #[derive(Default)]
    struct Piece {
        /// The frame its old fills were last dropped in.
        pruned: u64,
        /// From, to, frame, the number of the last submission started
        /// when it read (the flights in the air then have that number or
        /// a lower one, and only their writes can be ones it missed), and
        /// whether it waited for them (a latched piece) instead.
        fills: Vec<(usize, usize, u64, u64, bool)>,
    }

    /// The lowest submission number among the flights the landing thread
    /// is landing now; 0: not known (a landing by another way), and then
    /// every write counts. (Run 211: a read of frame 1381 was taken for
    /// missed because shaders wrote the same 80 bytes in frame 1397, in a
    /// flight sent sixteen frames after it.)
    static LANDING: AtomicU64 = AtomicU64::new(0);

    pub(super) fn landing(first: u64) {
        LANDING.store(first, Relaxed);
    }

    static READ: Mutex<Option<HashMap<usize, Piece>>> = Mutex::new(None);

    pub(super) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_WAIT").is_none_or(|v| v != "1")) && !WAIT.load(Relaxed)
    }

    /// `VICTORY_FILL_LATCH_PIECE=1`: the latch is per piece ([`Latch`]).
    pub(super) fn by_piece() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_LATCH_PIECE").is_some_and(|v| v == "1"))
    }

    /// `VICTORY_FILL_LATCH_DECAY=<frames>`: how long a piece stays latched
    /// after its last race; 0: for good.
    fn decay() -> u64 {
        static FRAMES: OnceLock<u64> = OnceLock::new();
        *FRAMES.get_or_init(|| {
            std::env::var("VICTORY_FILL_LATCH_DECAY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
        })
    }

    /// The pieces whose fills wait for flights (`VICTORY_FILL_LATCH_PIECE=1`).
    #[derive(Default)]
    pub(super) struct Latch {
        /// A latched piece, and the last frame a fill of it read (or,
        /// waiting, would have read) bytes a flight changed.
        pieces: HashMap<usize, u64>,
        /// Every piece that ever latched.
        ever: HashSet<usize>,
    }

    impl Latch {
        /// Whether a fill of `len` bytes at `src` reads a latched piece in
        /// `frame`, and how many pieces were let go first: with `decay`
        /// (frames; 0: never), a piece whose last race is more than that
        /// old.
        pub(super) fn holds(&mut self, src: usize, len: usize, frame: u64, decay: u64) -> (bool, u64) {
            let (mut held, mut let_go) = (false, 0);
            if len == 0 || self.pieces.is_empty() {
                return (false, 0);
            }
            for piece in src / PIECE..=(src + len - 1) / PIECE {
                let Some(&last) = self.pieces.get(&piece) else { continue };
                if decay != 0 && frame > last.saturating_add(decay) {
                    self.pieces.remove(&piece);
                    let_go += 1;
                    continue;
                }
                held = true;
            }
            (held, let_go)
        }

        /// A flight changed bytes `[from, to)` a fill read (or waited to
        /// read), seen in `frame`: their pieces latch, or stay latched from
        /// `frame` on. The pieces that were not latched, each with whether
        /// it had latched before (and was let go since).
        pub(super) fn race(&mut self, from: usize, to: usize, frame: u64) -> Vec<(usize, bool)> {
            let mut new = Vec::new();
            if from >= to {
                return new;
            }
            for piece in from / PIECE..=(to - 1) / PIECE {
                match self.pieces.entry(piece) {
                    Entry::Occupied(mut o) => *o.get_mut() = (*o.get()).max(frame),
                    Entry::Vacant(v) => {
                        v.insert(frame);
                        new.push((piece, !self.ever.insert(piece)));
                    }
                }
            }
            new
        }
    }

    static LATCH: Mutex<Option<Latch>> = Mutex::new(None);
    /// How many pieces [`LATCH`] holds: none, nothing to look up.
    static LATCHED: AtomicUsize = AtomicUsize::new(0);
    /// The last fill [`ahead`] counted waited for a latched piece: the
    /// submission's wait is timed for it (`blocked_by_latch`).
    static BLOCKED: AtomicBool = AtomicBool::new(false);

    /// Whether a fill of `len` bytes at `src` reads a latched piece now.
    fn held(src: usize, len: usize) -> bool {
        if LATCHED.load(Relaxed) == 0 {
            return false;
        }
        let frame = crate::frame::current();
        let (held, let_go) = {
            let mut latch = LATCH.lock().unwrap_or_else(|e| e.into_inner());
            let latch = latch.get_or_insert_with(Latch::default);
            let r = latch.holds(src, len, frame, decay());
            LATCHED.store(latch.pieces.len(), Relaxed);
            r
        };
        if let_go != 0 {
            let n = COUNT[6].fetch_add(let_go, Relaxed) + let_go;
            if n <= 16 {
                tracing::info!(
                    "fill latch by piece: the 64 KiB at {:#x} goes ahead of flights again in frame {frame}: no fill of it read, or \
                     waiting would have read, bytes a flight changed for VICTORY_FILL_LATCH_DECAY={} frames ({n} pieces let go)",
                    src / PIECE * PIECE,
                    decay()
                );
            }
        }
        held
    }

    /// Whether a fill of `len` bytes at `src` (or a title buffer copy that
    /// only reads there), which reads title memory flights may write, goes
    /// ahead of them; with `count` it is noted, to be checked when they
    /// land. Waiting by piece, it is noted too: whether a flight then
    /// changes its bytes says if the wait was needed, and keeps the piece
    /// latched.
    pub(super) fn ahead(src: usize, len: usize, count: bool) -> bool {
        if !on() {
            return false;
        }
        if by_piece() && held(src, len) {
            if count {
                BLOCKED.store(true, Relaxed);
                COUNT[3].fetch_add(1, Relaxed);
                COUNT[8].fetch_add(1, Relaxed);
                note(&[(src, len)], true);
            }
            return false;
        }
        if count {
            if by_piece() {
                PENDING.lock().unwrap_or_else(|e| e.into_inner()).push((src, len));
            } else {
                note(&[(src, len)], false);
            }
        }
        true
    }

    /// By piece: the fills a pass of [`super::blocked_by`] lets go ahead,
    /// noted only if the submission does not wait ([`passed`]). A fill
    /// before a step that waits reads after the wait, not ahead of the
    /// flights it lands; noted as ahead, a flight that changed its bytes
    /// would latch its piece for a race that did not happen.
    static PENDING: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    /// A pass of [`super::late_blocked`] ended: the submission goes
    /// (`ahead`) or waits first, and is looked at again after the wait.
    pub(super) fn passed(ahead: bool) {
        if !by_piece() {
            return;
        }
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if ahead {
            note(&pending, false);
        }
        pending.clear();
    }

    /// Whether the wait [`super::late_blocked`] just asked for is one for a
    /// latched piece (`VICTORY_FILL_LATCH_PIECE=1`).
    pub(super) fn blocked_by_latch() -> bool {
        BLOCKED.swap(false, Relaxed)
    }

    /// How long that wait took.
    pub(super) fn latch_waited(took: std::time::Duration) {
        COUNT[4].fetch_add(took.as_micros() as u64, Relaxed);
    }

    /// Fills (source, length) read ahead of flights that may write them,
    /// or (`waited`) wait for them because their piece is latched.
    fn note(fills: &[(usize, usize)], waited: bool) {
        if fills.is_empty() {
            return;
        }
        let frame = crate::frame::current();
        let started = super::STARTED.load(Relaxed);
        let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
        let map = read.get_or_insert_with(HashMap::new);
        for &(src, len) in fills {
            if len == 0 {
                continue;
            }
            if !waited {
                COUNT[0].fetch_add(1, Relaxed);
            }
            for piece in src / PIECE..=(src + len - 1) / PIECE {
                let p = map.entry(piece).or_default();
                if p.pruned != frame {
                    p.pruned = frame;
                    p.fills.retain(|f| f.2 + KEEP >= frame);
                }
                p.fills.push((src, src + len, frame, started, waited));
            }
        }
    }

    /// A landing is about to put `new` into title memory at `at`: bytes
    /// shaders wrote, merged into the title's.
    pub(crate) fn wrote(at: usize, new: &[u8]) {
        if new.is_empty() || WAIT.load(Relaxed) {
            return;
        }
        let frame = crate::frame::current();
        let landing = LANDING.load(Relaxed);
        let hits: Vec<(usize, usize, u64, bool)> = {
            let read = READ.lock().unwrap_or_else(|e| e.into_inner());
            let Some(map) = read.as_ref() else { return };
            let end = at + new.len();
            (at / PIECE..=(end - 1) / PIECE)
                .filter_map(|piece| map.get(&piece))
                .flat_map(|p| p.fills.iter().copied())
                .filter(|f| f.0 < end && f.1 > at && f.2 + KEEP >= frame && (landing == 0 || landing <= f.3))
                .map(|f| (f.0, f.1, f.2, f.4))
                .collect()
        };
        if hits.is_empty() {
            return;
        }
        COUNT[1].fetch_add(1, Relaxed);
        let mut now = Vec::new();
        for (from, to, read_in, waited) in hits {
            let (a, b) = (from.max(at), to.min(at + new.len()));
            now.clear();
            now.resize(b - a, 0);
            // Title memory as it is, which is what the fill read unless the
            // title wrote it since; not there: nothing to say.
            if !super::read_into(a as *const u8, &mut now) || now[..] == new[a - at..b - at] {
                continue;
            }
            let first = now.iter().zip(&new[a - at..b - at]).position(|(x, y)| x != y).unwrap_or(0);
            if by_piece() {
                // Every fill is looked at: other pieces may have raced in
                // the same landing. (A fill read ahead of the flights and a
                // fill of the same bytes that waited for them may both be
                // here; each piece is latched once.)
                let (new_pieces, latched, ever) = {
                    let mut latch = LATCH.lock().unwrap_or_else(|e| e.into_inner());
                    let latch = latch.get_or_insert_with(Latch::default);
                    let new_pieces = latch.race(a, b, frame);
                    LATCHED.store(latch.pieces.len(), Relaxed);
                    (new_pieces, latch.pieces.len(), latch.ever.len())
                };
                COUNT[7].fetch_add(new_pieces.len() as u64, Relaxed);
                if waited {
                    COUNT[5].fetch_add(1, Relaxed);
                    continue;
                }
                let n = COUNT[2].fetch_add(1, Relaxed) + 1;
                // Each piece the first time it latches (the first 256), and
                // the first 64 latches of pieces let go before.
                for (piece, again) in new_pieces {
                    let say = if again { COUNT[7].load(Relaxed) <= 64 } else { ever <= 256 };
                    if say {
                        tracing::warn!(
                            "fill latch by piece (VICTORY_FILL_LATCH_PIECE=1): a fill of upload memory read {} bytes at {from:#x} in \
                             frame {read_in} ahead of a flight whose shaders changed them (first at {:#x}, landed in frame {frame}): \
                             the lists of that submission drew with the bytes from before. Fills that read the 64 KiB at {:#x} wait \
                             for flights from here on{}; other pieces go on ahead ({latched} pieces latched; {n} such fills since \
                             the start)",
                            to - from,
                            a + first,
                            piece * PIECE,
                            if again { " (again: it had been let go)" } else { "" }
                        );
                    }
                }
                continue;
            }
            let n = COUNT[2].fetch_add(1, Relaxed) + 1;
            if !WAIT.swap(true, Relaxed) {
                tracing::warn!(
                    "a fill of upload memory read {} bytes at {from:#x} in frame {read_in} ahead of a flight whose shaders changed \
                     them (first at {:#x}, landed in frame {frame}): the lists of that submission drew with the bytes from before. \
                     Fills wait for flights again from here on, as with VICTORY_FILL_WAIT=1 ({n} such fills)",
                    to - from,
                    a + first
                );
            }
            return;
        }
    }

    /// With the frame line.
    pub(super) fn line(frames: f64) {
        let [ahead, looked, waits, waited_us] = [0, 1, 3, 4].map(|i| COUNT[i].swap(0, Relaxed));
        if ahead == 0 && looked == 0 && waits == 0 {
            return;
        }
        let kept = {
            let frame = crate::frame::current();
            let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
            read.as_mut().map_or(0, |map| {
                map.retain(|_, p| {
                    p.fills.retain(|f| f.2 + KEEP >= frame);
                    !p.fills.is_empty()
                });
                map.values().map(|p| p.fills.len()).sum::<usize>()
            })
        };
        let by = if by_piece() {
            let (now, ever) = {
                let latch = LATCH.lock().unwrap_or_else(|e| e.into_inner());
                latch.as_ref().map_or((0, 0), |l| (l.pieces.len(), l.ever.len()))
            };
            format!(
                "; by piece (VICTORY_FILL_LATCH_PIECE=1): {now} pieces of 64 KiB latched ({ever} ever, {} latches, {} let go \
                 after VICTORY_FILL_LATCH_DECAY={} frames); fills that waited for a latched piece: {:.2} per frame, {:.1} ms \
                 per frame, {} since the start, {} of them needed (a flight then changed their bytes)",
                COUNT[7].load(Relaxed),
                COUNT[6].load(Relaxed),
                decay(),
                waits as f64 / frames,
                waited_us as f64 / 1000.0 / frames,
                COUNT[8].load(Relaxed),
                COUNT[5].load(Relaxed)
            )
        } else {
            String::new()
        };
        tracing::info!(
            "fills of upload memory that read title memory flights may write, not waited for (VICTORY_FILL_WAIT=1 waits): {:.1} per \
             frame; {:.1} landings' writes per frame fell in the same 64 KiB as one and were compared with it; fills that read \
             bytes a flight then changed, since the start: {}{}; {kept} fills kept to check{by}",
            ahead as f64 / frames,
            looked as f64 / frames,
            COUNT[2].load(Relaxed),
            if WAIT.load(Relaxed) { " (fills wait again)" } else { "" }
        );
    }

    #[cfg(test)]
    mod tests {
        use super::{Latch, PIECE};

        /// A race latches the piece of the bytes it changed, and only that
        /// piece: fills of other pieces stay ahead; without decay it holds
        /// for good.
        #[test]
        fn a_race_latches_only_its_piece() {
            let mut latch = Latch::default();
            let at = 0xd_6ab9_c8c0usize;
            assert_eq!(latch.holds(at, 8, 2100, 0), (false, 0));
            assert_eq!(latch.race(at, at + 8, 2100), [(at / PIECE, false)]);
            // Racing again in the same piece latches nothing new.
            assert!(latch.race(at + 8, at + 16, 2101).is_empty());
            // Other bytes of the same 64 KiB wait too.
            assert_eq!(latch.holds(at, 8, 2101, 0), (true, 0));
            assert_eq!(latch.holds(at & !(PIECE - 1), 16, 2101, 0), (true, 0));
            // A fill from the piece before that runs into it waits.
            assert_eq!(latch.holds((at & !(PIECE - 1)) - 8, 16, 2101, 0), (true, 0));
            // The pieces around it, and the per-draw constants far away, go
            // on ahead.
            assert_eq!(latch.holds((at & !(PIECE - 1)) - 16, 16, 2101, 0), (false, 0));
            assert_eq!(latch.holds((at | (PIECE - 1)) + 1, 480, 2101, 0), (false, 0));
            assert_eq!(latch.holds(0x1b55_f270, 16, 2101, 0), (false, 0));
            // Nothing read: nothing waits.
            assert_eq!(latch.holds(at, 0, 2101, 0), (false, 0));
            // No decay: still latched much later.
            assert_eq!(latch.holds(at, 8, 1 << 40, 0), (true, 0));
        }

        /// Bytes that straddle two pieces latch both.
        #[test]
        fn a_race_over_two_pieces_latches_both() {
            let mut latch = Latch::default();
            let edge = 0x1_0000_0000usize;
            let new = latch.race(edge - 4, edge + 4, 7);
            assert_eq!(new, [(edge / PIECE - 1, false), (edge / PIECE, false)]);
            assert_eq!(latch.holds(edge - PIECE, 4, 8, 0), (true, 0));
            assert_eq!(latch.holds(edge + PIECE - 4, 4, 8, 0), (true, 0));
            assert_eq!(latch.holds(edge + PIECE, 4, 8, 0), (false, 0));
            // Empty or reversed: nothing.
            assert!(latch.race(edge + 2 * PIECE, edge + 2 * PIECE, 9).is_empty());
            assert!(latch.race(edge + 3 * PIECE, edge + 2 * PIECE, 9).is_empty());
        }

        /// With decay, a piece lets go once it has not raced for that many
        /// frames; a race (or a waited fill whose bytes changed) keeps it;
        /// latching again after it was let go is told apart.
        #[test]
        fn a_latched_piece_lets_go_after_decay_frames_without_a_race() {
            let mut latch = Latch::default();
            let at = 0x40_0000usize;
            latch.race(at, at + 8, 100);
            assert_eq!(latch.holds(at, 8, 150, 50), (true, 0));
            // Raced again (a fill that waited would have read old bytes).
            assert!(latch.race(at, at + 8, 140).is_empty());
            assert_eq!(latch.holds(at, 8, 190, 50), (true, 0));
            // Older frames do not move it back.
            assert!(latch.race(at, at + 8, 120).is_empty());
            assert_eq!(latch.holds(at, 8, 190, 50), (true, 0));
            // Quiet for more than 50 frames: let go, once.
            assert_eq!(latch.holds(at, 8, 191, 50), (false, 1));
            assert_eq!(latch.holds(at, 8, 192, 50), (false, 0));
            // It races again: latched again, known.
            assert_eq!(latch.race(at, at + 8, 300), [(at / PIECE, true)]);
            assert_eq!(latch.holds(at, 8, 301, 50), (true, 0));
            // Another piece that never raced is not touched by the decay.
            let other = at + 4 * PIECE;
            latch.race(other, other + 8, 300);
            assert_eq!(latch.holds(other, 8, 1000, 0), (true, 0));
            assert_eq!(latch.holds(at, 8, 1000, 0), (true, 0));
            assert_eq!(latch.holds(other, 8, 1000, 50), (false, 1));
        }
    }
}

pub(crate) use fill_ahead::wrote as shaders_write;

/// Diagnostics: the fills of upload memory that made a submission wait for
/// flights (`blocked_by`), which one they are, and whether the wait was
/// needed: the bytes the fill reads are kept when it blocks and compared
/// with what it reads once the flights have landed.
///
/// Runs 202 and 206: one such wait a frame, 56 to 95 ms of the submitting
/// thread standing still, the largest single wait of the frame. The ranges
/// flights "may write" are whole views shaders can store to; if the bytes
/// a fill reads never change under the wait, the wait is for nothing.
#[cfg(feature = "diagnostics")]
mod fill_check {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// The fill waited for now: source, length, its bytes when it blocked.
    static PENDING: Mutex<Option<(usize, usize, Vec<u8>)>> = Mutex::new(None);
    /// Fills that blocked by (source page, length): how often.
    static SEEN: Mutex<Vec<(usize, usize, u64)>> = Mutex::new(Vec::new());
    /// Fills checked after their wait; those whose bytes had changed; the
    /// bytes that had.
    static CHECKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    /// A fill of `len` bytes at `src` blocks on `written`.
    pub(super) fn blocked(written: &[(usize, usize)], src: usize, len: usize) {
        let at = written.partition_point(|r| r.1 <= src);
        let touched = written.get(at).copied().unwrap_or((0, 0));
        let key = (src & !0xfff, len);
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let known = seen.iter().position(|s| (s.0, s.1) == key);
        match known {
            Some(k) => seen[k].2 += 1,
            None if seen.len() < 256 => {
                seen.push((key.0, key.1, 1));
                if seen.len() <= 12 {
                    tracing::info!(
                        "a fill of upload memory waits for flights: {len} bytes at {src:#x}; the range shaders may write that it                          touches: {:#x}+{:#x} ({} ranges in the air); frame {}",
                        touched.0,
                        touched.1 - touched.0,
                        written.len(),
                        crate::frame::current()
                    );
                }
            }
            None => {}
        }
        drop(seen);
        let mut bytes = vec![0u8; len.min(1 << 20)];
        if super::read_into(src as *const u8, &mut bytes) {
            *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((src, len, bytes));
        }
    }

    /// The fill of `len` bytes at `src` runs now.
    pub(super) fn runs(src: usize, len: usize) {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if !pending.as_ref().is_some_and(|p| (p.0, p.1) == (src, len)) {
            return;
        }
        let Some((_, _, before)) = pending.take() else { return };
        drop(pending);
        let mut now = vec![0u8; before.len()];
        if !super::read_into(src as *const u8, &mut now) {
            return;
        }
        let differ = before.iter().zip(&now).filter(|(a, b)| a != b).count() as u64;
        let n = CHECKED[0].fetch_add(1, Relaxed) + 1;
        if differ > 0 {
            let bad = CHECKED[1].fetch_add(1, Relaxed) + 1;
            CHECKED[2].fetch_add(differ, Relaxed);
            if bad <= 12 {
                let first = before.iter().zip(&now).position(|(a, b)| a != b).unwrap_or(0);
                tracing::info!(
                    "a fill of upload memory that waited for flights read other bytes after the wait: {differ} of {len} bytes at                      {src:#x} changed, the first at +{first:#x} (check {n}, frame {})",
                    crate::frame::current()
                );
            }
        }
    }

    /// The title buffer copy waited for now: destination, source, length,
    /// the bytes of both when it blocked.
    static PENDING_COPY: Mutex<Option<(usize, usize, usize, Vec<u8>, Vec<u8>)>> = Mutex::new(None);
    /// Copies checked after their wait; those whose source had changed;
    /// those whose destination had.
    static COPIES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    /// Copies that blocked by (source page, destination page, length).
    static SEEN_COPIES: Mutex<Vec<(usize, usize, usize, u64)>> = Mutex::new(Vec::new());

    /// A title buffer copy of `len` bytes from `src` to `dst` blocks on
    /// `written`.
    pub(super) fn blocked_copy(written: &[(usize, usize)], dst: usize, src: usize, len: usize) {
        let by_src = super::touches(written, src, src + len);
        let by_dst = super::touches(written, dst, dst + len);
        let key = (src & !0xfff, dst & !0xfff, len);
        let mut seen = SEEN_COPIES.lock().unwrap_or_else(|e| e.into_inner());
        let known = seen.iter().position(|s| (s.0, s.1, s.2) == key);
        match known {
            Some(k) => seen[k].3 += 1,
            None if seen.len() < 256 => {
                seen.push((key.0, key.1, key.2, 1));
                if seen.len() <= 16 {
                    let range = |at: usize| {
                        let k = written.partition_point(|r| r.1 <= at);
                        written.get(k).copied().unwrap_or((0, 0))
                    };
                    let (s, d) = (range(src), range(dst));
                    tracing::info!(
                        "a title buffer copy waits for flights: {len} bytes from {src:#x} to {dst:#x}; source in a range shaders may                          write: {by_src} ({:#x}+{:#x}); destination: {by_dst} ({:#x}+{:#x}); {} ranges in the air; frame {}",
                        s.0,
                        s.1 - s.0,
                        d.0,
                        d.1 - d.0,
                        written.len(),
                        crate::frame::current()
                    );
                }
            }
            None => {}
        }
        drop(seen);
        let n = len.min(1 << 20);
        let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
        if super::read_into(src as *const u8, &mut a) && super::read_into(dst as *const u8, &mut b) {
            *PENDING_COPY.lock().unwrap_or_else(|e| e.into_inner()) = Some((dst, src, len, a, b));
        }
    }

    /// The title buffer copy runs now.
    pub(super) fn copy_runs(dst: usize, src: usize, len: usize) {
        let mut pending = PENDING_COPY.lock().unwrap_or_else(|e| e.into_inner());
        if !pending.as_ref().is_some_and(|p| (p.0, p.1, p.2) == (dst, src, len)) {
            return;
        }
        let Some((_, _, _, src_before, dst_before)) = pending.take() else { return };
        drop(pending);
        let (mut a, mut b) = (vec![0u8; src_before.len()], vec![0u8; dst_before.len()]);
        if !super::read_into(src as *const u8, &mut a) || !super::read_into(dst as *const u8, &mut b) {
            return;
        }
        let n = COPIES[0].fetch_add(1, Relaxed) + 1;
        let (src_changed, dst_changed) = (a != src_before, b != dst_before);
        if src_changed {
            COPIES[1].fetch_add(1, Relaxed);
        }
        if dst_changed {
            COPIES[2].fetch_add(1, Relaxed);
        }
        if (src_changed || dst_changed) && COPIES[1].load(Relaxed) + COPIES[2].load(Relaxed) <= 16 {
            let differ = |x: &[u8], y: &[u8]| x.iter().zip(y).filter(|(p, q)| p != q).count();
            tracing::info!(
                "a title buffer copy that waited for flights found other bytes after the wait: {len} bytes from {src:#x} to {dst:#x};                  {} source bytes changed, {} destination bytes changed (check {n}, frame {})",
                differ(&a, &src_before),
                differ(&b, &dst_before),
                crate::frame::current()
            );
        }
    }

    /// With the frame line.
    pub(super) fn line() {
        let copies = COPIES[0].load(Relaxed);
        if copies > 0 {
            let seen = SEEN_COPIES.lock().unwrap_or_else(|e| e.into_inner());
            let mut most: Vec<_> = seen.clone();
            most.sort_unstable_by_key(|s| std::cmp::Reverse(s.3));
            let most: Vec<String> =
                most.iter().take(6).map(|s| format!("{:#x}->{:#x}+{:#x} {}x", s.0, s.1, s.2, s.3)).collect();
            tracing::info!(
                "title buffer copies that waited for flights, since the start: {copies} checked after their wait; the source had                  other bytes after it {} times, the destination {} times; {} distinct copies, the most frequent: {}",
                COPIES[1].load(Relaxed),
                COPIES[2].load(Relaxed),
                seen.len(),
                most.join(", ")
            );
        }
        let n = CHECKED[0].load(Relaxed);
        if n == 0 {
            return;
        }
        let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let mut most: Vec<_> = seen.clone();
        most.sort_unstable_by_key(|s| std::cmp::Reverse(s.2));
        let most: Vec<String> = most.iter().take(6).map(|s| format!("{:#x}+{:#x} {}x", s.0, s.1, s.2)).collect();
        tracing::info!(
            "fills of upload memory that waited for flights, since the start: {n} checked after their wait, {} of them read other              bytes than before it ({} bytes in all); {} distinct fills (page, length), the most frequent: {}",
            CHECKED[1].load(Relaxed),
            CHECKED[2].load(Relaxed),
            seen.len(),
            most.join(", ")
        );
    }
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList]) -> bool {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    let mut idx_by_ptr: FxHashMap<usize, usize> = FxHashMap::default();
    for list in runs {
        let mut d = list.deferred();
        if frontwide::prestage_on() {
            d.ensure_prep();
            for (shadow, from, to) in &d.prep.refresh_spans {
                if shadow.writes_pending() {
                    let ptr = Arc::as_ptr(shadow) as usize;
                    match idx_by_ptr.get(&ptr) {
                        Some(&idx) => {
                            let s = &mut spans[idx];
                            (s.1, s.2) = (s.1.min(*from), s.2.max(*to));
                        }
                        None => {
                            idx_by_ptr.insert(ptr, spans.len());
                            spans.push((shadow.clone(), *from, *to));
                        }
                    }
                }
            }
            continue;
        }
        for step in &d.copies {
            if let Step::Refresh(shadow, address, len) = step
                && shadow.writes_pending()
            {
                let end = *address + *len;
                let ptr = Arc::as_ptr(shadow) as usize;
                match idx_by_ptr.get(&ptr) {
                    Some(&idx) => {
                        let s = &mut spans[idx];
                        (s.1, s.2) = (s.1.min(*address), s.2.max(end));
                    }
                    None => {
                        idx_by_ptr.insert(ptr, spans.len());
                        spans.push((shadow.clone(), *address, end));
                    }
                }
            }
        }
    }
    if late_exact() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done (the runs cap,
        // the whole pages and the patches: `crate::shadow::underwide`,
        // which with `VICTORY_UNDER_WIDE` merges the copies on the wide
        // threads).
        return crate::shadow::underwide::merge(&spans);
    }
    spans.iter().any(|(shadow, from, to)| shadow.stale_under_writes(*from, *to - *from))
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    late_signals(std::iter::once((fence, value)))
}

/// Enqueues ordinary signals from a single joined submission with one
/// landing notification. Each value still lands separately, in FIFO order.
pub(crate) fn late_signals(signals: impl ExactSizeIterator<Item = (usize, u64)>) -> bool {
    signal_behind(signals, false).is_some()
}

/// [`late_signal`]; `count`: with what is ahead of the signal in the line
/// (flights; bottom-of-pipe writes, those being landed too), else zeros.
/// None if nothing is in the air.
fn signal_behind(
    signals: impl ExactSizeIterator<Item = (usize, u64)>,
    count: bool,
) -> Option<(usize, usize)> {
    if !late() {
        return None;
    }
    let n = signals.len();
    let ahead = queue_late_signals(&mut line(), signals, count)?;
    LATE_STATS[14].fetch_add(n as u64, Ordering::Relaxed);
    // Signals behind a settle already in progress may have no flight to
    // wake the landing thread.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    Some(ahead)
}

fn queue_late_signals(
    line: &mut Line,
    signals: impl Iterator<Item = (usize, u64)>,
    count: bool,
) -> Option<(usize, usize)> {
    if line.line.is_empty() && !line.settling {
        return None;
    }
    let ahead = if count {
        let flights = line.line.iter().filter(|l| matches!(l, Late::Run(_))).count();
        let writes = line.line.iter().filter(|l| matches!(l, Late::Write(..))).count() + line.in_hand.len();
        (flights, writes)
    } else {
        (0, 0)
    };
    line.line.extend(signals.map(|(fence, value)| Late::Signal(fence, value)));
    Some(ahead)
}

/// VIcky, [`late_signal`] for the signal that begins a frame
/// (`VICTORY_FENCE_SENT=1`, `crate::fence::sent`), called when everything
/// its queue was given before it has been sent: it goes behind the flights
/// in the air and lands with them in order, as any signal does, and its
/// value is published to the title now (`crate::fence::set_early`). After
/// it is in the line: a landing that comes first leaves nothing to publish
/// (the fence is there already), and a value published always has its
/// landing still to come, which ends it. Whether it went behind flights;
/// if not the caller sets the fence now, as for any signal.
pub(crate) fn sent_signal(fence: usize, value: u64) -> bool {
    sent_signal_inner(fence, value, late())
}

fn sent_signal_inner(fence: usize, value: u64, late_active: bool) -> bool {
    if !late_active {
        return false;
    }
    let (ahead, defer_early) = {
        let mut l = line();
        let Some(ahead) = queue_late_signals(&mut l, std::iter::once((fence, value)), cfg!(feature = "diagnostics")) else {
            return false;
        };
        let need = l.bvh_sizes_until;
        let finished = FINISHED.load(Ordering::Acquire);
        let defer = if need > finished {
            l.deferred_early_signals.push((need, fence, value));
            BVH_SIZES_DEFER_STATS[2].fetch_add(1, Ordering::Relaxed);
            true
        } else {
            if need > 0 {
                BVH_SIZES_DEFER_STATS[1].fetch_add(1, Ordering::Relaxed);
            }
            false
        };
        (ahead, defer)
    };
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    if defer_early {
        return true;
    }
    let early = crate::fence::set_early(fence as crate::object::This, value);
    #[cfg(feature = "diagnostics")]
    crate::fence::pace::sent(early, ahead.0, ahead.1);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (early, ahead);
    true
}

fn drain_deferred_early_signals(finished: u64) {
    let ready: Vec<(u64, usize, u64)> = {
        let mut l = line();
        if l.deferred_early_signals.is_empty() {
            return;
        }
        let mut ready = Vec::new();
        l.deferred_early_signals.retain(|&(need, fence, value)| {
            if finished >= need {
                ready.push((need, fence, value));
                false
            } else {
                true
            }
        });
        ready
    };
    for (need, fence, value) in ready {
        let early = crate::fence::set_early(fence as crate::object::This, value);
        #[cfg(feature = "diagnostics")]
        {
            crate::bvhcheck::trace_sizes_landed(need);
            crate::fence::pace::sent(early, 0, 0);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (need, early);
    }
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return false;
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((at, what, n)),
            _ => None,
        }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        #[cfg(feature = "diagnostics")]
                        crate::wait_trace::write("flight-prediction", 0, 0, *at, *what, *n);
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return false;
        }
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// [`late_met`] without its settle: whether a bottom-of-pipe write of a
/// flight in the air, or of one being landed, is known to meet `wait`.
/// False says nothing about what else the flights may write there.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> bool {
    let known = known_wait_write(&line(), wait);
    if known.is_some() {
        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        if let Some((at, what, n)) = known {
            crate::wait_trace::write("flight-prediction", 0, 0, at, what, n);
        }
    }
    known.is_some()
}

#[cfg(feature = "diagnostics")]
pub(crate) fn late_met_known_for_slot_census(wait: &crate::list::ValueWait) -> Option<bool> {
    let line = match LINE.try_lock() {
        Ok(line) => line,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    Some(known_wait_write(&line, wait).is_some())
}

fn known_wait_write(line: &Line, wait: &crate::list::ValueWait) -> Option<(usize, crate::queue::Written, usize)> {
    let (address, bytes) = wait.place();
    let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
        Late::Write(at, what, n) => Some((at, what, n)),
        _ => None,
    }));
    for (at, what, n) in writes {
        if let crate::queue::Written::Value(v) = what
            && *at == address
            && *n >= bytes
            && wait.holds_for(*v)
        {
            return Some((*at, *what, *n));
        }
    }
    None
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
fn land() {
    let landed = std::mem::take(&mut line().landed);
    for (lists, order) in landed {
        crate::reaper::recycle(lists, order);
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    let Some(host) = host() else {
        return;
    };
    if relay() {
        let _ = crate::framelog::keep_on_slow_cores("victory-late-wait");
    } else {
        crate::framelog::keep_on_fast_cores("victory-late-wait");
    }
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            land();
            crate::queue::release_held(false);
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        // SAFETY: our fence and event.
        unsafe {
            if host.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// [`sizes_scoped`]: instead of draining the line, wait until every flight
/// at or before `submitted` has landed, which is when this submission's
/// bottom-of-pipe writes are in title memory (`relay_land` does them in
/// line order, then publishes `FINISHED`).
///
/// What keeps the ordering the whole-pipeline drain kept: the line is
/// strictly ordered and `relay_land` only ever takes a prefix of it
/// (`landable`), so a flight at or before `submitted` cannot still be in
/// the air once `FINISHED >= submitted`. Nothing after `submitted` is
/// waited for, which is the point: those flights were never part of the
/// constraint, and waiting for them is what cost 39.4 ms a frame.
fn sizes_barrier(submitted: u64, why: usize) {
    let waiting = std::time::Instant::now();
    let was_working = working(false);
    let mut line = line();
    while FINISHED.load(Ordering::Acquire) < submitted {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    submission_us(1, us);
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
///
/// `VICTORY_SETTLE_TIMELINE=1` (`crate::settle_timeline`) splits the wait by
/// what it was waiting FOR, sampling the card's completed fence value at each
/// wake: the card had not run the line's last flight (nothing to land yet), or
/// the card had run it and the relay was still landing. Without the switch the
/// wait is one number, which is what left "the settle is 32.7 ms" unexplained.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    let mut probe = crate::settle_timeline::Probe::start();
    // What stood ahead of this wait's own flight when it began: the flights
    // still in the line, and the host lists in them.
    #[cfg(feature = "diagnostics")]
    {
        let flights = line.line.iter().filter(|l| matches!(l, Late::Run(_))).count() as u64;
        let lists = line.lists as u64;
        probe.backlog(flights, lists);
    }
    while !done(&line) {
        // Before sleeping: what the card has run of the line, and what it
        // still has of ours queued.
        #[cfg(feature = "diagnostics")]
        probe.sample(&line, card_completed(), card_queued());
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    frontwide::discard_prestage();
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    #[cfg(feature = "diagnostics")]
    probe.finish(us);
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    submission_us(1, us);
}

/// What the card has finished of the host's fence, for the settle timeline.
fn card_completed() -> u64 {
    match host() {
        // SAFETY: a plain query.
        Some(host) => unsafe { host.fence.GetCompletedValue() },
        None => 0,
    }
}

/// What the card still has of ours queued: sends made and not yet reached by
/// the card's clock, which signals one value per send
/// ([`Host::card_sent`]). Zero when the card has caught up with everything
/// sent, which is what "the card is idle" means here.
fn card_queued() -> u64 {
    match host().and_then(|host| host.card_clock()) {
        Some(clock) => {
            let sent = clock.state.lock().unwrap_or_else(|e| e.into_inner()).0;
            // SAFETY: a plain query.
            let done = unsafe { clock.fence.GetCompletedValue() };
            sent.saturating_sub(done)
        }
        None => 0,
    }
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    let Some(host) = host() else {
        return;
    };
    if std::env::var_os("VICTORY_RELAY_SLOW_CORES").is_some_and(|v| v == "1") {
        let _ = crate::framelog::keep_on_slow_cores("victory-relay");
    } else {
        crate::framelog::keep_on_fast_cores("victory-relay");
    }
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch: Option<RelayFetch> = None;
    // VIcky (`VICTORY_HELPER_PRIORITY`, `crate::helpers`).
    let mut priority = crate::helpers::Priority::new();
    loop {
        priority.keep();
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<u64>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some(flight.fence),
                        _ => None,
                    })
                    .collect();
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or(0));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err(target) => {
                let waiting = std::time::Instant::now();
                // SAFETY: the host's fence and this thread's event.
                let waited = unsafe {
                    host.fence.SetEventOnCompletion(target, event).map(|()| {
                        WaitForSingleObject(event, INFINITE);
                    })
                };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards).
fn relay_hand_back(back: &[Declared]) {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() || shadow.in_place() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    if work.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    // Looked through without a lock: a piece that changes meanwhile (a
    // later flight writing, the title's bytes going in) is found now or by
    // that flight's landing, and the merge looks again under the lock.
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    let (mut now, mut title) = (Vec::new(), Vec::new());
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let mut written = 0;
        for (at, n) in found {
            written += shadow.relay_merge(at, n, &mut now, &mut title);
        }
        crate::census::pc_back(*from, *to, written);
        copy_back(1, written as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
        let _ = (from, to);
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    fill_check::line();
    fill_ahead::line(frames);
    {
        let [flights, ready, deferred] =
            [0, 1, 2].map(|i| BVH_SIZES_DEFER_STATS[i].swap(0, Ordering::Relaxed));
        if flights > 0 || deferred > 0 {
            tracing::info!(
                "bvh_sizes deferred (VICTORY_BVH_SIZES_DEFER=1): {:.2} size flights/frame ({flights} total), \
                 frame-begin signals {:.2}/f already landed + {:.2}/f published on relay ({deferred} total)",
                flights as f64 / frames,
                ready as f64 / frames,
                deferred as f64 / frames,
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::settle_timeline::line(frames);
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        let [again, noted] = [0, 1].map(|i| BESIDE_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!(
            "the relay per frame (VICTORY_RELAY={}): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it); pieces fetched on the copy queue beside later \
             submissions: {noted:.1}, pieces those fetched again at their own landing whatever the compare said: {again:.1} \
             (VICTORY_QUEUE2_REFETCH)",
            if relay_exact() { 2 } else { 1 },
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if inflight_fetch() {
            let i: Vec<f64> = INFLIGHT_STATS.iter().map(|i| i.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::info!(
                "card copies' pieces fetched inside their flights per frame (VICTORY_CARD_FETCH_INFLIGHT=1): {:.1} pieces \
                 ({:.2} MB) merged with no fetch of their own; {:.1} landings fetched the old way (the wait above), {:.1} of \
                 them because a flight's pieces overflowed the slots",
                i[0],
                i[1] / (1 << 20) as f64,
                i[3],
                i[2],
            );
        }
    }
    if late_exact() {
        let [pages, runs, bytes, unwatched, journal, no_snapshot, over, wanted, left] =
            crate::shadow::merged_stats().map(|n| n as f64 / frames);
        let per_trip = |n: f64| if over > 0.0 { n / over } else { 0.0 };
        // VIcky (`crate::fence::sent`, "The bytes kept as the title's go up
        // at the landing"): only with the switch, so that the line is as
        // before without it.
        let put_up = if crate::fence::sent::on() {
            let p = crate::shadow::put_up_stats().map(|n| n as f64 / frames);
            let (cards, pcs) = crate::fence::sent::put_up();
            format!(
                "; bytes the relay's merges kept as the title's, put up at the landing (VICTORY_FENCE_SENT_PUT_UP: card copies {cards}, PC copies {pcs}): \
                 card copies {:.0} runs {:.1} KB, PC copies {:.0} runs {:.1} KB; stretches with more than {} such runs, left to the next preparing: \
                 card copies {:.2} ({:.0} runs), PC copies {:.2} ({:.0} runs)",
                p[0],
                p[1] / 1024.0,
                p[4],
                p[5] / 1024.0,
                crate::fence::sent::put_up_most(),
                p[2],
                p[3],
                p[6],
                p[7],
            )
        } else {
            String::new()
        };
        // VIcky (`crate::shadow::dense_whole`): only with the switch.
        let dense = match crate::shadow::dense_whole() {
            Some(quiet) => {
                let d = crate::shadow::dense_stats();
                let f = |i: usize| d[i] as f64 / frames;
                format!(
                    "; pages over the runs left sent up whole (VICTORY_DENSE_PAGE_WHOLE, their piece not flagged by the compare for {quiet} \
                     frames): {:.1} pages ({:.2} MB), settles avoided {:.2}, pages found but settled all the same {:.2}, pages left to \
                     settle as their piece was flagged lately {:.2}; whole pages a flight in the air then wrote (must be about 0) {:.2}, \
                     {} since the start{}",
                    f(0),
                    f(1) / (1 << 20) as f64,
                    f(2),
                    f(3),
                    f(4),
                    f(5),
                    d[6],
                    // VIcky (`crate::shadow::dense_first`): only with the switch.
                    crate::shadow::dense_first_said(frames),
                )
            }
            None => String::new(),
        };
        // VIcky (`crate::shadow::dense_patch`): only with the switch.
        let patch = if crate::shadow::dense_patch() {
            let p = crate::shadow::patch_stats().map(|n| n as f64 / frames);
            let sent = PATCH_SENT.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
            let check = if patch_check() {
                let c = PATCH_CHECKED.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                let all = PATCH_WRONG_ALL.each_ref().map(|n| n.load(Ordering::Relaxed));
                format!(
                    "; patch check (VICTORY_DENSE_PAGE_PATCH_CHECK, one page in 16 read back): {} pages, masked bytes not the title's {} \
                     (must be 0), other bytes the patch changed {} (must be 0); {} wrong bytes in {} pages since the start",
                    c[0], c[1], c[2], all[0], all[1],
                )
            } else {
                String::new()
            };
            format!(
                "; pages over the runs left patched on the card (VICTORY_DENSE_PAGE_PATCH): {:.1} pages ({:.0} runs, {:.1} KB masked), \
                 settles avoided {:.2}, submissions that patched and settled all the same {:.2}; patch passes {:.1} ({:.2} MB up){check}",
                p[0],
                p[1],
                p[2] / 1024.0,
                p[3],
                p[4],
                sent[0],
                sent[1] / (1 << 20) as f64,
            )
        } else {
            String::new()
        };
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB; settles it asked for (\"title memory changed under shader writes\"), by why: \
             memory not write-watched {unwatched:.2}, the journal could not say {journal:.2}, a PC copy without a snapshot {no_snapshot:.2}, \
             a card copy's page over the runs left (VICTORY_MERGE_RUNS) {over:.2}, wanting {:.0} runs with {:.0} left each time{put_up}{dense}{patch}",
            bytes / (1 << 20) as f64,
            per_trip(wanted),
            per_trip(left),
        );
        #[cfg(feature = "diagnostics")]
        crate::shadow::over_cap_line(frames);
    }
}

#[cfg(test)]
mod late_tests {
    use super::{Flight, Late, Line, continues, in_the_air, join_ranges, queue_late_signals, touches};

    #[test]
    fn joined_signals_follow_pending_writes_without_coalescing_values() {
        let mut line = Line::EMPTY;
        let signals = [(0x100, 7), (0x200, 8), (0x100, 3)];
        assert_eq!(queue_late_signals(&mut line, signals.into_iter(), false), None);
        assert!(line.line.is_empty(), "an idle host leaves signals to immediate delivery");

        line.settling = true;
        assert_eq!(queue_late_signals(&mut line, signals[..1].iter().copied(), false), Some((0, 0)));
        line.line.push(Late::Write(0x300, crate::queue::Written::Value(4), 8));
        assert_eq!(queue_late_signals(&mut line, signals.into_iter(), true), Some((0, 1)));
        assert!(matches!(
            line.line.as_slice(),
            [
                Late::Signal(0x100, 7),
                Late::Write(0x300, crate::queue::Written::Value(4), 8),
                Late::Signal(0x100, 7),
                Late::Signal(0x200, 8),
                Late::Signal(0x100, 3),
            ]
        ));
    }

    /// What is in the air: the texture copy-backs' ranges join `written`
    /// only while held (without `VICTORY_TEXTURE_BACK_AHEAD`), and
    /// `texture_written` always; empty ranges are left out, what was there
    /// before is cleared, and both keep their storage.
    #[test]
    fn copy_backs_join_written_only_while_held() {
        let flight = |number: u64, order: Vec<usize>, ranges: Vec<(usize, usize)>| {
            Late::Run(Flight {
                number,
                fence: number,
                lists: Vec::new(),
                order,
                card: None,
                // 4.21: no benchmark timing on this path.
                timing: None,
                back: Vec::new(),
                texture_back_ranges: ranges,
            })
        };
        let items = [
            flight(1, vec![0, 1], vec![(0x3000, 0x4000), (0x1000, 0x2000)]),
            Late::Signal(0x100, 1),
            flight(2, Vec::new(), vec![(0x2000, 0x2800), (0x5000, 0x5000)]),
        ];
        let (mut written, mut textures) = (Vec::with_capacity(8), Vec::with_capacity(8));
        written.push((0x9000, 0xa000));
        let storage = (written.as_ptr(), textures.as_ptr());
        assert_eq!(in_the_air(&items, true, &mut written, &mut textures), 3);
        assert_eq!(written, [(0x1000, 0x2800), (0x3000, 0x4000)]);
        assert_eq!(textures, written);
        assert_eq!(in_the_air(&items, false, &mut written, &mut textures), 3);
        assert!(written.is_empty());
        assert_eq!(textures, [(0x1000, 0x2800), (0x3000, 0x4000)]);
        assert_eq!((written.as_ptr(), textures.as_ptr()), storage);
    }

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::with_capacity(8);
        let storage = ranges.as_ptr();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        assert_eq!(ranges.as_ptr(), storage);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
///
/// `VICTORY_JOIN_COPIES=1` enables joining;
/// `VICTORY_JOIN_COPIES=alt` joins them in turns of twenty seconds, said as
/// "(VICTORY_JOIN_COPIES=alt): ON/off".
fn join_copies() -> bool {
    JOIN_COPIES.on()
}

static JOIN_COPIES: crate::alt::Alt = crate::alt::Alt::new(
    "VICTORY_JOIN_COPIES",
    "a title buffer copy that continues the one recorded before it in its list becomes one step with it",
);

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    let mut idx_by_ptr: FxHashMap<usize, (usize, FxHashSet<(usize, usize)>)> = FxHashMap::default();
    for list in runs {
        let mut d = list.deferred();
        if frontwide::prestage_on() {
            d.ensure_prep();
            for (shadow, address, len) in &d.prep.gpu_writes {
                let range = (*address, *address + *len);
                let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                match idx_by_ptr.get_mut(&ptr) {
                    Some((idx, seen)) => {
                        if seen.insert(range) {
                            back[*idx].1.push(range);
                        }
                    }
                    None => {
                        let idx = back.len();
                        let mut seen = FxHashSet::default();
                        seen.insert(range);
                        idx_by_ptr.insert(ptr, (idx, seen));
                        back.push((shadow.clone(), vec![range]));
                    }
                }
            }
            continue;
        }
        for step in &d.copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                let range = (*address, *address + *len);
                let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                match idx_by_ptr.get_mut(&ptr) {
                    Some((idx, seen)) => {
                        if seen.insert(range) {
                            back[*idx].1.push(range);
                        }
                    }
                    None => {
                        let idx = back.len();
                        let mut seen = FxHashSet::default();
                        seen.insert(range);
                        idx_by_ptr.insert(ptr, (idx, seen));
                        back.push((shadow.clone(), vec![range]));
                    }
                }
            }
        }
    }
    back
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`),
/// after its texture copy-backs (`texture_back::read_backs`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                // The walls trace: what the title is handed (one row of at
                // most 24 values: its 5x1 and 1x1 float targets).
                if walls_trace() && *rows == 1 && *row <= 96 {
                    let mut values = [0f32; 24];
                    std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                    tracing::info!(
                        frame = crate::frame::current(),
                        to = format_args!("{:#x}", *at),
                        bytes = *row,
                        values = ?&values[..*row / 4],
                        "walls trace: a read-back lands in title memory"
                    );
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() || shadow.in_place() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            crate::census::pc_back(*from, *to, written);
            copy_back(1, written as u64);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() || shadow.in_place() {
            // Done before (`Host::card_back`), or nothing to do (in place).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from);
            crate::census::pc_back(from, to, written);
            copy_back(1, written as u64);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// Whether the host D3D12 device is backed by a software DXGI adapter (WARP).
    #[cfg(test)]
    pub(crate) fn is_software_adapter(&self) -> bool {
        self.adapter
            .as_ref()
            .and_then(|a| {
                // SAFETY: querying the adapter descriptor of a live DXGI adapter.
                unsafe { a.GetDesc1() }.ok()
            })
            .is_some_and(|d| (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0)
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        crate::census::made(8, 0);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            let prelude = OnceLock::new();
            if !lazy_prelude() {
                let _ = prelude.set(self.make_prelude());
            }
            let list6 = list.cast::<ID3D12GraphicsCommandList6>().ok();
            Ok(HostList {
                allocator,
                list,
                list6,
                #[cfg(feature = "diagnostics")]
                wait_timing: Default::default(),
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                twins: Mutex::default(),
                twins_writing: AtomicBool::new(false),
                prelude,
                pipelines: Mutex::default(),
                seen_psos: Mutex::default(),
                epoch: AtomicU64::new(next_list_epoch()),
                refresh_epoch: AtomicU64::new(next_refresh_epoch()),
                state_epoch: AtomicU64::new(next_state_epoch()),
                recording_id: AtomicU64::new(next_recording_id()),
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                window_check: OnceLock::new(),
                _alive: Counted::new(),
                meter: AtomicU32::new(u32::MAX),
                pipeline_meter: AtomicU32::new(u32::MAX),
                bvh_sizes: AtomicBool::new(false),
                gather_closed: AtomicBool::new(false),
                heap_buffers_used: AtomicBool::new(false),
                is_closed: AtomicBool::new(false),
                cleared_after_run: AtomicBool::new(true),
                gather: Mutex::default(),
                handed: std::sync::atomic::AtomicU64::new(0),
                #[cfg(feature = "diagnostics")]
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            card_clock_us(0, since.elapsed().as_micros() as u64);
            card_clock_us(1, worked().saturating_sub(worked_then));
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                CARD_COMPARE.as_ptr().cast(),
                CARD_COMPARE.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                taken: 0,
                out: 0,
                inflight: if inflight_fetch() { self.make_card_inflight(RESULTS) } else { None },
                patch: if crate::shadow::dense_patch_asked() { self.make_card_patch() } else { None },
            })
        }
    }

    /// [`CARD_PATCH`]'s pipeline (`crate::shadow::dense_patch`); `None`, and
    /// pages over the runs left settle as before, if it cannot be made.
    fn make_card_patch(&self) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
        match make_card_patch(&self.device) {
            Ok(made) => {
                CARD_PATCH_READY.store(true, Ordering::Relaxed);
                tracing::info!(
                    check = patch_check(),
                    "card copies' pages over the runs left are patched on the card, not settled (VICTORY_DENSE_PAGE_PATCH=1)"
                );
                Some(made)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no patches on the card (VICTORY_DENSE_PAGE_PATCH=1): pages over the runs left settle as before");
                None
            }
        }
    }

    /// [`CardInflight`] for `results` bytes of the compare's results; `None`
    /// (and the old fetch) if the shader or the memory cannot be had.
    fn make_card_inflight(&self, results: u64) -> Option<CardInflight> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let made = (|| -> windows::core::Result<CardInflight> {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source and names live through the call; the out
            // pointer is ours.
            unsafe {
                D3DCompile(
                    CARD_FETCH.as_ptr().cast(),
                    CARD_FETCH.len(),
                    windows::core::s!("card fetch in flight"),
                    None,
                    None,
                    windows::core::s!("main"),
                    windows::core::s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    None,
                )?;
            }
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let slots = inflight_slots(inflight_fetch_bytes());
            let (table, table_data) = self.shared_buffer(4 + results).ok_or_else(windows::core::Error::empty)?;
            name(&table, || "card fetch in flight: tickets".into());
            let fetched_bytes = u64::from(slots) * INFLIGHT_SLOT;
            let (fetched, fetched_data) = self.shared_buffer(fetched_bytes).ok_or_else(windows::core::Error::empty)?;
            name(&fetched, || "card fetch in flight: pieces".into());
            // SAFETY: the mapping holds the counter; nothing of ours ran
            // on the card with it yet.
            unsafe { table_data.cast::<u32>().write_volatile(0) };
            // SAFETY: the blob's own bytes; the root signature is inside
            // the shader.
            unsafe {
                let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
                let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
                let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })?;
                Ok(CardInflight {
                    root,
                    pso,
                    table: (table, table_data as usize, 4 + results),
                    fetched: (fetched, fetched_data as usize, slots),
                    landed: 0,
                    brought: Vec::new(),
                })
            }
        })();
        match made {
            Ok(inflight) => {
                tracing::info!(
                    slots = inflight.fetched.2,
                    "card copies' flagged pieces come down inside their flights (VICTORY_CARD_FETCH_INFLIGHT=1)"
                );
                Some(inflight)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no fetch inside flights (VICTORY_CARD_FETCH_INFLIGHT=1): pieces are fetched the old way");
                None
            }
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    ///
    /// `sent`: the last value signalled on the host's fence; the caller
    /// signals the next one behind this submission's lists.
    ///
    /// With `VICTORY_QUEUE2` bit 2 (`crate::queue2`; off by default) the
    /// changed bytes cross from the PC's memory to the card's on a copy
    /// queue, on the card's copy engine, while the direct queue still runs
    /// what was sent before: they go into a landing buffer in the card's
    /// memory that nothing else uses. The direct queue is told to wait for
    /// that copy and then moves the bytes from the landing buffer into the
    /// copies, inside the card's memory, in the same place of its order as
    /// before. So the copies change exactly when they did on one queue; what
    /// leaves the direct queue is the crossing from the PC's memory.
    /// Reads benchmark timestamps only after the GPU has finished writing them.
    fn finish_bench_timing(&self, timing: Option<GpuTiming>, fence: u64) {
        if let Some(timing) = timing {
            // SAFETY: a plain query of the submission fence.
            let completed = unsafe { self.fence.GetCompletedValue() };
            if completed >= fence && completed != u64::MAX {
                timing.finish();
            } else if completed != u64::MAX {
                // The normal wait failed; the lists may still be on the card.
                // Keep their resources alive rather than recycling the slot.
                std::mem::forget(timing);
            }
        }
    }

    /// Phase 4.1 Stage 1 (`card_take`): gathers declared shader writes and dirty
    /// card-copy ranges in submission order, allocates first-time `before` hash
    /// buffers, fills dense patches, and (with `VICTORY_SEND_OWN=1`) copies dirty
    /// ranges out of `Shadow` CPU sides into owned upload chunks so concurrent
    /// preparation of the next submission cannot overwrite them.
    fn card_take(
        &self,
        runs: &[&HostList],
        apart: bool,
    ) -> (Option<CardTake>, Option<std::sync::MutexGuard<'static, u64>>) {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return (None, None);
        }
        let mut declared: Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)> = Vec::new();
        let mut declared_idx: FxHashMap<usize, (usize, FxHashSet<(usize, usize)>)> = FxHashMap::default();
        for list in runs {
            let mut d = list.deferred();
            if frontwide::prestage_on() {
                d.ensure_prep();
                for (shadow, address, len) in &d.prep.gpu_writes {
                    if shadow.carded() {
                        let range = (*address, *address + *len);
                        let ptr = Arc::as_ptr(shadow) as usize;
                        match declared_idx.get_mut(&ptr) {
                            Some((idx, seen)) => {
                                if seen.insert(range) {
                                    declared[*idx].1.push(range);
                                }
                            }
                            None => {
                                let idx = declared.len();
                                let mut seen = FxHashSet::default();
                                seen.insert(range);
                                declared_idx.insert(ptr, (idx, seen));
                                declared.push((shadow.clone(), vec![range]));
                            }
                        }
                    }
                }
                continue;
            }
            for step in &d.copies {
                if let Step::GpuWrite(shadow, address, len) = step
                    && shadow.carded()
                {
                    let range = (*address, *address + *len);
                    let ptr = Arc::as_ptr(shadow) as usize;
                    match declared_idx.get_mut(&ptr) {
                        Some((idx, seen)) => {
                            if seen.insert(range) {
                                declared[*idx].1.push(range);
                            }
                        }
                        None => {
                            let idx = declared.len();
                            let mut seen = FxHashSet::default();
                            seen.insert(range);
                            declared_idx.insert(ptr, (idx, seen));
                            declared.push((shadow.clone(), vec![range]));
                        }
                    }
                }
            }
        }
        let copy_fetches = relay_copy() && crate::queue2::second().is_some_and(|s| s.fetches());
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let mut patches: Vec<(Arc<crate::shadow::Shadow>, Vec<crate::shadow::PatchPage>)> = Vec::new();
        let mut dirty = crate::shadow::card_dirty(sent_as, &mut patches);
        // This mode's fetches order themselves by the copy lane's fences.
        if copy_fetches {
            drop(order.take());
        }
        if declared.is_empty() && dirty.is_empty() {
            return (Some(CardTake { sent_as, ..CardTake::default() }), order);
        }
        let has_patch = card_patch_ready();
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for (shadow, _) in &declared {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        let mut patch_chunks: Vec<(Chunk, u64)> = Vec::new();
        let mut patch_checks: Vec<PatchCheck> = Vec::new();
        let mut passes: Vec<(Arc<crate::shadow::Shadow>, Vec<PatchPass>, Vec<(usize, usize)>)> = Vec::new();
        let mut used_bytes = 0u64;
        if !patches.is_empty() {
            static CHECK_EVERY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            for (shadow, pages) in patches {
                let (mut own, mut spans, mut filled) = (Vec::new(), Vec::new(), Vec::new());
                for page in &pages {
                    let (first, words) = page.window();
                    let bytes = 8 * words as u64;
                    let room = if has_patch { self.patch_room(&mut patch_chunks, &mut used_bytes, bytes) } else { None };
                    let Some((data, src)) = room else {
                        if let Some((_, ranges)) = dirty.iter_mut().find(|(s, _)| Arc::ptr_eq(s, &shadow)) {
                            ranges.extend_from_slice(page.runs());
                            ranges.sort_unstable();
                        }
                        continue;
                    };
                    // SAFETY: the room is `bytes` long, in a mapped upload chunk only this plan uses.
                    page.fill(unsafe { std::slice::from_raw_parts_mut(data, bytes as usize) });
                    own.push(PatchPass {
                        src,
                        first: first as u32,
                        words: words as u32,
                        check: None,
                    });
                    spans.push(page.span());
                    filled.push(data);
                    PATCH_SENT[0].fetch_add(1, Ordering::Relaxed);
                    PATCH_SENT[1].fetch_add(bytes, Ordering::Relaxed);
                }
                for i in 0..own.len() {
                    if !patch_check() || !CHECK_EVERY.fetch_add(1, Ordering::Relaxed).is_multiple_of(16) {
                        continue;
                    }
                    let window = |p: &PatchPass| (p.first, p.first + 4 * p.words);
                    let (from, to) = window(&own[i]);
                    if own.iter().enumerate().any(|(j, p)| j != i && window(p).0 < to && from < window(p).1) {
                        continue;
                    }
                    let bytes = 8 * own[i].words as usize;
                    let Some((down, at)) = self.shared_buffer(bytes as u64) else {
                        continue;
                    };
                    name(&down, || "card patch check".into());
                    // SAFETY: what `fill` wrote above, in the plan's chunk.
                    let up = unsafe { std::slice::from_raw_parts(filled[i], bytes) }.to_vec();
                    patch_checks.push(PatchCheck {
                        copy: shadow.span(),
                        first: from as usize,
                        up,
                        down: (down.clone(), at as usize),
                    });
                    own[i].check = Some(down);
                }
                if !own.is_empty() {
                    passes.push((shadow, own, spans));
                }
            }
        }
        let has_runs = dirty.iter().any(|(_, ranges)| !ranges.is_empty());
        let need_owned = send_own() && (apart || !split_asked());
        let owned = (has_runs && need_owned).then(|| self.take_owned_upload(&dirty)).flatten();
        let borrows_staging = has_runs && owned.is_none();
        // Do not observe hashes first allocated by a later take.
        let snapshot_hashes = apart && !borrows_staging;
        let declared_had_before = snapshot_hashes.then(|| declared.iter().map(|(s, _)| s.card_has_before()).collect());
        let dirty_had_before = snapshot_hashes.then(|| dirty.iter().map(|(s, _)| s.card_has_before()).collect());
        (
            Some(CardTake {
                declared,
                declared_had_before,
                sent_as,
                dirty,
                dirty_had_before,
                owned,
                borrows_staging,
                whole,
                passes,
                patch_chunks,
                patch_checks,
            }),
            order,
        )
    }

    /// Phase 4.1 Stage 1 (`card_record`): records and submits the send-and-hash
    /// prelude list on `self.queue`, signals `Second::sent_up` in submission order,
    /// and records the post-submission compare command list.
    fn card_record(
        &self,
        take: CardTake,
        order: Option<std::sync::MutexGuard<'static, u64>>,
        flown: bool,
        sent_fence_hint: u64,
    ) -> Option<CardPlan> {
        let CardTake {
            declared,
            declared_had_before,
            sent_as,
            dirty,
            dirty_had_before,
            owned,
            borrows_staging: _,
            whole,
            passes,
            patch_chunks,
            patch_checks,
        } = take;
        let numbered = || {
            if sent_as != 0
                && let Some(second) = crate::queue2::second().filter(|s| s.fetches())
            {
                second.sent_up(&self.queue, sent_as);
            }
        };
        if declared.is_empty() && dirty.is_empty() {
            numbered();
            drop(order);
            give_chunks(patch_chunks);
            return None;
        }
        let mut work_guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work_guard.as_mut() else {
            numbered();
            drop(order);
            give_chunks(patch_chunks);
            return None;
        };
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut steps = None;
        let mut landed: Option<ID3D12Resource> = None;
        let upload = owned.as_ref().and_then(|o| o.chunk.as_ref()).map(|c| &c._buffer);
        if let Some(second) = crate::queue2::second().filter(|s| s.uploads()) {
            let bytes: u64 = dirty
                .iter()
                .filter(|(shadow, _)| shadow.carded())
                .flat_map(|(_, ranges)| ranges.iter().map(|&(a, b)| (b - a) as u64))
                .sum();
            // SAFETY: a plain query.
            let completed = unsafe { self.fence.GetCompletedValue() };
            if bytes > 0
                && let Some(landing) = second.landing(bytes, completed, sent_fence_hint)
            {
                // SAFETY: an open copy list of the lane's; live buffers,
                // and the ranges lie in them; the host's queue.
                let sent_up = unsafe {
                    (|| -> windows::core::Result<()> {
                        let copy = second.up.list()?;
                        if let Some(upload) = upload {
                            copy.1.CopyBufferRegion(&landing, 0, upload, 0, bytes);
                        } else {
                            let mut at = 0;
                            for (shadow, ranges) in &dirty {
                                let Some((staging, _, _)) = shadow.card_sides() else {
                                    continue;
                                };
                                for &(a, b) in ranges {
                                    copy.1.CopyBufferRegion(&landing, at, staging, a as u64, (b - a) as u64);
                                    at += (b - a) as u64;
                                }
                            }
                        }
                        let job = second.up.send(copy, &[], bytes)?;
                        second.hold(&self.queue, job)
                    })()
                };
                if let Err(e) = sent_up {
                    fail(format_args!(
                        "host copies in the card's memory could not be brought up to date through the copy queue ({e}, VICTORY_QUEUE2)"
                    ));
                }
                landed = Some(landing);
            }
        }
        if !dirty.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished; live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let timed = crate::cardmeter::begin(list, crate::cardmeter::Kind::Sync);
                    steps = cardsync::record(
                        list,
                        work,
                        &dirty,
                        landed.as_ref().or(upload),
                        dirty_had_before.as_deref(),
                        &passes,
                        &whole,
                    );
                    crate::cardmeter::end(list, timed);
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((false, sync));
        }
        numbered();
        drop(order);
        let mut plan = CardPlan {
            order: steps.filter(|_| cardsync::checking()),
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).collect(),
            lists: used,
            sent_as,
            inflight: false,
            inflight_landed: 0,
            patch_chunks,
            _owned_upload: owned,
            patch_checks,
        };
        let mut at = work.taken;
        for (idx, (shadow, ranges)) in declared.iter().enumerate() {
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = declared_had_before.as_ref().map_or_else(|| shadow.card_has_before(), |h| h[idx]);
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let compared = twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span,
                    at,
                    compared,
                });
                if compared {
                    at += span.pieces;
                }
            }
        }
        work.taken = at;
        if plan.ranges.iter().any(|r| r.compared) {
            let Some(check) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished; live buffers; the compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let timed = crate::cardmeter::begin(list, crate::cardmeter::Kind::Check);
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let Some((_, Some(before), size)) = r.shadow.card_sides() else {
                            continue;
                        };
                        let hashed = r.shadow.card_hashed_len(size) as u32;
                        let constants = [r.span.first, r.span.skew, hashed, r.span.pieces, r.at * 4, if flown { 2 } else { 1 }];
                        list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        list.Dispatch(r.span.pieces.div_ceil(64), 1, 1);
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    if flown && let Some(inflight) = &work.inflight {
                        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    pResource: std::mem::ManuallyDrop::new(None),
                                }),
                            },
                        }]);
                        list.SetComputeRootSignature(&inflight.root);
                        list.SetPipelineState(&inflight.pso);
                        list.SetComputeRootUnorderedAccessView(2, work.differs.0.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(3, inflight.table.0.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(4, inflight.fetched.0.GetGPUVirtualAddress());
                        let mut every = true;
                        for r in plan.ranges.iter().filter(|r| r.compared) {
                            let Some((_, Some(_), size)) = r.shadow.card_sides() else {
                                every = false;
                                continue;
                            };
                            let groups = r.span.pieces.clamp(1, 65535);
                            let constants =
                                [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, inflight.landed, inflight.fetched.2, groups];
                            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                            list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                            list.Dispatch(groups, 1, 1);
                        }
                        plan.inflight = every;
                        plan.inflight_landed = inflight.landed;
                    }
                    crate::cardmeter::end(list, timed);
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        work.out += 1;
        Some(plan)
    }

    /// VIcky ([`CARD_PATCH`]): room for `bytes` in a plan's upload chunks
    /// `chunks` (the last one used up to `used`), on 256 bytes: its mapping
    /// and card address. A chunk is taken as lists take theirs
    /// ([`take_chunk`]) when the last one is full.
    fn patch_room(&self, chunks: &mut Vec<(Chunk, u64)>, used: &mut u64, bytes: u64) -> Option<(*mut u8, u64)> {
        let at = used.next_multiple_of(256);
        if let Some((chunk, size)) = chunks.last()
            && at + bytes <= *size
        {
            *used = at + bytes;
            return Some(((chunk.data + at as usize) as *mut u8, chunk.gpu + at));
        }
        let size = bytes.next_multiple_of(SCRATCH_CHUNK);
        let chunk = take_chunk(self, size)?;
        let room = (chunk.data as *mut u8, chunk.gpu);
        chunks.push((chunk, size));
        *used = bytes;
        Some(room)
    }

    fn take_owned_upload(&self, dirty: &[Declared]) -> Option<OwnedUpload> {
        let bytes: u64 = dirty.iter().flat_map(|(_, ranges)| ranges).map(|&(a, b)| (b - a) as u64).sum();
        let size = bytes.next_multiple_of(SCRATCH_CHUNK);
        let free = available_physical_ram()?;
        // UMA/WARP accounts upload memory in the local segment, not the
        // non-local segment used for discrete GPUs.
        let budget = self.video_memory().map(|[local, used, shared, shared_used]| {
            if shared == 0 { [0, 0, local, used] } else { [0, 0, shared, shared_used] }
        });
        let headroom = budget.map_or_else(
            || free.saturating_sub(2 << 30),
            |budget| crate::resource::pc_shared_headroom(Some(budget), Some(free), 2 << 30),
        );
        if size > headroom {
            return None;
        }
        let cap = owned_upload_cap();
        OWNED_UPLOAD_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
            held.checked_add(size).filter(|&total| total <= cap)
        }).ok()?;
        let mut owned = OwnedUpload { chunk: None, size };
        let chunk = take_chunk(self, size)?;
        let dst = chunk.data as *mut u8;
        owned.chunk = Some(chunk);
        let began = std::time::Instant::now();
        // SAFETY: `dirty` ranges fit their shadows and sum to `bytes` inside `chunk`.
        let count = unsafe { crate::shadow::take_card_bytes_batch(dirty, dst, bytes) };
        SEND_OWN_STATS[0].fetch_add(1, Ordering::Relaxed);
        SEND_OWN_STATS[1].fetch_add(bytes, Ordering::Relaxed);
        SEND_OWN_STATS[2].fetch_add(count, Ordering::Relaxed);
        SEND_OWN_STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(owned)
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        // VIcky ([`CARD_PATCH`]): its lists have run.
        give_chunks(plan.patch_chunks);
        if !plan.patch_checks.is_empty() {
            patch_checks_done(plan.patch_checks);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let list = self.make_prelude()?;
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                fence,
                event,
                sent: 0,
                buffer: None,
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up.
    ///
    /// With [`inflight_fetch`] the pieces are first looked for where the
    /// flights' own compare lists put them ([`Host::relay_card_inflight`]);
    /// only a landing that cannot take them from there fetches, as here.
    /// `behind`: the value signalled on the host's fence behind the last of
    /// the flights. With `VICTORY_QUEUE2` bit 1 (`crate::queue2`) the fetch
    /// goes to a copy queue, behind that value and nothing else: it does
    /// not stand behind what the submitting thread sent meanwhile (run
    /// 118: 114-157 ms a frame of this thread's time). It then reads the
    /// card's side while later flights may be writing it: a byte is the
    /// old one or the new one, and the flight that writes it has a compare
    /// and a landing of its own behind it.
    ///
    /// `plans` come with their flights' numbers and `landed` is the number
    /// of the last flight being landed: a piece an earlier fetch on the
    /// copy queue brought down beside one of these flights is fetched
    /// whatever the compare says ([`BESIDE`]).
    fn relay_card_back(&self, plans: &[(u64, &CardPlan)], fetch: &mut Option<RelayFetch>, behind: u64, landed: u64) {
        // Phase 4.3b: split the function into select / fetch / merge. Counting only.
        let selecting = std::time::Instant::now();
        if inflight_fetch() {
            let only: Vec<&CardPlan> = plans.iter().map(|p| p.1).collect();
            let taken = self.relay_card_inflight(&only);
            inflight_tickets_landed(&only);
            if taken {
                return;
            }
        }
        // `VICTORY_SKIP_WC_BACK` (`crate::census::skip_wc_back`): whether this
        // landing is a check, which leaves nothing on the card, and the
        // pieces left before that come back with these flights.
        let check = crate::census::check_landing();
        let due = crate::census::refetch_due(check);
        let due = due.as_ref();
        let lane = crate::queue2::second().filter(|s| s.fetches());
        // The pieces fetched beside flights that had started, as noted by
        // earlier landings: looked at for these plans, renewed below.
        let beside = lane.is_some() && refetch();
        let mut again = 0u64;
        // Every piece fetched now: (copy, piece number).
        let mut numbers: Vec<(usize, u32)> = Vec::new();
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let Some((differs, dwords)) = differs {
            // SAFETY: the mapping of the results. The compares of these
            // plans have run, and their dwords are given to no other plan
            // before these are done with (`card_done`).
            let differs = unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) };
            let notes = beside.then(|| BESIDE.lock().unwrap_or_else(|e| e.into_inner()));
            let noted = notes.as_ref().and_then(|notes| notes.as_ref());
            let mut seen = std::collections::HashSet::new();
            for &(number, plan) in plans {
                cardsync::results(plan, differs);
                gpu_readonly_found(plan, differs);
                let flags = plan.ranges.iter().flat_map(|r| {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    (0..r.span.pieces).map(move |p| {
                        let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| d != 0)
                            || due.is_some_and(|due| {
                                crate::census::due(due, r.shadow.census(), r.shadow.card_piece(&r.span, p).0)
                            });
                        ((copy, r.span.first + p), flagged)
                    })
                });
                // Refetch pieces an earlier flight brought down while this one might have written them.
                let fetched = flagged_pieces(flags.map(|(piece, flagged)| {
                    let repeat = !flagged && fetched_beside(noted.and_then(|m| m.get(&piece)).copied(), number);
                    again += u64::from(repeat);
                    (piece, flagged || repeat)
                }));
                if beside {
                    numbers.extend(fetched.iter().copied());
                }
                for r in &plan.ranges {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        if !fetched.contains(&(copy, r.span.first + p)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        // `VICTORY_SKIP_WC_BACK`: left on the card, unless
                        // another range has it fetched (as fork PR #868).
                        if lo < hi
                            && !crate::census::skip_back(r.shadow.census(), r.declared, lo, hi, check)
                            && seen.insert((copy, lo, hi))
                        {
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                    crate::census::compared(r.shadow.census(), r.declared, u64::from(r.span.pieces));
                }
            }
        }
        BESIDE_STATS[0].fetch_add(again, Ordering::Relaxed);
        if pieces.is_empty() {
            if inflight_fetch() {
                // The next merge may be of a flight in the air now, with
                // bytes from when it ran: only sends up to these plans' are
                // older than it.
                if let Some(last) = plans.iter().map(|p| p.1.sent_as).max() {
                    crate::shadow::relay_fetched(last);
                }
                return;
            }
            if beside {
                // Notes whose flights have all landed are done with.
                let mut all = BESIDE.lock().unwrap_or_else(|e| e.into_inner());
                note_beside(all.get_or_insert_with(Default::default), &[], landed, landed);
            }
            // Nothing to fetch: every send so far is older than the next
            // fetch (on a copy queue: every send the card has finished).
            crate::shadow::relay_fetched(match lane {
                Some(second) => second.order_done(),
                None => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            });
            return;
        }
        if inflight_fetch() {
            INFLIGHT_STATS[3].fetch_add(1, Ordering::Relaxed);
        }
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        // Phase 4.3b: the fetch's own time, split into building the copy list
        // and waiting for the card. Counting only.
        back_split(3, selecting.elapsed().as_micros() as u64);
        let fetching = std::time::Instant::now();
        let waiting = std::time::Instant::now();
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                if let Some(second) = lane {
                    // The sends of title bytes the card has finished are in
                    // what comes down. A later one may be too, if the card
                    // runs it before this fetch: the merge leaves its bytes
                    // out as a send that came after, and they are the
                    // title's either way.
                    let after = second.order_done();
                    let copy = second.down.list()?;
                    for (shadow, lo, hi, at) in &pieces {
                        copy.1.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                    }
                    let job = second.down.send(copy, &[(&self.fence, behind)], total)?;
                    // Phase 4.3b: the card wait was never counted -- this path
                    // does not call `stood()`, so `on the GPU` under-reports it.
                    back_split(6, fetching.elapsed().as_micros() as u64);
                    let at_wait = std::time::Instant::now();
                    second.down.wait(job, event)?;
                    let waited = at_wait.elapsed();
                    // The same counter `stood()` feeds, so the relay fetch's
                    // card wait is now part of `on the GPU` like every other.
                    stood(at_wait);
                    back_split(7, waited.as_micros() as u64);
                    if beside {
                        // Whatever had started by now may have been
                        // writing these pieces while they came down
                        // (counted before a submission's lists go to the
                        // queue, `Host::submit`: nothing later ran yet).
                        let started = STARTED.load(Ordering::Acquire);
                        let mut all = BESIDE.lock().unwrap_or_else(|e| e.into_inner());
                        let noted = note_beside(all.get_or_insert_with(Default::default), &numbers, landed, started);
                        BESIDE_STATS[1].fetch_add(noted, Ordering::Relaxed);
                    }
                    second.down.stats.waited_us.fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
                    return Ok(after);
                }
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in &pieces {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                fence.SetEventOnCompletion(sent, event)?;
                // Phase 4.3b: this wait was uncounted too (no `stood()` on this path).
                back_split(6, fetching.elapsed().as_micros() as u64);
                let at_wait = std::time::Instant::now();
                WaitForSingleObject(event, INFINITE);
                let waited = at_wait.elapsed();
                stood(at_wait);
                back_split(7, waited.as_micros() as u64);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        // This fetch may bring bytes of flights in the air now: their own
        // slots are older than what it puts in the CPU's side there
        // (`relay_card_inflight`). Sends up to `after` are numbered, and the
        // submission numbered `after` may not have its lists on the queue
        // yet; every one before it has (the submission lock).
        if inflight_fetch()
            && after > 1
            && let Some(inflight) = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|w| w.inflight.as_mut())
        {
            inflight.brought.extend(pieces.iter().map(|(shadow, lo, hi, _)| (shadow.clone(), *lo, *hi, after - 1)));
        }
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let mut title = Vec::new();
        let mut written = 0;
        // Phase 4.3b: the merge, timed on its own.
        let merging = std::time::Instant::now();
        for (shadow, lo, hi, at) in &pieces {
            // SAFETY: the mapping of the fetched bytes, `total` of them;
            // the copy into it has run.
            let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
            let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
            shadow.walls_merged(gpu.len(), merged);
            crate::census::merged(shadow.census(), *lo, *hi, merged, check);
            written += merged;
        }
        back_split(4, merging.elapsed().as_micros() as u64);
        copy_back(1, written as u64);
        // Sends up to `after` are of no use to any later merge; with the
        // fetch inside flights only those up to these plans' are
        // (`fallback_fetched_mark`).
        let landed = plans.iter().map(|p| p.1.sent_as).max();
        crate::shadow::relay_fetched(fallback_fetched_mark(inflight_fetch(), after, landed));
    }

    /// [`Host::relay_card_back`] with [`inflight_fetch`]: the pieces these
    /// plans' compares flagged are taken from the slots their own compare
    /// lists copied them to ([`CARD_FETCH`]) and merged, plan by plan in the
    /// line's order, with no list or wait of ours. `false` (nothing merged)
    /// if any plan cannot land so; the caller then lands them all the old
    /// way, as without the switch.
    ///
    /// The merge's "fetched after" (`Shadow::card_merge_relay`) is the
    /// plan's own `sent_as`. `QUEUE_ORDER` is raised only in
    /// `Host::card_before`, under the submission lock, and that lock is held
    /// until the submission's lists and its compare's list are on the queue
    /// behind its sync list: so when the compare's list ran, the card had
    /// received exactly the sends 1..=`sent_as` of title bytes and no later
    /// one, which is what the merge's skip of later sends asks. (The old
    /// fetch, by contrast, ran whenever it reached the queue, and took the
    /// count at its own ExecuteCommandLists.)
    ///
    /// When a landing goes the old way instead, all of it does: a fetch the
    /// old way brings the card's bytes as they are now, newer than the slots
    /// of plans in the air then, and merging an older slot after it would
    /// put a flight's bytes back over a later flight's. For the same reason
    /// the bytes such a fetch brought (`CardInflight::brought`) are left
    /// out of the slots of flights whose lists were on the queue ahead of
    /// it: the CPU's side holds what the card held after them there. The
    /// rest of their slots is merged, newer than anything merged there
    /// before. (Left out whole, a flight sent before such a fetch would have
    /// had to land the old way, its fetch taking a later count still: one
    /// overflow kept every landing on the old way while flights were in
    /// the air.) Plans land in the line's order, each plan's slot as it was
    /// right behind its own lists, so every merge here is of bytes at least
    /// as new as the CPU's side holds.
    ///
    /// shortcut: all or nothing per landing, and a plan whose pieces overflow
    /// the slots lands the old way for all its pieces, not only the ones
    /// left out.
    fn relay_card_inflight(&self, plans: &[&CardPlan]) -> bool {
        use std::sync::Arc;
        type Piece = (Arc<crate::shadow::Shadow>, usize, usize, usize, u64);
        let mut pieces: Vec<Piece> = Vec::new();
        {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let Some(work) = work.as_ref() else {
                return false;
            };
            let Some(inflight) = &work.inflight else {
                return false;
            };
            let dwords = (work.differs.2 / 4) as usize;
            // SAFETY: the mappings of the results and the tickets. The
            // compares and fetches of these plans have run, and their dwords
            // are given to no other plan before these are done with
            // (`card_done`).
            let (differs, table) = unsafe {
                (
                    std::slice::from_raw_parts(work.differs.1 as *const u32, dwords),
                    std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords),
                )
            };
            let slots = inflight.fetched.2;
            for plan in plans {
                if plan.ranges.is_empty() {
                    continue;
                }
                if !plan.inflight || plan.ranges.iter().any(|r| !r.compared) {
                    return false;
                }
                // Pieces (copy, number) the compare flagged, with their ticket.
                let mut tickets: std::collections::HashMap<(usize, u32), u32> = std::collections::HashMap::new();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let at = (r.at + p) as usize;
                        let (Some(&flag), Some(&entry)) = (differs.get(at), table.get(at)) else {
                            return false;
                        };
                        if flag != 0 {
                            if entry == INFLIGHT_NONE {
                                return false;
                            }
                            if !inflight_gets_slot(entry, plan.inflight_landed, slots) {
                                INFLIGHT_STATS[2].fetch_add(1, Ordering::Relaxed);
                                return false;
                            }
                            tickets.insert((copy, r.span.first + p), entry);
                        }
                    }
                }
                let mut seen = std::collections::HashSet::new();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let piece = r.span.first + p;
                        let Some(&k) = tickets.get(&(copy, piece)) else {
                            continue;
                        };
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo >= hi || !seen.insert((copy, lo, hi)) {
                            continue;
                        }
                        let from = inflight_piece_from(&r.span, p);
                        if lo < from || (hi - from) as u64 > INFLIGHT_SLOT {
                            return false;
                        }
                        let slot = inflight.fetched.1 + (k % slots) as usize * INFLIGHT_SLOT as usize;
                        // Bytes a fetch the old way brought after this flight ran.
                        let newer: Vec<(usize, usize)> = inflight
                            .brought
                            .iter()
                            .filter(|b| b.3 >= plan.sent_as && Arc::ptr_eq(&b.0, &r.shadow) && b.1 < hi && b.2 > lo)
                            .map(|b| (b.1, b.2))
                            .collect();
                        for (a, b) in crate::shadow::outside(lo, hi, newer) {
                            pieces.push((r.shadow.clone(), a, b, slot + (a - from), plan.sent_as));
                        }
                    }
                }
            }
        }
        // Outside the lock: no slot of these plans is written over before
        // their tickets are landed (`inflight_tickets_landed`, after this).
        let mut title = Vec::new();
        let (mut written, mut bytes) = (0, 0u64);
        for (shadow, lo, hi, at, after) in &pieces {
            // SAFETY: inside the mapping of the slots (checked above); the
            // copy into it ran in the plan's flight, which the card has run.
            let gpu = unsafe { std::slice::from_raw_parts(*at as *const u8, hi - lo) };
            let merged = shadow.card_merge_relay(*lo, gpu, *after, &mut title);
            // What of the slot is merged: bytes a newer fetch brought are
            // left out (iGoldenNinja, fork `b57479c`).
            crate::census::merged(shadow.census(), *lo, *hi, merged, false);
            written += merged;
            bytes += (hi - lo) as u64;
        }
        for plan in plans {
            for r in &plan.ranges {
                crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                crate::census::compared(r.shadow.census(), r.declared, u64::from(r.span.pieces));
            }
        }
        copy_back(1, written as u64);
        INFLIGHT_STATS[0].fetch_add(pieces.len() as u64, Ordering::Relaxed);
        INFLIGHT_STATS[1].fetch_add(bytes, Ordering::Relaxed);
        // The next merge is of a later plan, or a fetch the old way sent now.
        if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
            crate::shadow::relay_fetched(last);
        }
        true
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, mut items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        {
            let has_flights = items.iter().any(|l| matches!(l, Late::Run(_)));
            if has_flights {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let flights: Vec<&Flight> = items
                        .iter()
                        .filter_map(|l| match l {
                            Late::Run(flight) => Some(flight),
                            _ => None,
                        })
                        .collect();
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                // The GPU fence has already passed for every flight in `items`:
                // return their dynamic descriptor slots immediately before the
                // ~40-50 ms CPU readback merge so recording threads do not starve.
                for item in &mut items {
                    if let Late::Run(flight) = item {
                        crate::descriptor::host::dynamic::landed(&mut flight.lists);
                    }
                }
            }
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                fill_ahead::landing(flights.iter().map(|f| f.number).min().unwrap_or(0));
                let plans: Vec<(u64, &CardPlan)> = flights.iter().filter_map(|f| f.card.as_ref().map(|card| (f.number, card))).collect();
                let behind = flights.iter().map(|f| f.fence).max().unwrap_or(0);
                let landed = flights.iter().map(|f| f.number).max().unwrap_or(0);
                let flagged = if crate::shadow::dense_tracked() { card_flags_noted(&plans) } else { Vec::new() };
                // Phase 4.3: which step of the relay landing costs what.
                let at_card = std::time::Instant::now();
                self.relay_card_back(&plans, fetch, behind, landed);
                back_split(1, at_card.elapsed().as_micros() as u64);
                // VIcky (`crate::shadow::dense_whole`): after the merges.
                if !flagged.is_empty() {
                    crate::shadow::whole_overwritten(&flagged);
                }
                let at_declared = std::time::Instant::now();
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                back_split(0, at_declared.elapsed().as_micros() as u64);
                let at_hand = std::time::Instant::now();
                relay_hand_back(&back);
                back_split(2, at_hand.elapsed().as_micros() as u64);
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                copy_back(0, landing.elapsed().as_micros() as u64);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        let mut last = 0;
        let mut landed = Vec::new();
        for item in items {
            match item {
                Late::Run(flight) => {
                    last = flight.number;
                    texture_back::read_backs(flight.order.iter().map(|&i| flight.lists[i].host()), true);
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    self.finish_bench_timing(flight.timing, flight.fence);
                    landed.push((flight.lists, flight.order));
                }
                Late::Write(at, what, bytes) => landed_write(at, what, bytes, #[cfg(feature = "diagnostics")] last),
                Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
            }
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            bury(last);
            drain_deferred_early_signals(last);
        }
        self.log_messages();
        fill_ahead::landing(0);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                texture_written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                backs,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            // What is still in the air, from the flights that are.
            *backs = late_water::carrying(items);
            *lists = in_the_air(items, crate::texback::holding(), written, texture_written);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        cardsync::results(plan, differs);
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        // `VICTORY_SKIP_WC_BACK` (`crate::census::skip_wc_back`), as in
        // `Host::relay_card_back`.
        let check = crate::census::check_landing();
        let due = crate::census::refetch_due(check);
        gpu_readonly_found(&plan, &differs);
        for (i, r) in plan.ranges.iter().enumerate() {
            for p in 0..r.span.pieces {
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if r.compared
                    && differs[(r.at + p) as usize] == 0
                    && due.as_ref().is_none_or(|due| !crate::census::due(due, r.shadow.census(), lo))
                {
                    continue;
                }
                if lo < hi
                    && !crate::census::skip_back(r.shadow.census(), r.declared, lo, hi, check)
                    && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi))
                {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
            crate::census::compared(r.shadow.census(), r.declared, u64::from(r.span.pieces));
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    // With `VICTORY_QUEUE2` bit 1 the fetch goes to the copy
                    // queue here too, behind everything sent to the direct
                    // queue. Nothing is gained (the card has run it all
                    // when this is reached); the path is the same one the
                    // relay uses, in the plainest run there is.
                    if let Some(second) = crate::queue2::second().filter(|s| s.fetches()) {
                        let copy = second.down.list()?;
                        for &(i, lo, hi, at) in &pieces {
                            copy.1.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                        }
                        let job = second.down.send(copy, &[(&self.fence, *submitted)], total)?;
                        let was_working = working(false);
                        second.down.wait(job, self.event)?;
                        stood(waiting);
                        working(was_working);
                        second.down.stats.waited_us.fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
                        return Ok(());
                    }
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    self.fence.SetEventOnCompletion(*submitted, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                crate::census::merged(shadow.census(), lo, hi, merged, check);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    crate::census::merged(plan.ranges[i].shadow.census(), lo, hi, merged, check);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            copy_back(1, written as u64);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // (4.20: the role is named by `queue::execute_now`, which is the recording thread.)
        // Behind what the queues were given before it and have not run
        // yet (`crate::queue::behind`).
        crate::queue::before_sync();
        let _ = self.submit(runs, false);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        // (4.20: the thread's role is named by the caller -- `queue::worker` is the submitting
        // thread, `queue::before_sync` the late-wait one; naming it here would overwrite both
        // with `LateWait` and hide the submitting thread entirely.)
        if order.is_empty() {
            crate::reaper::recycle(lists, order);
            return;
        }
        late_threads();
        // VIcky (structural stage 0): the burst by place.
        crate::framelog::s_began();
        let apart = split_send();
        let (sent, bvh_sizes) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            if apart && runs.len() > late_most().min(256) {
                // Preserve the unsplittable batch, but don't admit it to LINE.
                self.submit(&runs, false);
                crate::reaper::recycle(lists, order);
                return;
            }
            let bvh_sizes = runs.iter().any(|list| list.bvh_sizes.load(Ordering::Relaxed));
            (self.submit_inner(&runs, true, apart), bvh_sizes)
        };
        let Some((mut submitted, mut sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::reaper::recycle(lists, order);
            return;
        };
        let told = !sent.writes.is_empty();
        let defer_bvh = bvh_sizes && bvh_sizes_defer() && relay();
        if defer_bvh {
            BVH_SIZES_DEFER_STATS[0].fetch_add(1, Ordering::Relaxed);
            if !BVH_SIZES_DEFER_LOGGED.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    "BVH compacted-size flights run ahead without WHY_WRITES settle; frame-begin fence waits for size landing before set_early (VICTORY_BVH_SIZES_DEFER=1)"
                );
            }
        }
        let waits_for_writes = (bvh_sizes && !defer_bvh) || (told && !late_writes());
        let most = {
            let mut line = line();
            let Line {
                line: items,
                written,
                texture_written,
                lists: flying,
                target,
                backs,
                bvh_sizes_until,
                ..
            } = &mut *line;
            let hold = crate::texback::holding();
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied().filter(|_| hold)),
            );
            join_ranges(texture_written, sent.texture_back_ranges.iter().copied());
            *flying += order.len();
            *backs += usize::from(!sent.texture_back_ranges.is_empty());
            *target = *submitted;
            if defer_bvh {
                *bvh_sizes_until = (*bvh_sizes_until).max(sent.number);
            }
            items.push(Late::Run(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                timing: sent.timing,
                back: sent.back,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            *flying >= late_most()
        };
        // Published: `Flight` is already in `LINE` before `victory-sender` runs,
        // so `send_published` always finds its flight and `WHY_READ`/`WHY_WRITES`
        // see its declared ranges immediately.
        if let Some(handoff) = sent.handoff.take() {
            publish(handoff);
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        // publish a frame-begin fence early) until the size output is in
        // title memory. GPU completion alone is not enough.
        #[cfg(feature = "diagnostics")]
        let after_send = crate::wait_trace::stamp();
        if waits_for_writes {
            // The sizes must be in title memory before the queue scheduler
            // may advance past this submission. Waiting for this
            // submission's own flights to land is enough for that
            // (`sizes_barrier`); draining the whole card queue behind them
            // is not, and cost 39.4 ms of the submitting thread's frame.
            if bvh_sizes && sizes_scoped() && !sent.wait_staging {
                sizes_barrier(*submitted, WHY_WRITES);
                #[cfg(feature = "diagnostics")]
                crate::bvhcheck::trace_sizes_landed(*submitted);
            } else {
                self.settle(&mut submitted, WHY_WRITES);
                #[cfg(feature = "diagnostics")]
                if bvh_sizes {
                    crate::bvhcheck::trace_sizes_landed(*submitted);
                }
            }
        } else if sent.wait_staging {
            self.settle(&mut submitted, WHY_SYNC);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        #[cfg(feature = "diagnostics")]
        if crate::wait_trace::active() {
            tracing::info!(submission = sent.number, begin_ns = after_send, end_ns = crate::wait_trace::stamp(),
                           bvh_sizes, wrote = told, "RT producer host post-send");
        }
        drop(submitted);
        land();
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((mut submitted, sent)) = self.submit(&[list], true) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                texture_written,
                lists: flying,
                target,
                backs,
                ..
            } = &mut *line;
            let hold = crate::texback::holding();
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied().filter(|_| hold)),
            );
            join_ranges(texture_written, sent.texture_back_ranges.iter().copied());
            *flying += 1;
            *backs += usize::from(!sent.texture_back_ranges.is_empty());
            *target = *submitted;
            items.push(Late::Run(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                timing: sent.timing,
                back: sent.back,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        if sent.wait_staging {
            self.settle(&mut submitted, WHY_SYNC);
        }
        drop(submitted);
        number
    }

    /// `victory-sender`: finishes heap-sync join, `card_record`, and D3D12 queue
    /// submission for a published `Handoff` without holding `self.submitted`.
    fn send_published(&self, mut h: Handoff) {
        let began = std::time::Instant::now();
        if h.flown && self.card_results_low() {
            let waiting = std::time::Instant::now();
            sender_wait(|line| !line.settling && !line.line.iter().any(|l| matches!(l, Late::Run(f) if f.fence < h.fence)));
            SPLIT_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let card = h.take.take().and_then(|take| self.card_record(take, None, h.flown, h.fence));
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            h.lists.push(Some(check));
        }
        if let Some(card) = card {
            let mut line = line();
            match line.line.iter_mut().find_map(|l| match l {
                Late::Run(f) if f.number == h.number => Some(f),
                _ => None,
            }) {
                Some(flight) => flight.card = Some(card),
                None => fail(format_args!("a published submission is missing from LINE (VICTORY_SUBMIT_SPLIT)")),
            }
        }
        if let Some(sync) = h.sync.take() {
            let joined = sync.finish();
            crate::descriptor::make_waiting();
            crate::descriptor::left::add2_timed(
                crate::descriptor::left::K::Joins,
                crate::descriptor::left::K::JoinUs,
                joined,
            );
        }
        // SAFETY: closed lists; the fence is ours, and `h.fence` was allocated
        // under `self.submitted` in the exact FIFO order `victory-sender` drains.
        let signalled = unsafe {
            self.queue.ExecuteCommandLists(&h.lists);
            self.queue.Signal(&self.fence, h.fence)
        };
        self.card_sent();
        lanes::sent();
        awake::sent(&self.device);
        if let Err(e) = signalled {
            fail(format_args!("a published submission sent ahead could not be followed by a signal ({e})"));
        }
        RELAY_MOVED.notify_one();
        SPLIT_STATS[0].fetch_add(1, Ordering::Relaxed);
        SPLIT_STATS[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        wait_sent();
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            // (`VICTORY_TEXTURE_BACK_ASYNC`: and the copy-backs the landing
            // thread handed to their writer.)
            crate::texback::drain();
            return;
        }
        frontwide::discard_prestage();
        let was_working = working(true);
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.texture_written.clear();
                line.lists = 0;
                line.backs = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                unsafe {
                    match self.fence.SetEventOnCompletion(*submitted, self.event) {
                        Ok(()) => {
                            working(false);
                            WaitForSingleObject(self.event, INFINITE);
                            stood(waiting);
                            working(true);
                        }
                        Err(e) => tracing::warn!(error = %e, "submissions sent ahead not waited for"),
                    }
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                submission_us(1, gpu.as_micros() as u64);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                let at_card = std::time::Instant::now();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                back_split(1, at_card.elapsed().as_micros() as u64);
                let at_hand = std::time::Instant::now();
                hand_back(&back);
                back_split(2, at_hand.elapsed().as_micros() as u64);
                copy_back(0, copying.elapsed().as_micros() as u64);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(flight) => {
                        last = flight.number;
                        texture_back::read_backs(flight.order.iter().map(|&i| flight.lists[i].host()), false);
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => landed_write(at, what, bytes, #[cfg(feature = "diagnostics")] last),
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
                drain_deferred_early_signals(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    fn submit<'a>(&'a self, runs: &[&HostList], late: bool) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        self.submit_inner(runs, late, false)
    }

    fn submit_inner<'a>(
        &'a self,
        runs: &[&HostList],
        late: bool,
        apart: bool,
    ) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        #[cfg(feature = "diagnostics")]
        let mut tl = crate::timeline::Submission::begin();
        #[cfg(feature = "diagnostics")]
        let prepare_ns = crate::wait_trace::stamp();
        #[cfg(feature = "diagnostics")]
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        #[cfg(feature = "diagnostics")]
        crate::profile::seen(crate::profile::Seen::Submit);
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        #[cfg(feature = "diagnostics")]
        let lock_began = std::time::Instant::now();
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.wait(crate::timeline::Cause::Lock, lock_began);
            tl.mark(crate::timeline::Phase::Lock);
        }
        #[cfg(feature = "diagnostics")]
        let lock_ns = crate::wait_trace::stamp();
        let was_working = working(true);
        submitting(1, runs.len());
        let split_active = late && split_send();
        if split_active {
            // LINE counts pending, sent, and currently landing host lists.
            let room = late_most().min(256) - runs.len();
            relay_wait(WHY_MOST, |line| line.lists <= room);
        }
        // VIcky (`VICTORY_HEAP_PASS_BESIDE=1`): the passes over the heap's
        // buffer views these lists wait for have ended, and their refreshes
        // stand in their lists' steps, before anything below reads those
        // steps or sends the lists (`crate::draw::heap_pass`).
        if crate::draw::heap_pass::beside() {
            // (VIcky, PF5b's meter: this submission's place in the burst.)
            crate::draw::heap_pass::submission_begins();
            for list in runs {
                list.join_heap_passes();
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::Passes);
        }
        #[cfg(feature = "diagnostics")]
        let passes_ns = crate::wait_trace::stamp();
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write. VIcky (`VICTORY_HEAP_SYNC_AT_SUBMIT`): a sync
        // started ahead is not taken by a submission that settled before
        // its sync's place (`crate::descriptor::at_submit`), if that
        // settle had flights to land.
        let mut settled_first = !late && flying();
        if !late {
            frontwide::discard_prestage();
            wait_sent();
            self.settle(&mut submitted, WHY_SYNC);
        } else if let Some(mut why) = late_blocked(runs) {
            settled_first = true;
            let reading = texture_back::reading(runs);
            loop {
                // VIcky (`VICTORY_FILL_LATCH_PIECE=1`): a wait for a fill
                // of a latched piece is timed (`fill_ahead`).
                let latch = fill_ahead::blocked_by_latch().then(std::time::Instant::now);
                #[cfg(feature = "diagnostics")]
                let settle_began = std::time::Instant::now();
                if relay_exact() && why == WHY_READ {
                    // Only until the flights that may write what is read have
                    // landed: their copy-back's end, not the card's other work.
                    relay_wait(why, |line| blocked_by(&line.written, runs, false).is_none());
                } else {
                    self.settle(&mut submitted, why);
                }
                #[cfg(feature = "diagnostics")]
                if let Some(tl) = tl.as_mut() {
                    tl.wait(crate::timeline::Cause::of_why(why), settle_began);
                }
                if let Some(waited) = latch {
                    fill_ahead::latch_waited(waited.elapsed());
                }
                // By piece, a pass that waits notes no fill as read ahead:
                // the fills that go ahead of what is still in the air are
                // noted now, and a piece latched by a landing meanwhile can
                // make this submission wait again.
                if !fill_ahead::by_piece() {
                    break;
                }
                match late_blocked(runs) {
                    Some(again) => why = again,
                    None => break,
                }
            }
            texture_back::waited(reading);
        } else {
            texture_back::went_ahead(runs);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::Deps);
        }
        #[cfg(feature = "diagnostics")]
        let deps_ns = crate::wait_trace::stamp();
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted. VIcky
        // (`VICTORY_HEAP_SYNC_BESIDE=1`): on a thread of its own from the
        // start of the refreshes to the snapshots' end, below
        // (`crate::descriptor::beside` says why that order holds).
        let beside = crate::descriptor::beside::on();
        if !beside {
            crate::descriptor::sync_heaps();
        }
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::Sync);
        }
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        #[cfg(feature = "diagnostics")]
        let sweep_ns = crate::wait_trace::stamp();
        if !behind {
            // VIcky: a sync started ahead never meets the sweep.
            crate::descriptor::at_submit::before_sweep();
            wait_sent();
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + 1500 {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            crate::descriptor::at_submit::before_sweep();
            settled_first = true;
            self.settle(&mut submitted, WHY_SYNC);
            wait_sent();
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::Sweep);
        }
        #[cfg(feature = "diagnostics")]
        let swept_ns = crate::wait_trace::stamp();
        let behind = late && flying();
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        // VIcky: the heap sync starts here, after the sweep, and this
        // thread goes on once it has asked for the heaps' pages (ahead of
        // the submission's own asking). With `VICTORY_HEAP_SYNC_AT_SUBMIT`
        // it may be the one started for this submission while it waited
        // in line (`crate::descriptor::at_submit`).
        let beside = beside.then(|| {
            let stamps = runs.iter().map(|l| l.handed.load(Ordering::SeqCst));
            crate::descriptor::at_submit::start(stamps, settled_first)
        });
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::Refresh);
        }
        #[cfg(feature = "diagnostics")]
        let refresh_ns = crate::wait_trace::stamp();
        #[cfg(feature = "diagnostics")]
        let mut steps: Option<[StepCost; DeferredKind::ALL.len()]> = (refresh_ns != 0).then(Default::default);
        #[cfg(feature = "diagnostics")]
        let block_cpu = (refresh_ns != 0).then(crate::framelog::thread_times);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let mut batch = Batch { lanes: lanes::Lanes::begin(), ..Batch::default() };
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // Of the copies the one asking below names, those it found to be
        // view memory the guards hold (the copies line's pairs).
        let mut views: Vec<usize> = Vec::new();
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        if crate::watch::once() {
            #[cfg(feature = "diagnostics")]
            if let Some(tl) = tl.as_mut() {
                tl.sub_open(crate::timeline::Sub::AskSpans);
            }
            let mut keys: Vec<usize> = Vec::new();
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            let mut idx_by_ptr: FxHashMap<usize, usize> = FxHashMap::default();
            for list in runs {
                let mut d = list.deferred();
                if frontwide::prestage_on() {
                    d.ensure_prep();
                    for (shadow, from, to) in &d.prep.refresh_spans {
                        if !shadow.unwatched() {
                            let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                            match idx_by_ptr.get(&ptr) {
                                Some(&idx) => {
                                    let span = &mut ranges[idx];
                                    *span = (span.0.min(*from), span.1.max(*to));
                                }
                                None => {
                                    idx_by_ptr.insert(ptr, keys.len());
                                    keys.push(ptr);
                                    ranges.push((*from, *to));
                                }
                            }
                        }
                    }
                    continue;
                }
                for step in &d.copies {
                    if let Step::Refresh(shadow, address, len) = step
                        && !shadow.unwatched()
                    {
                        let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                        let end = *address + *len;
                        match idx_by_ptr.get(&ptr) {
                            Some(&idx) => {
                                let span = &mut ranges[idx];
                                *span = (span.0.min(*address), span.1.max(end));
                            }
                            None => {
                                idx_by_ptr.insert(ptr, keys.len());
                                keys.push(ptr);
                                ranges.push((*address, end));
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(tl) = tl.as_mut() {
                tl.sub_open(crate::timeline::Sub::AskOnce);
            }
            crate::watch::ask_once(&ranges, |i| views.push(keys[i]));
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if behind && stale_under_flights(runs) {
                let settling = std::time::Instant::now();
                self.settle(&mut submitted, WHY_STALE);
                #[cfg(feature = "diagnostics")]
                if let Some(tl) = tl.as_mut() {
                    tl.wait(crate::timeline::Cause::Stale, settling);
                }
                settled += settling.elapsed();
                crate::watch::ask_once(&ranges, |_| {});
            }
        } else if behind && stale_under_flights(runs) {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            #[cfg(feature = "diagnostics")]
            if let Some(tl) = tl.as_mut() {
                tl.wait(crate::timeline::Cause::Stale, settling);
            }
            settled += settling.elapsed();
        }
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.sub_close();
            tl.mark(crate::timeline::Phase::Ask);
        }
        #[cfg(feature = "diagnostics")]
        let lists_ns = crate::wait_trace::stamp();
        #[cfg(feature = "diagnostics")]
        let lists_cpu = (lists_ns != 0).then(crate::framelog::thread_times);
        // VIcky ([`front`]): the submission's refreshes by part; with
        // `VICTORY_REFRESH_FRONT=1` the first part's copies are brought up
        // to date now, the others' after the step that starts each.
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.sub_open(crate::timeline::Sub::Walk);
        }
        if front::on() || cfg!(feature = "diagnostics") {
            let walk = front::walk(runs, front::on());
            // 4.20: what the walk read, so its ms can be said as a function of something.
            #[cfg(feature = "diagnostics")]
            {
                let w = *front::LAST_WALKED.lock().unwrap_or_else(|e| e.into_inner());
                crate::timeline::walked(
                    w.steps, w.touches, w.refresh, w.write, w.title,
                    w.parts, w.pairs, w.largest, w.named, w.kept,
                );
            }
            // 3c: `front::count` builds a HashSet of the view copies and walks every pair --
            // 3.05-3.21 ms a submission, ~12 % of this thread's call. It is opt-in
            // (`VICTORY_FRONT_COUNT=1`) so a timing run does not measure its own probe.
            #[cfg(feature = "diagnostics")]
            if front::count_on() {
                #[cfg(feature = "diagnostics")]
                if let Some(tl) = tl.as_mut() {
                    tl.sub_open(crate::timeline::Sub::Count);
                }
                front::count(&walk.parts, &views);
                #[cfg(feature = "diagnostics")]
                if let Some(tl) = tl.as_mut() {
                    tl.sub_open(crate::timeline::Sub::Deferred);
                }
            }
            if front::on() {
                if !settled_first && settled.is_zero() && late {
                    frontwide::adopt_prestage(runs, &mut batch.current);
                } else {
                    frontwide::discard_prestage();
                }
                batch.front_begin(walk);
            }
        }
        drop(views);
        for (i, list) in runs.iter().enumerate() {
            #[cfg(feature = "diagnostics")]
            if let Some(tl) = tl.as_mut() {
                tl.sub_open(crate::timeline::Sub::Deferred);
            }
            list.run_deferred(&mut batch, i, #[cfg(feature = "diagnostics")] &mut steps, #[cfg(feature = "diagnostics")] tl.as_mut());
            #[cfg(feature = "diagnostics")]
            if let Some(tl) = tl.as_mut() {
                tl.sub_open(crate::timeline::Sub::Notes);
            }
            firsts.push(lists.len());
            // Shaders' notes in the card's memory, once a frame: copied
            // back and cleared ahead of everything the submission runs
            // (`crate::memory::notes`; in the first run's group when each
            // run is timed on its own).
            if i == 0
                && let Some(notes) = crate::memory::notes::list(this_submission)
            {
                lists.push(Some(notes));
            }
            #[cfg(feature = "diagnostics")]
            let prelude_time = steps.as_mut().map(|costs| StepTimer {
                cost: &mut costs[DeferredKind::Prelude as usize], start: std::time::Instant::now(), list: i,
            });
            if let Some(prelude) = list.prelude() {
                lists.push(Some(prelude));
            }
            #[cfg(feature = "diagnostics")]
            drop(prelude_time);
            #[cfg(feature = "diagnostics")]
            if let Some(tl) = tl.as_mut() {
                tl.sub_open(crate::timeline::Sub::Cast);
            }
            lists.push(list.list.cast().ok());
        }
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.sub_close();
        }
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::Lists);
        }
        #[cfg(feature = "diagnostics")]
        let flush_ns = crate::wait_trace::stamp();
        #[cfg(feature = "diagnostics")]
        let lists_end_cpu = (flush_ns != 0).then(crate::framelog::thread_times);
        #[cfg(feature = "diagnostics")]
        let mut flush_trace = (flush_ns != 0).then(FlushTrace::default);
        batch.flush_inner(#[cfg(feature = "diagnostics")] flush_trace.as_mut());
        batch.flush();
        batch.front_end();
        crate::watch::ask_once_end();
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::Flush);
        }
        #[cfg(feature = "diagnostics")]
        let snapshots_ns = crate::wait_trace::stamp();
        // VIcky (`VICTORY_HEAP_SYNC_AT_SUBMIT`): the steps are done and the
        // asking has ended: the next submission's sync may start now, while
        // it waits in line.
        if beside.is_some() {
            crate::descriptor::at_submit::ahead();
        }
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::Snapshots);
        }
        #[cfg(feature = "diagnostics")]
        let heap_join_ns = crate::wait_trace::stamp();
        let flown = late && relay();
        let bench_timing = GpuTiming::take(self);
        #[cfg(feature = "diagnostics")]
        let diagnostic_timing = timing();
        #[cfg(not(feature = "diagnostics"))]
        let diagnostic_timing = false;
        let want_split = late && apart && !diagnostic_timing;
        let mut taken = want_split.then(|| {
            batch.lanes.finish();
            self.card_take(runs, true)
        });
        let do_publish = taken.as_ref().is_some_and(|(take, order)| {
            order.is_none() && take.as_ref().is_none_or(|t| !t.borrows_staging)
        });
        if want_split && !do_publish {
            SPLIT_STATS[4].fetch_add(1, Ordering::Relaxed);
        }
        if !do_publish {
            wait_sent();
        }
        let can_defer_sync = do_publish && !crate::descriptor::left::checking();
        let mut joined = std::time::Duration::ZERO;
        let mut _covered = false;
        let mut deferred_sync = None;
        if let Some(beside) = beside {
            #[cfg(feature = "diagnostics")]
            let join_began = std::time::Instant::now();
            let (for_sender, waited, covered) = beside.defer_to_sender(can_defer_sync);
            deferred_sync = for_sender;
            joined = waited;
            _covered = covered;
            if deferred_sync.is_none() {
                #[cfg(feature = "diagnostics")]
                if let Some(tl) = tl.as_mut() {
                    tl.wait(crate::timeline::Cause::HeapJoin, join_began);
                }
                crate::descriptor::make_waiting();
                crate::descriptor::left::add2_timed(
                    crate::descriptor::left::K::Joins,
                    crate::descriptor::left::K::JoinUs,
                    joined,
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::HeapJoin);
        }
        #[cfg(feature = "diagnostics")]
        let capacity_ns = crate::wait_trace::stamp();
        if deferred_sync.is_none() {
            crate::descriptor::left::check_submission(runs);
        }
        #[cfg(feature = "diagnostics")]
        crate::descriptor::burst::submitted(crate::descriptor::beside::on(), joined, _covered);
        if !want_split {
            batch.lanes.finish();
        }
        crate::draw::slot_audit::submitted(runs);
        crate::draw::frame_dump::submitted(runs);
        if !do_publish {
            // No direct-queue order lock is held while waiting for the relay.
            if flown && self.card_results_low() {
                let settling = std::time::Instant::now();
                self.settle(&mut submitted, WHY_MOST);
                #[cfg(feature = "diagnostics")]
                if let Some(tl) = tl.as_mut() {
                    tl.wait(crate::timeline::Cause::Most, settling);
                }
                settled += settling.elapsed();
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::Capacity);
        }
        #[cfg(feature = "diagnostics")]
        let card_ns = crate::wait_trace::stamp();
        #[cfg(feature = "diagnostics")]
        let card_began = std::time::Instant::now();
        let (mut card_taken, mut card_order) = taken.take().unwrap_or_else(|| self.card_take(runs, false));
        let wait_staging = split_active && card_taken.as_ref().is_some_and(|t| t.borrows_staging);
        #[cfg(windows)]
        if late {
            frontwide::kick_prestage_next(runs);
        }
        let card = if do_publish {
            None
        } else {
            let plan = card_taken.take().and_then(|t| self.card_record(t, card_order.take(), flown, *submitted + 1));
            #[cfg(feature = "diagnostics")]
            if let Some(tl) = tl.as_mut() {
                tl.wait(crate::timeline::Cause::Card, card_began);
            }
            if let Some(check) = plan.as_ref().and_then(|c| c.check.clone()) {
                lists.push(Some(check));
            }
            plan
        };
        let prepared = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::CardBefore);
        }
        #[cfg(feature = "diagnostics")]
        let block_end_cpu = block_cpu.map(|_| crate::framelog::thread_times());
        if late {
            *submitted += 1;
            #[cfg(feature = "diagnostics")]
            let send = crate::wait_trace::Send { prepare_ns, lock_ns, send_ns: crate::wait_trace::stamp() };
            let handoff = if do_publish {
                Some(Handoff {
                    number: this_submission,
                    fence: *submitted,
                    flown,
                    lists,
                    take: card_taken.take(),
                    sync: deferred_sync,
                })
            } else {
                // SAFETY: closed lists; the fence is ours.
                let signalled = unsafe {
                    self.queue.ExecuteCommandLists(&lists);
                    self.queue.Signal(&self.fence, *submitted)
                };
                self.card_sent();
                lanes::sent();
                awake::sent(&self.device);
                if let Err(e) = signalled {
                    fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
                }
                None
            };
            #[cfg(feature = "diagnostics")]
            if crate::wait_trace::active() {
                tracing::info!(submission = this_submission, lists = runs.len(), prepare_ns, lock_ns,
                               passes_ns, deps_ns, sweep_ns, swept_ns, refresh_ns, send_ns = send.send_ns,
                               "RT producer host preparation");
                let delta = |before: Option<(u64, u64)>, after: Option<(u64, u64)>| {
                    before.zip(after).map(|((u0, k0), (u1, k1))| (u1 - u0, k1 - k0))
                };
                tracing::info!(
                    submission = this_submission, refresh_ns, lists_ns, flush_ns, snapshots_ns,
                    heap_join_ns, capacity_ns, card_ns, send_ns = send.send_ns,
                    lists_cpu_us = ?delta(lists_cpu, lists_end_cpu), block_cpu_us = ?delta(block_cpu, block_end_cpu),
                    "RT producer preparation split"
                );
                if let Some(trace) = flush_trace {
                    trace.report(this_submission, snapshots_ns);
                }
                if let Some(costs) = steps {
                    for (kind, cost) in DeferredKind::ALL.into_iter().zip(costs).filter(|(_, c)| c.count != 0) {
                        tracing::info!(submission = this_submission, ?kind, count = cost.count,
                                       total_ns = cost.total_ns, max_ns = cost.max_ns,
                                       max_start_ns = cost.max_start_ns, max_list = cost.max_list,
                                       "RT producer deferred steps");
                    }
                }
            }
            let mut back: Vec<Declared> = Vec::new();
            let mut back_idx: FxHashMap<usize, (usize, FxHashSet<(usize, usize)>)> = FxHashMap::default();
            let mut writes = Vec::new();
            let mut texture_back_ranges = Vec::new();
            #[cfg(feature = "diagnostics")]
            let trace_active = crate::wait_trace::active();
            for list in runs {
                let mut d = list.deferred();
                if frontwide::prestage_on() {
                    d.ensure_prep();
                    for (shadow, address, len) in &d.prep.gpu_writes {
                        let range = (*address, *address + *len);
                        let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                        match back_idx.get_mut(&ptr) {
                            Some((idx, seen)) => {
                                if seen.insert(range) {
                                    back[*idx].1.push(range);
                                }
                            }
                            None => {
                                let idx = back.len();
                                let mut seen = FxHashSet::default();
                                seen.insert(range);
                                back_idx.insert(ptr, (idx, seen));
                                back.push((shadow.clone(), vec![range]));
                            }
                        }
                    }
                } else {
                    for step in &d.copies {
                        if let Step::GpuWrite(shadow, address, len) = step {
                            let range = (*address, *address + *len);
                            let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                            match back_idx.get_mut(&ptr) {
                                Some((idx, seen)) => {
                                    if seen.insert(range) {
                                        back[*idx].1.push(range);
                                    }
                                }
                                None => {
                                    let idx = back.len();
                                    let mut seen = FxHashSet::default();
                                    seen.insert(range);
                                    back_idx.insert(ptr, (idx, seen));
                                    back.push((shadow.clone(), vec![range]));
                                }
                            }
                        }
                    }
                }
                #[cfg(feature = "diagnostics")]
                if trace_active {
                    for &(at, what, bytes) in &d.writes {
                        crate::wait_trace::sent(this_submission, list.list.as_raw() as usize, at, what, bytes, &list.wait_timing, send);
                    }
                }
                writes.extend_from_slice(&d.writes);
                texture_back_ranges.extend(d.texture_backs.iter().map(crate::texback::Back::range));
            }
            submission_us(0, (prepared - started).saturating_sub(settled + joined).as_micros() as u64);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            #[cfg(feature = "diagnostics")]
            if let Some(tl) = tl.take() {
                tl.finish(crate::timeline::Phase::After);
            }
            let sent = Sent {
                number: this_submission,
                card,
                timing: bench_timing,
                back,
                texture_back_ranges,
                writes,
                handoff,
                wait_staging,
            };
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        submitting(2, runs.len());
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                self.card_sent();
                lanes::sent();
                awake::sent(&self.device);
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                match waited {
                    Ok(()) => {
                        #[cfg(feature = "diagnostics")]
                        if let Some(tl) = tl.as_mut() {
                            tl.mark(crate::timeline::Phase::Send);
                        }
                        working(false);
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        working(true);
                        // 4.20: the submitter's own wait for the card.
                        #[cfg(feature = "diagnostics")]
                        if let Some(tl) = tl.as_mut() {
                            tl.wait(crate::timeline::Cause::CardDone, started);
                        }
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        drain_deferred_early_signals(this_submission);
        let gpu = prepared.elapsed();
        submission_us(0, (prepared - started).saturating_sub(joined).as_micros() as u64);
        submission_us(1, gpu.as_micros() as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.as_mut() {
            tl.mark(crate::timeline::Phase::Send);
        }
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        let at_card = std::time::Instant::now();
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        back_split(1, at_card.elapsed().as_micros() as u64);
        let at_declared = std::time::Instant::now();
        let back = declared_writes(runs);
        back_split(0, at_declared.elapsed().as_micros() as u64);
        let at_hand = std::time::Instant::now();
        hand_back(&back);
        back_split(2, at_hand.elapsed().as_micros() as u64);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        copy_back(0, copying.elapsed().as_micros() as u64);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            texture_back::read_backs(std::iter::once(*list), false);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
                #[cfg(feature = "diagnostics")]
                crate::wait_trace::write("waited", this_submission, list.list.as_raw() as usize, at, what, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // 4.20: close the waited submission's timeline (the card's fetch and
        // merge, the declared writes and the hand-back are the `after` phase).
        #[cfg(feature = "diagnostics")]
        if let Some(tl) = tl.take() {
            tl.finish(crate::timeline::Phase::After);
        }
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// With the frame line (`VICTORY_D3D12_DEBUG=1`, diagnostics builds):
    /// the debug layer's messages since the last call go to our log, the
    /// first five of each kind in full, the rest counted, with one line of
    /// the counts by kind.
    ///
    /// They were only read when the device was lost ([`fail`]): a run that
    /// survived (run 205) said nothing of what the layer had found, and
    /// what it finds is what a driver's fault would have to be traced back
    /// to (an object let go while the card uses it, a resource in the
    /// wrong state, a view of something gone).
    pub(crate) fn drain_messages(&self) {
        let Some(queue) = &self.messages else {
            return;
        };
        static SEEN: Mutex<std::collections::BTreeMap<i32, (u64, i32)>> = Mutex::new(std::collections::BTreeMap::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        let stored = unsafe {
            let stored = queue.GetNumStoredMessages();
            for i in 0..stored {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let kind = seen.entry(m.ID.0).or_insert((0, m.Severity.0));
                    kind.0 += 1;
                    if kind.0 <= 5 {
                        let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                        let text = String::from_utf8_lossy(text);
                        let text = text.trim_end_matches('\0');
                        tracing::warn!(id = m.ID.0, severity = m.Severity.0, nth = kind.0, "D3D12 debug layer: {text}");
                    }
                }
            }
            queue.ClearStoredMessages();
            stored
        };
        if stored > 0 {
            let counts: Vec<String> = seen.iter().map(|(id, (n, severity))| format!("id {id} (severity {severity}) x{n}")).collect();
            tracing::info!(
                "D3D12 debug layer messages so far by kind (severity 0 corruption, 1 error, 2 warning, 3 info, 4 message): {}",
                counts.join(", ")
            );
        }
    }

    /// The host device (`crate::cardmeter`).
    pub(crate) fn device(&self) -> &ID3D12Device {
        &self.device
    }

    /// Ticks a second of the queue's timestamps; 0 if it has none.
    pub(crate) fn timestamp_frequency(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(0)
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        self.twins_to_depth();
        self.textures_back();
        let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((scratch, _)) = scratch {
            self.indirect_common(&scratch);
        }
        self.card_budget_out();
        // The scratch buffers its prelude fills and leaves readable as
        // arguments: common again behind the list, as every scratch buffer.
        for set in self.gather.lock().unwrap_or_else(|e| e.into_inner()).sets.iter().filter(|s| s.records() > 0) {
            // SAFETY: an open list and a live buffer.
            unsafe {
                self.list.ResourceBarrier(&[transition(
                    &set.scratch,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
        }
        crate::cardmeter::end(&self.list, crate::cardmeter::Span::from_raw(self.pipeline_meter.swap(u32::MAX, Ordering::Relaxed)));
        crate::cardmeter::end_named(
            &self.list,
            crate::cardmeter::Span::from_raw(self.meter.swap(u32::MAX, Ordering::Relaxed)),
            &self.pipelines.lock().unwrap_or_else(|e| e.into_inner()),
        );
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        self.is_closed.store(true, Ordering::Relaxed);
        self.cleared_after_run.store(false, Ordering::Relaxed);
        if frontwide::prestage_on() {
            let mut d = self.deferred();
            if d.heap_passes.is_empty() {
                d.ensure_prep();
            }
        }
    }

    #[inline]
    pub(crate) fn closed(&self) -> bool {
        self.is_closed.load(Ordering::Relaxed)
    }

    /// Ensures `cardmeter` is active on a newly created open command list.
    pub(crate) fn begin_meter_if_none(&self) {
        if self.meter.load(Ordering::Relaxed) == u32::MAX {
            self.meter.store(
                crate::cardmeter::begin(&self.list, crate::cardmeter::Kind::Lists).raw(),
                Ordering::Relaxed,
            );
        }
    }
    /// Closes a newly created empty placeholder list without taking `close()`'s
    /// per-recording mutexes.
    pub(crate) fn close_empty(&self) {
        if !self.is_closed.load(Ordering::Relaxed) {
            crate::cardmeter::end(
                &self.list,
                crate::cardmeter::Span::from_raw(self.pipeline_meter.swap(u32::MAX, Ordering::Relaxed)),
            );
            crate::cardmeter::end_named(
                &self.list,
                crate::cardmeter::Span::from_raw(self.meter.swap(u32::MAX, Ordering::Relaxed)),
                &Default::default(),
            );
            // SAFETY: `self.list` is open (`!is_closed`) and owned exclusively during `close_empty`.
            if let Err(e) = unsafe { self.list.Close() } {
                fail(format_args!("an empty host command list did not close ({e})"));
            }
            self.is_closed.store(true, Ordering::Release);
            self.cleared_after_run.store(true, Ordering::Release);
        }
    }


    /// Releases per-recording Rust state and returns upload scratch chunks to
    /// the spare pool once the GPU finishes executing the list, while keeping
    /// the D3D12 command list in its closed state so `detach` avoids 1,000+
    /// redundant `allocator.Reset` + `list.Reset` + `list.Close` driver locks/frame.
    pub(crate) fn clear_after_run(&self) {
        #[cfg(feature = "diagnostics")]
        self.wait_timing.reset();
        self._alive.used();
        self.changed_something();
        self.recording_id.store(next_recording_id(), Ordering::Relaxed);
        self.deferred().clear();
        self.refresh_epoch.store(next_refresh_epoch(), Ordering::Release);
        self.bvh_sizes.store(false, Ordering::Relaxed);
        self.twins_writing.store(false, Ordering::Relaxed);
        self.gather_closed.store(false, Ordering::Relaxed);
        self.heap_buffers_used.store(false, Ordering::Relaxed);
        crate::draw::bake_uploads::reset(self);
        crate::draw::frame_dump::reset(self);
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.state_epoch.store(next_state_epoch(), Ordering::Release);
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.seen_psos.lock().unwrap_or_else(|e| e.into_inner()).clear();
        {
            let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
            let Gather { closed, sets, spare, .. } = &mut *gather;
            *closed = false;
            for set in sets.drain(..) {
                if spare.len() < GATHER_SETS {
                    spare.push(set.into_scratch());
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        self.cleared_after_run.store(true, Ordering::Release);
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let was_closed = self.is_closed.load(Ordering::Acquire);
        if !was_closed || !self.cleared_after_run.swap(false, Ordering::AcqRel) {
            self.clear_after_run();
            self.cleared_after_run.store(false, Ordering::Release);
        }
        if !self.is_closed.load(Ordering::Relaxed) {
            // SAFETY: `self.list` is open (`!is_closed`) and must be closed before resetting its allocator.
            let _ = unsafe { self.list.Close() };
            self.is_closed.store(true, Ordering::Release);
        }
        // SAFETY: the list is closed and not executing on the GPU.
        let reset = unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        };
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        self.is_closed.store(false, Ordering::Release);
        self.meter.store(
            crate::cardmeter::begin(&self.list, crate::cardmeter::Kind::Lists).raw(),
            Ordering::Relaxed,
        );
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    #[inline]
    pub(crate) fn recording_id(&self) -> u64 {
        self.recording_id.load(Ordering::Relaxed)
    }

    /// Lock-free per-recording first-use check for `State::heap_buffers`
    /// (avoiding `deferred` mutex + `HashSet` probe on ~9.3k bindless draws/frame).
    #[inline]
    pub(crate) fn take_heap_buffers_once(&self) -> bool {
        !self.heap_buffers_used.load(Ordering::Relaxed)
            && !self.heap_buffers_used.swap(true, Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_list_epoch(), Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn list6(&self) -> Option<&ID3D12GraphicsCommandList6> {
        self.list6.as_ref()
    }

    #[inline]
    pub(crate) fn refresh_epoch(&self) -> u64 {
        self.refresh_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn state_epoch(&self) -> u64 {
        self.state_epoch.load(Ordering::Acquire)
    }

    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let state_ep = self.state_epoch();
        let tex_ep = crate::resource::tex_epoch();
        let key = resource as usize;
        let h = (key as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ u64::from(wanted).wrapping_mul(0x517c_c1b7_2722_0a95);
        let idx = ((h >> 56) as usize) ^ ((h as usize) & 0xff);
        let hit = TLS_TEX_STATE.with(|c| {
            // SAFETY: thread-local `Cell` read non-reentrantly.
            let e = unsafe { (&*c.as_ptr())[idx] };
            e.state_ep == state_ep
                && e.tex_ep == tex_ep
                && e.resource == key
                && e.wanted == wanted
        });
        if hit {
            return None;
        }
        let copy = crate::resource::host_copy(resource)?;
        let res = self.transition_copy(resource, copy, wanted);
        let after_state_ep = self.state_epoch();
        let after_tex_ep = crate::resource::tex_epoch();
        if after_tex_ep == tex_ep {
            TLS_TEX_STATE.with(|c| {
                // SAFETY: thread-local `Cell` updated non-reentrantly.
                unsafe { (&mut *c.as_ptr())[idx] = TlsTexState {
                    state_ep: after_state_ep,
                    tex_ep: after_tex_ep,
                    resource: key,
                    wanted,
                } };
            });
        }
        res
    }

    /// [`HostList::transition`] when the caller already looked up `copy`.
    pub(crate) fn transition_copy(
        &self,
        resource: crate::object::This,
        copy: std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        // SAFETY: `self.states` retains `copy` until `HostList::reset`.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for(copy.d3d_flags, wanted);
        // VIcky (`VICTORY_PICKED_MAKE_OWN`): a write ends uploads into it.
        crate::pickown::state(resource, wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.state_epoch.store(next_state_epoch(), Ordering::Release);
                self.changed_something();
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.state_epoch.store(next_state_epoch(), Ordering::Release);
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_for(copy.d3d_flags, wanted);
        self.changed_something();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                self.state_epoch.store(next_state_epoch(), Ordering::Release);
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.state_epoch.store(next_state_epoch(), Ordering::Release);
                }
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        self.twin_use_with(colour, write, depth, twin)
    }

    /// [`HostList::twin_use`] when the caller already holds `depth` and `twin`.
    pub(crate) fn twin_use_with(
        &self,
        colour: bool,
        write: bool,
        depth: std::sync::Arc<crate::resource::HostTexture>,
        twin: std::sync::Arc<crate::resource::Twin>,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed = false;
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| {
                changed = true;
                TwinUse {
                    depth: depth.clone(),
                    twin: twin.clone(),
                    needs: [false; 2],
                    behind: [None; 2],
                    writing: false,
                    late: false,
                }
            });
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                changed = true;
                false
            }
        };
        if u.behind[side] != Some(false) {
            u.behind[side] = Some(false);
            changed = true;
        }
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => {
                u.writing = true;
                self.twins_writing.store(true, Ordering::Relaxed);
                changed = true;
            }
            (true, false) => {
                if u.behind[1] != Some(true) {
                    u.behind[1] = Some(true);
                    changed = true;
                }
            }
            (false, _) => {}
        }
        // shortcut: the depth plane's twin is not drawn into the plane
        // here: the pass sets a pipeline and a target of ours, which a list
        // still recording the title's commands cannot take. This use sees
        // the plane as it was; the pass runs when the list closes
        // (`twins_to_depth`). Counted.
        if copy && !colour && twin.plane.is_some() {
            u.late = true;
            changed = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        drop(twins);
        if changed {
            self.changed_something();
        }
        if copy {
            self.twin_copy(&depth, &twin, colour);
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. Only
    /// for a list that records nothing of the title's afterwards
    /// (`record_plane_pass`).
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(&self.list, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    fn twins_to_depth(&self) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        if !self.twins_writing.swap(false, Ordering::Relaxed) {
            return;
        }
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let mut any = false;
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
            any = true;
        }
        drop(twins);
        if any {
            self.changed_something();
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind.
    fn prelude(&self) -> Option<ID3D12CommandList> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = copying.get(key).copied().unwrap_or(real);
            (real != *first)
                .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        // The records the list's draws read from slots (`crate::indirect::gather`).
        let gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        let gathered = gather.sets.iter().any(|s| s.records() > 0);
        if barriers.is_empty() && syncs.is_empty() && !gathered {
            return None;
        }
        let Some((allocator, list)) = self
            .prelude
            .get_or_init(|| host().and_then(|h| h.make_prelude()))
            .as_ref()
        else {
            fail(format_args!("no host list for a state prelude"));
        };
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live.
        let recorded = unsafe {
            allocator.Reset().and_then(|()| {
                list.Reset(allocator, None)?;
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                if gathered {
                    // The slots must hold clamped records before a draw
                    // reads them: a prelude that cannot record the passes
                    // is no prelude.
                    let filled = match &gather.budget {
                        Some(budget) => crate::indirect::record_gathers(list, &gather.sets, budget),
                        None => false,
                    };
                    if !filled {
                        fail(format_args!("a list's gathered indirect records could not be clamped in its prelude"));
                    }
                }
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// From here on the list gathers no records (`crate::indirect::gather`):
    /// what is about to be recorded may write arguments.
    pub(crate) fn gather_close(&self) {
        if !self.gather_closed.swap(true, Ordering::Relaxed) {
            self.gather.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
        }
    }

    /// A slot for the record at `offset` of the host copy `src` in the
    /// scratch buffer the list's prelude fills (`crate::indirect::gather`,
    /// which checked the record): the buffer and the slot's place in it.
    pub(crate) fn gather_slot(&self, src: &ID3D12Resource, src_id: u64, offset: u32, (kind, stride): (u32, u32)) -> Option<(ID3D12Resource, u64)> {
        let none = |why: usize| {
            crate::indirect::GATHER_NONE[why].fetch_add(1, Ordering::Relaxed);
            None
        };
        if self.gather_closed.load(Ordering::Relaxed) {
            return none(1);
        }
        let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        if gather.closed {
            self.gather_closed.store(true, Ordering::Relaxed);
            return none(1);
        }
        let found = gather
            .sets
            .iter()
            .position(|s| s.src_id == src_id && s.kind == kind && s.stride == stride && s.src.as_raw() == src.as_raw());
        let at = match found {
            Some(at) => at,
            None => {
                if gather.sets.len() >= GATHER_SETS {
                    return none(2);
                }
                // The prelude zeroes the budget as the list zeroes its own.
                if self.list.cast::<ID3D12GraphicsCommandList2>().is_err() {
                    return none(4);
                }
                let Some(host) = host() else {
                    return none(4);
                };
                if gather.budget.is_none() {
                    let Some(budget) = host.uav_buffer(256) else {
                        return none(4);
                    };
                    name(&budget, || "indirect budget of gathered records".to_owned());
                    gather.budget = Some(budget);
                }
                let scratch = match gather.spare.pop() {
                    Some(scratch) => scratch,
                    None => {
                        let Some(scratch) = host.uav_buffer(u64::from(crate::indirect::GATHER_MOST) * u64::from(crate::indirect::GATHER_STRIDE)) else {
                            return none(4);
                        };
                        name(&scratch, || "indirect arguments, gathered".to_owned());
                        scratch
                    }
                };
                let Some(table) = self.scratch(u64::from(crate::indirect::GATHER_MOST) * 4) else {
                    gather.spare.push(scratch);
                    return none(4);
                };
                gather.sets.push(crate::indirect::GatherSet::new(src.clone(), src_id, (kind, stride), scratch, table));
                gather.sets.len() - 1
            }
        };
        let set = &mut gather.sets[at];
        let Some(slot) = set.slot(offset) else {
            return none(3);
        };
        Some((set.scratch.clone(), u64::from(slot) * u64::from(stride)))
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes a pipeline the list binds; called where it is bound.
    pub(crate) fn used_pipeline(&self, name: &str) {
        {
            let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
            if !pipelines.contains(name) {
                pipelines.insert(name.to_owned());
            }
        }
        if crate::cardmeter::pipelines() {
            // The pipeline before it ends here on the card's clock.
            crate::cardmeter::end(&self.list, crate::cardmeter::Span::from_raw(self.pipeline_meter.swap(u32::MAX, Ordering::Relaxed)));
            self.pipeline_meter.store(crate::cardmeter::begin_named(&self.list, name).raw(), Ordering::Relaxed);
        }
    }

    /// Notes and retains `(pso, root)` once per distinct PSO in this recording
    /// of the list, avoiding repeated `QueryInterface`, `BTreeSet<String>`
    /// scans, and duplicate `kept` COM references across shader switches.
    pub(crate) fn bind_pipeline(
        &self,
        pso_key: usize,
        name: &str,
        pso: &ID3D12PipelineState,
        root: &ID3D12RootSignature,
    ) {
        let first = self
            .seen_psos
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(pso_key);
        if first {
            {
                let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                if !pipelines.contains(name) {
                    pipelines.insert(name.to_owned());
                }
            }
            let mut deferred = self.deferred();
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        if crate::cardmeter::pipelines() {
            crate::cardmeter::end(
                &self.list,
                crate::cardmeter::Span::from_raw(self.pipeline_meter.swap(u32::MAX, Ordering::Relaxed)),
            );
            self.pipeline_meter.store(
                crate::cardmeter::begin_named(&self.list, name).raw(),
                Ordering::Relaxed,
            );
        }
    }

    pub(crate) fn note_bvh_sizes(&self) {
        self.bvh_sizes.store(true, Ordering::Relaxed);
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Appends this list's Part 0 unwatched `!carded()` spans into `spans` for
    /// `N+1` pre-staging; returns `true` if a pending heap pass or title-memory
    /// barrier ends Part 0 here.
    pub(crate) fn collect_part0_unwatched(
        &self,
        spans: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        span_idx: &mut FxHashMap<usize, usize>,
        wrote_in_part0: &mut FxHashSet<usize>,
    ) -> bool {
        let mut d = self.deferred();
        if !d.heap_passes.is_empty() {
            return true;
        }
        d.ensure_prep();
        for (shadow, from, to) in &d.prep.part0_unwatched {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if wrote_in_part0.contains(&key) || shadow.writes_pending() {
                continue;
            }
            match span_idx.get(&key) {
                Some(&si) => {
                    let s = &mut spans[si];
                    s.1 = s.1.min(*from);
                    s.2 = s.2.max(*to);
                }
                None => {
                    span_idx.insert(key, spans.len());
                    spans.push((shadow.clone(), *from, *to));
                }
            }
        }
        for (shadow, _, _) in &d.prep.gpu_writes {
            wrote_in_part0.insert(std::sync::Arc::as_ptr(shadow) as usize);
        }
        d.prep.has_title_barrier
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.refreshed.clear();
        self.refresh_epoch.store(next_refresh_epoch(), Ordering::Release);
        self.changed_something();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len));
    }

    /// Batch-allocates 256-byte-aligned scratch slices and pushes all
    /// corresponding `Step::Fill` entries under a single `scratch` lock and a
    /// single `deferred` lock for an entire fresh descriptor table's CBVs.
    pub(crate) fn scratch_cbvs(
        &self,
        reqs: &[(u32, u64, u32)],
        out: &mut Vec<(u32, u64, u32)>,
    ) {
        out.clear();
        if reqs.is_empty() {
            return;
        }
        let Some(host) = host() else {
            return;
        };
        out.reserve(reqs.len());
        let mut fills_stack: [(usize, usize, usize); 16] = [(0, 0, 0); 16];
        let mut fills_len = 0usize;
        let mut fills_overflow: Vec<(usize, usize, usize)> = Vec::new();
        let mut big_uploads: Vec<(ID3D12Resource, u64)> = Vec::new();
        {
            let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            for &(k, address, size) in reqs {
                let aligned = u64::from(size).max(1).next_multiple_of(256);
                let (gpu, to) = if aligned > SCRATCH_CHUNK {
                    let Some((buffer, data)) =
                        host.upload_buffer(aligned, upmakers::Maker::ListScratchBig)
                    else {
                        continue;
                    };
                    name(&buffer, || format!("list scratch {aligned:#x}"));
                    // SAFETY: a live buffer.
                    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                    big_uploads.push((buffer, aligned));
                    (gpu, data)
                } else {
                    while s.current < s.chunks.len() && s.used + aligned > s.chunks[s.current].1 {
                        (s.current, s.used) = (s.current + 1, 0);
                    }
                    if s.current == s.chunks.len() {
                        let chunk_size =
                            if scratch_pool() && s.chunks.is_empty() && aligned <= SCRATCH_FIRST {
                                SCRATCH_FIRST
                            } else {
                                SCRATCH_CHUNK
                            };
                        let Some(chunk) = take_chunk(host, chunk_size) else {
                            continue;
                        };
                        s.chunks.push((chunk, chunk_size));
                        s.used = 0;
                    }
                    let current = s.current;
                    let at = s.used;
                    s.used += aligned;
                    let chunk = &s.chunks[current].0;
                    (chunk.gpu + at, (chunk.data + at as usize) as *mut u8)
                };
                out.push((k, gpu, size));
                let fill = (to as usize, address as usize, size as usize);
                if fills_overflow.is_empty() && fills_len < fills_stack.len() {
                    fills_stack[fills_len] = fill;
                    fills_len += 1;
                } else {
                    if fills_overflow.is_empty() {
                        fills_overflow.extend_from_slice(&fills_stack[..fills_len]);
                    }
                    fills_overflow.push(fill);
                }
            }
        }
        let fills: &[(usize, usize, usize)] = if fills_overflow.is_empty() {
            &fills_stack[..fills_len]
        } else {
            &fills_overflow
        };
        if !fills.is_empty() || !big_uploads.is_empty() {
            let mut deferred = self.deferred();
            for (buffer, len) in big_uploads {
                deferred.hold_upload(buffer, len);
            }
            deferred.copies.reserve(fills.len());
            for &(dst, src, len) in fills {
                deferred.copies.push(Step::Fill(dst, src, len));
            }
        }
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let shadow_ptr = std::sync::Arc::as_ptr(shadow) as usize;
        let ref_ep = self.refresh_epoch();
        let h = (shadow_ptr as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (address as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ (len as u64).wrapping_mul(0x2545_f491_4f6c_dd1d);
        let idx = ((h >> 56) as usize) ^ ((h as usize) & 0xff);
        let hit = TLS_REFRESHED.with(|c| {
            // SAFETY: thread-local `Cell` read non-reentrantly.
            let e = unsafe { (&*c.as_ptr())[idx] };
            e.ref_ep == ref_ep
                && e.shadow_ptr == shadow_ptr
                && e.address == address
                && e.len == len
        });
        if hit {
            return;
        }
        let mut deferred = self.deferred();
        let after_ep = self.refresh_epoch();
        let key = (shadow_ptr, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
        drop(deferred);
        if after_ep == ref_ep {
            TLS_REFRESHED.with(|c| {
                // SAFETY: thread-local `Cell` updated non-reentrantly.
                unsafe { (&mut *c.as_ptr())[idx] = TlsRefreshed {
                    ref_ep,
                    shadow_ptr,
                    address,
                    len,
                } };
            });
        }
    }

    /// VIcky (`VICTORY_HEAP_PASS_BESIDE=1`): the pass over the heap's buffer
    /// views runs beside (`crate::draw::heap_pass`); its refreshes go here,
    /// at this point of the list, and the list waits for it at its
    /// submission ([`HostList::join_heap_passes`]).
    pub(crate) fn defer_heap_pass(&self, pass: &std::sync::Arc<crate::draw::heap_pass::Pending>) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::HeapPass(pass.clone()));
        deferred.heap_passes.push(pass.clone());
    }

    /// VIcky: the list's shaders pick buffers from the heap that `pass`
    /// makes ready (the frame's pass beside, started by another list): the
    /// list waits for it at its submission, as it ran after it when the
    /// pass ran on the recording thread.
    pub(crate) fn after_heap_pass(&self, pass: &std::sync::Arc<crate::draw::heap_pass::Pending>) {
        let mut deferred = self.deferred();
        if !deferred.heap_passes.iter().any(|p| std::sync::Arc::ptr_eq(p, pass)) {
            deferred.heap_passes.push(pass.clone());
        }
    }

    /// VIcky (`VICTORY_TABLES_LEFT=check`): a draw of the list reads title
    /// slot `slot` of the heap at `heap` (first descriptor `start`) by an
    /// index it computes, through a table read in place.
    pub(crate) fn note_left_read(&self, heap: usize, start: u64, slot: u32) {
        self.deferred().left_reads.push((heap, start, slot));
    }

    /// VIcky (`VICTORY_TABLES_LEFT=check`): the list's shaders pick buffers
    /// from the whole heap.
    pub(crate) fn note_left_picks(&self) {
        self.deferred().left_picks = true;
    }

    /// VIcky (`VICTORY_TABLES_LEFT=check`): what [`HostList::note_left_read`]
    /// and [`HostList::note_left_picks`] noted, taken (a submission again
    /// finds nothing).
    pub(crate) fn take_left_reads(&self) -> (Vec<(usize, u64, u32)>, bool) {
        let mut deferred = self.deferred();
        (std::mem::take(&mut deferred.left_reads), std::mem::take(&mut deferred.left_picks))
    }

    /// VIcky: before anything reads the list's steps for a submission,
    /// waits for the passes beside it waits for, and puts the refreshes of
    /// the one whose step it holds in that step's place, as
    /// [`HostList::defer_refresh`] would have recorded them there
    /// (`crate::draw::heap_pass::splice`). Once done, nothing is left to
    /// wait for if the list is submitted again.
    pub(crate) fn join_heap_passes(&self) {
        use crate::draw::heap_pass::{Seen, splice};
        let passes = {
            let deferred = self.deferred();
            if deferred.heap_passes.is_empty() {
                return;
            }
            deferred.heap_passes.clone()
        };
        // Without the list's lock: nothing a pass does takes it.
        for pass in &passes {
            pass.wait();
        }
        let seen = |step: &Step| match step {
            Step::Copy(..) | Step::Run(_) => Seen::Barrier,
            Step::Refresh(shadow, address, len) => {
                Seen::Refresh((std::sync::Arc::as_ptr(shadow) as usize, *address, *len))
            }
            _ => Seen::Other,
        };
        let mut deferred = self.deferred();
        while let Some(at) = deferred.copies.iter().position(|step| matches!(step, Step::HeapPass(_))) {
            let Step::HeapPass(pass) = &deferred.copies[at] else {
                break;
            };
            let pass = pass.clone();
            let refreshes = pass
                .take_refreshes()
                .into_iter()
                .map(|(shadow, from, to)| {
                    // As `Shadow::refresh` records it.
                    let len = shadow.refresh_len(from, to - from) as usize;
                    let key = (std::sync::Arc::as_ptr(&shadow) as usize, from as usize, len);
                    (key, Step::Refresh(shadow, from as usize, len))
                })
                .collect();
            splice(&mut deferred.copies, at, refreshes, seen);
        }
        deferred.heap_passes.clear();
        if frontwide::prestage_on() {
            deferred.ensure_prep();
        }
    }

    /// The ranges the list's refresh steps bring up to date (copy, address,
    /// bytes), in order (tests).
    #[cfg(test)]
    pub(crate) fn refresh_keys(&self) -> Vec<(usize, usize, usize)> {
        self.deferred()
            .copies
            .iter()
            .filter_map(|step| match step {
                Step::Refresh(shadow, address, len) => Some((std::sync::Arc::as_ptr(shadow) as usize, *address, *len)),
                _ => None,
            })
            .collect()
    }

    /// Steps of passes beside the list still holds (tests).
    #[cfg(test)]
    pub(crate) fn heap_pass_steps(&self) -> usize {
        self.deferred().copies.iter().filter(|step| matches!(step, Step::HeapPass(_))).count()
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        self.deferred()
            .copies
            .push(Step::GpuWrite(shadow.clone(), address, len));
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// Whether the list, once it has run, stores at `address` a value of
    /// `bytes` bytes or more for which `holds` says yes (one of its
    /// bottom-of-pipe writes, as [`late_met`] reads them of a flight).
    pub(crate) fn will_write(&self, address: usize, bytes: usize, holds: impl Fn(u64) -> bool) -> bool {
        self.deferred()
            .writes
            .iter()
            .any(|&(at, what, n)| {
                let matched = at == address && n >= bytes && matches!(what, crate::queue::Written::Value(v) if holds(v));
                #[cfg(feature = "diagnostics")]
                if matched {
                    crate::wait_trace::write("joined-prediction", 0, self.list.as_raw() as usize, at, what, n);
                }
                matched
            })
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(size, upmakers::Maker::ListUpload)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        self.scratch_inner(len, |_, _, gpu, data| (gpu, data))
    }

    /// Upload scratch also used as an ExecuteIndirect argument buffer.
    pub(crate) fn scratch_with_buffer(&self, len: u64) -> Option<(ID3D12Resource, u64, u64, *mut u8)> {
        self.scratch_inner(len, |buffer, at, gpu, data| (buffer.clone(), at, gpu, data))
    }

    fn scratch_inner<T>(
        &self,
        len: u64,
        use_scratch: impl FnOnce(&ID3D12Resource, u64, u64, *mut u8) -> T,
    ) -> Option<T> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len, upmakers::Maker::ListScratchBig)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let scratch = use_scratch(&buffer, 0, gpu, data);
            self.deferred().hold_upload(buffer, len);
            return Some(scratch);
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let current = s.current;
        let at = s.used;
        s.used += len;
        let chunk = &s.chunks[current].0;
        Some(use_scratch(&chunk._buffer, at, chunk.gpu + at, (chunk.data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; dispatches: the largest
            // group count asked for in x, those run in parts, their parts,
            // those cut; with the card's copy, as the list's end copied
            // them here): taken, then zeroed.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                crate::indirect::note_budget_words(std::array::from_fn(|k| words.add(3 + k).read_volatile()));
                for k in 0..BUDGET_WORDS {
                    words.add(k).write_volatile(0);
                }
            })));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros: [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER; BUDGET_WORDS] =
            std::array::from_fn(|k| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: at + 4 * k as u64,
                Value: 0,
            });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let (Some(Some(card)), Some(Some((mapped, _)))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, 4, card, 4, 4 * (BUDGET_WORDS as u64 - 1));
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        let buffer = host()?.uav_buffer(alloc)?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// The list's buffers for `crate::indirect::window_check`.
    pub(crate) fn window_check(&self) -> Option<&crate::indirect::WindowCheck> {
        self.window_check.get_or_init(crate::indirect::WindowCheck::new).as_ref()
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether the list asked about `key` since the reset ([`first_use`]),
    /// without asking.
    ///
    /// [`first_use`]: HostList::first_use
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.refreshed.clear();
        self.refresh_epoch.store(next_refresh_epoch(), Ordering::Release);
        drop(deferred);
        self.changed_something();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// [`HostList::defer_host`] for work on `staging`'s state.
    pub(crate) fn defer_texture_host(&self, staging: &std::sync::Arc<crate::texture::Staging>, work: impl Fn() + Send + 'static) {
        let key = std::sync::Arc::as_ptr(staging) as *const () as usize;
        self.deferred().copies.push(Step::TextureHost(key, Box::new(work)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    fn run_deferred(
        &self,
        batch: &mut Batch,
        list: usize,
        #[cfg(feature = "diagnostics")] steps: &mut Option<[StepCost; DeferredKind::ALL.len()]>,
        #[cfg(feature = "diagnostics")] tl: Option<&mut crate::timeline::Submission>,
    ) {
        let _ = list;
        #[cfg(feature = "diagnostics")]
        let mut tl = tl;
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        for step in &self.deferred().copies {
            // VIcky ([`lanes`]): the refreshes on the wide threads are done
            // before a title write there, a buffer's before a step on it.
            match step {
                &Step::Copy(dst, _, len) => batch.lanes.before_copy(dst, len),
                Step::Run(_) => batch.lanes.join(),
                Step::TextureHost(key, _) => batch.lanes.wait_for(*key),
                _ => {}
            }
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let kind = DeferredKind::of(step) as usize;
            #[cfg(feature = "diagnostics")]
            let _step_time = steps.as_mut().map(|costs| StepTimer {
                cost: &mut costs[kind], start: started, list,
            });
            // 4.20: each step's own time, by kind, on the submitting thread's timeline.
            #[cfg(feature = "diagnostics")]
            let _step_tl = tl.as_mut().map(|t| StepMark { tl: t, kind, start: started });
            let copied = match step {
                &Step::Copy(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    // 3b: the three things a title-destination copy does, timed apart.
                    #[cfg(feature = "diagnostics")]
                    let t0 = std::time::Instant::now();
                    batch.title_wrote(dst, len);
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::timeline::copy_part(crate::timeline::COPY_TITLE_WROTE, t0.elapsed().as_nanos() as u64);
                        fill_check::copy_runs(dst, src, len);
                    }
                    #[cfg(feature = "diagnostics")]
                    let t1 = std::time::Instant::now();
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    #[cfg(feature = "diagnostics")]
                    let t2 = std::time::Instant::now();
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::timeline::copy_part(crate::timeline::COPY_MAPPED, (t2 - t1).as_nanos() as u64);
                        crate::timeline::copy_part(crate::timeline::COPY_WROTE, t2.elapsed().as_nanos() as u64);
                    }
                    len
                }
                &Step::Fill(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                        fill_check::runs(src, len);
                    }
                    // In place if short, with `VICTORY_FILLS_PLAIN=1`.
                    crate::plaincopy::fill(dst as *mut u8, src as *const u8, len);
                    len
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work) | Step::TextureHost(_, work) => {
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                    }
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    // A part begins ([`front`]).
                    if matches!(step, Step::Run(_)) && front::on() {
                        batch.front_next();
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::Texture(staging) => {
                    if batch.texture_due(staging) {
                        batch.lanes.refresh(staging);
                    }
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                Step::Inspect(shadow, work) => {
                    batch.flush_one(shadow);
                    work();
                    continue;
                }
                // Put in place at the start of the submission
                // (`HostList::join_heap_passes`), so not met here; if it
                // were, its refreshes are done as refresh steps are.
                Step::HeapPass(pass) => {
                    for (shadow, from, to) in pass.take_refreshes() {
                        let len = shadow.refresh_len(from, to - from) as usize;
                        batch.add(&shadow, from as usize, len);
                    }
                    continue;
                }
            };
            let us = started.elapsed().as_micros() as u64;
            preparing(0, us);
            preparing(1, copied as u64);
            #[cfg(feature = "diagnostics")]
            add(if matches!(step, Step::Fill(..)) { C::FillUs } else { C::CopyStepUs }, us);
            // After a title copy a part begins ([`front`]), counted apart.
            if matches!(step, Step::Copy(..)) && front::on() {
                batch.front_next();
            }
        }
        batch.lanes.flush();
    }
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=1`; off by default).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_REFRESH").is_some_and(|v| v == "1"))
}

/// Whether a range of a host copy brought up to date in a submission is
/// left alone for the rest of that submission, until a step of ours writes
/// title memory there (`VICTORY_REFRESH_ONCE=1`; off by default). After
/// upstream VIctory 6d021fe ("a copy's range brought up to date is not
/// copied again in the submission until a step writes title memory").
///
/// A list of dispatches records "refresh this range, shaders write it" for
/// every dispatch, and each of those refreshes was done on its own
/// (`Batch::flush_one`): a walk of the guards or a failed kernel asking
/// for a copy of view memory, some 1,800 to 2,700 a frame and 23 to 29 ms
/// (runs 222 and 225, "watches"), nearly all finding nothing new.
///
/// What changes: what the title's other threads write into a range while
/// its submission is being prepared is taken by the next submission, not
/// by a later step of this one, as `crate::watch::once` already has it for
/// write-watched memory. What this submission's lists read was written
/// before they were submitted. A title buffer copy of ours takes its
/// bytes out of what counts as up to date ([`Batch::title_wrote`]); any
/// other step that writes title memory takes everything out.
///
/// `VICTORY_REFRESH_ONCE=alt`: twenty seconds with, twenty without, in
/// turn, each change said in the log, so that one run measures both in
/// the same scene (two runs do not stand in the same scene at the same
/// second: runs 228 and 229).
fn refresh_once() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: OnceLock<u8> = OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_REFRESH_ONCE").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            let on = (now_us() / 20_000_000) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "refreshes once a submission from now (VICTORY_REFRESH_ONCE=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    /// VIcky ([`front`], `VICTORY_REFRESH_FRONT=1`): the copies to bring up
    /// to date at the start of each part of the submission still to come,
    /// the last part first.
    front_parts: Vec<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>>,
    /// By copy (its address): the range brought up to date ahead of the
    /// steps of the part being run.
    front: FxHashMap<usize, (usize, usize)>,
    /// Diagnostics (`VICTORY_REFRESH_FRONT_CHECK=1`): the part being run is
    /// checked.
    #[cfg(feature = "diagnostics")]
    front_checked: bool,
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: FxHashMap<usize, usize>,
    /// With [`refresh_once`], by copy (its address; the copy is held, so
    /// that the address names no other): the range of title addresses
    /// brought up to date in this submission that no step of ours has
    /// written since.
    current: FxHashMap<usize, (std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Staging buffers (by address) refreshed since the last title write.
    textures: FxHashSet<usize>,
    lanes: lanes::Lanes,
}

/// Where a host copy is brought up to date in a submission (the copies
/// line's counters).
#[derive(Clone, Copy)]
enum Refreshed {
    /// With the other pending refreshes ([`Batch::flush`]).
    Flush,
    /// Before a step gives the copy to shaders ([`Batch::flush_one`]).
    One,
    /// Ahead of a part's steps ([`front`]).
    Front,
}

/// VIcky: a submission's refreshes by part, `VICTORY_REFRESH_FRONT`.
pub(crate) mod front;

/// VIcky: ranges read around the holes found the last time,
/// `VICTORY_SPARSE_KNOWN`.
pub(crate) mod sparseknown;

/// VIcky (H2b stage 0): our buffers by maker, alive, for
/// `VICTORY_WINDOW_CENSUS`'s line (the upload heap's are write-combined).
pub(crate) mod upmakers;

/// The host list's side of the texture copy-back ([`crate::texback`]).
mod texture_back;
/// VIcky: alias copies by source (`VICTORY_ALIAS_COPY_AFTER_CPU`).
mod alias_source;

/// VIcky: the host list's side of `VICTORY_BVH_INPUT_CHECK`.
#[cfg(feature = "diagnostics")]
mod inspect;

/// VIcky: presents wait for the flights that copy textures back,
/// `VICTORY_LATE_WATER`.
pub(crate) mod late_water;

/// VIcky: the card kept awake between submissions, `VICTORY_CARD_AWAKE`.
mod awake;

/// VIcky: texture refreshes on the wide threads and the last drops on the
/// reaper, `VICTORY_SUBMIT_LANES` (structural stage 3).
pub(crate) mod lanes;

/// VIcky: a draw's refused dynamic slots asked again, `VICTORY_DYNAMIC_WAIT`.
pub(crate) mod dynamic_wait;

/// VIcky: a part's host-copy updates on the wide threads,
/// `VICTORY_FRONT_WIDE` (structural stage 4).
pub(crate) mod frontwide;

/// VIcky: the card's send-and-hash list in three steps,
/// `VICTORY_CARD_SYNC_BATCH` (structural stage 6, port of cuebert 9c4b2bc9).
mod cardsync;

/// The frame-rate lines (structural stage 0: written beside with
/// `VICTORY_LOG_BESIDE`, [`crate::logbeside`]).
mod meter;
use meter::Meter;

#[cfg(feature = "diagnostics")]
mod flicker;

/// The run's numbers on the picture (`VICTORY_PANEL=1`, F3 to toggle).
#[cfg(feature = "diagnostics")]
mod panel;

pub(crate) fn bench_flicker_requested() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        flicker::enabled()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        false
    }
}

impl Batch {
    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        // Brought up to date ahead of the part's steps ([`front`]).
        if self.front_covers(shadow, address, len) {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::Skipped, 1);
                crate::copystat::add(crate::copystat::C::SkippedBytes, len as u64);
            }
            return;
        }
        // Brought up to date in this submission already ([`refresh_once`];
        // nothing is in `current` without the switch).
        if let Some(&(_, from, to)) = self.current.get(&key)
            && from <= address
            && end <= to
        {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::Skipped, 1);
                crate::copystat::add(crate::copystat::C::SkippedBytes, len as u64);
            }
            return;
        }
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        Self::update(&shadow, from, to, #[cfg(feature = "diagnostics")] None, Refreshed::One);
        Self::brought(&mut self.current, &shadow, from, to);
    }

    /// With [`refresh_once`] (and [`front`], whose rule it is):
    /// `[from, to)` of `shadow`'s copy was brought up to date. Kept: its
    /// union with what was up to date if they touch, else the larger of the
    /// two.
    fn brought(
        current: &mut FxHashMap<usize, (std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        from: usize,
        to: usize,
    ) {
        if !(refresh_once() || front::on()) || from >= to {
            return;
        }
        Self::brought_always(current, shadow, from, to);
    }

    fn brought_always(
        current: &mut FxHashMap<usize, (std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        from: usize,
        to: usize,
    ) {
        if from >= to {
            return;
        }
        let entry = current
            .entry(std::sync::Arc::as_ptr(shadow) as usize)
            .or_insert_with(|| (shadow.clone(), from, to));
        if from <= entry.2 && entry.1 <= to {
            (entry.1, entry.2) = (entry.1.min(from), entry.2.max(to));
        } else if to - from > entry.2 - entry.1 {
            (entry.1, entry.2) = (from, to);
        }
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(
        shadow: &crate::shadow::Shadow,
        from: usize,
        to: usize,
        #[cfg(feature = "diagnostics")] totals: Option<&mut UpdateTrace>,
        _at: Refreshed,
    ) {
        let (us, copied) = Self::update_traced(
            shadow, from, to,
            #[cfg(feature = "diagnostics")] totals,
            #[cfg(feature = "diagnostics")] None,
            _at,
        );
        preparing(0, us);
        preparing(1, copied);
    }

    fn update_traced(
        shadow: &crate::shadow::Shadow,
        from: usize,
        to: usize,
        #[cfg(feature = "diagnostics")] mut totals: Option<&mut UpdateTrace>,
        #[cfg(feature = "diagnostics")] part: Option<&mut crate::shadow::straggler::Part>,
        _at: Refreshed,
    ) -> (u64, u64) {
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let copied = match (part, totals.as_deref_mut()) {
            (Some(part), _) => shadow.update_part(from, to - from, part),
            (None, Some(t)) if crate::shadow::population::enabled() => {
                shadow.update_with_population(from, to - from, &mut t.population)
            }
            _ => shadow.update(from, to - from),
        };
        #[cfg(not(feature = "diagnostics"))]
        let copied = shadow.update(from, to - from);
        let elapsed = started.elapsed();
        let us = elapsed.as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        if let Some(trace) = totals {
            trace.record(started, elapsed, from, to, copied);
        }
        // Lot 4's P8, one frame in 64 with `VICTORY_LOT4_PROBE=1`.
        if crate::lot4::device::recording() {
            crate::lot4::device::refreshed(shadow.id(), us);
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            crate::copystat::range(from, to - from, us, 0);
            crate::inplace::ground_update(shadow, copied, us);
            add(C::Updates, 1);
            add(C::UpdateUs, us);
            match _at {
                Refreshed::Flush => {}
                Refreshed::One => {
                    add(C::UpdatesOne, 1);
                    add(C::UpdateOneUs, us);
                }
                Refreshed::Front => {
                    add(C::UpdatesFront, 1);
                    add(C::UpdateFrontUs, us);
                }
            }
        }
        (us, copied as u64)
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures.insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        self.flush();
        self.textures.clear();
        // Where it writes is not known: no copy counts as up to date.
        self.current.clear();
        self.front.clear();
    }

    /// [`Batch::title_written`] for a write of ours whose place is known
    /// (a title buffer copy into `[at, at + len)`): of a copy up to date
    /// in this submission that holds some of those bytes, the larger part
    /// beside them stays so.
    fn title_wrote(&mut self, at: usize, len: usize) {
        self.flush();
        self.textures.clear();
        // The next part's front is brought once the copy is done.
        self.front.clear();
        let end = at + len;
        self.current.retain(|_, entry| {
            let (from, to) = (entry.1, entry.2);
            if end <= from || to <= at {
                return true;
            }
            let (left, right) = (at.saturating_sub(from), to.saturating_sub(end));
            if left >= right {
                entry.2 = from + left;
            } else {
                entry.1 = end;
            }
            entry.1 < entry.2
        });
    }

    fn flush(&mut self) {
        self.flush_inner(#[cfg(feature = "diagnostics")] None);
    }

    fn flush_inner(&mut self, #[cfg(feature = "diagnostics")] mut trace: Option<&mut FlushTrace>) {
        #[cfg(feature = "diagnostics")]
        if let Some(t) = trace.as_deref_mut() {
            t.begin_ns = crate::wait_trace::stamp();
            t.ranges = self.refreshes.len();
        }
        #[cfg(feature = "diagnostics")]
        let brackets = if trace.is_some() && crate::plaincopy::timing_on() {
            crate::plaincopy::arm(true);
            Some((crate::plaincopy::take(), query_take()))
        } else {
            None
        };
        self.index.clear();
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| !r.0.unwatched())
                .map(|r| (r.1, r.2))
                .collect();
            #[cfg(feature = "diagnostics")]
            if let Some(t) = trace.as_deref_mut() {
                t.ask_ranges = ranges.len();
                t.ask_begin_ns = crate::wait_trace::stamp();
                t.ask_cpu = crate::framelog::thread_times();
            }
            crate::watch::ask_ahead(ranges.iter().copied());
            #[cfg(feature = "diagnostics")]
            if let Some(t) = trace.as_deref_mut() {
                let (user, kernel) = crate::framelog::thread_times();
                t.ask_end_ns = crate::wait_trace::stamp();
                t.ask_cpu = (user - t.ask_cpu.0, kernel - t.ask_cpu.1);
            }
            let us = started.elapsed().as_micros() as u64;
            preparing(0, us);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::AskAheadUs, us);
        }
        let wide = wide_refresh() && self.refreshes.len() >= 4;
        #[cfg(feature = "diagnostics")]
        if let Some(t) = trace.as_deref_mut() {
            t.wide = wide;
            t.update_begin_ns = crate::wait_trace::stamp();
            t.update_cpu = crate::framelog::thread_times();
        }
        if wide {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            // Noted now: nothing reads the notes before the jobs are done.
            for (shadow, from, to) in &self.refreshes {
                Self::brought(&mut self.current, shadow, *from, *to);
            }
            #[cfg(feature = "diagnostics")]
            let totals = trace.is_some().then(|| std::sync::Arc::new(Mutex::new(UpdateTrace::default())));
            const FLUSH_SLICE: usize = 4 << 20;
            let mut items: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::with_capacity(self.refreshes.len());
            for (shadow, from, to) in self.refreshes.drain(..) {
                let step = if shadow.unwatched() && !shadow.carded() {
                    256 << 10
                } else {
                    FLUSH_SLICE
                };
                if to - from > step {
                    let mut at = from;
                    while at < to {
                        let next = ((at / crate::watch::PAGE) * crate::watch::PAGE + step)
                            .max(at + crate::watch::PAGE)
                            .min(to);
                        items.push((shadow.clone(), at, next));
                        at = next;
                    }
                } else {
                    items.push((shadow, from, to));
                }
            }
            items.sort_unstable_by_key(|(_, from, to)| std::cmp::Reverse(to - from));
            let jobs: Vec<Box<dyn FnOnce() + Send>> = items
                .into_iter()
                .map(|(shadow, from, to)| {
                    #[cfg(feature = "diagnostics")]
                    let totals = totals.clone();
                    Box::new(move || {
                        #[cfg(feature = "diagnostics")]
                        if let Some(totals) = &totals {
                            let mut sample = UpdateTrace::default();
                            Self::update(&shadow, from, to, Some(&mut sample), Refreshed::Flush);
                            totals.lock().unwrap_or_else(|e| e.into_inner()).merge(sample);
                            return;
                        }
                        Self::update(&shadow, from, to, #[cfg(feature = "diagnostics")] None, Refreshed::Flush);
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            crate::shadow::wide_run(jobs);
            #[cfg(feature = "diagnostics")]
            if let (Some(t), Some(totals)) = (trace.as_deref_mut(), totals) {
                t.updates = *totals.lock().unwrap_or_else(|e| e.into_inner());
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            let over = summed.saturating_sub(started.elapsed().as_micros() as u64);
            PREPARING[0].fetch_sub(over, Ordering::Relaxed);
            crate::framelog::sub(crate::framelog::T::CopyUs, over);
            crate::descriptor::left::copies_us(-(over as i64));
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(
                    &shadow,
                    from,
                    to,
                    #[cfg(feature = "diagnostics")] trace.as_deref_mut().map(|t| &mut t.updates),
                    Refreshed::Flush,
                );
                Self::brought(&mut self.current, &shadow, from, to);
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t) = trace.as_deref_mut() {
            let (user, kernel) = crate::framelog::thread_times();
            t.update_end_ns = crate::wait_trace::stamp();
            t.update_cpu = (user - t.update_cpu.0, kernel - t.update_cpu.1);
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
        #[cfg(feature = "diagnostics")]
        if let Some((copy_before, query_before)) = brackets {
            crate::plaincopy::arm(false);
            if let Some(t) = trace.as_deref_mut() {
                t.copy_brackets = Some((copy_before, crate::plaincopy::take()));
                t.query_brackets = Some((query_before, query_take()));
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t) = trace {
            t.flush_end_ns = crate::wait_trace::stamp();
        }
    }
}

#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, Debug, Default)]
struct UpdateTrace {
    calls: usize,
    range_bytes: usize,
    copied_bytes: usize,
    call_ns: u64,
    longest_ns: u64,
    longest_begin_ns: u64,
    longest_from: usize,
    longest_len: usize,
    longest_copied: usize,
    population: crate::shadow::population::Population,
}

#[cfg(feature = "diagnostics")]
impl UpdateTrace {
    fn record(&mut self, started: std::time::Instant, elapsed: std::time::Duration, from: usize, to: usize, copied: usize) {
        let ns = elapsed.as_nanos() as u64;
        self.calls += 1;
        self.range_bytes += to - from;
        self.copied_bytes += copied;
        self.call_ns += ns;
        if ns > self.longest_ns {
            self.longest_ns = ns;
            self.longest_begin_ns = crate::wait_trace::stamp_at(started);
            self.longest_from = from;
            self.longest_len = to - from;
            self.longest_copied = copied;
        }
    }

    fn merge(&mut self, other: Self) {
        let (calls, range_bytes, copied_bytes, call_ns) = (
            self.calls + other.calls, self.range_bytes + other.range_bytes,
            self.copied_bytes + other.copied_bytes, self.call_ns + other.call_ns,
        );
        let mut population = self.population;
        population.merge(other.population);
        if other.longest_ns > self.longest_ns {
            *self = other;
        }
        (self.calls, self.range_bytes, self.copied_bytes, self.call_ns) = (calls, range_bytes, copied_bytes, call_ns);
        self.population = population;
    }
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct FlushTrace {
    begin_ns: u64,
    ask_begin_ns: u64,
    ask_end_ns: u64,
    update_begin_ns: u64,
    update_end_ns: u64,
    flush_end_ns: u64,
    ranges: usize,
    ask_ranges: usize,
    wide: bool,
    ask_cpu: (u64, u64),
    update_cpu: (u64, u64),
    updates: UpdateTrace,
    copy_brackets: Option<(crate::plaincopy::Times, crate::plaincopy::Times)>,
    query_brackets: Option<([u64; 5], [u64; 5])>,
}

#[cfg(feature = "diagnostics")]
impl FlushTrace {
    fn report(self, submission: u64, watch_end_ns: u64) {
        let Self { begin_ns, ask_begin_ns, ask_end_ns, update_begin_ns, update_end_ns,
                   flush_end_ns, ranges, ask_ranges, wide, ask_cpu, update_cpu, updates,
                   copy_brackets, query_brackets } = self;
        tracing::info!(submission, begin_ns, ask_begin_ns, ask_end_ns, update_begin_ns, update_end_ns,
                       flush_end_ns, watch_end_ns, ranges, ask_ranges, wide, ?ask_cpu, ?update_cpu,
                       ?updates, "RT producer final flush split");
        if crate::shadow::population::enabled() {
            tracing::info!(submission, population = ?updates.population, "RT producer refresh population");
            tracing::info!(submission, routes = ?updates.population.first_routes(), "RT producer first-fill routes");
        }
        if let (Some((copy_before, copy_after)), Some((query_before, query_after))) = (copy_brackets, query_brackets) {
            let t = copy_after.since(copy_before);
            let q: [u64; 5] = std::array::from_fn(|i| query_after[i].saturating_sub(query_before[i]));
            tracing::info!(submission,
                ok_calls = t.ok.calls, ok_bytes = t.ok.bytes,
                ok_wall_ms = t.ok.wall_ns as f64 / 1e6, ok_user_ms = t.ok.user_us as f64 / 1e3,
                ok_kernel_ms = t.ok.kernel_us as f64 / 1e3, ok_faults = t.ok.faults,
                fail_calls = t.failed.calls, fail_bytes = t.failed.bytes,
                fail_wall_ms = t.failed.wall_ns as f64 / 1e6, fail_user_ms = t.failed.user_us as f64 / 1e3,
                fail_kernel_ms = t.failed.kernel_us as f64 / 1e3, fail_faults = t.failed.faults,
                query_calls = q[0], query_wall_ms = q[1] as f64 / 1e6,
                query_user_ms = q[2] as f64 / 1e3, query_kernel_ms = q[3] as f64 / 1e3,
                query_faults = q[4], "RT flush copy brackets");
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    copy_mapped_inner(dst, src, len, title_dst, #[cfg(feature = "diagnostics")] None);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn copy_mapped_measured(dst: *mut u8, src: *const u8, len: usize, routes: &mut crate::shadow::population::Mapped) {
    copy_mapped_inner(dst, src, len, false, Some(routes));
}

fn copy_mapped_inner(
    dst: *mut u8,
    src: *const u8,
    len: usize,
    title_dst: bool,
    #[cfg(feature = "diagnostics")] mut routes: Option<&mut crate::shadow::population::Mapped>,
) {
    // VIcky (`VICTORY_LOT4_PROBE`, P6): no-access blocks opened first.
    #[cfg(feature = "diagnostics")]
    crate::lot4::faults::release(if title_dst { dst as usize } else { src as usize }, len);
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    // The kernel writes the destination: it must not be guarded (VIcky,
    // `VICTORY_ALIAS_NOTICES`: its texture notice once the copy is done).
    // 3b: bracketed apart from the copy itself, so the ~700 us a title-destination
    // Step::Copy costs is attributed to what it is rather than inferred.
    #[cfg(feature = "diagnostics")]
    let guard_began = std::time::Instant::now();
    let _writing = if title_dst { crate::watch::copying_to_title(dst as usize, len) } else { None };
    #[cfg(feature = "diagnostics")]
    crate::timeline::copy_mapped_part(crate::timeline::MAPPED_ASK, guard_began.elapsed().as_nanos() as u64);
    // VIcky (`VICTORY_SPARSE_KNOWN`): around the holes found the last time.
    let known = if !title_dst && len >= SPARSE_LEAST {
        sparseknown::copy(dst, src, len)
    } else {
        sparseknown::Known::Off
    };
    if matches!(known, sparseknown::Known::Done) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    // A range read around its holes if the copy fails (into host memory,
    // 64 KiB or more): with `VICTORY_SPARSE_PROBE=1` the kernel's count of
    // the bytes it copied before failing is kept, and that reading starts
    // there.
    let probe = !title_dst && len >= SPARSE_LEAST && sparse_probe();
    let mut done = 0;
    // Into host memory: in place first, if asked for (`crate::plaincopy`);
    // through the kernel if that is off or met a page that was not there.
    #[cfg(feature = "diagnostics")]
    let direct_started = routes.as_ref().map(|_| std::time::Instant::now());
    let direct = !title_dst && crate::plaincopy::copy(dst, src, len);
    #[cfg(feature = "diagnostics")]
    if let Some(r) = routes.as_deref_mut() {
        r.direct_ns += direct_started.unwrap().elapsed().as_nanos() as u64;
        r.direct_calls += 1;
        if direct {
            r.direct_success += 1;
            r.direct_bytes += len;
        }
    }
    let whole = direct || {
        #[cfg(feature = "diagnostics")]
        let kernel_started = routes.as_ref().map(|_| std::time::Instant::now());
        let read_all = if probe {
            match read_counted(src, dst, len) {
                Ok(()) => true,
                Err(n) => {
                    done = n;
                    false
                }
            }
        } else {
            read(src, dst, len)
        };
        #[cfg(feature = "diagnostics")]
        if let Some(r) = routes.as_deref_mut() {
            let ns = kernel_started.unwrap().elapsed().as_nanos() as u64;
            r.kernel_ns += ns;
            r.kernel_calls += 1;
            r.kernel_bytes += if read_all { len } else { done };
            if !read_all {
                r.kernel_failed += 1;
                r.kernel_failed_ns += ns;
            }
        }
        read_all
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    #[cfg(feature = "diagnostics")]
    crate::timeline::copy_mapped_part(crate::timeline::MAPPED_COPY, moved.elapsed().as_nanos() as u64);
    if whole {
        sparseknown::whole(&known, src as usize, len);
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    let mut calls = SparseCalls::default();
    if !title_dst && len >= SPARSE_LEAST {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::SparseRanges, 1);
        if probe {
            read_probing(src, dst, len, done, &mut calls);
        } else {
            read_sparse(src, dst, len, &mut calls);
        }
        sparseknown::found(&known, src as usize, len, &calls.holes);
    } else {
        read_pieces(src, dst, len, &mut calls);
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        let sparse_elapsed = sparse.elapsed();
        add(C::SparseUs, sparse_elapsed.as_micros() as u64);
        add(C::SparseReads, calls.reads);
        add(C::SparseReadsFailed, calls.failed);
        add(C::SparseQueries, calls.queries);
        if let Some(r) = routes {
            r.sparse_ns += sparse_elapsed.as_nanos() as u64;
            r.sparse_calls += 1;
            r.sparse_bytes += len - done;
            r.sparse_zero_bytes += calls.zero;
            r.sparse_reads += calls.reads;
            r.sparse_reads_failed += calls.failed;
            r.sparse_queries += calls.queries;
            r.sparse_owned_hits += calls.owned_hits;
            r.sparse_owned_bytes += calls.owned_bytes;
            r.sparse_owned_checks += calls.owned_checks;
            r.sparse_owned_wrong += calls.owned_wrong;
        }
    }
}

/// The fewest bytes of a host copy read around its holes region by region
/// ([`read_sparse`], [`read_probing`]); shorter ones go piece by piece
/// ([`read_pieces`]).
const SPARSE_LEAST: usize = 64 << 10;

/// Kernel calls made reading around holes after a failed copy (the frame
/// line's "sparse reads"): reads, the reads among them that failed, and
/// `VirtualQuery` questions.
#[derive(Default)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct SparseCalls {
    reads: u64,
    failed: u64,
    queries: u64,
    #[cfg(feature = "diagnostics")]
    zero: usize,
    #[cfg(feature = "diagnostics")]
    owned_hits: u64,
    #[cfg(feature = "diagnostics")]
    owned_bytes: usize,
    #[cfg(feature = "diagnostics")]
    owned_checks: u64,
    #[cfg(feature = "diagnostics")]
    owned_wrong: u64,
    /// The holes zeroed (first byte, bytes), for `sparseknown`.
    holes: Vec<(usize, usize)>,
}

/// Whether to keep the initial kernel read's prefix and probe short holes
/// before querying the region (`VICTORY_SPARSE_PROBE=1`; off by default:
/// use [`read_sparse`] for the whole range).
fn sparse_probe() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SPARSE_PROBE").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "sparse reads keep the kernel's copied prefix and query contiguous holes after a short page walk (VICTORY_SPARSE_PROBE=1)"
            );
        }
        on
    })
}

/// The frame line's words on reading around holes, given its counters per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn sparse_clause(ranges: f64, reads: f64, failed: f64, queries: f64) -> String {
    let how = if sparse_probe() { "probed, VICTORY_SPARSE_PROBE=1" } else { "asked" };
    format!(
        " ({ranges:.1} ranges of 64 KiB or more read around holes ({how}); in all fallbacks {reads:.0} kernel reads, \
         {failed:.0} of them failed, and {queries:.1} questions to VirtualQuery)"
    )
}

fn unmapped(n: usize, _calls: &mut SparseCalls) {
    #[cfg(feature = "diagnostics")]
    {
        _calls.zero += n;
        crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = n;
}

/// Diagnostics: the region queries made while copies are bracketed
/// (`VICTORY_FLUSH_TIMES=1`): calls, wall, thread user, thread kernel, and
/// the process's page faults.
#[cfg(feature = "diagnostics")]
static QUERY_TIMES: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

#[cfg(feature = "diagnostics")]
pub(crate) fn query_take() -> [u64; 5] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| QUERY_TIMES[i].load(Relaxed))
}

/// What `VirtualQuery` says of the memory at `at`: its bytes up to the end of
/// its region (at most `most`), and whether they are committed and not
/// `PAGE_NOACCESS`; `None` if it cannot say.
fn region(at: *const u8, most: usize, calls: &mut SparseCalls) -> Option<(usize, bool)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    calls.queries += 1;
    #[cfg(feature = "diagnostics")]
    let bracket = crate::plaincopy::armed().then(|| {
        (std::time::Instant::now(), crate::framelog::thread_times(), crate::copystat::page_faults())
    });
    // SAFETY: the query inspects an address and fills a local structure.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a valid aligned local buffer of `size_of_val(&info)` bytes; `VirtualQuery` inspects `at` without dereferencing it.
    let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
    #[cfg(feature = "diagnostics")]
    if let Some((started, (user0, kernel0), faults0)) = bracket {
        use std::sync::atomic::Ordering::Relaxed;
        let (user, kernel) = crate::framelog::thread_times();
        QUERY_TIMES[0].fetch_add(1, Relaxed);
        QUERY_TIMES[1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        QUERY_TIMES[2].fetch_add(user - user0, Relaxed);
        QUERY_TIMES[3].fetch_add(kernel - kernel0, Relaxed);
        QUERY_TIMES[4].fetch_add(crate::copystat::page_faults().saturating_sub(faults0), Relaxed);
    }
    let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
        .saturating_sub(at as usize).min(most);
    if size != size_of_val(&info) || n == 0 {
        return None;
    }
    Some((n, info.State == MEM_COMMIT && info.Protect != PAGE_NOACCESS))
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize, calls: &mut SparseCalls) {
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        let Some((n, readable)) = region(at, remaining, calls) else {
            read_pieces(at, to, remaining, calls);
            break;
        };
        if !readable {
            unmapped(n, calls);
            calls.holes.push((at as usize, n));
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else {
            calls.reads += 1;
            if !read(at, to, n) {
                calls.failed += 1;
                // A mapping may change between query and read.
                read_pieces(at, to, n, calls);
            }
        }
        offset += n;
    }
}

/// Pages, as [`read_probing`] tries them.
const PAGE: usize = 4 << 10;
/// Readable pages [`read_probing`] reads one by one after the kernel's count
/// before it tries the rest whole again. The count stops at the start of the
/// kernel's piece that met the hole ([`read_counted`]: 56 KiB, 14 pages), so
/// the hole is within this many pages of it.
const WALK_PAGES: usize = 16;
/// Region queries are expensive in large title pools. Ask only after a
/// MiB of failed pages and when at least a MiB of probing could be saved.
const HOLE_PAGES: usize = 256;

/// Keep the prefix of the failed bulk read. Its count can stop before the
/// hole, so walk pages until the next bulk read is worthwhile. For a run
/// of failed pages, skip only a freshly queried unreadable region or an
/// xmem placeholder still owned at the point of lookup. Unknown ranges
/// retain the original probing and query behavior.
///
/// The bytes are [`read_sparse`]'s: a page's bytes where it reads, zeros
/// where it does not. `from` is the prefix already read by the kernel.
fn read_probing(src: *const u8, dst: *mut u8, len: usize, from: usize, calls: &mut SparseCalls) {
    let base = src as usize;
    // The end of the page holding byte `at` of the range, within the range.
    let page_end = |at: usize| (((base + at) / PAGE + 1) * PAGE - base).min(len);
    let mut at = from.min(len);
    #[cfg(feature = "diagnostics")]
    let mut next_owned = if crate::watch::sparse_owned_holes() { base + at } else { usize::MAX };
    // The caller already tried a bulk read from this range.
    while at < len {
        let mut read_pages = 0;
        let mut hole = None;
        let mut failed_bytes = 0;
        let mut queried = false;
        while at < len {
            #[cfg(feature = "diagnostics")]
            if base + at >= next_owned {
                match crate::watch::sparse_owned_hole(base + at, &mut calls.owned_checks, &mut calls.owned_wrong) {
                    Ok(end) => {
                        let end = (end - base).min(len);
                        hole.get_or_insert(at);
                        calls.owned_hits += 1;
                        calls.owned_bytes += end - at;
                        at = end;
                        failed_bytes = 0;
                        next_owned = base + at;
                        continue;
                    }
                    Err(next) => next_owned = next,
                }
            }
            let next = page_end(at);
            let n = next - at;
            calls.reads += 1;
            if read(src.wrapping_add(at), dst.wrapping_add(at), n) {
                if let Some(from) = hole.take() {
                    zero_hole(dst, base, from, at, calls);
                    at = next;
                    break;
                }
                at = next;
                read_pages += 1;
                if read_pages == WALK_PAGES {
                    break;
                }
                continue;
            }
            calls.failed += 1;
            hole.get_or_insert(at);
            at = next;
            failed_bytes += n;
            if !queried && failed_bytes >= HOLE_PAGES * PAGE && len - at >= HOLE_PAGES * PAGE {
                // Query the next untested byte; the result does not outlive this copy.
                queried = true;
                if let Some((n, readable)) = region(src.wrapping_add(at), len - at, calls) {
                    if !readable {
                        calls.holes.push((base + at, n));
                        at += n;
                    }
                    break;
                }
            }
        }
        if let Some(from) = hole {
            zero_hole(dst, base, from, at, calls);
        }
        if at < len {
            calls.reads += 1;
            match read_counted(src.wrapping_add(at), dst.wrapping_add(at), len - at) {
                Ok(()) => return,
                Err(n) => {
                    calls.failed += 1;
                    at += n.min(len - at);
                }
            }
        }
    }
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn test_sparse_owned(src: usize, out: &mut [u8]) -> usize {
    let Err(done) = read_counted(src as _, out.as_mut_ptr(), out.len()) else {
        panic!("fixture must have holes");
    };
    let mut calls = SparseCalls::default();
    read_probing(src as _, out.as_mut_ptr(), out.len(), done, &mut calls);
    calls.owned_bytes
}

/// Zeroes `[from, to)` of the range and records it as one hole, at its
/// **source** address (`calls.holes` holds absolute source addresses, as
/// the per-page pushes do; `sparseknown::around` and its test read them so).
fn zero_hole(dst: *mut u8, base: usize, from: usize, to: usize, calls: &mut SparseCalls) {
    unmapped(to - from, calls);
    if to > from {
        calls.holes.push((base + from, to - from));
    }
    // SAFETY: these bytes are inside the writable destination and exclude
    // any page that read successfully.
    unsafe { dst.add(from).write_bytes(0, to - from) };
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize, calls: &mut SparseCalls) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        calls.reads += 1;
        if !read(at as *const u8, to, n) {
            calls.failed += 1;
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                calls.reads += 1;
                if !read(at as *const u8, to, n) {
                    calls.failed += 1;
                    unmapped(n, calls);
                    calls.holes.push((at, n));
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(feature = "diagnostics")]
    crate::lot4::faults::release(src as usize, dst.len());
    // In place first, if asked for (`crate::plaincopy`): the destination is
    // memory of ours, as in `copy_mapped`.
    crate::plaincopy::copy(dst.as_mut_ptr(), src, dst.len()) || read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

/// VIcky (`VICTORY_WINDOW_RUNS`): whether the byte at `at` reads at all,
/// asked of the kernel (a page that is not there is reported, not faulted).
pub(crate) fn readable(at: usize) -> bool {
    // (`VICTORY_LOT4_PROBE`, P6: its no-access blocks opened first.)
    #[cfg(feature = "diagnostics")]
    crate::lot4::faults::release(at, 1);
    let mut byte = 0u8;
    read(at as *const u8, &mut byte, 1)
}

/// As [`read`], with the kernel's count when the read fails: `Err(n)`, the
/// first `n` bytes are in `dst`. The kernel copies in pieces of 56 KiB from
/// `src` and counts the pieces it finished (Windows 11, test
/// `the_kernels_count_stops_at_or_before_the_hole`), so the page that did not
/// read is at or after byte `n`, within the next piece.
fn read_counted(src: *const u8, dst: *mut u8, len: usize) -> Result<(), usize> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    // SAFETY: as in `read`.
    if unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) } != 0 {
        Ok(())
    } else {
        Err(done.min(len))
    }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}


/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(feature = "diagnostics")]
    crate::lot4::faults::release(dst as usize, len);
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let direct = direct_writes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || crate::plaincopy::write(dst, src, len) || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                write(at, n);
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

#[cfg(test)]
mod sparse {
    use super::{HOLE_PAGES, PAGE, SparseCalls, read_counted, read_probing, read_sparse};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualProtect,
    };

    /// How a page of a test region is left.
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum P {
        Read,
        ReadOnly,
        Reserved,
        NoAccess,
        Decommitted,
    }

    /// A reserved region whose pages are left as asked, each written page
    /// full of bytes of its own (none zero), and what reading it gives: the
    /// bytes of the pages that read, zeros for the others.
    struct Region {
        base: *mut u8,
        len: usize,
        expected: Vec<u8>,
    }

    fn byte(page: usize, at: usize) -> u8 {
        ((page * 131 + at * 7) % 251 + 1) as u8
    }

    impl Region {
        fn new(pages: &[P]) -> Self {
            let len = pages.len() * PAGE;
            // SAFETY: a private region of ours; pages are written only while
            // committed read-write.
            unsafe {
                let base = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                let mut expected = vec![0; len];
                for (i, &p) in pages.iter().enumerate() {
                    if p == P::Reserved {
                        continue;
                    }
                    let at = base.add(i * PAGE);
                    assert_eq!(VirtualAlloc(at.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    for j in 0..PAGE {
                        at.add(j).write(byte(i, j));
                    }
                    let mut old = 0;
                    match p {
                        P::Read => {}
                        P::ReadOnly => assert_ne!(VirtualProtect(at.cast(), PAGE, PAGE_READONLY, &mut old), 0),
                        P::NoAccess => assert_ne!(VirtualProtect(at.cast(), PAGE, PAGE_NOACCESS, &mut old), 0),
                        P::Decommitted => assert_ne!(VirtualFree(at.cast(), PAGE, MEM_DECOMMIT), 0),
                        P::Reserved => unreachable!(),
                    }
                    if matches!(p, P::Read | P::ReadOnly) {
                        for j in 0..PAGE {
                            expected[i * PAGE + j] = byte(i, j);
                        }
                    }
                }
                Region { base, len, expected }
            }
        }
    }

    impl Drop for Region {
        fn drop(&mut self) {
            // SAFETY: the region reserved in `new`.
            unsafe { VirtualFree(self.base.cast(), 0, MEM_RELEASE) };
        }
    }

    fn same(what: &str, got: &[u8], want: &[u8]) {
        assert_eq!(got.len(), want.len());
        if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
            panic!("{what}: byte {i} (page {} of the range) is {:#x}, should be {:#x}", i / PAGE, got[i], want[i]);
        }
    }

    /// Reads `[from, to)` of the region the old way (`VirtualQuery`), the
    /// new way from its start, and the new way after a failed bulk read's
    /// count (as `copy_mapped` does), into buffers full of 0xee; all three
    /// must give what the pages hold and write nothing outside.
    fn check(r: &Region, from: usize, to: usize, what: &str) -> (SparseCalls, SparseCalls) {
        let len = to - from;
        let src = r.base.wrapping_add(from).cast_const();
        let want = &r.expected[from..to];
        let run = |f: &dyn Fn(*mut u8, &mut SparseCalls)| {
            let mut out = vec![0xeeu8; len + 128];
            let mut calls = SparseCalls::default();
            f(out.as_mut_ptr().wrapping_add(64), &mut calls);
            assert!(out[..64].iter().chain(&out[64 + len..]).all(|&v| v == 0xee), "{what}: written outside");
            (out[64..64 + len].to_vec(), calls)
        };
        let (old, old_calls) = run(&|dst, c| read_sparse(src, dst, len, c));
        let (new, new_calls) = run(&|dst, c| read_probing(src, dst, len, 0, c));
        let (counted, _) = run(&|dst, c| {
            if let Err(done) = read_counted(src, dst, len) {
                read_probing(src, dst, len, done, c);
            }
        });
        same(&format!("{what} [{from}, {to}) the old way"), &old, want);
        same(&format!("{what} [{from}, {to}) probing"), &new, want);
        same(&format!("{what} [{from}, {to}) probing after the count"), &counted, want);
        (old_calls, new_calls)
    }

    /// Every range of interest of a layout: whole, cut inside its first and
    /// last pages, and starting and ending a page in.
    fn check_layout(pages: &[P], what: &str) -> (SparseCalls, SparseCalls) {
        let r = Region::new(pages);
        let len = r.len;
        let mut whole = None;
        for (from, to) in [(0, len), (27, len - 27), (PAGE, len - PAGE), (PAGE + 5, len.saturating_sub(2 * PAGE + 9)), (PAGE - 1, PAGE + 1)] {
            if from < to {
                let calls = check(&r, from, to, what);
                whole.get_or_insert(calls);
            }
        }
        whole.unwrap()
    }

    fn layout(runs: &[(P, usize)]) -> Vec<P> {
        runs.iter().flat_map(|&(p, n)| std::iter::repeat_n(p, n)).collect()
    }

    /// Equal bytes for short holes, alternating layouts, readable pages,
    /// and short tails; none of these layouts needs a `VirtualQuery`.
    #[test]
    fn probing_reads_the_same_bytes_as_asking() {
        use P::*;
        let mut single = vec![Read; 24];
        for i in [5, 9, 10, 17] {
            single[i] = Reserved;
        }
        let layouts: Vec<(&str, Vec<P>)> = vec![
            ("hole at the start", layout(&[(Reserved, 3), (Read, 20)])),
            ("hole at the end", layout(&[(Read, 20), (Reserved, 3)])),
            ("single-page holes", single),
            ("every other page", (0..40).map(|i| if i % 2 == 0 { Read } else { Reserved }).collect()),
            ("every other page, from a hole", (0..41).map(|i| if i % 2 == 1 { Read } else { Reserved }).collect()),
            ("kinds", layout(&[(Read, 2), (NoAccess, 3), (ReadOnly, 2), (Decommitted, 4), (Read, 1), (Reserved, 2), (ReadOnly, 3), (NoAccess, 1), (Read, 2)])),
            ("after many pages", layout(&[(Read, 40), (Reserved, 2), (Read, 40), (Decommitted, 1), (Read, 37)])),
            ("all holes", vec![Reserved; 20]),
            ("no access", vec![NoAccess; 20]),
            ("no holes", vec![Read; 20]),
        ];
        for (what, pages) in &layouts {
            let (old, new) = check_layout(pages, what);
            assert_eq!(new.queries, 0, "{what}: short holes or tails need no region query");
            eprintln!(
                "{what}: asking {} reads ({} failed), {} queries; probing {} reads ({} failed)",
                old.reads, old.failed, old.queries, new.reads, new.failed
            );
        }
    }

    /// Long holes are skipped by region, preserving readable islands and
    /// zero-filling even an unaligned tail.
    #[test]
    fn long_holes_are_asked_about_and_read_the_same() {
        use P::*;
        for (what, pages) in [
            ("a long hole", layout(&[(Read, 3), (Reserved, 4 * HOLE_PAGES + 7), (Read, 1), (Reserved, 3)])),
            ("a long hole at the start", layout(&[(Reserved, 4 * HOLE_PAGES), (Read, 2)])),
            ("long no access", layout(&[(Read, 1), (NoAccess, 4 * HOLE_PAGES + 10), (Read, 1)])),
            ("adjacent holes of two kinds", layout(&[(Read, 1), (Reserved, 4 * HOLE_PAGES), (NoAccess, 4 * HOLE_PAGES), (Read, 2)])),
        ] {
            let (old, new) = check_layout(&pages, what);
            assert!(new.queries >= 1, "{what}: asked about");
            assert!(new.failed < pages.len() as u64 / 2, "{what}: {} failed reads for {} pages", new.failed, pages.len());
            eprintln!(
                "{what}: asking {} reads, {} queries; probing {} reads ({} failed), {} queries",
                old.reads, old.queries, new.reads, new.failed, new.queries
            );
        }
    }

    /// Random layouts of runs of every kind of page.
    #[test]
    fn probing_reads_random_layouts_the_same() {
        use P::*;
        let kinds = [Read, Read, Read, ReadOnly, Reserved, Reserved, NoAccess, Decommitted];
        for seed in 1..=12u64 {
            let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as usize
            };
            let mut pages = Vec::new();
            while pages.len() < 120 {
                let p = kinds[next() % kinds.len()];
                let n = 1 + next() % 12;
                pages.extend(std::iter::repeat_n(p, n));
            }
            check_layout(&pages, &format!("seed {seed}"));
        }
    }

    /// What `read_probing` takes from the kernel: when a read fails, its
    /// count stops at or before the page that did not read, and the bytes
    /// it counts are in the destination.
    #[test]
    fn the_kernels_count_stops_at_or_before_the_hole() {
        for hole_page in [0, 1, 7, 13, 14, 15, 16, 17, 30, 64] {
            let mut pages = vec![P::Read; 80];
            pages[hole_page] = P::Reserved;
            let r = Region::new(&pages);
            for from in [0, 27, 3 * PAGE + 100].into_iter().filter(|&from| from < (hole_page + 1) * PAGE) {
                let len = r.len - from;
                let mut out = vec![0xeeu8; len];
                let Err(n) = read_counted(r.base.wrapping_add(from).cast_const(), out.as_mut_ptr(), len) else {
                    panic!("read through a hole");
                };
                let hole = (hole_page * PAGE).saturating_sub(from);
                assert!(n <= hole, "hole at byte {hole} of the range, the kernel counted {n}");
                same("counted bytes", &out[..n], &r.expected[from..from + n]);
                eprintln!("hole at byte {hole} of the range: the kernel counted {n}");
            }
        }
    }
}

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// A buffer in the upload heap, mapped for writing.
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        crate::census::made(0, size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    /// A mapped upload buffer of `size` bytes, made by `maker` (VIcky:
    /// counted by maker for `VICTORY_WINDOW_CENSUS`, [`upmakers`]).
    pub(crate) fn upload_buffer(&self, size: u64, maker: upmakers::Maker) -> Option<(ID3D12Resource, *mut u8)> {
        crate::census::made(1, size);
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => {
                let buffer = buffer?;
                upmakers::made(&buffer, maker, size);
                Some((buffer, data.cast()))
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    #[cfg(feature = "diagnostics")]
    flicker: Option<flicker::Detector>,
    /// The run's numbers on the picture (`VICTORY_PANEL=1`, F3).
    #[cfg(feature = "diagnostics")]
    panel: panel::Panel,
    hwnd: HWND,
    meter: Meter,
}

#[cfg(feature = "diagnostics")]
impl Presenter {
    fn drain_flicker(&mut self) {
        if let Some(detector) = &mut self.flicker {
            detector.drain(FINISHED.load(Ordering::Acquire), |sample| {
                crate::bench::note_host_visual(
                    sample.frame,
                    sample.middle.map(|m| (m.frame, m.flicker, m.black_flash)),
                    sample.double_black_at,
                    sample.frozen_at,
                );
            });
        }
    }
}

// (The frame-rate lines moved to `meter::Meter` with VIcky's structural stage 0.)


impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on). `None` if nothing was
    /// shown; else, in diagnostics builds, whether the frame was black.
    pub(crate) fn present(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        frame: u64,
        over: Option<(&ID3D12Resource, u32)>,
    ) -> Option<bool> {
        let showing = std::time::Instant::now();
        // The frame ends here: shaders' notes in the card's memory are
        // copied back with the next submission, as a rule the present's own
        // (`crate::memory::notes`).
        crate::memory::notes::presented();
        let shown = self.present_now(texture, state, frame, over);
        crate::framelog::add(crate::framelog::T::PresentShowUs, showing.elapsed().as_micros() as u64);
        shown
    }

    fn present_now(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        frame: u64,
        over: Option<(&ID3D12Resource, u32)>,
    ) -> Option<bool> {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = swap_format(desc.Format) else {
            tracing::warn!(format = desc.Format.0, "cannot present this format");
            return None;
        };
        let (width, height) = (desc.Width as u32, desc.Height);
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(BUFFERS, width, height, format, DXGI_SWAP_CHAIN_FLAG(0))
            };
            match resized {
                Ok(()) => {
                    (p.width, p.height, p.format) = (width, height, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        p.drain_flicker();
        let state = D3D12_RESOURCE_STATES(state as i32);
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            let list = &copy.list;
            // SAFETY: a live back buffer; this is inside the enclosing `unsafe` block.
            let back_desc = back.GetDesc();
            // A FLOAT source cannot be copied into an 8-bit back buffer at all: a
            // `CopyResource` needs the same format and a `CopyTextureRegion` needs
            // format-compatible types, and neither holds for R16G16B16A16_FLOAT into
            // R8G8B8A8_UNORM. It is resolved by a pass instead (`crate::hdrpresent`).
            //
            // This is the case that matters on this machine: the finished, lit frame
            // sits in a 2560x1440 R16G16B16A16_FLOAT target, and the
            // title's own step from there to the presented 8-bit texture writes black.
            // Every 8-bit target in that submission is a mask, a depth buffer or
            // normals, so a copy-only path can only ever present a debug buffer.
            let float_source = !matches!(desc.Format.0, 27..=32 | 87 | 90 | 91 | 23..=25);
            let hdr = if float_source {
                self.hdr.get_or_init(|| crate::hdrpresent::HdrPresent::new(self)).as_ref()
            } else {
                None
            };
            let resolved = match hdr {
                Some(hdr) => {
                    list.ResourceBarrier(&[
                        transition(texture, state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                        transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    ]);
                    let drawn = hdr.draw(self, list, texture, &back);
                    if drawn {
                        list.ResourceBarrier(&[
                            transition(texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                            transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST),
                        ]);
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| {
                            tracing::info!(
                                src_format = desc.Format.0,
                                src_width = desc.Width,
                                src_height = desc.Height,
                                dst_format = back_desc.Format.0,
                                dst_width = back_desc.Width,
                                dst_height = back_desc.Height,
                                "present: a float scene target resolved into the swap chain"
                            );
                        });
                    } else {
                        // The pass could not be made: leave the back buffer as it is
                        // rather than recording an invalid copy.
                        tracing::warn!("the HDR present pass could not be made; nothing presented");
                        return None;
                    }
                    true
                }
                None => false,
            };
            if !resolved {
                list.ResourceBarrier(&[
                    transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(
                        &back,
                        D3D12_RESOURCE_STATE_PRESENT,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ),
                ]);
                // THIS MUST NOT BE `CopyResource` when the sizes differ: that needs
                // identical type, dimensions, format and mip count, and with a mismatch
                // it is an INVALID CALL. The back buffer then keeps whatever it held,
                // which on a freshly made swap chain is undefined -- measured here as a
                // pure WHITE window, with `Present` reporting no error at all.
                let same = (desc.Width, desc.Height, desc.Format.0, desc.MipLevels)
                    == (back_desc.Width, back_desc.Height, back_desc.Format.0, back_desc.MipLevels);
                if same {
                    list.CopyResource(&back, texture);
                } else {
                    // The chain keeps its size (DXGI refuses to shrink one whose buffers
                    // the window still references: 0x80070005, measured 28 times) and the
                    // smaller source goes in its top-left corner, with the uncovered part
                    // cleared first so an older frame cannot show through.
                    let rtv = self.rtv(Some(&back), None);
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                    )]);
                    list.ClearRenderTargetView(rtv, &[0., 0., 0., 1.], None);
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                    // SAFETY: a live source and back buffer; the box is inside both, and
                    // this is inside the enclosing `unsafe` block.
                    {
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        };
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&back),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        };
                        let region = D3D12_BOX {
                            left: 0,
                            top: 0,
                            front: 0,
                            right: desc.Width.min(back_desc.Width) as u32,
                            bottom: desc.Height.min(back_desc.Height) as u32,
                            back: 1,
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&region));
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame)
                .then(|| crate::capture::read_back(&self.device, list, texture))
                .flatten();
            // The probe: on the present's own list, after the copy, so the buffer
            // holds what this present is about to show. A present sent ahead
            // (`slot.is_some()`) skips it -- `black` maps the buffer, which needs
            // the copy to have run -- unless `VICTORY_PRESENT_PROBE=1`, which
            // records it here and reads it once the flight has landed
            // (`crate::capture::probe_ahead`). Either way nothing is settled and
            // the present order is unchanged.
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() {
                if crate::capture::probe_ahead() {
                    let made = crate::capture::probe(&self.device, list, texture);
                    #[cfg(feature = "diagnostics")]
                    crate::capture::probe_called(made.is_some());
                    made
                } else {
                    None
                }
            } else {
                crate::capture::probe(&self.device, list, texture)
            };
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            // The present's second plane, if it has one, goes over the copy
            // ([`crate::over`]): the back buffer is a target meanwhile.
            // The panel's box goes under it, on the copied picture.
            #[cfg(feature = "diagnostics")]
            p.panel.draw(self, copy, &back, (width, height), format);
            let readable = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            let over = over.and_then(|(plane, was)| {
                // SAFETY: a live resource.
                let format = swap_format(plane.GetDesc().Format)?;
                Some((plane, D3D12_RESOURCE_STATES(was as i32), format))
            });
            let mut drawn = false;
            if let Some((plane, was, plane_format)) = over {
                let mut barriers = vec![
                    transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state),
                    transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                    ),
                ];
                let moved = was.0 & readable.0 == 0;
                if moved {
                    barriers.push(transition(plane, was, readable));
                }
                list.ResourceBarrier(&barriers);
                drawn = crate::over::record(
                    &self.device,
                    list,
                    &back,
                    format,
                    (width, height),
                    plane,
                    plane_format,
                );
                let mut barriers = vec![transition(
                    &back,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_PRESENT,
                )];
                if moved {
                    barriers.push(transition(plane, readable, was));
                }
                list.ResourceBarrier(&barriers);
            } else {
                list.ResourceBarrier(&[
                    transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state),
                    transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_PRESENT,
                    ),
                ]);
            }
            let _ = drawn;
            // Downsample the composed back buffer, not the source-plane probe.
            #[cfg(feature = "diagnostics")]
            let flicker_slot = p.flicker.as_mut().and_then(|detector| detector.record(
                &self.device, list, &back, back_desc.Format,
                (back_desc.Width as u32, back_desc.Height),
            ));
            copy.close();
            // The submission this present's copy flew as, when it was sent ahead: a
            // probe recorded on that list may only be read once it has landed.
            #[cfg(feature = "diagnostics")]
            let mut flown = 0u64;
            // (The present's own submission, for the heap sync's line by
            // place in the burst.)
            #[cfg(feature = "diagnostics")]
            let own = crate::descriptor::burst::present_own();
            match slot {
                Some(i) => {
                    let number = self.execute_own(copy);
                    p.ahead[i].1 = number;
                    #[cfg(feature = "diagnostics")]
                    {
                        flown = number;
                    }
                }
                None => self.execute(&[copy]),
            }
            #[cfg(feature = "diagnostics")]
            drop(own);
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            let stamp = crate::bench::active().then(std::time::Instant::now);
            let shown = p.swap_chain.Present(0, DXGI_PRESENT(0)) == windows::Win32::Foundation::S_OK;
            if let Some(at) = stamp.filter(|_| shown) {
                crate::bench::note_host_present(frame, at);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(i) = flicker_slot {
                p.flicker.as_mut().expect("the recorded detector").submitted(i, flown, frame, shown);
                p.drain_flicker();
            }
            #[cfg(feature = "diagnostics")]
            p.panel.frame(p.meter.line_due());
            p.meter.frame(p.hwnd);
            // Probes parked by earlier presents whose flight has landed are read
            // here, on the submitting thread: it already holds `FINISHED`, and a
            // read-back buffer's `Map` costs the title nothing. This is the only
            // place they are drained.
            #[cfg(feature = "diagnostics")]
            {
                let finished = FINISHED.load(Ordering::Acquire);
                crate::capture::drain_probes(finished);
            }
            // A probe recorded on this present's own list, waited for (`slot` is
            // `None`), is read here: its copy has run. One that flew as a flight of
            // its own (`slot.is_some()`) is parked with the submission it flew as
            // and read when that flight has landed -- reading it here would map a
            // buffer the card has not written yet.
            #[cfg(feature = "diagnostics")]
            {
                if slot.is_none() {
                    if let Some(buffer) = &probe {
                        return Some(crate::capture::read_probe_bench(buffer, frame));
                    }
                    crate::capture::unprobed();
                    crate::capture::unprobed_bench(frame);
                    return Some(false);
                }
                // Sent ahead. With a probe recorded it is parked and counted when
                // its flight lands; with none it is counted as not probed here.
                if let Some(buffer) = probe {
                    crate::capture::park_probe(buffer, flown);
                } else {
                    crate::capture::unprobed();
                    crate::capture::unprobed_bench(frame);
                }
                return Some(false);
            }
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// Gate 4's source-plane black-frame probe, separate from the composed-image detector.
    /// Parked readbacks are counted when their flight lands, by the original frame number.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn bench_black_frames(&self, first: Option<u64>, last: u64) -> (u64, u64) {
        // Drain what the parked presents have landed, so the count includes them.
        crate::capture::drain_probes(FINISHED.load(Ordering::Acquire));
        // The benchmark's own counters, not the meter's: the meter drains those every five
        // seconds, so reading them here would count only the last few seconds of the window.
        //
        // And only the frames INSIDE the measured window: the caller passes the first
        // measured presented frame. Without this the gate counted every black frame since
        // launch, which made it fail by construction on any route whose boot needs input.
        let (inside, outside) = crate::capture::take_bench_verdicts_in(first, last);
        let [_lit, black, _unprobed] = inside;
        // (inside, outside): only the inside count may trip the gate.
        (black, outside)
    }

    /// Retires the final composed-image samples after the benchmark settles the GPU.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn drain_bench_flicker(&self) {
        if let Some(presenter) = self.presenter.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            presenter.drain_flicker();
        }
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let usage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            #[cfg(feature = "diagnostics")]
            let flicker = if crate::bench::active() && bench_flicker_requested() {
                let detector = flicker::Detector::new(&self.device);
                if detector.is_none() {
                    tracing::warn!("flicker detector unavailable; no composed-image samples");
                }
                detector
            } else {
                None
            };
            #[cfg(feature = "diagnostics")]
            let usage = if flicker.is_some() { usage | DXGI_USAGE_SHADER_INPUT } else { usage };
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: usage,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let swap_chain = factory
                .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                .cast::<IDXGISwapChain3>()?;
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, "presenting to a window");
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                #[cfg(feature = "diagnostics")]
                flicker,
                #[cfg(feature = "diagnostics")]
                panel: panel::Panel::new(),
                hwnd,
                meter: Meter::new(),
            })
        }
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        crate::census::made(2, size);
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => {
                let buffer = buffer?;
                upmakers::made(&buffer, upmakers::Maker::Shared, size);
                Some((buffer, data.cast()))
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        crate::census::made(3, size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => {
                if let Some(buffer) = &buffer {
                    upmakers::made(buffer, upmakers::Maker::Card, size);
                }
                buffer
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("VIctory"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(!text.contains("thing 4 done"), "the oldest entries are dropped");
    }
}

#[cfg(test)]
mod spare {
    use super::Spare;

    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit.
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.give(1, 4, 10), None);
        assert_eq!(spare.give(2, 1, 10), None);
        assert_eq!(spare.give(3, 4, 10), None);
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(spare.give(4, 4, 10), Some(4));
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }
}

#[cfg(test)]
mod batch {   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::Batch;
    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn vram_idle_ms_scales_with_pressure() {
        use super::vram_idle_ms;
        let gib = 1024 * 1024 * 1024;
        // Normal (< 75%)
        assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
        // Moderate (75%..85%)
        assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
        // High (>= 85%, including over-budget)
        assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
        // Missing or zero budget falls back to normal
        assert_eq!(vram_idle_ms(None), 5_000);
        assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
    }

    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        use super::ram_idle_ms;
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 6 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(6 * gib)), 10_000);
        // Moderate (2 GiB..6 GiB)
        assert_eq!(ram_idle_ms(Some(6 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }
}

/// The host's own paths for a copy in the card's memory, end to end, on
/// the software adapter only: the title's bytes go up, a shader reads them
/// and writes, and what it wrote comes back into title memory. Run it with
/// the switches under test in the environment (they are read once per
/// process); it does nothing unless the host device is the software
/// adapter (`VICTORY_D3D12_WARP=1` in a diagnostics build) and the copy is
/// in the card's memory (`VICTORY_CARD_BUFFERS_MIN_MB=1`):
///
/// `VICTORY_D3D12_WARP=1 VICTORY_CARD_BUFFERS_MIN_MB=1 [VICTORY_QUEUE2=n]
///  [VICTORY_RELAY=2 | VICTORY_LATE_WAIT=3] cargo test -p victory-gpu
///  --features diagnostics queue2_tests`
///
/// The same title memory must come out whatever the switches: through the
/// direct queue alone, and through the copy queues.
#[cfg(test)]
mod queue2_tests {
    use super::*;

    /// `memory[to] = memory[from] + add`, after `spin` steps.
    const ADD: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), UAV(u0)"
cbuffer What : register(b0) { uint to; uint from; uint add; uint spin; };
RWByteAddressBuffer memory : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint h = 0u;
    [loop]
    for (uint i = 0u; i < spin; i++) {
        h = (h ^ memory.Load(from)) * 0x01000193u;
    }
    memory.Store(to, memory.Load(from) + add + (h & 0u));
}
"#;

    #[test]
    fn warp_title_bytes_go_up_and_shader_writes_come_back_whatever_the_queues() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(host) = host() else {
            return;
        };
        // Never on a real card.
        let software = host
            .adapter
            .as_ref()
            .and_then(|a| {
                // SAFETY: querying the description of a live DXGI adapter.
                unsafe { a.GetDesc1() }.ok()
            })
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        if !software {
            eprintln!("queue2_tests: skipped, the host device is not the software adapter (VICTORY_D3D12_WARP=1, diagnostics)");
            return;
        }
        const PIECE: usize = 64 << 10;
        const LEN: usize = 4 << 20;
        const ROUNDS: usize = 12;
        // "Title memory": write-watched, as the title's is.
        // SAFETY: a plain allocation of our own.
        let title = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as *mut u8;
        assert!(!title.is_null());
        let dword = |at: usize| {
            // SAFETY: callers only pass byte offsets within the `LEN`-byte `title` allocation.
            unsafe { title.add(at).cast::<u32>() }
        };
        for i in 0..LEN / 4 {
            // SAFETY: inside the allocation.
            unsafe { dword(i * 4).write_volatile(0x5A00_0000 | i as u32) };
        }
        crate::shadow::register(0x51_5151, title as u64, LEN as u64);
        let shadow = crate::shadow::find(title as u64, LEN as u64).expect("a host copy");
        if !shadow.carded() {
            eprintln!("queue2_tests: skipped, the copy is not in the card's memory (VICTORY_CARD_BUFFERS_MIN_MB=1)");
            return;
        }
        let code = compile(ADD, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("the test's shader");
        // SAFETY: the shader's own root signature; plain creation.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).expect("a root signature");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("a pipeline");
            (root, pso)
        };
        // Round k: the title writes a dword in piece 1+k; a submission's
        // shader adds k to it and stores the sum in piece 30+k, a range
        // declared as shader-written. Nothing is waited for between the
        // rounds where submissions are sent ahead.
        let from = |k: usize| (1 + k) * PIECE + 4 * k + 64;
        let to = |k: usize| (30 + k) * PIECE + 8 * k + 128;
        let titles = |k: usize| 0x0100_0000 + 0x1000 * k as u32 + 7;
        let mut lists = Vec::new();
        for k in 0..ROUNDS {
            // SAFETY: inside the allocation.
            unsafe { dword(from(k)).write_volatile(titles(k)) };
            let list = host.new_list().expect("a host list");
            shadow.refresh(&list, title as u64, LEN as u64);
            shadow.gpu_writes(&list, (title as usize + (30 + k) * PIECE) as u64, PIECE as u64);
            // SAFETY: an open list; the copy's buffer, with unordered
            // access; the shader's own root signature.
            unsafe {
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                let constants = [to(k) as u32, from(k) as u32, k as u32, 30_000];
                list.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                list.list.SetComputeRootUnorderedAccessView(1, shadow.buffer.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            if late() {
                host.execute_own(&list);
            } else {
                host.execute(&[&list]);
            }
            lists.push(list);
        }
        settle_now(WHY_SYNC);
        for k in 0..ROUNDS {
            // SAFETY: inside the allocation.
            let (sum, kept) = unsafe { (dword(to(k)).read_volatile(), dword(from(k)).read_volatile()) };
            assert_eq!(kept, titles(k), "round {k}: the title's own dword changed");
            assert_eq!(
                sum,
                titles(k) + k as u32,
                "round {k}: the shader read {:#x} where the title had written {:#x}, or its write did not come back",
                sum.wrapping_sub(k as u32),
                titles(k)
            );
        }
        // Nothing else moved.
        let touched: std::collections::HashSet<usize> = (0..ROUNDS).flat_map(|k| [from(k), to(k)]).collect();
        for i in (0..LEN / 4).filter(|i| !touched.contains(&(i * 4))) {
            // SAFETY: inside the allocation.
            let got = unsafe { dword(i * 4).read_volatile() };
            assert_eq!(got, 0x5A00_0000 | i as u32, "dword {i} of title memory changed");
        }
        // The queues the switches name did the work.
        if let Some(second) = crate::queue2::second() {
            let (down, up) = (second.down.stats.jobs.load(Ordering::Relaxed), second.up.stats.jobs.load(Ordering::Relaxed));
            // (Sends that found no landing buffer went the old way.)
            let no_room = second.landing[1].load(Ordering::Relaxed);
            eprintln!(
                "queue2_tests: VICTORY_QUEUE2={} late {} relay {}: {down} fetches and {up} sends through the copy queues ({no_room} more found no landing buffer), the direct queue told to wait {} times",
                crate::queue2::bits(),
                late(),
                relay(),
                second.held[0].load(Ordering::Relaxed)
            );
            assert_eq!(down > 0, second.fetches(), "fetches through the copy queue");
            assert_eq!(up + no_room > 0, second.uploads(), "sends through the copy queue");
            assert_eq!(up, second.held[0].load(Ordering::Relaxed), "the direct queue waits for every send");
        } else {
            eprintln!("queue2_tests: the direct queue alone (late {}, relay {})", late(), relay());
        }
        drop(lists);
    }

    /// `memory[to] = first` at once; then `spin` steps, each a store to
    /// `memory[to + 4]`; then `memory[to + 4] = 0` and `memory[to] = last`.
    /// Whatever `spin` is, the bytes it leaves are the same.
    const TWICE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), UAV(u0)"
cbuffer What : register(b0) { uint to; uint first; uint last; uint spin; };
RWByteAddressBuffer memory : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    memory.Store(to, first);
    [loop]
    for (uint i = 0u; i < spin; i++) {
        memory.Store(to + 4u, i);
    }
    memory.Store(to + 4u, 0u);
    memory.Store(to, last);
}
"#;

    /// The hole a fetch on the copy queue had (`VICTORY_QUEUE2` bit 1 with
    /// the relay): flight A writes a piece; flight B, sent behind it,
    /// writes the same piece through a half-way value and leaves it as A
    /// left it. A is landed while B is half way: the fetch, beside B on
    /// the copy queue, brings B's half-way bytes into title memory. B's
    /// compare finds the piece as A's compare left it and flags nothing,
    /// so B's landing fetched nothing and title memory kept the half-way
    /// bytes. With the fix B's landing fetches the piece all the same
    /// (`BESIDE`).
    ///
    /// `VICTORY_D3D12_WARP=1 VICTORY_CARD_BUFFERS_MIN_MB=1 VICTORY_QUEUE2=1
    ///  VICTORY_RELAY=1 cargo test -p victory-gpu --features diagnostics
    ///  fetched_again -- --nocapture` (alone: it lands its two flights
    /// itself; `VICTORY_QUEUE2_REFETCH=0` shows the fault).
    #[test]
    fn warp_a_piece_fetched_while_a_later_flight_writes_it_is_fetched_again() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(host) = host() else {
            return;
        };
        // Never on a real card.
        let software = host
            .adapter
            .as_ref()
            .and_then(|a| {
                // SAFETY: querying the description of a live DXGI adapter.
                unsafe { a.GetDesc1() }.ok()
            })
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        if !software {
            eprintln!("queue2_tests: skipped, the host device is not the software adapter (VICTORY_D3D12_WARP=1, diagnostics)");
            return;
        }
        if !relay() || !crate::queue2::second().is_some_and(|s| s.fetches()) {
            eprintln!("queue2_tests: skipped, fetches do not go to a copy queue beside the relay (VICTORY_RELAY=1 VICTORY_QUEUE2=1)");
            return;
        }
        const PIECE: usize = 64 << 10;
        const LEN: usize = 4 << 20;
        // SAFETY: a plain allocation of our own.
        let title = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as *mut u8;
        assert!(!title.is_null());
        let dword = |at: usize| {
            // SAFETY: callers only pass byte offsets within the `LEN`-byte `title` allocation.
            unsafe { title.add(at).cast::<u32>() }
        };
        for i in 0..LEN / 4 {
            // SAFETY: inside the allocation.
            unsafe { dword(i * 4).write_volatile(0x5A00_0000 | i as u32) };
        }
        crate::shadow::register(0x52_5252, title as u64, LEN as u64);
        let shadow = crate::shadow::find(title as u64, LEN as u64).expect("a host copy");
        if !shadow.carded() {
            eprintln!("queue2_tests: skipped, the copy is not in the card's memory (VICTORY_CARD_BUFFERS_MIN_MB=1)");
            return;
        }
        let code = compile(TWICE, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("the test's shader");
        // SAFETY: the shader's own root signature; plain creation.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).expect("a root signature");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("a pipeline");
            (root, pso)
        };
        // A list whose shader writes the dword at 256 of `piece`, declared.
        let record = |piece: usize, first: u32, last: u32, spin: u32| {
            let list = host.new_list().expect("a host list");
            shadow.refresh(&list, title as u64, LEN as u64);
            shadow.gpu_writes(&list, (title as usize + piece * PIECE) as u64, PIECE as u64);
            // SAFETY: an open list; the copy's buffer, with unordered
            // access; the shader's own root signature.
            unsafe {
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                let constants = [(piece * PIECE + 256) as u32, first, last, spin];
                list.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                list.list.SetComputeRootUnorderedAccessView(1, shadow.buffer.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            list
        };
        // SAFETY: a plain query.
        let completed = || unsafe { host.fence.GetCompletedValue() };
        let wait_for = |value: u64| {
            while completed() < value {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        // How many steps keep the card busy for some seconds: timed on
        // another piece, waited for.
        const TRIAL: u32 = 1 << 20;
        let trial = record(40, 1, 2, TRIAL);
        let timing = std::time::Instant::now();
        host.execute(&[&trial]);
        let took = timing.elapsed().as_secs_f64().max(1e-4);
        let spin = (f64::from(TRIAL) * 3.0 / took).clamp(f64::from(TRIAL), 2.0e9) as u32;
        // SAFETY: inside the allocation.
        assert_eq!(unsafe { dword(40 * PIECE + 256).read_volatile() }, 2, "the trial's write did not come back");
        const AT: usize = 20 * PIECE + 256;
        const HALF_WAY: u32 = 0xDEAD_0001;
        const LEFT: u32 = 0x600D_0002;
        // Flight A, and the card has run it.
        let a = record(20, HALF_WAY, LEFT, 16);
        let (submitted, mut sent_a) = host.submit(&[&a], true).expect("flight A sent ahead");
        let fence_a = *submitted;
        drop(submitted);
        wait_for(fence_a);
        // Flight B: the same piece, through the half-way value, for seconds.
        let b = record(20, HALF_WAY, LEFT, spin);
        let (submitted, mut sent_b) = host.submit(&[&b], true).expect("flight B sent ahead");
        let fence_b = *submitted;
        drop(submitted);
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(
            completed() < fence_b,
            "flight B had run after 0.3 s ({spin} steps; the trial's {TRIAL} took {took:.3} s): nothing to show"
        );
        // A lands, as `Host::relay_land` lands it, while B is half way.
        let mut fetch = None;
        {
            let plan = sent_a.card.as_ref().expect("flight A has a plan for the card's copies");
            host.relay_card_back(&[(sent_a.number, plan)], &mut fetch, fence_a, sent_a.number);
        }
        for (copy, ranges) in &sent_a.back {
            copy.copy_back_done(ranges);
        }
        // SAFETY: inside the allocation.
        let seen = unsafe { dword(AT).read_volatile() };
        let b_ran = completed() >= fence_b;
        eprintln!(
            "queue2_tests: after A's landing title memory holds {seen:#x} (half way {HALF_WAY:#x}, left {LEFT:#x}); B had run: {b_ran}; {spin} steps"
        );
        assert_eq!(
            seen, HALF_WAY,
            "the fetch for A did not come down beside B (it waited for B, or B had not begun): this machine cannot show the fault"
        );
        // B has run; it left the piece as A left it, so its compare flags
        // nothing. Its landing must bring the piece down all the same.
        wait_for(fence_b);
        {
            let plan = sent_b.card.as_ref().expect("flight B has a plan for the card's copies");
            host.relay_card_back(&[(sent_b.number, plan)], &mut fetch, fence_b, sent_b.number);
        }
        for (copy, ranges) in &sent_b.back {
            copy.copy_back_done(ranges);
        }
        // SAFETY: inside the allocation.
        let (left, beside) = unsafe { (dword(AT).read_volatile(), dword(AT + 4).read_volatile()) };
        assert_eq!(
            left, LEFT,
            "title memory kept flight B's half-way bytes: B's compare found the piece as A left it and B's landing fetched nothing"
        );
        assert_eq!(beside, 0, "the dword beside it holds a half-way count");
        for sent in [&mut sent_a, &mut sent_b] {
            if let Some(plan) = sent.card.take() {
                host.card_done(plan);
            }
        }
        drop((a, b, trial));
    }
}

#[cfg(test)]
mod patch_tests {
    use super::*;

    /// A flight's shader: every fifth word of the first `words` of the
    /// buffer gets a value of its own.
    const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0)"
cbuffer What : register(b0) { uint words; uint seed; };
RWByteAddressBuffer memory : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= words || id.x % 5u != 0u) return;
    memory.Store(id.x * 4u, (id.x * 2654435761u) ^ seed);
}
"#;

    fn scattered(word: u32, seed: u32) -> u32 {
        word.wrapping_mul(2_654_435_761) ^ seed
    }

    fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, size: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.expect("a buffer");
        made.expect("a buffer")
    }

    fn mapped(buffer: &ID3D12Resource) -> *mut u8 {
        let mut data = std::ptr::null_mut();
        // SAFETY: a CPU-visible buffer of ours.
        unsafe { buffer.Map(0, None, Some(&mut data)) }.expect("a mapping");
        data.cast()
    }

    /// VIcky (`crate::shadow::dense_patch`), on the software adapter: a copy
    /// in the card's memory, a flight's shader writing it (sent, not waited
    /// for), then the masked patches of two pages as `Host::card_before`
    /// records them (`record_card_patches`, `CARD_PATCH`), one of them
    /// read back for the check. The masked bytes are the title's, also in
    /// words the flight wrote (queue order: the patch after the writer);
    /// every other byte is the shader's or the copy's own, including the
    /// title bytes put up outside the runs and the window's bytes outside
    /// the page's part (a copy not on a 4-byte line). The check finds 0
    /// wrong bytes, and finds a wrong one.
    #[test]
    fn warp_a_masked_patch_takes_the_title_bytes_and_leaves_the_shaders() {
        let _warp = crate::test_warp::hold();
        let Ok(adapter) = warp_adapter() else {
            eprintln!("patch_tests: skipped, no software adapter or device");
            return;
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain creation on the software adapter.
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("patch_tests: skipped, no software adapter or device");
            return;
        }
        let device = device.expect("a device");
        const LEN: usize = 2 << 16;
        const SEED: u32 = 0x00c3_5a00;
        // The flight writes over three quarters of the copy.
        const WORDS: u32 = (LEN * 3 / 4 / 4) as u32;
        // SAFETY: plain creation calls.
        let (queue, allocator, list, fence): (ID3D12CommandQueue, ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12Fence) = unsafe {
            let queue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("a queue");
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
            let list = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("a list");
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
            (queue, allocator, list, fence)
        };
        // SAFETY: an open list of ours; closed before its first use.
        unsafe { list.Close() }.expect("a closed list");
        let (root, pso) = make_card_patch(&device).expect("the patch's pipeline");
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("the test's shader");
        // SAFETY: the shader's own bytes; its root signature is inside.
        let (scatter_root, scatter): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("a root signature");
            let pso = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("a pipeline");
            (root, pso)
        };
        let card = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, LEN as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        const UP: usize = LEN + (1 << 20);
        let up = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, UP as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, LEN as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let content: Vec<u8> = (0..LEN).map(|i| (i * 13 + 7) as u8).collect();
        // SAFETY: the mapping holds `UP` bytes.
        let upload = unsafe { std::slice::from_raw_parts_mut(mapped(&up), UP) };
        upload[..LEN].copy_from_slice(&content);
        // Page A: from offset 2 to its end (the copy starts 2 bytes into a
        // word); runs of 1 to 3 bytes 11 bytes apart. Page B: 1,000 bytes
        // from offset 65,538, runs at both ends. C: the 2 bytes before B,
        // in B's first word (two parts of a page in two declared ranges):
        // the later pass reads what the earlier wrote. The title's bytes
        // outside the runs are garbage: they must not go up.
        let page = |at: usize, n: usize, runs: Vec<(usize, usize)>| {
            let mut title = vec![0xeeu8; n];
            for &(a, b) in &runs {
                for i in a..b {
                    title[i - at] = content[i] ^ 0x5a;
                }
            }
            crate::shadow::PatchPage::new(at, title, runs)
        };
        let a_runs: Vec<(usize, usize)> = (0..).map(|k| (5 + 11 * k, 5 + 11 * k + 1 + k % 3)).take_while(|r| r.1 <= 1 << 16).collect();
        let pages = [
            page(2, (1 << 16) - 2, a_runs),
            page(65_538, 1000, vec![(65_538, 65_540), (65_600, 65_603), (66_537, 66_538)]),
            page(65_536, 2, vec![(65_536, 65_537)]),
        ];
        assert_eq!(pages[0].window(), (0, 1 << 14));
        assert_eq!(pages[1].window(), (65_536, 251));
        assert_eq!(pages[2].window(), (65_536, 1));
        let mut passes = Vec::new();
        let mut at = LEN;
        let mut check = None;
        for (i, p) in pages.iter().enumerate() {
            let (first, words) = p.window();
            let bytes = 8 * words;
            p.fill(&mut upload[at..at + bytes]);
            let down = (i == 0).then(|| {
                let down = buffer(&device, D3D12_HEAP_TYPE_READBACK, bytes as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
                check = Some(PatchCheck {
                    copy: (0, LEN as u64),
                    first,
                    up: upload[at..at + bytes].to_vec(),
                    down: (down.clone(), mapped(&down) as usize),
                });
                down
            });
            // SAFETY: a live buffer.
            let src = unsafe { up.GetGPUVirtualAddress() } + at as u64;
            passes.push(PatchPass {
                src,
                first: first as u32,
                words: words as u32,
                check: down,
            });
            at = (at + bytes).next_multiple_of(256);
        }
        // SAFETY: lists of ours on live buffers; each list's run is over
        // before its allocator is reset (the fence is waited for).
        unsafe {
            let run = |record: &dyn Fn(&ID3D12GraphicsCommandList)| {
                allocator.Reset().expect("a reset");
                list.Reset(&allocator, None).expect("a reset");
                record(&list);
                list.Close().expect("a closed list");
                queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            };
            // The copy's bytes; waited for (the allocator is reset next).
            run(&|list| list.CopyBufferRegion(&card, 0, &up, 0, LEN as u64));
            queue.Signal(&fence, 1).expect("a signal");
            while fence.GetCompletedValue() < 1 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            // The flight and, behind it on the queue, the patch: one list
            // each, as on the host (the patch is the next send's list).
            let flight_allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
            let flight: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &flight_allocator, None).expect("a list");
            flight.SetComputeRootSignature(&scatter_root);
            flight.SetPipelineState(&scatter);
            flight.SetComputeRoot32BitConstants(0, 2, [WORDS, SEED].as_ptr().cast(), 0);
            flight.SetComputeRootUnorderedAccessView(1, card.GetGPUVirtualAddress());
            flight.Dispatch(WORDS.div_ceil(64), 1, 1);
            flight.Close().expect("a closed list");
            queue.ExecuteCommandLists(&[Some(flight.cast().expect("a command list"))]);
            run(&|list| {
                record_card_patches(list, &root, &pso, &card, &passes);
                list.ResourceBarrier(&[transition(&card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&back, 0, &card, 0, LEN as u64);
            });
            queue.Signal(&fence, 2).expect("a signal");
            while fence.GetCompletedValue() < 2 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        // What the copy must hold: its bytes, the flight's words, then the
        // title's bytes in the runs.
        let mut expected = content.clone();
        for w in (0..WORDS).filter(|w| w % 5 == 0) {
            expected[w as usize * 4..w as usize * 4 + 4].copy_from_slice(&scattered(w, SEED).to_le_bytes());
        }
        let after_flight = expected.clone();
        let mut both = 0;
        for p in &pages {
            for &(a, b) in p.runs() {
                for i in a..b {
                    both += usize::from(i / 4 % 5 == 0 && i / 4 < WORDS as usize);
                    expected[i] = content[i] ^ 0x5a;
                }
            }
        }
        assert!(both > 100, "runs in words the flight wrote: {both}");
        // SAFETY: the readback's mapping holds `LEN` bytes; the list ran.
        let got = unsafe { std::slice::from_raw_parts(mapped(&back), LEN) };
        let wrong: Vec<usize> = (0..LEN).filter(|&i| got[i] != expected[i]).collect();
        if let Some(&i) = wrong.first() {
            panic!(
                "{} bytes wrong, the first at {i}: got {:#x}, expected {:#x} (the copy's {:#x}, after the flight {:#x})",
                wrong.len(),
                got[i],
                expected[i],
                content[i],
                after_flight[i],
            );
        }
        // The check: the window came down after the flight and after the
        // patch, and nothing is wrong.
        let check = check.expect("a check");
        assert_eq!(patch_compared(&check), (0, 0));
        // SAFETY: the check's mapping holds both halves; the list ran.
        let before = unsafe { std::slice::from_raw_parts(check.down.1 as *const u8, 1 << 16) };
        assert_eq!(before, &after_flight[..1 << 16], "the window as the flight left it");
        // A wrong byte is found: a masked byte the card did not take.
        let mut bad = check.up.clone();
        let (a, _) = pages[0].runs()[7];
        bad[a] ^= 1;
        let bad = PatchCheck { up: bad, ..check };
        assert_eq!(patch_compared(&bad), (1, 0));
    }

    #[test]
    fn submission_phase_reports_actual_in_flight_submissions() {
        assert_eq!(
            super::format_submission_phase(0, 42, 42),
            "between submissions (nothing of ours was running on the card)"
        );
        assert_eq!(
            super::format_submission_phase(1, 45, 44),
            "preparing a submission (1 submission running on the card)"
        );
        assert_eq!(
            super::format_submission_phase(3, 50, 47),
            "copying back what a submission wrote (3 submissions running on the card)"
        );
    }

    /// Phase 4.1 Stage 1 (`VICTORY_SEND_OWN=1`): `card_take` copies dirty card
    /// ranges into owned upload chunks so mutating the `Shadow` CPU side before
    /// `card_record` runs cannot corrupt the earlier submission's GPU bytes.
    #[test]
    #[ignore = "requires a dedicated WARP process with VICTORY_SEND_OWN=1"]
    fn send_own_isolates_taken_card_bytes_from_later_staging_writes() {
        use windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_FLAG_SOFTWARE;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const LEN: usize = 2 << 20;
        let host = super::host().expect("a WARP host");
        let software = host
            .adapter
            .as_ref()
            .and_then(|a| {
                // SAFETY: querying the description of a live DXGI adapter.
                unsafe { a.GetDesc1() }.ok()
            })
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        assert!(software && host.card_ready() && super::send_own());
        // SAFETY: allocates a fresh `LEN`-byte write-watched region in the process address space.
        let title = unsafe {
            VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE).cast::<u8>()
        };
        assert!(!title.is_null());
        let dword = |at: usize| {
            // SAFETY: callers only pass byte offsets within the `LEN`-byte `title` allocation.
            unsafe { title.add(at).cast::<u32>() }
        };
        for i in 0..LEN / 4 {
            // SAFETY: `i * 4 < LEN` and `title` is 4-byte aligned.
            unsafe { dword(i * 4).write_volatile(0x1100_0000 | i as u32) };
        }
        crate::shadow::register(0x51_9100, title as u64, LEN as u64);
        let shadow = crate::shadow::find(title as u64, LEN as u64).expect("shadow");
        assert!(shadow.carded(), "set VICTORY_CARD_BUFFERS_MIN_MB=1");
        let list1 = host.new_list().expect("list 1");
        // SAFETY: byte offset 64 is 4-byte aligned and within `LEN`.
        unsafe { dword(64).write_volatile(0xDEAD_BEEF) };
        shadow.refresh(&list1, title as u64, 256);
        list1.close();
        let mut batch = super::Batch { lanes: super::lanes::Lanes::begin(), ..super::Batch::default() };
        #[cfg(feature = "diagnostics")]
        let mut steps = None;
        list1.run_deferred(&mut batch, 0, #[cfg(feature = "diagnostics")] &mut steps, #[cfg(feature = "diagnostics")] None);
        batch.flush();
        batch.lanes.finish();
        let (take1, order1) = host.card_take(&[&list1], false);
        let take1 = take1.expect("dirty card_take");
        assert!(take1.owned.is_some(), "no owned upload: DXGI {:?}, physical RAM {:?}", host.video_memory(), available_physical_ram());
        // Overwrite the same Shadow CPU staging side with Submission N+1's value BEFORE Submission N calls card_record.
        let list2 = host.new_list().expect("list 2");
        // SAFETY: byte offset 64 is 4-byte aligned and within `LEN`.
        unsafe { dword(64).write_volatile(0xCAFE_BABE) };
        shadow.refresh(&list2, title as u64, 256);
        list2.close();
        let mut batch2 = super::Batch { lanes: super::lanes::Lanes::begin(), ..super::Batch::default() };
        list2.run_deferred(&mut batch2, 0, #[cfg(feature = "diagnostics")] &mut steps, #[cfg(feature = "diagnostics")] None);
        batch2.flush_inner(#[cfg(feature = "diagnostics")] None);
        batch2.flush();
        batch2.lanes.finish();
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let plan1 = host.card_record(take1, order1, false, *submitted + 1).expect("card_record 1");
        let (rb_buf, rb_ptr) = host.shared_buffer(256).expect("readback buffer");
        let rb_list = host.new_list().expect("rb list");
        // SAFETY: `rb_list` is open and both buffer ranges (`0..256`) are within their allocations.
        unsafe {
            rb_list.list.CopyBufferRegion(&rb_buf, 0, &shadow.buffer, 0, 256);
        }
        rb_list.close();
        *submitted += 1;
        let target = *submitted;
        // SAFETY: `rb_list` is closed, and `host.fence`/`host.event` are valid D3D12/Win32 objects under the submission lock.
        unsafe {
            let cmd: ID3D12CommandList = rb_list.list.cast().unwrap();
            host.queue.ExecuteCommandLists(&[Some(cmd)]);
            host.queue.Signal(&host.fence, target).unwrap();
            host.fence.SetEventOnCompletion(target, host.event).unwrap();
            WaitForSingleObject(host.event, INFINITE);
        }
        drop(submitted);
        host.card_done(plan1);
        // SAFETY: GPU execution finished before `WaitForSingleObject` returned, and `16 * 4 < 256` lies inside `rb_ptr`.
        let got1 = unsafe { (rb_ptr as *const u32).add(16).read_volatile() };
        assert_eq!(got1, 0xDEAD_BEEF, "card_record must upload the snapshot taken at card_take, not N+1's overwrite");
        // Now record take2 and verify N+1's 0xCAFE_BABE lands afterwards in order.
        let (take2, order2) = host.card_take(&[&list2], false);
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let plan2 = host.card_record(take2.expect("dirty card_take 2"), order2, false, *submitted + 1).expect("card_record 2");
        let rb_list2 = host.new_list().expect("rb list 2");
        // SAFETY: `rb_list2` is open and both buffer ranges (`0..256`) are within their allocations.
        unsafe {
            rb_list2.list.CopyBufferRegion(&rb_buf, 0, &shadow.buffer, 0, 256);
        }
        rb_list2.close();
        *submitted += 1;
        let target2 = *submitted;
        // SAFETY: `rb_list2` is closed, and `host.fence`/`host.event` are valid D3D12/Win32 objects under the submission lock.
        unsafe {
            let cmd: ID3D12CommandList = rb_list2.list.cast().unwrap();
            host.queue.ExecuteCommandLists(&[Some(cmd)]);
            host.queue.Signal(&host.fence, target2).unwrap();
            host.fence.SetEventOnCompletion(target2, host.event).unwrap();
            WaitForSingleObject(host.event, INFINITE);
        }
        drop(submitted);
        host.card_done(plan2);
        // SAFETY: GPU execution finished before `WaitForSingleObject` returned, and `16 * 4 < 256` lies inside `rb_ptr`.
        let got2 = unsafe { (rb_ptr as *const u32).add(16).read_volatile() };
        assert_eq!(got2, 0xCAFE_BABE, "second take must upload N+1's bytes after N");
    }

    /// Phase 4.1 Stages 2 & 3 (`VICTORY_RELAY_COPY=1` + `VICTORY_SUBMIT_SPLIT=1`):
    /// published `Handoff`s execute on `victory-sender` in FIFO order, attach
    /// `CardPlan`s to `LINE`, signal monotonic fences, and `wait_sent()` drains
    /// pending sends before synchronous work proceeds.
    #[test]
    #[ignore = "requires a dedicated WARP process with all three split switches"]
    fn submit_split_publishes_and_drains_in_monotonic_fence_order() {
        use windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_FLAG_SOFTWARE;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const LEN: usize = 2 << 20;
        let host = super::host().expect("a WARP host");
        let software = host
            .adapter
            .as_ref()
            .and_then(|a| {
                // SAFETY: querying the description of a live DXGI adapter.
                unsafe { a.GetDesc1() }.ok()
            })
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        assert!(software && host.card_ready() && super::split_send());
        // SAFETY: allocates a fresh `LEN`-byte write-watched region in the process address space.
        let title = unsafe {
            VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE).cast::<u8>()
        };
        assert!(!title.is_null());
        let dword = |at: usize| {
            // SAFETY: callers only pass byte offsets within the `LEN`-byte `title` allocation.
            unsafe { title.add(at).cast::<u32>() }
        };
        crate::shadow::register(0x51_9200, title as u64, LEN as u64);
        let shadow = crate::shadow::find(title as u64, LEN as u64).expect("shadow");
        assert!(shadow.carded(), "set VICTORY_CARD_BUFFERS_MIN_MB=1");
        super::late_threads();
        let (rb_buf, rb_ptr) = host.shared_buffer(8).expect("readback buffer");
        let published_before = super::SPLIT_STATS[0].load(std::sync::atomic::Ordering::Relaxed);
        let mut kept_lists = Vec::new();
        let mut last_fence = 0u64;
        let values = [0x1111_2222u32, 0x3333_4444];
        for (i, step_val) in values.into_iter().enumerate() {
            let list = host.new_list().expect("split test list");
            // SAFETY: byte offset 128 is 4-byte aligned and within `LEN`.
            unsafe { dword(128).write_volatile(step_val) };
            shadow.refresh(&list, title as u64, 256);
            // Observe each submission's bytes on the card, not just the final value.
            // SAFETY: the list is open and both buffer ranges are in bounds.
            unsafe { list.list.CopyBufferRegion(&rb_buf, (i * 4) as u64, &shadow.buffer, 128, 4) };
            list.close();
            let (submitted, mut sent) = host.submit_inner(&[&list], true, true).expect("published submit");
            assert!(sent.handoff.is_some(), "submit_inner(..., apart=true) must produce a Handoff even under VICTORY_BENCH_OUT");
            let fence = *submitted;
            assert!(fence > last_fence);
            last_fence = fence;
            {
                let mut line = super::line();
                line.target = fence;
                line.lists += 1;
                line.line.push(super::Late::Run(super::Flight {
                    number: sent.number,
                    fence,
                    lists: Vec::new(),
                    order: Vec::new(),
                    card: sent.card.take(),
                    timing: sent.timing.take(),
                    back: sent.back,
                    texture_back_ranges: sent.texture_back_ranges,
                }));
            }
            super::publish(sent.handoff.take().unwrap());
            super::RELAY_MOVED.notify_one();
            drop(submitted);
            kept_lists.push(list);
        }
        super::wait_sent();
        {
            let sends = super::SENDS.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(sends.1, sends.2, "wait_sent must drain all published handoffs");
        }
        assert!(super::SPLIT_STATS[0].load(std::sync::atomic::Ordering::Relaxed) >= published_before + 2);
        super::settle_now(super::WHY_SYNC);
        // SAFETY: these two dwords belong to the mapped readback, and both flights landed.
        let got = unsafe { std::ptr::read(rb_ptr.cast::<[u32; 2]>()) };
        assert_eq!(got, values, "each flight must observe its own upload in FIFO order");
        drop(kept_lists);
    }

    #[test]
    fn bvh_sizes_defer_holds_early_signal_until_size_flight_lands() {
        use std::sync::atomic::Ordering;

        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 10, 0, &crate::fence::FENCE_IIDS[0], &mut fence),
            crate::object::S_OK,
        );

        let base_finished = super::FINISHED.load(Ordering::Acquire);
        let size_num = base_finished + 100;
        let tail_num = base_finished + 101;

        let saved_settling = {
            let mut l = super::line();
            let was = l.settling;
            l.settling = true;
            l.bvh_sizes_until = l.bvh_sizes_until.max(size_num);
            was
        };

        assert!(super::bvh_sizes_unlanded());
        assert!(super::sent_signal_inner(fence as usize, 11, true));
        assert_eq!(
            crate::fence::completed(fence),
            10,
            "frame-begin fence must stay at 10 until BVH size flight lands",
        );

        super::FINISHED.store(size_num, Ordering::Release);
        super::drain_deferred_early_signals(size_num);
        assert!(!super::bvh_sizes_unlanded());
        assert_eq!(
            crate::fence::completed(fence),
            11,
            "frame-begin fence publishes early immediately once BVH size flight lands",
        );
        assert_eq!(crate::fence::landed(fence), 10);

        {
            let mut l = super::line();
            l.settling = saved_settling;
            if let Some(pos) = l
                .line
                .iter()
                .position(|item| matches!(item, &super::Late::Signal(f, 11) if f == fence as usize))
            {
                l.line.remove(pos);
            }
            l.bvh_sizes_until = 0;
        }
        crate::fence::set(fence, 11);
        assert_eq!(crate::fence::landed(fence), 11);
        super::FINISHED.store(tail_num.max(base_finished), Ordering::Release);
    }
}
