//! The title's crowded thread groups get more processors to run on.
//!
//! The title pins its threads as on the console: sixteen logical
//! processors of eight like cores. Measured on a 14700KF (eight fast cores
//! as logical processors 0-15, twelve efficiency cores as 16-27): eleven
//! of its threads, the ones that record lists and run its jobs, share
//! logical processors 8-12, which are two and a half fast cores; a
//! two-second sample found those five 70 to 107 % busy while fast core 7
//! and the efficiency cores carried no pinned thread at all. The profile
//! of run 236 shows what that costs: code of the recording threads that
//! cannot wait for anything (a load of an atomic, a step in a tree) was
//! on a processor in only 58 to 72 of 100 looks, where the same kind of
//! code on the layer's unpinned submit thread was in 90 to 97. The frame
//! waits about 50 ms for those threads before the submit thread's 80.
//!
//! With `VICTORY_SPREAD=1` a group with more threads than processors may
//! also run on the processors no pinned thread of the title uses: the
//! slow cores by default (`VICTORY_SPREAD_SPARE=<hex mask>`: those
//! instead). The title cannot tell which processor a thread is on (it
//! imports neither `GetCurrentProcessorNumber` nor uses `rdpid`), and a
//! wider set is a place to run, not an order: the scheduler still prefers
//! the fast cores. `VICTORY_SPREAD=alt`: twenty seconds with, twenty
//! without, in turn, each change said in the log, to measure it in one
//! scene. Off by default.

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next};
use windows_sys::Win32::System::SystemInformation::GROUP_AFFINITY;
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId, GetProcessAffinityMask, GetThreadGroupAffinity, OpenThread,
    SetThreadGroupAffinity, SetThreadSelectedCpuSets, THREAD_QUERY_INFORMATION, THREAD_SET_INFORMATION,
};
/// 0 off, 1 on, 2 in turn.
fn mode() -> u8 {
    static MODE: LazyLock<u8> = LazyLock::new(|| match std::env::var("VICTORY_SPREAD").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    });
    *MODE
}

/// Whether title recording threads are uncaged from partial console masks
/// and steered onto fast P-cores (`VICTORY_RECORD_FAST_CORES=0` or
/// `VICTORY_FAST_CORES=0` turns it off).
fn record_fast_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        std::env::var_os("VICTORY_RECORD_FAST_CORES").is_none_or(|v| v != "0")
            && std::env::var_os("VICTORY_FAST_CORES").is_none_or(|v| v != "0")
    });
    *ON
}

/// Recording thread IDs and any console affinity mask they held before
/// [`recording_here`] widened them, so [`pass`] keeps counting their group.
static RECORDERS: LazyLock<Mutex<(HashSet<u32>, HashMap<u32, usize>)>> =
    LazyLock::new(|| Mutex::new((HashSet::new(), HashMap::new())));

thread_local! {
    static FAST_TITLE_NOTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Called on a title thread making list calls (`crate::list::with_state`):
/// widens any console `< 16` mask to all process processors and selects fast
/// P-core CPU sets.
#[inline]
pub(crate) fn recording_here() {
    if !FAST_TITLE_NOTED.get() {
        register_fast_title_thread("title-recorder");
    }
}

/// Called on the title's presenting thread (`crate::queue::present`): steers
/// the serial render/submit thread onto fast P-core CPU sets too.
#[inline]
pub(crate) fn presenting_here() {
    if !FAST_TITLE_NOTED.get() {
        register_fast_title_thread("title-render");
    }
}

#[cold]
fn register_fast_title_thread(what: &'static str) {
    FAST_TITLE_NOTED.set(true);
    if !record_fast_on() {
        return;
    }
    let fast = crate::framelog::fast_processors();
    if fast == 0 {
        return;
    }
    let (mut all, mut system) = (0usize, 0usize);
    // SAFETY: our own process and valid out pointers.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut all, &mut system) } == 0 || all == 0 {
        return;
    }
    // SAFETY: plain queries on the calling thread.
    let id = unsafe { GetCurrentThreadId() };
    // SAFETY: returns a pseudo-handle to the calling thread.
    let thread = unsafe { GetCurrentThread() };
    if let Some(mask) = mask_of(thread) {
        let mut rec = RECORDERS.lock().unwrap_or_else(|e| e.into_inner());
        rec.0.insert(id);
        if console_pinning(mask, all) {
            rec.1.entry(id).or_insert(mask);
        }
        drop(rec);
        if mask != all {
            let affinity = GROUP_AFFINITY { Mask: all, Group: 0, Reserved: [0; 3] };
            // SAFETY: current thread handle and process-valid group-0 mask.
            unsafe { SetThreadGroupAffinity(thread, &affinity, std::ptr::null_mut()) };
        }
    }
    crate::framelog::keep_on_fast_cores(what);
}

/// A pinned thread of the title: the mask the title gave it and the one it
/// has from us.
struct Pinned {
    original: usize,
    wide: usize,
}

/// The mask for a group of `threads` threads the title pinned to `mask`:
/// with `spare` added if they are more than its processors.
fn widened(mask: usize, threads: usize, spare: usize) -> usize {
    if threads > mask.count_ones() as usize { mask | spare } else { mask }
}

/// Hybrid-aware widening: on hybrid processors (`fast != 0`), console masks
/// assume `0..15` are uniform fast cores, which strands P-cores above bit 15
/// and traps threads in E-core-heavy masks (`0x1f00`, `0x2000`). Any group
/// with more threads than fast processors in `mask` widens to include all
/// fast and spare processors.
fn widened_hybrid(mask: usize, threads: usize, fast: usize, spare: usize) -> usize {
    if fast == 0 {
        return widened(mask, threads, spare);
    }
    if threads > (mask & fast).count_ones() as usize {
        mask | fast | spare
    } else if threads > 1 && (mask & !fast) != 0 {
        mask | (fast & !0xFFFF)
    } else {
        mask
    }
}

/// Whether `mask` is a pinning of the title's: some of the console's
/// sixteen logical processors, not all the processors there are.
fn console_pinning(mask: usize, all: usize) -> bool {
    mask != 0 && mask != all && mask & !0xFFFF == 0
}

/// The ids of this process's threads.
fn threads() -> Vec<u32> {
    let mut ids = Vec::new();
    // SAFETY: a snapshot handle, closed below; the entry says its own size.
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return ids;
        }
        let process = GetCurrentProcessId();
        let mut entry: THREADENTRY32 = std::mem::zeroed();
        entry.dwSize = size_of::<THREADENTRY32>() as u32;
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            if entry.th32OwnerProcessID == process {
                ids.push(entry.th32ThreadID);
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
    }
    ids
}

/// A thread's mask in processor group 0, if it can be asked.
fn mask_of(thread: HANDLE) -> Option<usize> {
    // SAFETY: plain data filled in by the query.
    let mut affinity: GROUP_AFFINITY = unsafe { std::mem::zeroed() };
    // SAFETY: an open thread handle and a valid out pointer.
    (unsafe { GetThreadGroupAffinity(thread, &mut affinity) } != 0 && affinity.Group == 0).then_some(affinity.Mask)
}

/// One look at all threads: the title's pinned ones are noted, and each
/// gets its wide mask (`wide`) or the title's own back.
fn pass(pinned: &mut HashMap<u32, Pinned>, all: usize, fast: usize, spare: usize, wide: bool, said: &mut String) {
    let ids = threads();
    pinned.retain(|id, _| ids.contains(id));
    let (recorders, recorder_orig) = {
        let mut rec = RECORDERS.lock().unwrap_or_else(|e| e.into_inner());
        rec.0.retain(|id| ids.contains(id));
        rec.1.retain(|id, _| ids.contains(id));
        (rec.0.clone(), rec.1.clone())
    };
    let mut open: Vec<(u32, HANDLE, usize)> = Vec::new();
    for id in ids {
        // SAFETY: a thread id of this process; the handle is closed below.
        let handle = unsafe { OpenThread(THREAD_QUERY_INFORMATION | THREAD_SET_INFORMATION, 0, id) };
        if handle.is_null() {
            continue;
        }
        match mask_of(handle) {
            Some(mask) => {
                let is_rec = recorders.contains(&id);
                let ours = pinned.get(&id).is_some_and(|p| mask == p.wide || mask == p.original || (is_rec && mask == all));
                if !ours {
                    if console_pinning(mask, all) {
                        // New, or the title pinned it again.
                        pinned.insert(id, Pinned { original: mask, wide: mask });
                    } else if let Some(&orig) = recorder_orig.get(&id) {
                        pinned.insert(id, Pinned { original: orig, wide: all });
                    } else {
                        // Not pinned (an id used again by another thread).
                        pinned.remove(&id);
                    }
                }
                open.push((id, handle, mask));
            }
            // SAFETY: the handle opened above.
            None => unsafe {
                CloseHandle(handle);
            },
        }
    }
    let mut groups: HashMap<usize, usize> = HashMap::new();
    for p in pinned.values() {
        *groups.entry(p.original).or_default() += 1;
    }
    for (&id, p) in pinned.iter_mut() {
        p.wide = if recorders.contains(&id) {
            all
        } else {
            widened_hybrid(p.original, groups[&p.original], fast, spare)
        };
    }
    let fast_sets: Vec<u32> = if fast != 0 {
        let sets = crate::framelog::cpu_sets();
        let best = sets.iter().map(|c| c.2).max().unwrap_or(0);
        sets.iter().filter(|c| c.2 == best).map(|c| c.0).collect()
    } else {
        Vec::new()
    };
    for (id, handle, mask) in open {
        if let Some(p) = pinned.get(&id) {
            let want = if wide { p.wide } else { p.original };
            if mask != want {
                let affinity = GROUP_AFFINITY { Mask: want, Group: 0, Reserved: [0; 3] };
                // SAFETY: an open thread handle and a mask of this system's processors.
                if unsafe { SetThreadGroupAffinity(handle, &affinity, std::ptr::null_mut()) } == 0 {
                    tracing::debug!(id, want, error = %std::io::Error::last_os_error(), "a thread's processors could not be set");
                }
            }
            if recorders.contains(&id) && !fast_sets.is_empty() && record_fast_on() {
                // SAFETY: open thread handle and valid system CPU set IDs (or null to clear in `alt` off phase).
                unsafe {
                    if wide {
                        SetThreadSelectedCpuSets(handle, fast_sets.as_ptr(), fast_sets.len() as u32);
                    } else {
                        SetThreadSelectedCpuSets(handle, std::ptr::null(), 0);
                    }
                }
            }
        }
        // SAFETY: the handle opened above.
        unsafe { CloseHandle(handle) };
    }
    let mut table: Vec<(usize, usize)> = groups.into_iter().collect();
    table.sort();
    let text = table
        .iter()
        .map(|&(mask, threads)| {
            let to = widened_hybrid(mask, threads, fast, spare);
            if to == mask {
                format!("{threads} on {mask:#x} ({} processors)", mask.count_ones())
            } else {
                format!("{threads} on {mask:#x} ({} processors) -> {to:#x} ({})", mask.count_ones(), to.count_ones())
            }
        })
        .collect::<Vec<_>>()
        .join("; ");
    if text != *said {
        tracing::info!("spread: the title's pinned threads by its mask: {text}");
        *said = text;
    }
}

/// Starts the thread that widens the title's crowded groups, if asked for.
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if mode() == 0 {
        return;
    }
    ONCE.call_once(|| {
        let made = std::thread::Builder::new().name("victory-spread".into()).spawn(|| {
            let (mut all, mut system) = (0usize, 0usize);
            // SAFETY: our own process and valid out pointers.
            if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut all, &mut system) } == 0 || all == 0 {
                tracing::warn!("spread: the process's processors could not be asked; nothing is widened");
                return;
            }
            let fast = crate::framelog::fast_processors() & all;
            let spare = match std::env::var("VICTORY_SPREAD_SPARE").ok().and_then(|v| usize::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
                Some(mask) => mask & all,
                None => (crate::framelog::slow_processors() | (fast & !0xFFFF)) & all,
            };
            if spare == 0 && fast == 0 {
                tracing::info!("spread: no spare processors (all cores are alike and VICTORY_SPREAD_SPARE names none); nothing is widened");
                return;
            }
            tracing::info!(
                "spread: the title's thread groups with more threads than fast processors may also run on fast={fast:#x} spare={spare:#x} (VICTORY_SPREAD=1; alt: in turn)"
            );
            let epoch = std::time::Instant::now();
            let mut pinned = HashMap::new();
            let mut said = String::new();
            let mut last = None;
            loop {
                let wide = mode() == 1 || (epoch.elapsed().as_secs() / 20) % 2 == 1;
                if mode() == 2 && last != Some(wide) {
                    tracing::info!(
                        "the title's crowded thread groups run on more processors from now (VICTORY_SPREAD=alt): {}",
                        if wide { "ON" } else { "off, as usual" }
                    );
                }
                last = Some(wide);
                pass(&mut pinned, all, fast, spare, wide, &mut said);
                // Often enough to catch threads the title starts and to turn with the
                // twenty-second phases; a pass is a snapshot and a query a thread.
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        });
        if let Err(error) = made {
            tracing::warn!(%error, "the spread thread could not be started");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_crowded_groups_are_widened() {
        let spare = 0x0FFF_0000;
        // eleven threads on five processors: crowded
        assert_eq!(widened(0x1F00, 11, spare), 0x0FFF_1F00);
        // eight on eight, three on six, one on one: left alone
        assert_eq!(widened(0xFF, 8, spare), 0xFF);
        assert_eq!(widened(0x3F00, 3, spare), 0x3F00);
        assert_eq!(widened(0x2000, 1, spare), 0x2000);
        assert_eq!(widened(0x3FFF, 11, spare), 0x3FFF);
        assert_eq!(widened(0x3FFF, 15, spare), 0x0FFF_3FFF);
    }

    #[test]
    fn hybrid_arrow_lake_masks_unlock_stranded_p_cores() {
        // Core Ultra 7 255HX: fast P-cores at 0,1,6,7,8,9,18,19 (0x0c03c3), slow E-cores at 0x03fc3c.
        let fast = 0x0c_03c3;
        let spare = 0x03_fc3c | (fast & !0xFFFF);
        // 11 recording/job threads on 0x1f00 (only 2 P-cores) -> all 20 processors
        assert_eq!(widened_hybrid(0x1F00, 11, fast, spare), 0x0F_FFFF);
        // 1 thread pinned to LP 13 (0x2000, an E-core: 0 P-cores) -> all 20 processors
        assert_eq!(widened_hybrid(0x2000, 1, fast, spare), 0x0F_FFFF);
        // 1 thread pinned to LP 0 (0x0001, a P-core: 1 P-core) -> left alone
        assert_eq!(widened_hybrid(0x0001, 1, fast, spare), 0x0001);
    }

    #[test]
    fn hybrid_p_vs_e_core_speed_and_stranded_high_p_cores() {
        let fast = 0x0c_03c3;
        let spare = 0x03_fc3c | (fast & !0xFFFF);
        // 6 threads on 0x3fff (6 P-cores + 8 E-cores) also unlock P-cores 18..19 (0xc0000):
        assert_eq!(widened_hybrid(0x3fff, 6, fast, spare), 0x0c_3fff);

        let host_fast = crate::framelog::fast_processors();
        let host_slow = crate::framelog::slow_processors();
        if host_fast == 0 || host_slow == 0 {
            return;
        }
        fn run_on(mask: usize) -> f64 {
            std::thread::spawn(move || {
                // SAFETY: returns a pseudo-handle to the calling thread.
                let thread = unsafe { GetCurrentThread() };
                let affinity = GROUP_AFFINITY { Mask: mask, Group: 0, Reserved: [0; 3] };
                // SAFETY: `thread` is the current thread pseudo-handle and `affinity` specifies a non-zero processor mask in group 0.
                unsafe { SetThreadGroupAffinity(thread, &affinity, std::ptr::null_mut()) };
                std::thread::yield_now();
                let mut acc = 0x9e37_79b9_7f4a_7c15u64;
                let mut table = [0u64; 256];
                let t0 = std::time::Instant::now();
                for i in 0..2_000_000u64 {
                    acc = acc.wrapping_mul(0x517c_c1b7_2722_0a95).rotate_left(17) ^ i;
                    let idx = (acc as usize) & 255;
                    table[idx] = table[idx].wrapping_add(acc);
                }
                std::hint::black_box((acc, table[0]));
                t0.elapsed().as_secs_f64() * 1e3
            })
            .join()
            .unwrap()
        }
        let p_ms = run_on(1usize << host_fast.trailing_zeros());
        let e_ms = run_on(1usize << host_slow.trailing_zeros());
        println!("BENCH hybrid single-thread recording mix: P-core={p_ms:.3}ms E-core={e_ms:.3}ms ratio={:.2}x", e_ms / p_ms.max(1e-6));
        assert!(p_ms > 0.0 && e_ms > 0.0);
    }

    #[test]
    fn a_pinning_of_the_title_is_within_the_console_s_sixteen() {
        let all = 0x0FFF_FFFF;
        assert!(console_pinning(0x1F00, all));
        assert!(console_pinning(0xFFFF, all));
        assert!(!console_pinning(all, all), "not pinned");
        assert!(!console_pinning(0x0FFF_1F00, all), "already wide: not the title's");
        assert!(!console_pinning(0, all));
        // a PC with sixteen processors: all of them is not a pinning
        assert!(!console_pinning(0xFFFF, 0xFFFF));
    }

    #[test]
    fn this_process_has_threads_and_they_have_masks() {
        let ids = threads();
        assert!(!ids.is_empty());
        // SAFETY: a thread id of this process.
        let handle = unsafe { OpenThread(THREAD_QUERY_INFORMATION | THREAD_SET_INFORMATION, 0, ids[0]) };
        assert!(!handle.is_null());
        assert!(mask_of(handle).is_some_and(|m| m != 0));
        // SAFETY: the handle opened above.
        unsafe { CloseHandle(handle) };
    }
}
