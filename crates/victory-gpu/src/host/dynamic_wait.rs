//! VIcky (`VICTORY_DYNAMIC_WAIT=1`, off by default;
//! `crate::descriptor::host::dynamic`): a draw's table or root view refused
//! its dynamic view slots asks again before the draw is dropped.
//!
//! First, without waiting for anything: the host lists the card has run
//! that still hold slots give them back. Those are the lists of flights
//! settled but not yet handed to the reaper ([`super::land`]'s `landed`),
//! and of flights at the front of the line whose fence the card has
//! passed (what the relay would land next, [`super::landable`]); their
//! slots are named by nothing the card has still to run. If that gave
//! slots back, the table asks again.
//!
//! Then, if flights in the air hold at least as many slots as the table
//! needs: one settle ([`super::settle_now`], counted with the synchronous
//! ones in the late line), the lists it landed give their slots back, and
//! the table asks once more. One settle for slots at a time: a thread that
//! waited for another's settle does not settle again.
//!
//! # Locks
//!
//! A refusal is met on a title thread inside a list call, holding that
//! list's draw state (`crate::list`'s `with_state`) and nothing else of
//! ours: the heap's `next` lock is let go before the asking again
//! ([`crate::descriptor::host::HostHeap::dynamic_for_draw`]). A list's
//! state is taken by its own recording thread and, once the list is
//! closed, at its submission (`crate::list::detach`, `detach_parts`,
//! `tables_done`), never while the submission lock is held and never for a
//! list being recorded; the threads that land flights and reset lists
//! take none. So a settle from here waits for the submission lock, the
//! card and the relay, and none of them waits for this thread. The order
//! is: the list's state, the settle-for-slots lock, the submission lock
//! or the line. The slots are given back (`crate::descriptor::release_dynamic`:
//! the list of heaps, the heap's `next` lock) after the line's lock is let
//! go, so the line is never held around them.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::descriptor::host::dynamic::{W, count};
#[cfg(windows)]
use windows::Win32::Foundation::HANDLE;
#[cfg(windows)]
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

/// The dynamic slots of host lists the card has run that still hold them,
/// taken out of their states (under the line's lock, given back after
/// it): the lists of settled flights not yet handed to the reaper, and of
/// the flights at the front of the line the card has passed.
fn run_tables() -> Vec<(usize, u64, u32, u32)> {
    if !super::late() {
        return Vec::new();
    }
    let Some(host) = super::host() else {
        return Vec::new();
    };
    // SAFETY: a plain query.
    let completed = unsafe { host.fence.GetCompletedValue() };
    let mut out = Vec::new();
    let mut line = super::line();
    for (lists, _) in &mut line.landed {
        for list in lists {
            out.extend(list.tables_taken());
        }
    }
    // As the relay lands: everything ahead of the first flight the card
    // has not run.
    for item in &mut line.line {
        if let super::Late::Run(flight) = item {
            if flight.fence > completed {
                break;
            }
            for list in &mut flight.lists {
                out.extend(list.tables_taken());
            }
        }
    }
    out
}

/// Gives back the dynamic slots of the host lists the card has run that
/// still hold them ([`run_tables`]); nothing waits. The slots given back.
pub(crate) fn free_run() -> u64 {
    let mut given = 0;
    for (heap, id, first, n) in run_tables() {
        crate::descriptor::release_dynamic(heap, id, first, n);
        given += u64::from(n);
    }
    given
}

/// The dynamic slots held by the host lists of flights in the air.
fn held_in_air() -> u64 {
    let line = super::line();
    line.line
        .iter()
        .filter_map(|item| match item {
            super::Late::Run(flight) => Some(flight),
            _ => None,
        })
        .flat_map(|flight| flight.lists.iter())
        .map(crate::list::Detached::tables_held)
        .sum()
}

/// Picks an in-flight GPU fence past `completed` that reclaims at least
/// `min_slots` (`~112 Ki` slots = 43% of the `262 Ki` ring) so the ring
/// defragments cleanly in one wait without draining the newest GPU work to idle.
fn watermark_slot_flight_fence(completed: u64, min_slots: u64) -> Option<u64> {
    let line = super::line();
    let mut acc = 0u64;
    let mut last_with_slots = None;
    for item in &line.line {
        if let super::Late::Run(flight) = item
            && flight.fence > completed
        {
            let held: u64 = flight
                .lists
                .iter()
                .map(crate::list::Detached::tables_held)
                .sum();
            if held > 0 {
                acc = acc.saturating_add(held);
                last_with_slots = Some(flight.fence);
                if acc >= min_slots {
                    return Some(flight.fence);
                }
            }
        }
    }
    last_with_slots
}

#[cfg(windows)]
fn wait_event() -> Option<HANDLE> {
    static EVENT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    (*EVENT.get_or_init(|| {
        // SAFETY: auto-reset unnamed Win32 event serialized under `SETTLING`.
        unsafe { CreateEventW(None, false, false, None) }
            .ok()
            .map(|h| h.0 as usize)
    }))
    .map(|raw| HANDLE(raw as *mut core::ffi::c_void))
}

/// One settle for slots at a time, and how many were made.
static SETTLING: std::sync::Mutex<()> = std::sync::Mutex::new(());
static SETTLES: AtomicU64 = AtomicU64::new(0);

/// A table of `n` slots was refused: the slots of the lists the card has
/// run go back and `again` asks again; if it is still refused and flights
/// in the air hold enough slots, one settle, and `again` once more. What
/// the last asking gave.
pub(crate) fn retry(n: u32, again: impl Fn() -> Option<u32>) -> Option<u32> {
    count(W::Tried, 1);
    if free_run() > 0
        && let Some(first) = again()
    {
        count(W::Freed, 1);
        return Some(first);
    }
    let available = held_in_air().saturating_add(crate::queue::held_dynamic_slots());
    if !super::late() || (available < u64::from(n) && !super::settling_now()) {
        count(W::Refused, 1);
        return None;
    }
    {
        let _one = SETTLING.lock().unwrap_or_else(|e| e.into_inner());
        free_run();
        if let Some(first) = again() {
            count(W::Settled, 1);
            return Some(first);
        }
        const WATERMARK: u64 = 114_688;
        let mut flushed_queue = false;
        if held_in_air() < WATERMARK && crate::queue::held_dynamic_slots() > 0 {
            flushed_queue = true;
            crate::queue::before_sync();
            free_run();
            if let Some(first) = again() {
                count(W::Settled, 1);
                return Some(first);
            }
        }
        for _ in 0..16 {
            let Some(host) = super::host() else {
                break;
            };
            // SAFETY: free-threaded D3D12 fence query.
            let completed = unsafe { host.fence.GetCompletedValue() };
            if let Some(target_fence) = watermark_slot_flight_fence(completed, WATERMARK) {
                let started = std::time::Instant::now();
                #[cfg(windows)]
                if let Some(event) = wait_event() {
                    // SAFETY: `event` is owned exclusively under `SETTLING`.
                    unsafe {
                        if host.fence.SetEventOnCompletion(target_fence, event).is_ok() {
                            WaitForSingleObject(event, 200);
                        }
                    }
                }
                SETTLES.fetch_add(1, Relaxed);
                count(W::Settles, 1);
                count(W::SettleUs, started.elapsed().as_micros() as u64);
                free_run();
                if let Some(first) = again() {
                    count(W::Settled, 1);
                    return Some(first);
                }
                continue;
            }
            if !flushed_queue && crate::queue::held_dynamic_slots() > 0 {
                flushed_queue = true;
                crate::queue::before_sync();
                free_run();
                if let Some(first) = again() {
                    count(W::Settled, 1);
                    return Some(first);
                }
                continue;
            }
            let started = std::time::Instant::now();
            crate::queue::before_sync();
            super::settle_now(super::WHY_SYNC);
            SETTLES.fetch_add(1, Relaxed);
            count(W::Settles, 1);
            count(W::SettleUs, started.elapsed().as_micros() as u64);
            break;
        }
    }
    free_run();
    let first = again();
    count(
        if first.is_some() {
            W::Settled
        } else {
            W::Refused
        },
        1,
    );
    first
}
