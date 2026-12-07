//! VIcky (`VICTORY_SLOT_AUDIT`, `VICTORY_POOL_PIN`; off by default): where
//! the uploads of a decoration bake draw's real sources stand when the draw
//! is recorded ([`Upload`]), and with `VICTORY_POOL_PIN=1` the wait for them
//! before the draw ([`State::wait_for_uploads`]).
//!
//! A source's view can be right while its host copy still holds older bytes:
//! its upload may wait in the texture queue (due, held, its memory not
//! there), or sit in another list that is submitted after the bake's. The
//! card runs one queue in submission order, so an upload has landed for the
//! bake when it is recorded before the draw in the draw's own list, or in a
//! list already submitted.
//!
//! - **Tracking.** `crate::texture::upload` notes, per host list not
//!   submitted yet (by [`list_key`]), the title textures whose staging copy
//!   it records, and per texture the frame of its last recorded upload. A
//!   submission (`crate::draw::slot_audit::submitted`) lets its lists go.
//! - **The wait** (`VICTORY_POOL_PIN=1`, `VICTORY_PIN_WAIT_MS`, 200 unless
//!   said): after the bake draw's own texture pass, a real source that has
//!   not landed and whose memory is mapped is made due now and uploaded into
//!   the draw's list by a drain of those slots alone (no time span, no holds;
//!   a DirectStorage write under way into its memory is waited for first),
//!   until every one has landed or the time is up. Counted on the
//!   `pool pins:` line.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;

use super::{BAKE_DRAIN, PASS_BUDGET, State};
use crate::descriptor::View;
use crate::descriptor::host::HostHeap;
use crate::descriptor::host::pool_pin::{self, N};
use crate::host::HostList;

/// Whether uploads are tracked: the slot audit, the pins, or the bake's
/// fresh sources (`VICTORY_BAKE_FRESH`, `crate::draw::bake_fresh`).
pub(crate) fn tracking() -> bool {
    super::slot_audit::on() || pool_pin::on() || super::bake_fresh::on()
}

/// A host list's key: its command list's address, which stays the same
/// while the host list is moved (into a part of a list cut at its waits,
/// or out of the title's list at its submission, `crate::list::Detached`).
/// The host list's own address does not: keyed by it, an audit never met
/// its submission.
pub(crate) fn list_key(list: &HostList) -> usize {
    list.list.as_raw() as usize
}

/// The lists not submitted yet: by key, the title textures whose upload each
/// records, and when it recorded its first.
static LISTS: LazyLock<Mutex<HashMap<usize, (Instant, HashSet<usize>)>>> = LazyLock::new(Mutex::default);
/// By title texture: the frame (`crate::frame::current`) of its last upload
/// recorded.
static LAST: LazyLock<Mutex<HashMap<usize, u64>>> = LazyLock::new(Mutex::default);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A list's entry older than this is let go at the next submission (a list
/// reset without having been submitted).
const STALE: Duration = Duration::from_secs(10);

/// `crate::texture::upload` recorded the copy of title texture `resource`'s
/// staging buffer into its host copy in `list`.
pub(crate) fn note(list: &HostList, resource: usize) {
    if !tracking() {
        return;
    }
    lock(&LISTS).entry(list_key(list)).or_insert_with(|| (Instant::now(), HashSet::new())).1.insert(resource);
    lock(&LAST).insert(resource, crate::frame::current());
}

/// `list` was reset (`HostList::reset`): what it uploaded is forgotten (a
/// list reset without having been submitted).
pub(crate) fn reset(list: &HostList) {
    if tracking() {
        lock(&LISTS).remove(&list_key(list));
        super::bake_fresh::reset(list_key(list));
    }
}

/// The title released `resource`.
pub(crate) fn forget(resource: usize) {
    if tracking() {
        lock(&LAST).remove(&resource);
        super::bake_fresh::forget(resource);
    }
}

/// The lists `keys` were submitted: what they upload goes to the card ahead
/// of every later submission.
pub(crate) fn submitted(keys: &[usize]) {
    {
        let mut lists = lock(&LISTS);
        for k in keys {
            lists.remove(k);
        }
        lists.retain(|_, (at, _)| at.elapsed() < STALE);
    }
    super::bake_fresh::submitted(keys);
}

/// VIcky (`VICTORY_BAKE_FRESH`): whether `list` records an upload of title
/// texture `resource` (a copy before the draws recorded after it).
pub(crate) fn in_list(list: &HostList, resource: usize) -> bool {
    lock(&LISTS).get(&list_key(list)).is_some_and(|l| l.1.contains(&resource))
}

/// Where a real source's upload stands at the bake draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Upload {
    /// Waiting in the texture queue, its write not uploaded yet.
    Pending,
    /// Recorded in another list not submitted yet.
    Other,
    /// Filled by the title, and no upload of it recorded since the start.
    Unseen,
    /// Recorded in the draw's own list, before the draw.
    List,
    /// Recorded in a list submitted already.
    Earlier,
    /// Not filled by the title (the card writes it: a target).
    Card,
}

impl Upload {
    pub(crate) const ALL: [Upload; 6] =
        [Upload::Pending, Upload::Other, Upload::Unseen, Upload::List, Upload::Earlier, Upload::Card];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Upload::Pending => "pending",
            Upload::Other => "other-list",
            Upload::Unseen => "unseen",
            Upload::List => "this-list",
            Upload::Earlier => "earlier",
            Upload::Card => "card",
        }
    }

    /// Whether it has landed for the draw.
    pub(crate) fn landed(self) -> bool {
        matches!(self, Upload::List | Upload::Earlier | Upload::Card)
    }
}

/// Where an upload stands: `in_list` (recorded in the draw's list),
/// `pending` (its write not uploaded yet, in the queue), `other` (recorded in
/// another list not submitted), `uploaded` (a recorded upload since the
/// start), `title_fills`. Pure, for testing.
pub(crate) fn classify(in_list: bool, pending: bool, other: bool, uploaded: bool, title_fills: bool) -> Upload {
    if in_list {
        Upload::List
    } else if pending {
        Upload::Pending
    } else if other {
        Upload::Other
    } else if !title_fills {
        Upload::Card
    } else if uploaded {
        Upload::Earlier
    } else {
        Upload::Unseen
    }
}

/// Of `real` (title slot, its title texture; 0: none made yet), where each
/// one's upload stands for a draw recorded in `list` now, with the frame of
/// its last recorded upload.
pub(crate) fn sources(host: &HostHeap, list: &HostList, real: &[(u32, usize)]) -> Vec<(Upload, Option<u64>)> {
    let key = list_key(list);
    let queued: Vec<bool> = real.iter().map(|&(index, _)| host.queued_upload(index).pending).collect();
    let lists = lock(&LISTS);
    let last = lock(&LAST);
    real.iter()
        .zip(queued)
        .map(|(&(_, resource), pending)| {
            let in_list = lists.get(&key).is_some_and(|l| l.1.contains(&resource));
            let other = lists.iter().any(|(&k, l)| k != key && l.1.contains(&resource));
            let fills = resource == 0 || crate::resource::title_fills(resource as crate::object::This);
            let frame = last.get(&resource).copied();
            (classify(in_list, pending, other, frame.is_some(), fills), frame)
        })
        .collect()
}

/// `VICTORY_PIN_WAIT_MS` (200 unless said): the longest a bake draw waits
/// for its sources' uploads.
fn wait_ms() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_PIN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(200))
}

/// The most drains one wait runs.
const PASSES: u32 = 32;

thread_local! {
    /// While the wait's drain runs: the only title slots it takes.
    static ONLY: RefCell<Option<HashSet<u32>>> = const { RefCell::new(None) };
}

/// For the texture pass's drain (`State::drain_due`): with the wait's slots
/// set, the others left for later.
pub(super) fn only(due: &mut Vec<(u32, u64)>) {
    ONLY.with_borrow(|only| {
        if let Some(only) = only {
            due.retain(|d| only.contains(&d.0));
        }
    });
}

/// The memory of the placed texture slot `index` of `heap` views (address,
/// end), if it is a placed texture view.
fn memory_of(heap: &crate::descriptor::Heap, index: u32) -> Option<(u64, u64)> {
    match heap.handle(index).and_then(crate::descriptor::view) {
        Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let len = crate::resource::placed_bytes(&resource).unwrap_or(1);
            Some((address, address.saturating_add(len)))
        }
        _ => None,
    }
}

impl State {
    /// `VICTORY_POOL_PIN=1`, after a bake draw's own texture pass in `list`:
    /// of its candidate slots `slots` (title slot, handle), the real sources
    /// whose upload has not landed are uploaded into `list` now (see the
    /// module's note), within `VICTORY_PIN_WAIT_MS`. Their title textures are
    /// looked up again each round (a placed view's is made by its making).
    pub(super) fn wait_for_uploads(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &HostHeap,
        slots: &[(u32, u64)],
    ) {
        if !pool_pin::on() || host.slot_textures(slots).is_empty() {
            return;
        }
        pool_pin::count(N::Checks, 1);
        let began = Instant::now();
        let limit = Duration::from_millis(wait_ms());
        let frame = crate::frame::current();
        let (mut waited, mut passes, mut forced) = (false, 0u32, HashSet::new());
        loop {
            let real = host.slot_textures(slots);
            let states = sources(host, list, &real);
            let open: Vec<(u32, Upload)> =
                real.iter().zip(&states).filter(|(_, s)| !s.0.landed()).map(|(r, s)| (r.0, s.0)).collect();
            if open.is_empty() {
                break;
            }
            // Only memory that is there can land; a DirectStorage write
            // under way into it is waited for first (the drain holds nothing).
            let memory: Vec<(u32, Option<(u64, u64)>)> = open.iter().map(|&(s, _)| (s, memory_of(heap, s))).collect();
            let mapped: Vec<u32> = memory
                .iter()
                .filter(|(_, m)| m.is_none_or(|(at, end)| crate::texture::mapped_bytes(at as *const u8, (end - at) as usize) > 0))
                .map(|m| m.0)
                .collect();
            let writing = memory.iter().any(|(_, m)| m.is_some_and(|(at, end)| crate::texstale::write_pending(at, end)));
            if mapped.is_empty() || began.elapsed() >= limit || passes >= PASSES {
                if !mapped.is_empty() {
                    pool_pin::count(N::TimedOut, 1);
                }
                pool_pin::count(N::LeftPending, open.iter().filter(|o| o.1 == Upload::Pending).count() as u64);
                pool_pin::count(N::LeftOther, open.iter().filter(|o| o.1 == Upload::Other).count() as u64);
                break;
            }
            waited = true;
            if writing {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            passes += 1;
            host.texture_slots_due_now(&mapped, frame);
            ONLY.set(Some(mapped.iter().copied().collect()));
            BAKE_DRAIN.set(true);
            PASS_BUDGET.set(Some((wait_ms().max(1), 2 << 30)));
            crate::resource::with_bake_fallback(|| {
                crate::texbake::keep_drained(|| self.heap_textures(list, heap, host));
            });
            PASS_BUDGET.set(None);
            BAKE_DRAIN.set(false);
            ONLY.set(None);
            forced.extend(mapped.iter().copied());
            // Nothing landed by that pass (the card without room, memory
            // half there): a moment before the next.
            let after = sources(host, list, &host.slot_textures(slots));
            if after.iter().filter(|s| !s.0.landed()).count() == open.len() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        pool_pin::count(N::Forced, forced.len() as u64);
        if waited {
            let us = began.elapsed().as_micros() as u64;
            pool_pin::count(N::Waits, 1);
            pool_pin::count(N::WaitUs, us);
            pool_pin::count_max(N::LongestUs, us);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An upload in the draw's own list or in a list submitted already has
    /// landed, as has a texture the card fills; one waiting in the queue, in
    /// another list not submitted yet, or never seen, has not. The draw's
    /// own list wins over a queued write (its upload goes before the draw).
    #[test]
    fn an_upload_has_landed_in_the_draws_list_or_in_a_list_submitted_before() {
        assert_eq!(classify(true, true, true, true, true), Upload::List);
        assert_eq!(classify(false, true, false, true, true), Upload::Pending);
        assert_eq!(classify(false, false, true, true, true), Upload::Other);
        assert_eq!(classify(false, false, false, true, true), Upload::Earlier);
        assert_eq!(classify(false, false, false, false, true), Upload::Unseen);
        assert_eq!(classify(false, false, false, false, false), Upload::Card);
        let landed: Vec<&str> = Upload::ALL.iter().filter(|u| u.landed()).map(|u| u.name()).collect();
        assert_eq!(landed, ["this-list", "earlier", "card"]);
        let mut names: Vec<&str> = Upload::ALL.iter().map(|u| u.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Upload::ALL.len());
    }

    /// The wait's drain takes its own slots alone; without them set, all.
    #[test]
    fn the_waits_drain_takes_only_its_slots() {
        let mut due = vec![(1, 10), (5, 11), (9, 12)];
        only(&mut due);
        assert_eq!(due.len(), 3, "nothing set: all");
        ONLY.set(Some([5, 9].into_iter().collect()));
        only(&mut due);
        ONLY.set(None);
        assert_eq!(due, [(5, 11), (9, 12)]);
    }
}
