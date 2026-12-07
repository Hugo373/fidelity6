//! VIcky (`VICTORY_PICKED_MAKE_OWN`; since 2026-11-29 `make` by default: made
//! and zeroed, never uploaded into; `=1` also uploads title memory until the
//! card writes; `=0` off; `VICTORY_PICKED_MAKE_OWN_KB` the size cap, 1,024
//! unset): a texture the host owns (a target, depth or
//! unordered access texture) that shaders reach only by a computed index gets
//! its host copy.
//!
//! The pixel shader of the tessellated terrain reads the page table of its
//! virtual texture through a texture picked by index: the fourth of four
//! indices in a constant buffer, a 256x256 16-bit texture with six levels that
//! carries a card-write flag. A title texture gets its host copy on first use
//! (`VICTORY_LAZY_TEXTURES`), and a heap slot written before that stays null
//! until then (`crate::descriptor::make_waiting`). The pass over textures
//! picked by index is no use of a texture the host owns: it marked the slot
//! done and left it null. Nothing else named that texture, so the slot stayed
//! null for the run. A null slot reads 0, which the shader takes as atlas page
//! (0, 0) at level 0, valid: every virtual page of the ground showed the
//! atlas's first page, one cell repeated over the ground.
//!
//! What the switch does, in that pass (`draw.rs` `texture_look`,
//! `texture_upload`):
//!
//! - **Made** ([`look`]). Such a texture with no host copy yet is made there
//!   (`crate::resource::host_copy`), and the slots that waited for it, a
//!   writer's included, are made before the next submission
//!   (`crate::descriptor::make_waiting`). Not while the card has no room: the
//!   slot is held as the pass holds the others. Not one of more than
//!   [`MAKE_MOST`] bytes: the heap may also hold views of screen-size targets
//!   nothing draws with, and each host copy is memory of its own.
//! - **Zeroed** ([`serve`]). Its first serving copies zeros into every level
//!   and layer: a fresh target or unordered access texture has no defined
//!   contents on every card. Not if title memory is uploaded instead (below),
//!   nor if the card wrote it already.
//! - **Uploaded** (not with `=make`). No dump showed who writes the page
//!   table: a shader through a slot picked by index (null too, so its writes
//!   were lost), or the title from the CPU despite the flag. For the second,
//!   title memory is uploaded (`crate::texture::upload`, which refuses a
//!   texture the card copied into, `crate::texture::host_wrote`, and counts
//!   the upload for `crate::copykeep`), and the slot is looked at again every
//!   [`LOOK_EVERY`] frames with a print of all its memory, and uploaded again
//!   when that changes ([`look_again`]). Until a card write to it is seen: a
//!   list that moves its host copy to a write state ([`state`], from
//!   `HostList::transition`: target, unordered access, depth write, resolve
//!   destination) or a copy into it (`crate::texture::host_wrote`) ends the
//!   uploads for good. A depth, multisampled or stand-in texture, one whose
//!   layout the upload cannot read, and one of more than [`UPLOAD_MOST`]
//!   bytes, is never uploaded into.
//!
//! Only the textures this pass made are its own. Any use before would have
//! made the host copy (every list's use of a texture goes through
//! `HostList::transition`, which makes it), so a texture the pass makes has
//! had no card write, and every one from then on is seen. Its entry goes into
//! the table before the making, so a write another thread records meanwhile
//! is seen too. It leaves the table at its release ([`forget`], from `Drop for
//! Resource`), before another texture can take its address.
//!
//! shortcut: writes through views a shader picks by index move no list's
//! state, so they are not seen: uploads go on into such a texture, but only
//! when its title memory changes, which those writes do not do. An upload or
//! the zero recorded before a card write in another list and submitted after
//! it lands over that write: the order fault of `crate::copykeep` (a), not
//! undone here.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::HostList;
use crate::object::This;

/// What `VICTORY_PICKED_MAKE_OWN` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `0`: the pass leaves such slots null, as before.
    Off,
    /// Unset, `make` or anything but the two others: made and zeroed, never
    /// uploaded into (the default since 2026-11-29: runs VM1 and VM2).
    Make,
    /// `1`: made, zeroed, and title memory uploaded until the card writes it.
    Upload,
}

/// The mode a value of `VICTORY_PICKED_MAKE_OWN` asks for. Pure, for testing.
pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::Upload,
        Some("0") => Mode::Off,
        _ => Mode::Make,
    }
}

/// The mode, from `VICTORY_PICKED_MAKE_OWN` (said once when on).
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_PICKED_MAKE_OWN").ok().as_deref());
        match mode {
            Mode::Off => tracing::info!("host-owned textures picked by index are left null (VICTORY_PICKED_MAKE_OWN=0)"),
            Mode::Make => tracing::info!(
                most_kb = make_most() >> 10,
                "host-owned textures picked by index are made and zeroed by the texture pass, never uploaded into \
                 (VICTORY_PICKED_MAKE_OWN, make by default; =0 off; VICTORY_PICKED_MAKE_OWN_KB the size cap)"
            ),
            Mode::Upload => tracing::info!(
                "host-owned textures picked by index are made and zeroed by the texture pass, and take title memory until \
                 the card writes them (VICTORY_PICKED_MAKE_OWN=1)"
            ),
        }
        mode
    })
}

/// Frames between looks at the memory of a texture uploaded into.
pub(crate) const LOOK_EVERY: u64 = 2;

/// The most bytes of title memory a texture the pass makes may have, unless
/// `VICTORY_PICKED_MAKE_OWN_KB` says otherwise. A page table is a few hundred
/// KiB. The heap may also hold views of screen-size targets nothing draws with
/// any more (transient targets often share memory on the console), and each
/// host copy takes memory of its own on the card: with a 16 MiB cap the pass
/// made 1,136 textures (2.6 GB) in a single run. Larger ones are left as
/// before (counted).
pub(crate) const MAKE_MOST: u64 = 1 << 20;

/// [`MAKE_MOST`], or `VICTORY_PICKED_MAKE_OWN_KB` KiB.
pub(crate) fn make_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_PICKED_MAKE_OWN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&kb| kb > 0)
            .map_or(MAKE_MOST, |kb| kb << 10)
    })
}

/// The most bytes of title memory a texture uploaded into may have: a page
/// table is a few hundred KiB; a large target is no texture the title fills.
pub(crate) const UPLOAD_MOST: u64 = 4 << 20;

/// What decides whether the pass makes a texture the host owns, and whether
/// title memory may be uploaded into it (`crate::resource::own_facts`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Facts {
    /// Where its title memory starts.
    pub(crate) at: u64,
    /// The bytes of its console layout (`None`: no layout known).
    pub(crate) bytes: Option<u64>,
    /// Whether the upload can read that layout (one plane, no XOR mode).
    pub(crate) readable: bool,
    /// Its resource flags and sample count, as the title described it.
    pub(crate) flags: u32,
    pub(crate) samples: u32,
}

/// Whether the pass makes a texture of `facts`: one of a known size, at most
/// [`make_most`] bytes ([`MAKE_MOST`] unless set).
pub(crate) fn makes(facts: &Facts) -> bool {
    facts.bytes.is_some_and(|bytes| bytes <= make_most())
}

/// The most bytes one level or layer may take in the buffer of zeros; a
/// larger texture is not zeroed by a copy (counted).
const ZERO_MOST: u64 = 16 << 20;

/// The host states that write a texture: target, unordered access, depth
/// write, resolve destination. Not the copy destination: the uploads and
/// zeros made here are copies, and a title's copy into a texture is told by
/// `crate::texture::host_wrote`.
const WRITES: u32 = 0x4 | 0x8 | 0x10 | 0x1000;

/// Whether host state `state` writes the texture. Pure, for testing.
pub(crate) fn writes(state: u32) -> bool {
    state & WRITES != 0
}

/// What is known of a texture the pass made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Own {
    /// Made and not served yet: its first serving zeroes it or uploads into it.
    pub(crate) fresh: bool,
    /// A list moved its host copy to a write state since it was made.
    pub(crate) card_wrote: bool,
}

/// What one serving does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// Title memory uploaded, the slot looked at again.
    Upload,
    /// Zeros copied in, the slot done.
    Zero,
    /// Nothing; `true` if the card wrote it (counted as skipped).
    Leave(bool),
}

/// What a serving of texture `own` does: `host_wrote`, a copy on the card
/// wrote it; `uploadable`, title memory may be uploaded into it (and the mode
/// asks for uploads). The card's writes come first: neither zero nor upload
/// goes over them. Pure, for testing.
pub(crate) fn plan(own: Own, host_wrote: bool, uploadable: bool) -> Plan {
    if own.card_wrote || host_wrote {
        Plan::Leave(true)
    } else if uploadable {
        Plan::Upload
    } else if own.fresh {
        Plan::Zero
    } else {
        Plan::Leave(false)
    }
}

/// Whether title memory may be uploaded into a texture of `facts`;
/// `stands_in`: its host copy is in a stand-in format. A depth texture's
/// unordered access goes to its colour twin, which no state here shows: never
/// uploaded into. Pure, for testing.
pub(crate) fn uploadable(facts: &Facts, stands_in: bool) -> bool {
    const DEPTH: u32 = 0x2;
    facts.flags & DEPTH == 0
        && facts.samples <= 1
        && !stands_in
        && facts.readable
        && facts.bytes.is_some_and(|bytes| bytes > 0 && bytes <= UPLOAD_MOST)
}

/// The bytes the buffer of zeros needs for levels and layers of `parts` (row
/// pitch, rows, depth slices), each copied from its start. Pure, for testing.
pub(crate) fn zero_bytes(parts: impl Iterator<Item = (u32, u32, u32)>) -> u64 {
    parts.map(|(pitch, rows, depth)| u64::from(pitch) * u64::from(rows) * u64::from(depth)).max().unwrap_or(0)
}

/// The textures the pass made, by title texture address. Pure, for testing.
#[derive(Default)]
pub(crate) struct Table(HashMap<usize, Own>);

impl Table {
    /// Texture `key` is about to be made by the pass: in the table, fresh.
    /// False if it was there already (left as it is).
    pub(crate) fn claim(&mut self, key: usize) -> bool {
        match self.0.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(Own { fresh: true, card_wrote: false });
                true
            }
            std::collections::hash_map::Entry::Occupied(_) => false,
        }
    }

    /// Texture `key` leaves the table (released, or not made by the pass
    /// after all). Whether it was there.
    pub(crate) fn forget(&mut self, key: usize) -> bool {
        self.0.remove(&key).is_some()
    }

    /// Texture `key` is served: what was known of it, and it is fresh no more.
    pub(crate) fn serve(&mut self, key: usize) -> Option<Own> {
        let own = self.0.get_mut(&key)?;
        let was = *own;
        own.fresh = false;
        Some(was)
    }

    /// A list moved texture `key` to a write state: whether that is the first
    /// card write seen of a texture in the table.
    pub(crate) fn card_wrote(&mut self, key: usize) -> bool {
        self.0.get_mut(&key).is_some_and(|own| !std::mem::replace(&mut own.card_wrote, true))
    }

    pub(crate) fn get(&self, key: usize) -> Option<Own> {
        self.0.get(&key).copied()
    }

    /// Textures in the table, and of them the card wrote.
    pub(crate) fn census(&self) -> (usize, usize) {
        (self.0.len(), self.0.values().filter(|own| own.card_wrote).count())
    }
}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);

/// Textures in [`TABLE`]: none, and nothing here locks it.
static TRACKED: AtomicUsize = AtomicUsize::new(0);

/// A filter over [`TABLE`]'s keys for [`state`], which the recording threads
/// call at every draw that binds a target: a bit per key's hash, set before
/// the texture is made and never cleared. A texture whose bit is clear is not
/// in the table, and its move takes no lock. (The bit is set before the
/// making asks the texture's own lock again, and every move asks that lock
/// first: a move of a texture the pass made sees it.)
static MAYBE: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];

/// The word and the bit of [`MAYBE`] for `key`. Pure, for testing.
pub(crate) fn maybe_bit(key: usize) -> (usize, u64) {
    let hash = ((key as u64) >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52;
    ((hash >> 6) as usize, 1 << (hash & 63))
}

fn maybe(key: usize) -> bool {
    let (word, bit) = maybe_bit(key);
    MAYBE[word].load(Relaxed) & bit != 0
}

/// Locks the table; nothing else is locked while it is held.
fn table() -> TableGuard {
    TableGuard(TABLE.lock().unwrap_or_else(|e| e.into_inner()))
}

struct TableGuard(MutexGuard<'static, Option<Table>>);

impl TableGuard {
    fn get(&mut self) -> &mut Table {
        self.0.get_or_insert_with(Table::default)
    }
}

impl Drop for TableGuard {
    fn drop(&mut self) {
        TRACKED.store(self.0.as_ref().map_or(0, |t| t.0.len()), Relaxed);
    }
}

/// Since the start: textures made by the pass, and their bytes of title
/// memory; of them zeroed, and not zeroed by a copy; looks held while the
/// card had no room; looks at larger ones left as before ([`MAKE_MOST`]);
/// uploads of title memory recorded; servings and looks skipped as
/// card-written; first card writes seen of a texture in the table.
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const MADE: usize = 0;
const MADE_BYTES: usize = 1;
const ZEROED: usize = 2;
const NOT_ZEROED: usize = 3;
const HELD: usize = 4;
const LARGE: usize = 5;
const UPLOADS: usize = 6;
const SKIPPED: usize = 7;
const SEEN: usize = 8;

fn count(which: usize) {
    add(which, 1);
}

fn add(which: usize, n: u64) {
    COUNTS[which].fetch_add(n, Relaxed);
}

thread_local! {
    /// This thread records a zero or an upload here: the state changes it
    /// makes (to the copy destination and back) are no card write.
    static OURS: Cell<bool> = const { Cell::new(false) };
}

struct Ours(bool);

impl Ours {
    fn enter() -> Ours {
        Ours(OURS.replace(true))
    }
}

impl Drop for Ours {
    fn drop(&mut self) {
        OURS.set(self.0);
    }
}

/// What the pass does with a slot of a texture the host owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seen {
    /// Made (now or before): the slot is made and handed to [`serve`].
    Serve,
    /// No host copy, and the card has no room: the slot is held.
    Hold,
}

/// For `draw.rs` `texture_look`: title texture `resource`, which the host owns,
/// is reached by a due slot; `room`: the card has room for new host copies.
/// `None`: done as before (the switch is off, the texture is not the pass's
/// own, or the card wrote it).
pub(crate) fn look(resource: This, room: bool) -> Option<Seen> {
    let mode = mode();
    if mode == Mode::Off || resource.is_null() {
        return None;
    }
    let key = resource as usize;
    if crate::resource::host_waits(resource) {
        let Some(facts) = crate::resource::own_facts(resource).filter(makes) else {
            count(LARGE);
            return None;
        };
        if !room {
            count(HELD);
            return Some(Seen::Hold);
        }
        // In the table before it is made: a write another thread records
        // meanwhile is seen ([`state`]). Made by another thread between the
        // two questions: not the pass's own (its first write may have gone
        // unseen). (Claimed already: another thread's pass makes it too.)
        let claimed = table().get().claim(key);
        let (word, bit) = maybe_bit(key);
        MAYBE[word].fetch_or(bit, Relaxed);
        if claimed && !crate::resource::host_waits(resource) {
            table().get().forget(key);
            return None;
        }
        if crate::resource::host_copy(resource).is_none() {
            // The card refused it: as before.
            if claimed {
                table().get().forget(key);
            }
            return None;
        }
        if claimed {
            count(MADE);
            add(MADE_BYTES, facts.bytes.unwrap_or(0));
        }
        return Some(Seen::Serve);
    }
    if mode != Mode::Upload || TRACKED.load(Relaxed) == 0 {
        return None;
    }
    let own = table().get().get(key)?;
    if own.card_wrote || crate::texture::host_wrote(key) {
        count(SKIPPED);
        return None;
    }
    Some(Seen::Serve)
}

/// For `draw.rs` `texture_upload`: title slot `index` (as handed out with
/// `write`) of texture `resource`, which the host owns, made: zeroed or
/// uploaded into in `list` if the pass made it, and the slot done or looked at
/// again. False if the texture is not the pass's own: the caller marks the
/// slot done, as before.
pub(crate) fn serve(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    (index, write): (u32, u64),
    resource: This,
    frame: u64,
) -> bool {
    let mode = mode();
    if mode == Mode::Off || TRACKED.load(Relaxed) == 0 {
        return false;
    }
    let Some(own) = table().get().serve(resource as usize) else {
        return false;
    };
    let Some(copy) = crate::resource::host_copy(resource) else {
        return false;
    };
    let facts = crate::resource::own_facts(resource).unwrap_or_default();
    let can_upload = mode == Mode::Upload && uploadable(&facts, crate::resource::stands_in(resource));
    match plan(own, crate::texture::host_wrote(resource as usize), can_upload) {
        Plan::Upload => {
            let recorded = recorded(list, resource, &copy, || crate::texture::upload(list, resource, &copy.texture));
            // The next upload makes its staging anew, read whole at its
            // list's submission (as the pass does for the textures the
            // title fills).
            crate::texture::unstage(resource);
            let (at, len) = (facts.at, facts.bytes.unwrap_or(0));
            // A print of every byte, with the upload: the looks find any
            // change. Not recorded (a DirectStorage write under way, or the
            // list asked about the texture already): no print (0), looked at
            // again soon all the same, and served again then.
            if recorded {
                count(UPLOADS);
                let all: crate::descriptor::host::Mips = std::sync::Arc::from([(0, len)]);
                let print = crate::texture::fingerprint(at, len, &all);
                host.texture_slot_recheck(index, write, frame + LOOK_EVERY, (at, len), Some(all), print, 0, frame);
            } else {
                host.texture_slot_recheck(index, write, frame + LOOK_EVERY, (at, len), None, 0, 0, frame);
            }
        }
        Plan::Zero => {
            if recorded(list, resource, &copy, || zero(list, &copy.texture)) {
                count(ZEROED);
            } else {
                count(NOT_ZEROED);
            }
            host.texture_slot_done(index, write, None);
        }
        Plan::Leave(card) => {
            if card {
                count(SKIPPED);
            }
            host.texture_slot_done(index, write, None);
        }
    }
    true
}

/// For `draw.rs` `texture_look`, when a look finds the memory of title slot
/// `index` as it was: if the slot's texture is one the pass uploads into and
/// the card has not written, the next look (frame, look count); `None`
/// otherwise (the schedule as before).
pub(crate) fn look_again(heap: &crate::descriptor::Heap, index: u32, frame: u64) -> Option<(u64, u8)> {
    if mode() != Mode::Upload || TRACKED.load(Relaxed) == 0 {
        return None;
    }
    let Some(crate::descriptor::View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view) else {
        return None;
    };
    let own = table().get().get(object)?;
    (!own.card_wrote && !crate::texture::host_wrote(object)).then_some((frame + LOOK_EVERY, 0))
}

/// From `HostList::transition`: a list moves title texture `resource`'s host
/// copy to host state `wanted`. A write state ends uploads into a texture the
/// pass made. Called for every move: a bit test, a counter and the filter's
/// word for a texture that is not the pass's own.
pub(crate) fn state(resource: This, wanted: u32) {
    if !writes(wanted) || TRACKED.load(Relaxed) == 0 || !maybe(resource as usize) || OURS.get() {
        return;
    }
    if table().get().card_wrote(resource as usize) {
        count(SEEN);
    }
}

/// From `Drop for Resource`: title texture `resource` is released.
pub(crate) fn forget(resource: usize) {
    if TRACKED.load(Relaxed) == 0 {
        return;
    }
    table().get().forget(resource);
}

/// Records `what` (a zero or an upload, which leave the texture in the copy
/// destination state) in `list` with `resource`'s host copy `copy` in the copy
/// destination state, and moves it back to the state it was in: the list's,
/// or the one it rests in between lists if this list had not used it.
fn recorded(
    list: &HostList,
    resource: This,
    copy: &crate::resource::HostTexture,
    what: impl FnOnce() -> bool,
) -> bool {
    const COPY_DEST: u32 = 0x400;
    let _ours = Ours::enter();
    let back = list.transition(resource, COPY_DEST).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_DEST);
        let barrier =
            crate::host::transition(texture, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    let back = back.unwrap_or_else(|| copy.state.load(Relaxed));
    let recorded = what();
    crate::list::ensure_state(list, resource, back);
    recorded
}

/// Copies zeros into every level and layer of host texture `texture`, which
/// is in the copy destination state. False if it is not zeroed so: a depth or
/// multisampled texture, a level of more than [`ZERO_MOST`] bytes, no buffer.
fn zero(list: &HostList, texture: &ID3D12Resource) -> bool {
    let Some(host) = crate::host::host() else {
        return false;
    };
    // SAFETY: a live texture.
    let d = unsafe { texture.GetDesc() };
    if d.SampleDesc.Count > 1 || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
        return false;
    }
    let parts = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(d.MipLevels)
    } else {
        u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize)
    };
    if parts == 0 {
        return false;
    }
    let mut layouts = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize];
    let mut rows = vec![0u32; parts as usize];
    // SAFETY: a plain query; the out pointers hold `parts` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            0,
            parts,
            0,
            Some(layouts.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            None,
        );
    }
    let need = zero_bytes(layouts.iter().zip(&rows).map(|(l, &n)| (l.Footprint.RowPitch, n, l.Footprint.Depth)));
    if need == 0 || need > ZERO_MOST {
        return false;
    }
    let Some(zeros) = zeros(host, need) else {
        return false;
    };
    for (part, layout) in layouts.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: part as u32 },
        };
        // Every level and layer from the buffer's start: it is zeros all
        // through.
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&zeros) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: layout.Footprint },
            },
        };
        // SAFETY: an open list; both locations name live resources, and the
        // buffer holds the footprint from its start.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    list.keep(&zeros);
    true
}

/// The buffer of zeros (an upload buffer, mapped, written with zeros once)
/// and its bytes. A larger one replaces it; the lists that copied from the
/// old one hold it until they have run.
struct Zeros(ID3D12Resource, u64);

// SAFETY: a buffer only lists read, never written after it is made.
unsafe impl Send for Zeros {}

static ZEROS: Mutex<Option<Zeros>> = Mutex::new(None);

/// A buffer of at least `need` bytes of zeros.
fn zeros(host: &crate::host::Host, need: u64) -> Option<ID3D12Resource> {
    let mut zeros = ZEROS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(Zeros(buffer, bytes)) = zeros.as_ref()
        && *bytes >= need
    {
        return Some(buffer.clone());
    }
    let bytes = need.max(256 << 10).next_power_of_two();
    let (buffer, data) = host.upload_buffer(bytes, crate::host::upmakers::Maker::Zeros)?;
    // SAFETY: the buffer's own mapping, `bytes` long, which nothing else
    // holds yet.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    crate::host::name(&buffer, || format!("zeros for host-owned textures picked by index, {bytes} bytes"));
    *zeros = Some(Zeros(buffer.clone(), bytes));
    Some(buffer)
}

/// Every five seconds with the frame line (`crate::texbake::lines`), while
/// the switch is on.
pub(crate) fn line() {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let [made, bytes, zeroed, not_zeroed, held, large, uploads, skipped, seen] =
        COUNTS.each_ref().map(|c| c.load(Relaxed));
    let (tracked, wrote) = table().get().census();
    tracing::info!(
        "host-owned textures picked by index (VICTORY_PICKED_MAKE_OWN={}), since the start: {made} made by the texture \
         pass ({:.1} MB; {zeroed} zeroed, {not_zeroed} not zeroed by a copy), {held} looks held for room, {large} looks at \
         larger ones left; {uploads} uploads of title memory into them, {skipped} skipped as card-written ({seen} card \
         writes seen); now {tracked} textures tracked, {wrote} of them card-written",
        if mode == Mode::Make { "make" } else { "1" },
        bytes as f64 / f64::from(1u32 << 20),
    );
}

#[cfg(test)]
mod tests {
    use super::{
        Facts, MAKE_MOST, Mode, Own, Plan, Table, UPLOAD_MOST, makes, maybe_bit, parse, plan, uploadable, writes, zero_bytes,
    };

    /// `make` (made and zeroed) unless `0` (off) or `1` (made, zeroed,
    /// uploaded into).
    #[test]
    fn the_switch_makes_by_default() {
        assert_eq!(parse(None), Mode::Make);
        assert_eq!(parse(Some("")), Mode::Make);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some(" 0 ")), Mode::Off);
        assert_eq!(parse(Some("alt")), Mode::Make);
        assert_eq!(parse(Some("1")), Mode::Upload);
        assert_eq!(parse(Some(" 1 ")), Mode::Upload);
        assert_eq!(parse(Some("make")), Mode::Make);
        assert_eq!(parse(Some(" make")), Mode::Make);
    }

    /// Target, unordered access, depth write and resolve destination write
    /// a texture; reads and the copy states do not.
    #[test]
    fn only_write_states_count_as_card_writes() {
        for state in [0x4, 0x8, 0x10, 0x1000, 0x8 | 0x40, 0x10 | 0x20] {
            assert!(writes(state), "{state:#x}");
        }
        // Common, shader reads, depth read, copy destination and source,
        // resolve source, the generic read state.
        for state in [0x0, 0x40, 0x80, 0x40 | 0x80, 0x20, 0x400, 0x800, 0x2000, 0xac3] {
            assert!(!writes(state), "{state:#x}");
        }
    }

    /// The card's writes come first; then an upload; a fresh texture with
    /// no upload is zeroed; one served before is left.
    #[test]
    fn a_card_write_ends_both_zero_and_upload() {
        let fresh = Own { fresh: true, card_wrote: false };
        let served = Own { fresh: false, card_wrote: false };
        let written = Own { fresh: true, card_wrote: true };
        assert_eq!(plan(fresh, false, false), Plan::Zero);
        assert_eq!(plan(fresh, false, true), Plan::Upload, "an upload writes every level: no zero before it");
        assert_eq!(plan(served, false, true), Plan::Upload);
        assert_eq!(plan(served, false, false), Plan::Leave(false));
        assert_eq!(plan(written, false, true), Plan::Leave(true));
        assert_eq!(plan(written, false, false), Plan::Leave(true), "not zeroed over the card's write");
        assert_eq!(plan(fresh, true, true), Plan::Leave(true), "a copy on the card wrote it");
        assert_eq!(plan(served, true, false), Plan::Leave(true));
    }

    const UNORDERED: u32 = 0x4;
    const TARGET: u32 = 0x1;
    const DEPTH: u32 = 0x2;

    /// The page table of the bug: 256x256, 16 bits, six levels, unordered
    /// access, in a layout the upload reads.
    fn page_table() -> Facts {
        Facts { at: 0x1000_0000, bytes: Some(174_848), readable: true, flags: UNORDERED, samples: 1 }
    }

    /// Never into a depth, multisampled or stand-in texture, one whose
    /// layout the upload cannot read, an empty one or one too large.
    #[test]
    fn only_small_plain_textures_take_title_memory() {
        let f = page_table();
        assert!(uploadable(&f, false));
        assert!(uploadable(&Facts { flags: TARGET, ..f }, false));
        assert!(uploadable(&Facts { flags: TARGET | UNORDERED, samples: 0, ..f }, false));
        assert!(uploadable(&Facts { bytes: Some(UPLOAD_MOST), ..f }, false));
        assert!(!uploadable(&Facts { bytes: Some(UPLOAD_MOST + 1), ..f }, false));
        assert!(!uploadable(&Facts { flags: DEPTH, ..f }, false));
        assert!(!uploadable(&Facts { flags: DEPTH | UNORDERED, ..f }, false));
        assert!(!uploadable(&Facts { flags: TARGET, samples: 4, ..f }, false));
        assert!(!uploadable(&f, true), "a stand-in format: other texels");
        assert!(!uploadable(&Facts { readable: false, ..f }, false), "an XOR mode, or more than one plane");
        assert!(!uploadable(&Facts { bytes: None, ..f }, false));
        assert!(!uploadable(&Facts { bytes: Some(0), ..f }, false));
    }

    /// Made up to [`MAKE_MOST`] bytes, whatever the upload could read; a
    /// texture of no known size is not.
    #[test]
    fn only_textures_of_a_known_moderate_size_are_made() {
        let f = page_table();
        assert!(makes(&f));
        assert!(makes(&Facts { readable: false, flags: TARGET, ..f }), "a target in an XOR mode is made, not uploaded into");
        assert!(makes(&Facts { bytes: Some(MAKE_MOST), ..f }));
        assert!(!makes(&Facts { bytes: Some(MAKE_MOST + 1), ..f }), "a screen-size target");
        assert!(!makes(&Facts { bytes: None, ..f }));
    }

    /// The filter's bit is the same for a key every time, in range, and
    /// title objects some bytes apart mostly land on bits of their own.
    #[test]
    fn the_filter_spreads_object_addresses() {
        let keys: Vec<usize> = (0..64).map(|i| 0x2_1000_0000 + i * 0x150).collect();
        let mut bits = std::collections::HashSet::new();
        for &key in &keys {
            let (word, bit) = maybe_bit(key);
            assert!(word < 64);
            assert_eq!(bit.count_ones(), 1);
            assert_eq!(maybe_bit(key), (word, bit));
            bits.insert((word, bit));
        }
        assert!(bits.len() >= 56, "{} distinct bits of 64", bits.len());
    }

    /// The buffer of zeros is as large as the largest level or layer.
    #[test]
    fn the_zeros_cover_the_largest_level() {
        // 256x256 16-bit, six levels: pitches of 512 and 256 bytes.
        let levels = [(512, 256, 1), (256, 128, 1), (256, 64, 1), (256, 32, 1), (256, 16, 1), (256, 8, 1)];
        assert_eq!(zero_bytes(levels.into_iter()), 512 * 256);
        assert_eq!(zero_bytes([(256, 4, 8), (256, 2, 4)].into_iter()), 256 * 4 * 8, "3D: every slice");
        assert_eq!(zero_bytes(std::iter::empty()), 0);
    }

    /// Claimed once, fresh until served, a card write marked once, and out
    /// at its release.
    #[test]
    fn the_table_follows_a_texture_from_its_making_to_its_release() {
        let mut t = Table::default();
        assert!(t.claim(0x1000));
        assert!(!t.claim(0x1000), "claimed already: left as it is");
        assert_eq!(t.get(0x1000), Some(Own { fresh: true, card_wrote: false }));
        assert!(!t.card_wrote(0x2000), "not the pass's own");
        assert_eq!(t.serve(0x1000), Some(Own { fresh: true, card_wrote: false }));
        assert_eq!(t.serve(0x1000), Some(Own { fresh: false, card_wrote: false }), "fresh once");
        assert_eq!(t.serve(0x2000), None);
        assert_eq!(t.census(), (1, 0));
        assert!(t.card_wrote(0x1000));
        assert!(!t.card_wrote(0x1000), "the first write counts");
        assert_eq!(t.census(), (1, 1));
        assert!(t.claim(0x3000));
        assert!(t.card_wrote(0x3000));
        assert_eq!(t.serve(0x3000), Some(Own { fresh: true, card_wrote: true }));
        assert!(t.forget(0x1000));
        assert!(!t.forget(0x1000));
        assert_eq!(t.get(0x1000), None);
        assert!(t.claim(0x1000), "a later texture at the address starts afresh");
        assert_eq!(t.get(0x1000), Some(Own { fresh: true, card_wrote: false }));
    }
}
