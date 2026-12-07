//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both for water buoyancy; without readback it read
//! memory nothing had written (~30 CPU call sites read those two formats), and
//! buoyant objects sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! VIcky: on by default (`=1` or unset enables the four water formats; `=0`
//! disables readback).
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.
//!
//! The read-back buffers are kept and used again ([`read_back_buffer`]):
//! every list that copies back made one and let it go at its reset, about
//! 770 a second (~966,000 across a 21-minute session), and on some drivers
//! that churn exhausted DMA mappings.
//!
//! A thread that lands copy-backs keeps its buffer for the title's bytes
//! and the tiling geometry of the textures it tiled ([`Scratch`]), after
//! TaynanGT f0019f2e20 (Taynan Piza): a buffer of the texture's
//! size (up to 512 KiB) was made, and the runs of its layout found again,
//! at every landing.
//!
//! Two opt-in switches, each `1` or `alt` (twenty seconds off, twenty on,
//! in turn, as `VICTORY_LIGHT_REFRESH=alt`; each change said in the log):
//!
//! - `VICTORY_TEXTURE_BACK_LEAN`: a copy that a later copy of the same
//!   memory in the same flight supersedes is not landed (nothing tells the
//!   title anything between the read-backs of one flight's lists), and
//!   texels title memory holds already are not written again (the write
//!   opens the guards over them and makes the textures placed there due
//!   again). What the title can read, and when, is the same.
//! - `VICTORY_TEXTURE_BACK_AHEAD`: the memory copy-backs write no longer
//!   holds back a submission sent ahead whose preparing reads it (a texture
//!   of the title's in the same memory, a buffer copy, a fill): its
//!   flights are not waited for. What the title's CPU reads is the same:
//!   a copy-back still lands before anything behind its flight is told to
//!   the title. What changes is what such a preparing takes: the texels of
//!   the last landing, older by the flights in the air (about a frame; on
//!   the console a pass after the compute pass reads what it wrote), and,
//!   if it reads while a landing writes, a mix until the next landing.
//! - `VICTORY_TEXTURE_BACK_ASYNC`: the thread that lands
//!   flights (`VICTORY_RELAY`) only copies a copy-back's texels out of its
//!   read-back buffer; waiting for the locks (the one against mapping
//!   changes, [`crate::watch::title_memory_reading`], which the title takes
//!   all the time while it streams the world: 124-416 ms a frame there on a
//!   16 GB machine), tiling and writing into title memory go to a thread of
//!   its own ([`writer`]), which writes only the newest of several copies
//!   of one allocation. The relay goes on landing what follows (merges,
//!   read-backs, bottom-of-pipe writes, signals) meanwhile. What changes for
//!   the title: a fence or a bottom-of-pipe value behind a flight can be
//!   seen before its copy-backs are in title memory (they follow within a
//!   landing). What does not: every point that settles flights (a
//!   synchronous submission, a present, a wait for a fence or a memory
//!   value), the present's wait of `VICTORY_LATE_WATER`, and a submission
//!   whose preparing reads that memory (unless `VICTORY_TEXTURE_BACK_AHEAD`)
//!   wait for the writer too ([`drain`]); a copy-back landed by any other
//!   thread is written there and then, after what the writer holds.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_KINDS: std::cell::Cell<Option<&'static [(u64, u32, u32)]>> =
        const { std::cell::Cell::new(None) };
}

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    #[cfg(test)]
    if let Some(kinds) = TEST_KINDS.get() {
        return kinds;
    }
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        let kinds = parse_kinds(std::env::var("VICTORY_TEXTURE_BACK").ok().as_deref());
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        } else {
            tracing::info!("no texture shaders write is copied back into title memory (VICTORY_TEXTURE_BACK=0)");
        }
        kinds
    })
}

/// The kinds `VICTORY_TEXTURE_BACK` asks for (`None`: unset): unset or `1`,
/// the four water kinds; `0` (or anything that names no kind), none.
fn parse_kinds(spec: Option<&str>) -> Vec<(u64, u32, u32)> {
    const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
    let list = match spec.map(str::trim) {
        None | Some("1") => DEFAULT,
        Some(spec) => spec,
    };
    list.split(',')
        .filter_map(|k| {
            let (size, format) = k.trim().split_once('f')?;
            let (w, h) = size.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
        })
        .collect()
}

/// An opt-in switch: unset or `0` off, `1` on, `alt` twenty seconds off
/// and twenty on, in turn from the first asking, each change said in the
/// log as `<what> from now (<name>=alt): ON` (or `off, as usual`).
struct Switch {
    name: &'static str,
    what: &'static str,
    mode: OnceLock<u8>,
    epoch: OnceLock<std::time::Instant>,
    last: AtomicU8,
}

impl Switch {
    const fn new(name: &'static str, what: &'static str) -> Self {
        Self { name, what, mode: OnceLock::new(), epoch: OnceLock::new(), last: AtomicU8::new(2) }
    }

    fn mode(&self) -> u8 {
        *self.mode.get_or_init(|| {
            let mode = match std::env::var(self.name).as_deref().map(str::trim) {
                Ok("1") => 1,
                Ok("alt") => 2,
                _ => 0,
            };
            if mode == 1 {
                tracing::info!("{} ({}=1)", self.what, self.name);
            }
            mode
        })
    }

    fn on(&self) -> bool {
        match self.mode() {
            0 => false,
            1 => true,
            _ => {
                let on = (self.epoch.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
                if self.last.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                    tracing::info!("{} from now ({}=alt): {}", self.what, self.name, if on { "ON" } else { "off, as usual" });
                }
                on
            }
        }
    }

    /// Its state, for the frame-rate line.
    fn said(&self) -> &'static str {
        match (self.mode(), self.last.load(Ordering::Relaxed)) {
            (0, _) => "off",
            (1, _) => "on",
            (_, 1) => "alt, ON",
            _ => "alt, off",
        }
    }
}

static LEAN: Switch = Switch::new(
    "VICTORY_TEXTURE_BACK_LEAN",
    "texture copy-backs land lean: a copy a later one of the same memory in the same flight supersedes is not landed, texels title memory holds already are not written again",
);
static AHEAD: Switch = Switch::new(
    "VICTORY_TEXTURE_BACK_AHEAD",
    "submissions that read memory texture copy-backs in the air write go ahead without waiting for them: they read the last landing's texels",
);
static ASYNC: Switch = Switch::new(
    "VICTORY_TEXTURE_BACK_ASYNC",
    "texture copy-backs the relay lands are written into title memory by a thread of their own",
);

/// Whether copy-backs land lean (`VICTORY_TEXTURE_BACK_LEAN`).
pub(crate) fn lean() -> bool {
    LEAN.on()
}

/// Whether the memory copy-backs in the air write holds back a submission
/// whose preparing reads it (unless `VICTORY_TEXTURE_BACK_AHEAD`).
pub(crate) fn holding() -> bool {
    !AHEAD.on()
}

/// Since the last frame-rate line ([`summary`]): copies recorded and their
/// bytes; copies landed into title memory and their bytes; copies left out
/// as superseded and as unchanged (`VICTORY_TEXTURE_BACK_LEAN`);
/// microseconds landing; settles for a submission that reads memory
/// copy-backs in the air write, and the microseconds they waited;
/// such submissions that went ahead (`VICTORY_TEXTURE_BACK_AHEAD`); with
/// `VICTORY_TEXTURE_BACK_ASYNC`: copies handed to the writer, those a newer
/// one replaced there, the writer's microseconds waiting for its locks and
/// writing, and the waits for it ([`drain`]) and their microseconds.
pub(crate) static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
const HANDED: usize = 10;
const REPLACED: usize = 11;
const WRITER_LOCKS_US: usize = 12;
const WRITER_US: usize = 13;
const DRAINS: usize = 14;
const DRAINED_US: usize = 15;
pub(crate) const SUPERSEDED: usize = 4;
pub(crate) const SETTLES: usize = 7;
pub(crate) const WAITED_US: usize = 8;
pub(crate) const WENT_AHEAD: usize = 9;

/// Whether a copy-back was ever recorded (the frame-rate line says
/// nothing of them before).
static EVER: AtomicBool = AtomicBool::new(false);

/// The copy-backs' part of the frame-rate line, per frame since the line
/// before; empty before the first copy-back.
pub(crate) fn summary(frames: f64) -> String {
    let frames = frames.max(1.0);
    let [copied, copied_bytes, landed, bytes, superseded, unchanged, landing_us, settles, waited_us, ahead, handed, replaced, locks_us, writer_us, drains, drained_us] =
        std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if !EVER.load(Ordering::Relaxed) {
        return String::new();
    }
    let writer = if ASYNC.mode() == 0 {
        String::new()
    } else {
        format!(
            " (async {}: {handed:.1} handed to the writer, {replaced:.1} replaced there by a newer one, the writer {:.2} ms \
             waiting for its locks and {:.2} ms tiling and writing; {drains:.2} waits for it, {:.2} ms)",
            ASYNC.said(),
            locks_us / 1e3,
            writer_us / 1e3,
            drained_us / 1e3
        )
    };
    format!(
        " texture copy-back: {copied:.1} copied {:.1} MB, {landed:.1} landed {:.1} MB in {:.2} ms (lean {}: {superseded:.1} \
         superseded, {unchanged:.1} unchanged), {settles:.2} settles for a read of its memory, {:.1} ms waiting for the card \
         (ahead {}: {ahead:.2} such reads went ahead){writer};",
        copied_bytes / 1e6,
        bytes / 1e6,
        landing_us / 1e3,
        LEAN.said(),
        waited_us / 1e3,
        AHEAD.said()
    )
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    !kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k))
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true) });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let _mapping = crate::watch::title_memory_reading();
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self { copy, layout, ticket })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }

    /// Whether the ticket is still valid: the texture's memory has not been
    /// reused or remapped since it was registered. A stale target is
    /// re-registered so the read-back tracks the memory the texture is in
    /// now, not where it was when it was last written.
    pub(crate) fn fresh(&self) -> bool { self.ticket.valid.load(Ordering::Acquire) }
}

/// A read-back buffer nothing holds.
struct Spare(ID3D12Resource);

// SAFETY: a D3D12 buffer (free-threaded), touched by nobody while it is
// spare.
unsafe impl Send for Spare {}

/// Spare read-back buffers by size (a power of two), and their bytes in all.
static SPARE: Mutex<(BTreeMap<u64, Vec<Spare>>, u64)> = Mutex::new((BTreeMap::new(), 0));
/// The most bytes kept spare unless `VICTORY_READBACK_POOL_MB` says, and
/// the largest buffer that is pooled.
const SPARE_MOST: (u64, u64) = (256 << 20, 16 << 20);
/// Read-back buffers taken from the spare ones, and made, since the start.
static SPARE_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Lets go of the spare read-back buffers (`VICTORY_ENTRY_TRIM`, under
/// memory pressure at world entry); their bytes.
pub(crate) fn let_go_spare() -> u64 {
    let (bytes, taken) = {
        let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = all.1;
        all.1 = 0;
        (bytes, std::mem::take(&mut all.0))
    };
    if !taken.is_empty() {
        crate::reaper::dispose_away(taken, |_| {});
    }
    bytes
}

/// Whether read-back buffers are kept and used again (on unless
/// `VICTORY_READBACK_POOL=0`: made for each copy and let go, as before).
fn pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READBACK_POOL").is_none_or(|v| v != "0"))
}

/// The most bytes of read-back buffers kept spare (`VICTORY_READBACK_POOL_MB`).
fn spare_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_READBACK_POOL_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(SPARE_MOST.0, |mb| mb << 20)
    })
}

/// The size a buffer of `total` bytes is pooled at; 0: not pooled.
fn pool_size(total: u64, on: bool) -> u64 {
    let size = total.max(64 << 10).next_power_of_two();
    if on && size <= SPARE_MOST.1 { size } else { 0 }
}

/// A read-back buffer of at least `total` bytes, in COPY_DEST (where a
/// read-back buffer always stays), and its pool size (0: not pooled).
/// Nothing needs clearing: [`land`] reads only the footprints the list's
/// copies wrote.
fn read_back_buffer(host: &crate::host::Host, total: u64) -> Option<(ID3D12Resource, u64)> {
    let size = pool_size(total, pool_on());
    if size != 0 {
        let spare = {
            let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            let taken = all.0.get_mut(&size).and_then(Vec::pop);
            if taken.is_some() {
                all.1 -= size;
            }
            taken
        };
        if let Some(Spare(buffer)) = spare {
            SPARE_STATS[0].fetch_add(1, Ordering::Relaxed);
            return Some((buffer, size));
        }
    }
    let made = if size != 0 { size } else { total };
    let buffer = host.read_back_buffer(made)?;
    SPARE_STATS[1].fetch_add(1, Ordering::Relaxed);
    Some((buffer, size))
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: ID3D12Resource,
    /// The buffer's pool size ([`read_back_buffer`]); 0: its own, released
    /// when this is dropped.
    pooled: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

/// A list keeps its copies back until it is reset, which is after its last
/// submission has run (also when a closed list is submitted more than once:
/// every run lands from the same buffer), or until the list itself goes,
/// unrun or run: the buffer is free for another list then.
impl Drop for Back {
    fn drop(&mut self) {
        if self.pooled != 0 && !crate::entrymem::holding() {
            let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            if all.1 + self.pooled <= spare_most() {
                all.1 += self.pooled;
                all.0.entry(self.pooled).or_default().push(Spare(self.buffer.clone()));
            }
        }
    }
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }

    /// Whether its allocation is still the one it was recorded for.
    pub(crate) fn fresh(&self) -> bool {
        self.ticket.valid.load(Ordering::Acquire)
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let (buffer, pooled) = read_back_buffer(host, total)?;
    EVER.store(true, Ordering::Relaxed);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(total, Ordering::Relaxed);
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(Back { buffer, pooled, footprints, rows, mips, layout: target.layout, ticket: target.ticket })
}

/// What a thread that lands copy-backs keeps from one landing to the next:
/// the title's bytes being tiled, the same as read
/// (`VICTORY_TEXTURE_BACK_LEAN`), and the tiling geometry of the mips it
/// tiled. After TaynanGT f0019f2e20 (there one is handed down by
/// each caller; here each thread that lands keeps its own).
#[derive(Default)]
struct Scratch {
    tiled: Vec<u8>,
    read: Vec<u8>,
    tiling: victory_formats::texture::TilingCache,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

/// Once the list has run, tile its texels back into the same title allocation.
/// `relay`: landed by the thread that lands flights, whose copy-backs go to
/// [`writer`] with `VICTORY_TEXTURE_BACK_ASYNC` on now.
pub(crate) fn land(back: &Back, relay: bool) {
    let began = std::time::Instant::now();
    match (relay && ASYNC.on()).then(writer).flatten() {
        Some(writer) => hand(back, writer),
        None => {
            // A newer copy written here must not be overwritten by an older
            // one the writer still holds.
            drain_quietly();
            SCRATCH.with_borrow_mut(|scratch| {
                // SAFETY: our read-back buffer, written by the list that has run.
                let _ = unsafe { mapped(back, |data| write(&Parts::of(back), data, scratch)) };
            });
        }
    }
    STATS[6].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What tiling a copy-back into title memory needs besides its texels: of a
/// [`Back`] being landed, or of a [`Landing`] the writer holds.
struct Parts<'a> {
    footprints: &'a [D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    rows: &'a [u32],
    mips: u32,
    layout: &'a victory_formats::texture::Layout,
    ticket: &'a Ticket,
}

impl<'a> Parts<'a> {
    fn of(back: &'a Back) -> Self {
        Parts { footprints: &back.footprints, rows: &back.rows, mips: back.mips, layout: &back.layout, ticket: &back.ticket }
    }

    /// The bytes of the read-back buffer the footprints take: from 0 to the
    /// end of the last subresource.
    fn len(&self) -> usize {
        self.footprints
            .iter()
            .zip(self.rows)
            .map(|(f, &rows)| f.Offset as usize + f.Footprint.RowPitch as usize * rows as usize * f.Footprint.Depth as usize)
            .max()
            .unwrap_or(0)
    }
}

/// `f` with the first [`Parts::len`] bytes of `back`'s read-back buffer,
/// mapped; `None` if it cannot be mapped.
///
/// # Safety
/// `back`'s buffer was written by a list that has run.
unsafe fn mapped<T>(back: &Back, f: impl FnOnce(&[u8]) -> T) -> Option<T> {
    let len = Parts::of(back).len();
    let mut data = std::ptr::null_mut();
    // SAFETY: our read-back buffer (the caller's word that it was written).
    unsafe {
        if back.buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return None;
        }
        // The buffer holds every footprint ([`record`] made it that large).
        let out = f(std::slice::from_raw_parts(data.cast::<u8>().cast_const(), len));
        back.buffer.Unmap(0, None);
        Some(out)
    }
}

fn stale() {
    static STALE: AtomicU64 = AtomicU64::new(0);
    let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
    if skipped.is_power_of_two() {
        tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
    }
}

/// Tiles a copy-back's texels (`data`, the read-back buffer's bytes) into
/// its title allocation. Returns the microseconds it waited for its locks.
fn write(parts: &Parts<'_>, data: &[u8], scratch: &mut Scratch) -> u64 {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    let asked = std::time::Instant::now();
    let _mapping = crate::watch::title_memory_reading();
    let _ticket_guard = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    let locks = asked.elapsed().as_micros() as u64;
    if !parts.ticket.valid.load(Ordering::Acquire) {
        stale();
        return locks;
    }
    let (at, end) = (parts.ticket.at, parts.ticket.end);
    let size = end - at;
    let Scratch { tiled, read, tiling } = scratch;
    if tiled.len() < size {
        tiled.resize(size, 0);
    }
    let tiled = &mut tiled[..size];
    // Keep title bytes the subresources do not cover.
    if !crate::host::read_into(at as *const u8, tiled) {
        return locks;
    }
    let lean = lean();
    if lean {
        read.clear();
        read.extend_from_slice(tiled);
    }
    for (i, (footprint, &rows)) in parts.footprints.iter().zip(parts.rows).enumerate() {
        let (mip, slice) = (i as u32 % parts.mips, i as u32 / parts.mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let from = footprint.Offset as usize;
        let Some(linear) = data.get(from..from + pitch * rows as usize * f.Depth as usize) else {
            return locks;
        };
        if let Err(e) = tiling.tile(parts.layout, tiled, (mip, slice), linear, (pitch, pitch * rows as usize)) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
            return locks;
        }
    }
    if lean && read[..] == tiled[..] {
        STATS[5].fetch_add(1, Ordering::Relaxed);
        return locks;
    }
    crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
    STATS[2].fetch_add(1, Ordering::Relaxed);
    STATS[3].fetch_add(size as u64, Ordering::Relaxed);
    // VIcky (`VICTORY_LOT4_PROBE`, P6): in a sampled frame, held no-access.
    #[cfg(feature = "diagnostics")]
    crate::lot4::faults::written(at, size);
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(
            copied,
            bytes = size,
            buffers_reused = SPARE_STATS[0].load(Ordering::Relaxed),
            buffers_made = SPARE_STATS[1].load(Ordering::Relaxed),
            "texture readback landed"
        );
    }
    locks
}

/// A copy-back's texels taken out of its read-back buffer, for [`writer`]
/// (`VICTORY_TEXTURE_BACK_ASYNC`).
struct Landing {
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
    /// The read-back buffer's bytes, from 0 to the end of its last
    /// subresource.
    data: Vec<u8>,
}

/// On the thread that lands flights: `back`'s texels copied out of its
/// buffer and handed to `writer` (a stale one is left out here).
fn hand(back: &Back, writer: &Writer) {
    if !back.ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    // SAFETY: our read-back buffer, written by the list that has run.
    let Some(data) = (unsafe { mapped(back, <[u8]>::to_vec) }) else {
        return;
    };
    STATS[HANDED].fetch_add(1, Ordering::Relaxed);
    writer.send(Landing {
        footprints: back.footprints.clone(),
        rows: back.rows.clone(),
        mips: back.mips,
        layout: back.layout.clone(),
        ticket: back.ticket.clone(),
        data,
    });
}

/// What the writer holds: by title address, the newest landing for that
/// allocation; and whether it is writing.
#[derive(Default)]
struct Held {
    waiting: std::collections::HashMap<usize, Landing>,
    busy: bool,
}

/// The thread that writes copy-backs into title memory
/// (`VICTORY_TEXTURE_BACK_ASYNC`), and what waits for it.
struct Writer {
    held: Mutex<Held>,
    /// Told when something is handed to it.
    more: std::sync::Condvar,
    /// Told when it holds nothing and writes nothing.
    idle: std::sync::Condvar,
}

impl Writer {
    fn send(&self, landing: Landing) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if held.waiting.insert(landing.ticket.at, landing).is_some() {
            STATS[REPLACED].fetch_add(1, Ordering::Relaxed);
        }
        drop(held);
        self.more.notify_one();
    }

    /// The writer's loop: whatever is waiting, newest per allocation, each
    /// written with this thread's scratch.
    fn run(&self) {
        let _ = crate::framelog::keep_on_slow_cores("victory-texture-back");
        // VIcky (`VICTORY_HELPER_PRIORITY`, `crate::helpers`).
        let mut priority = crate::helpers::Priority::new();
        loop {
            priority.keep();
            let batch: Vec<Landing> = {
                let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
                while held.waiting.is_empty() {
                    held = self.more.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held.busy = true;
                held.waiting.drain().map(|(_, landing)| landing).collect()
            };
            let began = std::time::Instant::now();
            let mut locks = 0;
            SCRATCH.with_borrow_mut(|scratch| {
                for landing in &batch {
                    let parts = Parts {
                        footprints: &landing.footprints,
                        rows: &landing.rows,
                        mips: landing.mips,
                        layout: &landing.layout,
                        ticket: &landing.ticket,
                    };
                    locks += write(&parts, &landing.data, scratch);
                }
            });
            let us = began.elapsed().as_micros() as u64;
            STATS[WRITER_LOCKS_US].fetch_add(locks, Ordering::Relaxed);
            STATS[WRITER_US].fetch_add(us.saturating_sub(locks), Ordering::Relaxed);
            drop(batch);
            let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            held.busy = false;
            if held.waiting.is_empty() {
                self.idle.notify_all();
            }
        }
    }

    /// Whether it holds or writes anything.
    fn pending(&self) -> bool {
        let held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        held.busy || !held.waiting.is_empty()
    }

    /// Waits until it holds and writes nothing; whether it had to.
    fn wait_idle(&self) -> bool {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if !held.busy && held.waiting.is_empty() {
            return false;
        }
        while held.busy || !held.waiting.is_empty() {
            held = self.idle.wait(held).unwrap_or_else(|e| e.into_inner());
        }
        true
    }
}

/// The writer, started at the first asking; `None` if its thread could not
/// be started (copy-backs are then written where they land, as before).
static WRITER: OnceLock<Option<&'static Writer>> = OnceLock::new();

fn writer() -> Option<&'static Writer> {
    *WRITER.get_or_init(|| {
        let writer: &'static Writer = Box::leak(Box::new(Writer {
            held: Mutex::new(Held::default()),
            more: std::sync::Condvar::new(),
            idle: std::sync::Condvar::new(),
        }));
        match std::thread::Builder::new().name("victory-texture-back".into()).spawn(move || writer.run()) {
            Ok(_) => Some(writer),
            Err(e) => {
                tracing::warn!(error = %e, "no thread for texture copy-backs (VICTORY_TEXTURE_BACK_ASYNC): they are written where they land");
                None
            }
        }
    })
}

/// With `VICTORY_TEXTURE_BACK_ASYNC`: waits until the writer has written
/// every copy-back handed to it, for a point that settles flights (or a
/// submission whose preparing reads their memory): title memory is then as
/// after the copy-backs landed there and then. At once when nothing was
/// ever handed to it, or nothing is left.
pub(crate) fn drain() {
    let Some(Some(writer)) = WRITER.get() else {
        return;
    };
    let began = std::time::Instant::now();
    if writer.wait_idle() {
        STATS[DRAINS].fetch_add(1, Ordering::Relaxed);
        STATS[DRAINED_US].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// [`drain`] before a copy-back written where it lands, not counted.
fn drain_quietly() {
    if let Some(Some(writer)) = WRITER.get()
        && writer.pending()
    {
        writer.wait_idle();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On unless `0`; `1` is the four water kinds, not an empty list (as it
    /// was in vx-layer `eee5667d`).
    #[test]
    fn the_switch_is_on_unless_zero() {
        let water: Vec<(u64, u32, u32)> = vec![(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)];
        assert_eq!(parse_kinds(None), water);
        assert_eq!(parse_kinds(Some("1")), water);
        assert_eq!(parse_kinds(Some(" 1 ")), water);
        assert!(parse_kinds(Some("0")).is_empty());
        assert!(parse_kinds(Some("")).is_empty());
        assert_eq!(parse_kinds(Some("64x64f16, 128x128f36")), water[2..]);
    }

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }

    #[test]
    fn readback_buffers_pool_by_power_of_two_up_to_16_mib() {
        // The water kinds: a 256x256 R32 map with its levels, and smaller.
        assert_eq!(pool_size(1, true), 64 << 10);
        assert_eq!(pool_size(64 << 10, true), 64 << 10);
        assert_eq!(pool_size((256 * 256 * 4) * 4 / 3, true), 512 << 10);
        assert_eq!(pool_size(16 << 20, true), 16 << 20);
        assert_eq!(pool_size((16 << 20) + 1, true), 0);
        assert_eq!(pool_size(1, false), 0);
    }
}
