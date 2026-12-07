//! VIcky (`VICTORY_FRAME_DUMP=<presented frame>[,...]`; off by default): one
//! frame's draws, the draws that write one pixel of it, and what those draws
//! sample, written to a folder for `cargo xtask dump-diff`.
//!
//! When a character's baked clothing texture renders wrong in cutscenes (as a
//! mosaic or wrong palette) despite the slot audit verifying the bake's
//! sources and views, this tool names the draw that writes the target pixel
//! and the exact textures it samples, with hashes of the host
//! bytes and of title memory, and tie any input the card wrote (the
//! decoration bake's target) to the draws that wrote it. Stage 1: no change
//! to the translator, so no change to the shader cache.
//!
//! - **Switches** (none in the translation's fingerprint):
//!   `VICTORY_FRAME_DUMP` lists presented frames (the numbering of the
//!   capture's operation lists: a draw belongs to frame `presented + 1`);
//!   `VICTORY_FRAME_DUMP_PIXEL=x,y` is a pixel of the capture's picture of the
//!   frame (half the presented frame: a 1920x1080 picture of a 3840x2160
//!   frame), `x,y@WxH` one of a picture of another size;
//!   `VICTORY_FRAME_DUMP_TAG` names the dump (the capture folder's name
//!   without `cap-` unless said); `VICTORY_FRAME_DUMP_MB` (256) caps the bytes
//!   read back for one dump. `VICTORY_FRAME_DUMP_ON_BIND=<hash>+<n>[,+<m>...]`
//!   adds frames counted from the one in which a pipeline with that shader
//!   (a hex prefix of 4 to 16 digits) is first bound ([`first_bind`]): a
//!   shot's frame numbers move by hundreds from run to run, its first binds
//!   do not. They are dumped as listed ones (at most [`SLOTS`]).
//!   `VICTORY_FRAME_DUMP_REQUEST=<path>` (diagnostics) instead takes one live
//!   capture per request. Atomically publish `x,y[@WxH][;pixel-shader-prefix]`
//!   to that file; the game consumes it. With a prefix, `draws.json` also
//!   keeps the selected zero-coverage draws' submitted slot states.
//! - **Records.** Every draw, mesh draw, indirect draw and dispatch of a
//!   listed frame ([`State::dump_draw`], [`State::dump_dispatch`],
//!   [`State::dump_dropped`]): its list and place, shaders, targets, counts,
//!   and [`sig`], which names it across runs. An indirect draw's counts are
//!   the first three words of its first record as the card has them after
//!   our clamp ([`State::dump_draw_args`]: groups in x, y, z for a mesh
//!   draw; count, instances and first for the others), read back at the
//!   finalization; zeros if they could not be read.
//! - **Pixel pick.** A draw whose target has the picture's shape (an eighth
//!   of the presented width or more) is recorded twice: first with its
//!   scissors set to the 3x3 box around the pixel ([`pixel_box`], scaled to
//!   the draw's viewport, or its target, and cut by the title's own scissor),
//!   inside an occlusion query of our own heap, then as it is. An opaque draw
//!   comes out the same (the second copy fails or passes the depth test with
//!   the same values); a blended one blends twice on 9 pixels. A draw whose
//!   stencil test writes ([`stencil_writes`]) is not drawn twice: `unprobed`.
//!   The queries are resolved at the present; the draws whose query passed,
//!   in submission order, are the pixel's chain ("passers").
//! - **Queries.** No collision with the title's: its query heaps
//!   (`crate::query`) are descriptions without a host heap, its `BeginQuery`
//!   and `EndQuery` do nothing (`crate::list::query_mark`), and its
//!   `ResolveQueryData` writes fixed values into its buffer at submission on
//!   the CPU (`crate::list::resolve_queries`). The host's other query heaps
//!   are timestamp heaps. Ours is an occlusion heap of [`QUERIES`], half for
//!   even frames and half for odd ones; only one of our queries is open at a
//!   time in a list, and ours are resolved in a list of our own into a buffer
//!   of our own.
//! - **Inputs.** Of a probed draw, at record time: the words of its small
//!   buffers, constants and root views, and its texture slots (those its
//!   tables name, then every word that names a texture view: the bake's
//!   candidate scan, `bake_sources`), each as the slot audit sees it
//!   (`crate::descriptor::host::slot_audit`); again after the heap sync of
//!   the submission that sends it ([`submitted`]), with the host resource the
//!   slot shows. At the present, for the passers: each texture's title
//!   address, format, size and levels, the hash of its title memory and of
//!   its last detiling, and a read back of every level of its host copy
//!   (hashed on the dump's thread). Pictures only for the passers' textures,
//!   their targets and the textures the card wrote; the bytes read back stop
//!   at `VICTORY_FRAME_DUMP_MB`, in batches of 64 MB, each waited for, and
//!   none when less than 2 GB is left to commit.
//! - **Writers** (whenever the switch is set, from the start): for each
//!   target that is not screen-sized, its last writers ([`Writer`]: frame,
//!   shaders, candidate slots, constants hash, whether a bake program, and a
//!   bake's sources); at most [`REGISTRY_MOST`] targets. A passer's texture
//!   that the card wrote gets the writers of its memory.
//!
//! Output (`write`): `dump-<tag>-<frame>/` beside the capture folder, with
//! `draws.json`, `chain.txt`, `tex-<hash>.png|dds`, `rt-<order>-<addr>.png|dds`
//! and `buf-<hash>.bin`.
//!
//! With `VICTORY_FRAME_DUMP_VS` (`records`) the switch is instead a window of
//! presented frames for lines about the draws of those vertex shaders and,
//! with `VICTORY_DUMP_RECORD=1`, the material records they read: no frame is
//! dumped.

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Instant;

use victory_shader::{ResourceType, RootType};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::{BAKE_PIXEL_SHADERS, Root, State, bake_sources, bake_uploads};
use crate::descriptor::View;
use crate::descriptor::host::slot_audit::Seen;
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

pub(crate) mod records;
mod write;

/// Our query heap: [`SLOTS`] slots of [`PER_SLOT`] queries, a listed frame
/// taking the slot of its place in the list until it is finalized.
const SLOTS: usize = 4;
const PER_SLOT: u32 = 8192;
const QUERIES: u32 = SLOTS as u32 * PER_SLOT;
/// Presents a listed frame waits for the submission of every list recorded
/// in it before it is finalized all the same.
const WAIT_PRESENTS: u32 = 8;
/// The most bytes of one buffer read for words, and of a root view.
const SMALL: u64 = 2048;
const ROOT_VIEW: u64 = 512;
/// Targets the writer registry keeps, and writers per target.
const REGISTRY_MOST: usize = 4096;
const WRITERS_MOST: usize = 8;
/// Bytes read back between waits.
const BATCH: u64 = 64 << 20;
/// Commit left below which nothing is read back.
const COMMIT_FLOOR: u64 = 2 << 30;

/// What the switches ask.
struct Asked {
    frames: Vec<u64>,
    /// `VICTORY_FRAME_DUMP_ON_BIND`.
    on_bind: Option<OnBind>,
    request: Option<PathBuf>,
    /// Frames listed or a live/on-bind trigger: the dump's switch is set.
    on: bool,
    pixel: Option<Pixel>,
    /// Where the dumps go (`dump-<tag>-<frame>` in it), and the tag.
    root: PathBuf,
    tag: String,
    /// The most bytes read back for one dump.
    budget: u64,
}

/// `VICTORY_FRAME_DUMP_PIXEL`: a pixel of a picture of the frame (the
/// capture's, half the presented frame, unless `picture` names its size).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Pixel {
    x: f64,
    y: f64,
    picture: Option<(u32, u32)>,
}

#[derive(Debug, PartialEq)]
struct LivePick {
    pixel: Pixel,
    ps: Option<Arc<str>>,
}

/// The listed frames: comma-separated presented frames (at most 64; 0 and
/// words that are not numbers left out). Pure, for testing.
fn parse_frames(v: Option<&str>) -> Vec<u64> {
    v.map(|v| v.split(',').filter_map(|f| f.trim().parse().ok()).filter(|&f| f > 0).take(64).collect())
        .unwrap_or_default()
}

/// `VICTORY_FRAME_DUMP_ON_BIND`: the shader (a lowercase hex prefix) and the
/// frames after the one in which a pipeline with it is first bound.
#[derive(Clone, Debug, PartialEq)]
struct OnBind {
    hash: String,
    offsets: Vec<u64>,
}

/// The shader part of an on-bind switch, `<hash>+<rest>`: a prefix of 4 to
/// 16 hex digits, lowercase (a longer one cut to 16), and the rest. Pure,
/// for testing; also `VICTORY_CAPTURE_ON_BIND`'s ([`parse_capture_on_bind`]).
fn split_on_bind(v: &str) -> Option<(String, &str)> {
    let (hash, rest) = v.trim().split_once('+')?;
    let hash = hash.trim().to_ascii_lowercase();
    (hash.len() >= 4 && hash.chars().all(|c| c.is_ascii_hexdigit())).then(|| (hash.chars().take(16).collect(), rest))
}

/// `<hash>+<n>[,+<m>...]`: offsets of 1 to 100,000 frames (the later ones'
/// `+` may be left out; others and repeats left out; at most [`SLOTS`]).
/// Pure, for testing.
fn parse_on_bind(v: Option<&str>) -> Option<OnBind> {
    let (hash, rest) = split_on_bind(v?)?;
    let mut offsets = Vec::new();
    for part in rest.split(',') {
        let n = part.trim().trim_start_matches('+').trim().parse::<u64>().ok();
        if let Some(n) = n.filter(|n| (1..=100_000).contains(n))
            && !offsets.contains(&n)
            && offsets.len() < SLOTS
        {
            offsets.push(n);
        }
    }
    (!offsets.is_empty()).then_some(OnBind { hash, offsets })
}

/// `VICTORY_CAPTURE_ON_BIND` (`crate::capture`): the shader, and every
/// `step`th frame from `from` to `to` after the one that first binds it.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CaptureOnBind {
    pub(crate) hash: String,
    pub(crate) from: u64,
    pub(crate) to: u64,
    pub(crate) step: u64,
}

/// `<hash>+<from>-<to>[/<step>]`, or `<hash>+<n>[/<step>]` for one frame
/// (step 1 unless said; `to` at most 100,000). Pure, for testing.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn parse_capture_on_bind(v: Option<&str>) -> Option<CaptureOnBind> {
    let (hash, rest) = split_on_bind(v?)?;
    let (window, step) = match rest.split_once('/') {
        Some((window, step)) => (window, step.trim().parse::<u64>().ok().filter(|&s| s > 0)?),
        None => (rest, 1),
    };
    let (from, to) = window.split_once('-').unwrap_or((window, window));
    let (from, to) = (from.trim().parse::<u64>().ok()?, to.trim().parse::<u64>().ok()?);
    (from <= to && to <= 100_000).then_some(CaptureOnBind { hash, from, to, step })
}

/// Whether frame `n` is one of `window`'s, its first bind recorded in frame
/// `bound`. Pure, for testing.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn in_capture_window(window: &CaptureOnBind, bound: u64, n: u64) -> bool {
    let (from, to) = (bound + window.from, bound + window.to);
    from <= n && n <= to && (n - from).is_multiple_of(window.step)
}

/// The first of `hashes` (a pipeline's shaders) that `prefix` names. Pure,
/// for testing.
pub(crate) fn bind_match<'a>(prefix: &str, hashes: &[&'a str]) -> Option<&'a str> {
    hashes.iter().copied().find(|h| h.starts_with(prefix))
}

/// The frames a first bind recorded in frame `bound` (`presented + 1`)
/// arms: `bound` plus each offset, those listed already left out. Pure, for
/// testing.
fn bind_frames(listed: &[u64], offsets: &[u64], bound: u64) -> Vec<u64> {
    offsets.iter().map(|n| bound + n).filter(|f| !listed.contains(f)).take(SLOTS).collect()
}

/// The place of frame `frame` among the frames dumped: the listed ones,
/// then those a first bind armed (0 in `armed`: none). Its query slot
/// follows from it. Pure, for testing.
fn place_in(listed: &[u64], armed: &[u64], frame: u64) -> Option<usize> {
    if frame == 0 {
        return None;
    }
    listed.iter().position(|&f| f == frame).or_else(|| armed.iter().position(|&f| f == frame).map(|i| listed.len() + i))
}

/// `x,y` or `x,y@WxH`. Pure, for testing.
fn parse_pixel(v: &str) -> Option<Pixel> {
    let (at, picture) = match v.trim().split_once('@') {
        Some((at, size)) => {
            let (w, h) = size.trim().split_once(['x', 'X'])?;
            let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
            if w == 0 || h == 0 {
                return None;
            }
            (at, Some((w, h)))
        }
        None => (v.trim(), None),
    };
    let (x, y) = at.split_once(',')?;
    let (x, y) = (x.trim().parse::<f64>().ok()?, y.trim().parse::<f64>().ok()?);
    (x.is_finite() && y.is_finite() && x >= 0.0 && y >= 0.0).then_some(Pixel { x, y, picture })
}

fn parse_request(contents: &str) -> Option<LivePick> {
    let (pos, ps) = if let Some((pos, prefix)) = contents.split_once(';') {
        let prefix = prefix.trim();
        if !(4..=16).contains(&prefix.len()) || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        (pos, Some(Arc::from(prefix.to_ascii_lowercase())))
    } else {
        (contents, None)
    };
    Some(LivePick { pixel: parse_pixel(pos)?, ps })
}

/// A tag fit for a folder name.
fn clean_tag(tag: &str) -> String {
    tag.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' }).collect()
}

fn asked() -> &'static Asked {
    static ASKED: OnceLock<Asked> = OnceLock::new();
    ASKED.get_or_init(|| {
        // With `VICTORY_FRAME_DUMP_VS` the switch is the window of the
        // material records alone (`records`): no frame is dumped.
        let request = cfg!(feature = "diagnostics")
            .then(|| std::env::var_os("VICTORY_FRAME_DUMP_REQUEST"))
            .flatten()
            .map(PathBuf::from);
        let frames = if request.is_some() || records::vs_set() {
            Vec::new()
        } else {
            parse_frames(std::env::var("VICTORY_FRAME_DUMP").ok().as_deref())
        };
        let pixel = std::env::var("VICTORY_FRAME_DUMP_PIXEL").ok().as_deref().and_then(parse_pixel);
        let capture = std::env::var_os("VICTORY_CAPTURE").map(PathBuf::from);
        let root = capture.as_ref().and_then(|c| c.parent()).map_or_else(|| PathBuf::from("."), PathBuf::from);
        let tag = std::env::var("VICTORY_FRAME_DUMP_TAG")
            .ok()
            .filter(|t| !t.trim().is_empty())
            .or_else(|| {
                let name = capture.as_ref()?.file_name()?.to_string_lossy().into_owned();
                Some(name.strip_prefix("cap-").map_or(name.clone(), str::to_owned))
            })
            .unwrap_or_else(|| "run".into());
        let mb = std::env::var("VICTORY_FRAME_DUMP_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256).clamp(1, 4096);
        let on_bind = request
            .is_none()
            .then(|| parse_on_bind(std::env::var("VICTORY_FRAME_DUMP_ON_BIND").ok().as_deref()))
            .flatten();
        let on = !frames.is_empty() || on_bind.is_some() || request.is_some();
        let asked = Asked { frames, on_bind, request, on, pixel, root, tag: clean_tag(&tag), budget: mb << 20 };
        if let Some(b) = &asked.on_bind {
            tracing::info!(
                hash = %b.hash,
                offsets = ?b.offsets,
                "frame dump on first bind: the first time a pipeline with this shader is bound, the frames this many \
                 presents after the frame being recorded are dumped as listed ones (VICTORY_FRAME_DUMP_ON_BIND)"
            );
            if b.offsets.iter().any(|&n| n < 3) {
                tracing::warn!(
                    offsets = ?b.offsets,
                    "frame dump on first bind: an offset below 3 may be armed too late (the dump is armed two presents ahead)"
                );
            }
        } else if asked.request.is_none() && std::env::var_os("VICTORY_FRAME_DUMP_ON_BIND").is_some() {
            tracing::warn!("frame dump: VICTORY_FRAME_DUMP_ON_BIND not understood (<hash>+<n>[,+<m>...], a hash prefix of 4 to 16 hex digits)");
        }
        if let Some(path) = &asked.request {
            tracing::info!(path = %path.display(), "frame dump: waiting for live requests (VICTORY_FRAME_DUMP_REQUEST)");
        }
        if asked.on {
            tracing::info!(
                frames = ?asked.frames,
                pixel = ?asked.pixel,
                tag = %asked.tag,
                folder = %asked.root.display(),
                mb,
                "frame dump at these presented frames: every draw recorded, the draws that pass a 3x3 box at the pixel \
                 (drawn twice, the first time inside an occlusion query of ours) and what they sample, hashed and read back; \
                 the writers of targets that are not screen-sized noted from the start (VICTORY_FRAME_DUMP, \
                 VICTORY_FRAME_DUMP_PIXEL, VICTORY_FRAME_DUMP_TAG, VICTORY_FRAME_DUMP_MB; lines 'frame dump')"
            );
            if asked.request.is_none() && asked.pixel.is_none() {
                tracing::warn!("frame dump: no VICTORY_FRAME_DUMP_PIXEL (x,y or x,y@WxH): draws are recorded, none is probed");
            }
        }
        asked
    })
}

/// Whether the switch is set (frames listed, or an on-bind trigger: then
/// from the start, so that the writer registry runs).
pub(crate) fn on() -> bool {
    asked().on
}

/// Frames a first bind armed (`VICTORY_FRAME_DUMP_ON_BIND`; 0: none), after
/// the listed ones; and whether the trigger fired.
static BIND_FRAMES: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static BIND_DONE: AtomicBool = AtomicBool::new(false);

// Live capture is exclusive with scheduled frames and reuses query slot 0
// only after the previous capture has freed it.
static LIVE_FRAME: AtomicU64 = AtomicU64::new(0);
static LIVE_PICK: Mutex<Option<LivePick>> = Mutex::new(None);

fn live_pixel(frame: u64) -> Option<Pixel> {
    if frame != LIVE_FRAME.load(Relaxed) || frame == 0 {
        return None;
    }
    lock(&LIVE_PICK).as_ref().map(|pick| pick.pixel)
}

fn live_ps(frame: u64) -> Option<Arc<str>> {
    if frame != LIVE_FRAME.load(Relaxed) || frame == 0 {
        return None;
    }
    lock(&LIVE_PICK).as_ref().and_then(|pick| pick.ps.clone())
}

fn take_live_request(path: &std::path::Path, frame: u64) {
    if LIVE_FRAME.load(Relaxed) != 0 {
        return;
    }
    let Ok(contents) = std::fs::read_to_string(path) else { return };
    if std::fs::remove_file(path).is_err() {
        return;
    }
    if let Some(pick) = parse_request(&contents) {
        *lock(&LIVE_PICK) = Some(pick);
        LIVE_FRAME.store(frame, Relaxed);
        tracing::info!(frame, "frame dump: live request armed");
    } else {
        tracing::warn!("frame dump: invalid request; expected x,y[@WxH][;pixel-shader-prefix]");
    }
}

/// The place of frame `frame` among the frames dumped ([`place_in`]).
fn place(frame: u64) -> Option<usize> {
    if frame != 0 && frame == LIVE_FRAME.load(Relaxed) {
        return Some(0);
    }
    let armed: [u64; SLOTS] = std::array::from_fn(|i| BIND_FRAMES[i].load(Relaxed));
    place_in(&asked().frames, &armed, frame)
}

/// Whether frame `frame` is dumped: listed, or armed by a first bind.
fn listed(frame: u64) -> bool {
    place(frame).is_some()
}

/// `VICTORY_FRAME_DUMP_ON_BIND`, at the first bind of a title pipeline whose
/// shaders have these hashes (`crate::pipeline::bound`): the first with the
/// asked shader arms the dump at the frame being recorded (`presented + 1`)
/// plus each offset. Once a run.
pub(crate) fn first_bind(hashes: &[&str]) {
    let Some(b) = asked().on_bind.as_ref() else {
        return;
    };
    let Some(hash) = bind_match(&b.hash, hashes) else {
        return;
    };
    if BIND_DONE.swap(true, Relaxed) {
        return;
    }
    let bound = crate::queue::presented() + 1;
    let frames = bind_frames(&asked().frames, &b.offsets, bound);
    for (slot, &f) in BIND_FRAMES.iter().zip(&frames) {
        slot.store(f, Relaxed);
    }
    tracing::info!(
        hash,
        frame = bound,
        frames = ?frames,
        "frame dump on first bind: a pipeline with this shader is bound for the first time in this frame; these \
         presented frames are dumped (VICTORY_FRAME_DUMP_ON_BIND)"
    );
}

/// Whether the presents are wanted (`crate::queue`): for the dump, or for
/// the material records (`records`).
pub(crate) fn wanted() -> bool {
    on() || records::on()
}

/// Draws of a listed frame are being recorded (set at the presents).
static ARMED: AtomicBool = AtomicBool::new(false);
/// Records since the start, and records in submission order.
static SEQ: AtomicU64 = AtomicU64::new(0);
static ORDER: AtomicU64 = AtomicU64::new(0);
/// Per query slot: the frame using it (0: free), and its next query.
static BUSY: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static NEXT: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
/// Listed frames presented and not finalized yet: each with the presents it
/// has waited for its lists.
static DUE: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());
/// Pipelines that write nothing: since the start, made, refused, and the
/// microseconds their making took.
static QUIET_MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The presented frame's size (width << 32 | height; 0 before the first).
static SCREEN: AtomicU64 = AtomicU64::new(0);
/// Records waiting for their list's submission, by list key
/// ([`bake_uploads::list_key`]); then in submission order.
static PENDING: LazyLock<Mutex<HashMap<usize, Vec<Record>>>> = LazyLock::new(Mutex::default);
static ANY_PENDING: AtomicBool = AtomicBool::new(false);
static SUBMITTED: Mutex<Vec<Record>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The presented frame's size (zeros before the first present).
fn screen() -> (u32, u32) {
    let s = SCREEN.load(Relaxed);
    ((s >> 32) as u32, s as u32)
}


/// Our occlusion query heap, made on first use.
fn query_heap() -> Option<&'static ID3D12QueryHeap> {
    static HEAP: OnceLock<Option<ID3D12QueryHeap>> = OnceLock::new();
    HEAP.get_or_init(|| {
        let host = crate::host::host()?;
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain object creation.
        unsafe {
            host.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION, Count: QUERIES, NodeMask: 0 },
                &mut heap,
            )
        }
        .ok()?;
        heap
    })
    .as_ref()
}

/// The query slot of listed frame `frame`.
fn slot_of(frame: u64) -> usize {
    place(frame).unwrap_or(0) % SLOTS
}

/// A query of frame `frame`'s slot (claimed for it if free), or why none.
fn take_query(frame: u64) -> Result<u32, &'static str> {
    use std::sync::atomic::Ordering::SeqCst;
    let slot = slot_of(frame);
    if BUSY[slot].load(SeqCst) != frame
        && let Err(owner) = BUSY[slot].compare_exchange(0, frame, SeqCst, SeqCst)
        && owner != frame
    {
        return Err("our query heap is busy (an earlier listed frame is not finalized yet)");
    }
    let n = NEXT[slot].fetch_add(1, SeqCst);
    if n >= PER_SLOT {
        return Err("our query heap is full");
    }
    Ok(slot as u32 * PER_SLOT + n)
}

/// Frame `frame` is finalized: its query slot is free.
fn free_queries(frame: u64) {
    use std::sync::atomic::Ordering::SeqCst;
    let slot = slot_of(frame);
    if BUSY[slot].load(SeqCst) == frame {
        NEXT[slot].store(0, SeqCst);
        BUSY[slot].store(0, SeqCst);
    }
}

/// By host pipeline: the pipeline (held, so that its address is not taken
/// by another) and the pipeline like it that writes nothing (none: refused).
static QUIET: LazyLock<Mutex<HashMap<usize, (ID3D12PipelineState, Option<ID3D12PipelineState>)>>> =
    LazyLock::new(Mutex::default);

/// The pipeline like `p` (title pipeline `this`) that writes nothing, made on
/// first ask (on this thread, waited for: armed frames only) and kept for the
/// run.
fn quiet_for(this: This, p: &HostPipeline) -> Option<ID3D12PipelineState> {
    let key = p.pso.as_raw() as usize;
    if let Some((_, quiet)) = lock(&QUIET).get(&key) {
        return quiet.clone();
    }
    let began = Instant::now();
    let made = crate::pipeline::quiet_pipeline(this);
    QUIET_MADE[usize::from(made.is_err())].fetch_add(1, Relaxed);
    QUIET_MADE[2].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    if let Err(why) = &made {
        tracing::warn!(pipeline = %p.name, why = %why, "frame dump: no pipeline that writes nothing for a stencil-writing draw (not probed)");
    }
    let quiet = made.ok();
    lock(&QUIET).entry(key).or_insert_with(|| (p.pso.clone(), quiet.clone()));
    quiet
}

/// A target of a draw, as the dump keeps it.
#[derive(Clone)]
struct Target {
    /// The title texture, its title memory, format and size.
    this: usize,
    addr: u64,
    format: u32,
    w: u64,
    h: u32,
    /// Its host copy, held for the read at the present (probed draws only).
    copy: Option<Arc<crate::resource::HostTexture>>,
}

/// Title texture `this` as a target (`hold`: its host copy held too).
fn target(this: usize, hold: bool) -> Option<Target> {
    let (words, addr, _) = crate::resource::audit_texture(this as This)?;
    Some(Target {
        this,
        addr,
        format: words[8],
        w: u64::from(words[4]) | u64::from(words[5]) << 32,
        h: words[6],
        copy: hold.then(|| crate::resource::host_copy(this as This)).flatten(),
    })
}

/// A texture slot of a probed draw.
struct SlotRec {
    slot: u32,
    handle: u64,
    /// Where the slot number was found: `table s0+12`, `word s1+56+0x1c`.
    source: String,
    /// As the slot audit saw it at record time, and after the heap sync of
    /// the submission (with the host resource its host view showed then).
    record: Option<Seen>,
    sync: Option<Seen>,
    shown: Option<ID3D12Resource>,
}

/// What the pixel pick did with a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pick {
    /// Drawn once more under the box, inside a query.
    Probed,
    /// Its target does not cover the pixel (another shape, too small, or the
    /// box outside its scissors).
    Off,
    /// It covers the pixel but was not drawn twice: why.
    Unprobed(&'static str),
    /// A dispatch: no pixel test.
    Dispatch,
    /// Not recorded on the host.
    Dropped,
}

/// One draw or dispatch of a listed frame.
struct Record {
    seq: u64,
    frame: u64,
    /// Its list (key) and place in it, and its place in submission order.
    list: usize,
    ordinal: u64,
    order: Option<u64>,
    kind: &'static str,
    vs: String,
    ps: String,
    cs: String,
    state: String,
    targets: Vec<Target>,
    depth: Option<Target>,
    /// Vertex or index count and instances (0 for indirect draws), or the
    /// groups of a dispatch.
    counts: [u32; 3],
    /// Indirect draws: the buffer their first record's words are copied
    /// into, read at the finalization.
    args: Option<ArgsRead>,
    /// Probed draws: the words of their small buffers, constants and root
    /// views, and the candidates among them (place, slot).
    words: Vec<u32>,
    word_slots: Vec<(usize, u32)>,
    slots: Vec<SlotRec>,
    bake: bool,
    pick: Pick,
    query: Option<u32>,
    /// Probed with the pipeline like its own that writes nothing (its
    /// stencil test writes), instead of drawn twice.
    quiet: bool,
    /// Its list was reset without having been submitted.
    abandoned: bool,
    /// The box in the target's pixels (before the scissors), and per title
    /// scissor the box it was drawn under.
    area: Option<RECT>,
    boxes: Vec<RECT>,
}

impl Record {
    fn sig(&self) -> u64 {
        let size = |t: &Target| (t.format, t.w, t.h);
        let targets: Vec<(u32, u64, u32)> = self.targets.iter().map(size).collect();
        sig(self.kind, &self.vs, &self.ps, &self.cs, &targets, self.depth.as_ref().map(size), self.counts)
    }
}

/// A draw's signature across runs: its kind, shaders, the formats and sizes
/// of its targets and depth, and its counts; no address, list or slot
/// number, which differ from run to run. Pure, for testing.
pub(super) fn sig(
    kind: &str,
    vs: &str,
    ps: &str,
    cs: &str,
    targets: &[(u32, u64, u32)],
    depth: Option<(u32, u64, u32)>,
    counts: [u32; 3],
) -> u64 {
    let mut text = format!("{kind}|{vs}|{ps}|{cs}|");
    for (f, w, h) in targets {
        let _ = write!(text, "t{f}:{w}x{h};");
    }
    if let Some((f, w, h)) = depth {
        let _ = write!(text, "d{f}:{w}x{h};");
    }
    let _ = write!(text, "|{}x{}x{}", counts[0], counts[1], counts[2]);
    crate::texexact::h64(&blake3::hash(text.as_bytes()))
}

/// The vertex (or mesh) and pixel shaders of a graphics pipeline, or the
/// compute shader.
fn shaders(p: &HostPipeline) -> (String, String, String) {
    let hash = |i: usize| p.stages.get(i).map(|s| s.shader.hash.clone()).unwrap_or_default();
    if p.compute { (String::new(), String::new(), hash(0)) } else { (hash(0), hash(1), String::new()) }
}

fn is_bake(p: &HostPipeline) -> bool {
    p.stages.iter().any(|s| BAKE_PIXEL_SHADERS.contains(&s.shader.base_hash()))
}

/// Whether a pipeline's short state (`HostPipeline::state`) says its stencil
/// test may write the stencil plane: the test on, a write mask other than 0
/// and an operation other than KEEP (1) on either face; `None` when the state
/// does not say. Pure, for testing.
pub(super) fn stencil_writes(state: &str) -> Option<bool> {
    let part = state.split("; ").find(|p| p.starts_with("stencil "))?;
    let tokens: Vec<&str> = part.split_whitespace().collect();
    let on = *tokens.get(1)? == "true";
    let (mut write, mut ops) = (None, Vec::new());
    for pair in tokens.windows(2) {
        let next = pair[1].trim_end_matches(']');
        match pair[0] {
            "write" => write = u32::from_str_radix(next.trim_start_matches("0x"), 16).ok(),
            "[fail" | "depth-fail" | "pass" => ops.push(next.parse::<u32>().ok()?),
            _ => {}
        }
    }
    if ops.len() != 6 {
        return None;
    }
    Some(on && write? != 0 && ops.iter().any(|&op| op != 1))
}

/// Whether `w` by `h` has the shape of `picture` (within 2 %).
fn same_shape(w: f64, h: f64, picture: (u32, u32)) -> bool {
    let (pw, ph) = (f64::from(picture.0), f64::from(picture.1));
    w > 0.0 && h > 0.0 && pw > 0.0 && ph > 0.0 && (w * ph - h * pw).abs() <= 0.02 * w * ph
}

/// Whether a texture of `size` is screen-sized: the presented frame's shape
/// and an eighth of its width or more. False before the first present. Pure,
/// for testing.
pub(super) fn screen_sized(size: (u64, u32), screen: (u32, u32)) -> bool {
    screen.0 > 0 && same_shape(size.0 as f64, f64::from(size.1), screen) && size.0 * 8 >= u64::from(screen.0)
}

/// The 3x3 box around `pixel` (of a picture of size `picture`) in a target
/// of `size`, clamped to it: the pixel scaled to the draw's viewport (left,
/// top, width, height) when that has the picture's shape, else to the whole
/// target. None if the target is not screen-like (another shape, or less
/// than an eighth of `screen_w` wide) or the box misses it. Pure, for
/// testing.
pub(super) fn pixel_box(
    pixel: (f64, f64),
    picture: (u32, u32),
    size: (u64, u32),
    viewport: Option<(f32, f32, f32, f32)>,
    screen_w: u32,
) -> Option<RECT> {
    let (tw, th) = (size.0 as f64, f64::from(size.1));
    if !same_shape(tw, th, picture) || (screen_w > 0 && size.0 * 8 < u64::from(screen_w)) {
        return None;
    }
    let (left, top, w, h) = match viewport {
        Some((x, y, w, h)) if same_shape(f64::from(w), f64::from(h), picture) => {
            (f64::from(x), f64::from(y), f64::from(w), f64::from(h))
        }
        _ => (0.0, 0.0, tw, th),
    };
    let cx = (left + pixel.0 * w / f64::from(picture.0)).floor() as i64;
    let cy = (top + pixel.1 * h / f64::from(picture.1)).floor() as i64;
    let r = [(cx - 1).max(0), (cy - 1).max(0), (cx + 2).min(size.0 as i64), (cy + 2).min(i64::from(size.1))];
    (r[0] < r[2] && r[1] < r[3]).then(|| RECT { left: r[0] as i32, top: r[1] as i32, right: r[2] as i32, bottom: r[3] as i32 })
}

/// `a` cut by `b` (none: not cut); an empty rectangle if they miss. Pure.
pub(super) fn cut(a: RECT, b: Option<RECT>) -> RECT {
    let Some(b) = b else { return a };
    let r = RECT { left: a.left.max(b.left), top: a.top.max(b.top), right: a.right.min(b.right), bottom: a.bottom.min(b.bottom) };
    if r.left < r.right && r.top < r.bottom { r } else { RECT::default() }
}

fn empty(r: &RECT) -> bool {
    r.left >= r.right || r.top >= r.bottom
}

/// A writer of a target ([`note_writers`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Writer {
    /// The frame it drew in (`presented + 1`).
    pub(super) frame: u64,
    pub(super) vs: String,
    pub(super) ps: String,
    /// Its texture slots (table and candidate words), and its constants'
    /// hash (the words of its small buffers, constants and root views).
    pub(super) slots: Vec<u32>,
    pub(super) constants: u64,
    pub(super) bake: bool,
    /// Draws of it in a row into the target (same frame and shaders).
    pub(super) draws: u32,
    /// A bake program's real sources as it saw them.
    pub(super) sources: Vec<Source>,
}

/// A bake writer's real source: its slot, the slot audit's kind, the title
/// texture's format and size, the hash its last detiling took, and whether
/// the card writes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Source {
    pub(super) slot: u32,
    pub(super) kind: &'static str,
    pub(super) format: u32,
    pub(super) w: u64,
    pub(super) h: u32,
    pub(super) detiled: Option<u64>,
    pub(super) gpu: bool,
}

/// A target the registry knows.
struct Written {
    last: u64,
    writers: VecDeque<Writer>,
}

/// By title address: targets that are not screen-sized and their last
/// writers.
static REGISTRY: LazyLock<Mutex<HashMap<u64, Written>>> = LazyLock::new(Mutex::default);

/// The registry's last writers of the texture at title address `addr`,
/// oldest first.
fn writers_of(addr: u64) -> Vec<Writer> {
    lock(&REGISTRY).get(&addr).map(|w| w.writers.iter().cloned().collect()).unwrap_or_default()
}

/// Notes `writer` as the last of the target at `addr`: counted with the last
/// writer when it is the same frame and shaders (a bake's sources and the
/// constants of later draws of a row are not looked at again), else added,
/// the oldest of [`WRITERS_MOST`] let go; a new target when the registry is
/// full lets go the one written longest ago. Pure on `map`, for testing.
fn note_in(map: &mut HashMap<u64, Written>, addr: u64, writer: &Writer) {
    if !map.contains_key(&addr) && map.len() >= REGISTRY_MOST {
        if let Some((&old, _)) = map.iter().min_by_key(|(_, w)| w.last) {
            map.remove(&old);
        }
    }
    let w = map.entry(addr).or_insert_with(|| Written { last: 0, writers: VecDeque::new() });
    w.last = writer.frame;
    match w.writers.back_mut() {
        Some(last) if last.frame == writer.frame && last.vs == writer.vs && last.ps == writer.ps => {
            last.draws = last.draws.saturating_add(1);
        }
        _ => {
            if w.writers.len() >= WRITERS_MOST {
                w.writers.pop_front();
            }
            w.writers.push_back(writer.clone());
        }
    }
}

/// What [`State::input_words`] reads.
struct Inputs {
    words: Vec<u32>,
    /// Texture slots: (slot, handle, where found).
    slots: Vec<(u32, u64, String)>,
    candidates: Vec<(usize, u32)>,
}

impl State {
    /// The view heap bound now.
    fn view_heap(&self) -> Option<&'static crate::descriptor::Heap> {
        self.heaps.iter().filter(|&&h| h != 0).map(|&h| crate::descriptor::heap(h as This)).find(|h| !h.samplers())
    }

    // The two exact texture indices in PS_DeferredTextured's material record,
    // not the unrelated words that happen to name textures in the small-buffer scan.
    fn porch_sample_slots(&self, p: &HostPipeline, heap: &crate::descriptor::Heap) -> Option<[(u32, u64, String); 2]> {
        if !std::env::var_os("VICTORY_TRACE_PORCH_SAMPLE").is_some_and(|v| v == "1") {
            return None;
        }
        let stage = p.stages.iter().find(|s| s.shader.base_hash() == "43e24028d4a1faef")?;
        let u = stage.translated().host.user_data.iter().find(|u| u.index == 14)?;
        let at = u64::from(self.user_value(false, u.slot, u.root, u.dword));
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let view = crate::descriptor::view(*table + 688 * 4)?;
        let (base, len) = crate::descriptor::host::buffer_range(&view)?;
        if at + 8 > len {
            return None;
        }
        let w = bake_sources::words_at(base + at, 8)?;
        let entry = |word: usize, pc: u32| Some((w[word], heap.handle(w[word])?, format!("PS sample {pc:#x}, material {at:#x}+{:#x}", word * 4)));
        // Native 0x00dc selects the parameters at +4; 0x00d4 selects the base texture at +0.
        Some([entry(1, 0x410)?, entry(0, 0x46c)?])
    }

    /// The words of the small buffers (2 KiB or less) and constant views the
    /// stages of `p` read through tables, of the root constants and of the
    /// first 512 bytes of each root view; the texture slots its tables name;
    /// and the words among them that name a texture view in `heap` (the
    /// bake's candidate scan, `bake_sources`).
    fn input_words(&self, p: &HostPipeline, heap: &crate::descriptor::Heap) -> Inputs {
        let roots = self.roots_ref(p.compute);
        let mut words: Vec<u32> = Vec::new();
        let mut parts: Vec<(usize, String)> = Vec::new();
        let mut slots: Vec<(u32, u64, String)> = Vec::new();
        if let Some(exact) = self.porch_sample_slots(p, heap) {
            slots.extend(exact);
        }
        for stage in &p.stages {
            let t = stage.translated();
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                let Some(view) = crate::descriptor::view(handle) else {
                    continue;
                };
                let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
                let range = match &view {
                    View::Constant(address, size) => Some((*address, u64::from(*size))),
                    other => crate::descriptor::host::buffer_range(other),
                };
                match range {
                    Some((address, len)) if len <= SMALL => {
                        if let Some(w) = bake_sources::words_at(address, len) {
                            parts.push((words.len(), label));
                            words.extend(w);
                        }
                    }
                    Some(_) => {}
                    None if crate::descriptor::host::is_texture_view(&view) => {
                        if let Some(index) = heap.index(handle)
                            && !slots.iter().any(|s| s.0 == index)
                        {
                            slots.push((index, handle, format!("table {label}")));
                        }
                    }
                    None => {}
                }
            }
        }
        for (i, root) in roots.iter().enumerate() {
            match root {
                Root::Constants(c) => {
                    parts.push((words.len(), format!("root{i} constants")));
                    words.extend_from_slice(c);
                }
                Root::View(address) if *address != 0 => {
                    if let Some(w) = bake_sources::words_at(*address, ROOT_VIEW) {
                        parts.push((words.len(), format!("root{i} view")));
                        words.extend(w);
                    }
                }
                _ => {}
            }
        }
        let names = |w: u32| {
            heap.handle(w).and_then(crate::descriptor::view).as_ref().is_some_and(crate::descriptor::host::is_texture_view)
        };
        let candidates = bake_sources::slot_candidates(&words, names);
        for &(at, index) in &candidates {
            if slots.iter().any(|s| s.0 == index) {
                continue;
            }
            let Some(handle) = heap.handle(index) else {
                continue;
            };
            let (start, label) = parts.iter().rev().find(|p| p.0 <= at).map_or((0, "?"), |p| (p.0, p.1.as_str()));
            slots.push((index, handle, format!("word {label}+{:#x}", (at - start) * 4)));
        }
        Inputs { words, slots, candidates }
    }

    /// `VICTORY_FRAME_DUMP` (from the start): this draw of `p` as the last
    /// writer of each of its targets that is not screen-sized.
    fn note_writers(&self, p: &HostPipeline) {
        if p.compute || self.targets.is_empty() {
            return;
        }
        let screen = screen();
        let addrs: Vec<u64> = self
            .targets
            .iter()
            .filter_map(|&t| {
                let (w, addr, _) = crate::resource::audit_texture(t as This)?;
                let size = (u64::from(w[4]) | u64::from(w[5]) << 32, w[6]);
                (!screen_sized(size, screen)).then_some(addr)
            })
            .collect();
        if addrs.is_empty() {
            return;
        }
        let frame = crate::queue::presented() + 1;
        let (vs, ps, _) = shaders(p);
        let bake = is_bake(p);
        // A row of draws of the same shaders in a frame: counted only.
        {
            let mut map = lock(&REGISTRY);
            let repeat = !bake
                && addrs.iter().all(|a| {
                    map.get(a).and_then(|w| w.writers.back()).is_some_and(|l| l.frame == frame && l.vs == vs && l.ps == ps)
                });
            if repeat {
                let writer = Writer { frame, vs, ps, slots: Vec::new(), constants: 0, bake, draws: 1, sources: Vec::new() };
                for &a in &addrs {
                    note_in(&mut map, a, &writer);
                }
                return;
            }
        }
        let mut writer = Writer { frame, vs, ps, slots: Vec::new(), constants: 0, bake, draws: 1, sources: Vec::new() };
        if let Some(heap) = self.view_heap()
            && !writer.ps.is_empty()
        {
            let inputs = self.input_words(p, heap);
            writer.constants = words_hash(&inputs.words);
            writer.slots = inputs.slots.iter().map(|s| s.0).collect();
            if bake && let Some(host) = heap.host() {
                let pairs: Vec<(u32, u64)> = inputs.slots.iter().map(|s| (s.0, s.1)).collect();
                for (&(slot, _), seen) in pairs.iter().zip(host.slot_audit(&pairs)) {
                    if !seen.real() {
                        continue;
                    }
                    writer.sources.push(Source {
                        slot,
                        kind: seen.kind.name(),
                        format: seen.format,
                        w: seen.width,
                        h: seen.height,
                        detiled: (seen.resource != 0).then(|| crate::texexact::record(seen.resource)).flatten().map(|r| r.hash),
                        gpu: super::bake_fresh::gpu_written(seen.resource),
                    });
                }
            }
        }
        let mut map = lock(&REGISTRY);
        for &a in &addrs {
            note_in(&mut map, a, &writer);
        }
    }

    /// A record of this draw of `p` (none: dropped before its pipeline was
    /// known) in `list`.
    fn record_base(&self, list: &HostList, p: Option<&HostPipeline>, kind: &'static str, counts: [u32; 3], frame: u64) -> Record {
        let compute = p.is_some_and(|p| p.compute);
        let (vs, ps, cs) = p.map(shaders).unwrap_or_default();
        Record {
            seq: SEQ.fetch_add(1, Relaxed),
            frame,
            list: bake_uploads::list_key(list),
            ordinal: 0,
            order: None,
            kind,
            vs,
            ps,
            cs,
            state: p.map(|p| p.state.clone()).unwrap_or_default(),
            targets: if compute { Vec::new() } else { self.targets.iter().filter_map(|&t| target(t, false)).collect() },
            depth: (!compute && self.depth != 0).then(|| target(self.depth, false)).flatten(),
            counts,
            args: None,
            words: Vec::new(),
            word_slots: Vec::new(),
            slots: Vec::new(),
            bake: p.is_some_and(is_bake),
            pick: if compute { Pick::Dispatch } else { Pick::Off },
            query: None,
            quiet: false,
            abandoned: false,
            area: None,
            boxes: Vec::new(),
        }
    }

    /// The frame being recorded, if listed and the dump is armed.
    fn armed_frame() -> Option<u64> {
        if !ARMED.load(Relaxed) {
            return None;
        }
        let frame = crate::queue::presented() + 1;
        listed(frame).then_some(frame)
    }

    /// Whether this draw is probed: its box, or why not.
    fn pick_for(&self, p: &HostPipeline, r: &mut Record) -> Pick {
        let Some(pixel) = live_pixel(r.frame).or(asked().pixel) else {
            return Pick::Unprobed("no pixel asked");
        };
        let Some(size) = r.targets.first().or(r.depth.as_ref()).map(|t| (t.w, t.h)) else {
            return Pick::Off;
        };
        let screen = screen();
        let picture = pixel.picture.unwrap_or(if screen.0 > 0 { ((screen.0 / 2).max(1), (screen.1 / 2).max(1)) } else { (1920, 1080) });
        let viewport = self.viewports.first().map(|v| (v.TopLeftX, v.TopLeftY, v.Width, v.Height));
        let Some(area) = pixel_box((pixel.x, pixel.y), picture, size, viewport, screen.0) else {
            return Pick::Off;
        };
        if self.scissors.is_empty() {
            return Pick::Unprobed("no scissor set");
        }
        let widened = super::scissor_test();
        let boxes: Vec<RECT> = self.scissors.iter().map(|s| cut(area, (!widened).then_some(*s))).collect();
        if boxes.iter().all(empty) {
            return Pick::Off;
        }
        r.area = Some(area);
        r.boxes = boxes;
        if super::mesh_test() == 2 {
            return Pick::Unprobed("VICTORY_MESH_TEST=scissor");
        }
        // A draw whose stencil test writes (or whose state does not say) is
        // probed with a pipeline like its own that writes nothing.
        r.quiet = stencil_writes(&p.state) != Some(false);
        Pick::Probed
    }

    /// `VICTORY_FRAME_DUMP`, at a draw prepared in `list` and about to be
    /// recorded (`kind`, `counts`): its writers noted; in a listed frame its
    /// record, and if it covers the pixel `draw` (the same draw) recorded
    /// first under the box inside a query of ours.
    pub(super) fn dump_draw(&self, list: &HostList, kind: &'static str, counts: [u32; 3], draw: impl FnOnce(&ID3D12GraphicsCommandList)) {
        self.dump_draw_args(list, kind, counts, None, draw);
    }

    /// [`Self::dump_draw`] for an indirect draw whose records the card reads
    /// from `args` (the buffer and the offset of the first record): in a
    /// listed frame the first record's first three words are copied into a
    /// buffer of ours, and given as its counts at the finalization.
    pub(super) fn dump_draw_args(
        &self,
        list: &HostList,
        kind: &'static str,
        counts: [u32; 3],
        args: Option<(&ID3D12Resource, u64)>,
        draw: impl FnOnce(&ID3D12GraphicsCommandList),
    ) {
        if records::on() {
            self.record_draw(list, kind, counts, true);
        }
        if !on() {
            return;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This);
        if let Some(p) = p {
            self.note_writers(p);
        }
        let (Some(frame), Some(p)) = (Self::armed_frame(), p) else {
            return;
        };
        let mut r = self.record_base(list, Some(p), kind, counts, frame);
        r.args = args.and_then(|(buffer, at)| read_args(list, buffer, at));
        r.pick = self.pick_for(p, &mut r);
        if r.pick == Pick::Probed {
            let quiet = if r.quiet { quiet_for(self.pipeline as This, p) } else { None };
            match (take_query(frame), query_heap()) {
                _ if r.quiet && quiet.is_none() => {
                    r.pick = Pick::Unprobed("its stencil test writes and no pipeline that writes nothing could be made");
                }
                (Ok(q), Some(heap)) => {
                    r.query = Some(q);
                    self.dump_inputs(p, &mut r);
                    self.probe(list, heap, q, &r.boxes, (quiet.as_ref(), p), draw);
                }
                (Err(why), _) => r.pick = Pick::Unprobed(why),
                (_, None) => r.pick = Pick::Unprobed("no query heap"),
            }
        }
        push(r);
    }

    /// An indirect draw recorded in parts, which is not drawn twice.
    pub(super) fn dump_unprobed(&self, list: &HostList, kind: &'static str, why: &'static str) {
        if records::on() {
            self.record_draw(list, kind, [0; 3], true);
        }
        if !on() {
            return;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This);
        if let Some(p) = p {
            self.note_writers(p);
        }
        let (Some(frame), Some(p)) = (Self::armed_frame(), p) else {
            return;
        };
        let mut r = self.record_base(list, Some(p), kind, [0; 3], frame);
        if self.pick_for(p, &mut r) != Pick::Off {
            r.pick = Pick::Unprobed(why);
        }
        push(r);
    }

    /// A dispatch of a listed frame, recorded in `list`.
    pub(super) fn dump_dispatch(&self, list: &HostList, kind: &'static str, groups: [u32; 3]) {
        let Some(frame) = on().then(Self::armed_frame).flatten() else {
            return;
        };
        let p = crate::pipeline::host_pipeline(self.pipeline as This);
        push(self.record_base(list, p, kind, groups, frame));
    }

    /// A draw of a listed frame that was not recorded on the host.
    pub(super) fn dump_dropped(&self, list: &HostList, kind: &'static str, counts: [u32; 3]) {
        if records::on() {
            self.record_draw(list, kind, counts, false);
        }
        let Some(frame) = on().then(Self::armed_frame).flatten() else {
            return;
        };
        let p = crate::pipeline::host_pipeline(self.pipeline as This);
        let mut r = self.record_base(list, p, kind, counts, frame);
        r.pick = Pick::Dropped;
        push(r);
    }

    /// A probed draw's inputs at record time, and its targets' host copies
    /// held.
    fn dump_inputs(&self, p: &HostPipeline, r: &mut Record) {
        for t in r.targets.iter_mut().chain(r.depth.as_mut()) {
            t.copy = crate::resource::host_copy(t.this as This);
        }
        let Some(heap) = self.view_heap() else {
            return;
        };
        let inputs = self.input_words(p, heap);
        let pairs: Vec<(u32, u64)> = inputs.slots.iter().map(|s| (s.0, s.1)).collect();
        let seen = heap.host().map(|h| h.slot_audit(&pairs)).unwrap_or_default();
        r.slots = inputs
            .slots
            .into_iter()
            .enumerate()
            .map(|(i, (slot, handle, source))| SlotRec { slot, handle, source, record: seen.get(i).copied(), sync: None, shown: None })
            .collect();
        r.words = inputs.words;
        r.word_slots = inputs.candidates;
    }

    /// `draw` recorded under `boxes` inside our query `q` (with `quiet`, the
    /// pipeline like `p`'s that writes nothing, if given: `p`'s again after);
    /// then the title's scissors again (widened as `State::set_scissors`
    /// widens them).
    fn probe(
        &self,
        list: &HostList,
        heap: &ID3D12QueryHeap,
        q: u32,
        boxes: &[RECT],
        (quiet, p): (Option<&ID3D12PipelineState>, &HostPipeline),
        draw: impl FnOnce(&ID3D12GraphicsCommandList),
    ) {
        let l = &list.list;
        // SAFETY: an open list with everything set for the draw; our heap; a
        // pipeline of the same root signature, kept for the run.
        unsafe {
            if let Some(quiet) = quiet {
                l.SetPipelineState(quiet);
            }
            l.BeginQuery(heap, D3D12_QUERY_TYPE_OCCLUSION, q);
            l.RSSetScissorRects(boxes);
        }
        draw(l);
        // SAFETY: as above; the query begun above; the draw's own pipeline.
        unsafe {
            l.EndQuery(heap, D3D12_QUERY_TYPE_OCCLUSION, q);
            if quiet.is_some() {
                l.SetPipelineState(&p.pso);
            }
        }
        if super::scissor_test() {
            let full = RECT { left: 0, top: 0, right: 16384, bottom: 16384 };
            super::scissors(list, &vec![full; self.scissors.len()]);
        } else {
            super::scissors(list, &self.scissors);
        }
    }
}

/// A record waits for its list's submission.
fn push(r: Record) {
    lock(&PENDING).entry(r.list).or_default().push(r);
    ANY_PENDING.store(true, Relaxed);
}

/// The hash of `words` as little-endian bytes (0 for none).
fn words_hash(words: &[u32]) -> u64 {
    if words.is_empty() {
        return 0;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    crate::texexact::h64(&blake3::hash(&bytes))
}

/// After the heap sync of a submission (`crate::host`, beside
/// `crate::draw::slot_audit::submitted`): the records of its lists take their
/// place in submission order, and the probed ones look at their slots again.
pub(crate) fn submitted(runs: &[&HostList]) {
    records::submitted(runs);
    if !ANY_PENDING.load(Relaxed) || !on() {
        return;
    }
    let mut taken: Vec<Record> = Vec::new();
    {
        let mut pending = lock(&PENDING);
        for list in runs {
            if let Some(v) = pending.remove(&bake_uploads::list_key(list)) {
                taken.extend(v);
            }
        }
        ANY_PENDING.store(!pending.is_empty(), Relaxed);
    }
    if taken.is_empty() {
        return;
    }
    let mut ordinals: HashMap<usize, u64> = HashMap::new();
    for r in &mut taken {
        let n = ordinals.entry(r.list).or_default();
        r.ordinal = *n;
        *n += 1;
        r.order = Some(ORDER.fetch_add(1, Relaxed));
        if r.pick != Pick::Probed || r.slots.is_empty() {
            continue;
        }
        let Some(host) = crate::descriptor::host_heap_at(r.slots[0].handle) else {
            continue;
        };
        let pairs: Vec<(u32, u64)> = r.slots.iter().map(|s| (s.slot, s.handle)).collect();
        #[cfg(feature = "diagnostics")]
        let live_inputs = live_ps(r.frame).is_some_and(|ps| r.ps.starts_with(ps.as_ref()));
        for (s, after) in r.slots.iter_mut().zip(host.slot_audit(&pairs)) {
            s.sync = Some(after);
            s.shown = host.slot_shown(s.slot);
            #[cfg(feature = "diagnostics")]
            if s.source.starts_with("PS sample ") || (live_inputs && after.real() && s.shown.is_none()) {
                use std::fmt::Write as _;
                let _ = write!(s.source, "; submit queue: {}", host.texture_slot_state(s.slot, crate::frame::current()));
                if live_inputs && s.shown.is_none() {
                    let copy = match crate::resource::copy_state(after.resource as This) {
                        Some((2, _, _)) => "exists",
                        Some((1, _, _)) => "evicted",
                        Some(_) => "not made",
                        None => "no texture object",
                    };
                    let _ = write!(s.source, "; submit host copy: {copy}");
                }
                if s.shown.is_none() && let Some(View::Placed(false, resource, desc)) = crate::descriptor::view(s.handle) {
                    let addr = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    if let Some(len) = crate::resource::placed_bytes(&resource) {
                        let mapped = crate::texture::mapped_bytes(addr as *const u8, len as usize);
                        let _ = write!(s.source, "; guest placement {addr:#x}: {mapped}/{len} bytes mapped");
                    }
                }
            }
        }
    }
    lock(&SUBMITTED).extend(taken);
}

/// At the reset of `list` (`HostList::reset`): records still waiting for its
/// submission belong to a recording that was never submitted (their queries
/// never ran): kept as abandoned.
pub(crate) fn reset(list: &HostList) {
    records::reset(list);
    if !ANY_PENDING.load(Relaxed) {
        return;
    }
    let taken = {
        let mut pending = lock(&PENDING);
        let taken = pending.remove(&bake_uploads::list_key(list));
        ANY_PENDING.store(!pending.is_empty(), Relaxed);
        taken
    };
    if let Some(mut v) = taken {
        for r in &mut v {
            r.abandoned = true;
        }
        lock(&SUBMITTED).extend(v);
    }
}

/// Records of frame `frame` still waiting for their list's submission.
fn pending_of(frame: u64) -> usize {
    lock(&PENDING).values().map(|v| v.iter().filter(|r| r.frame == frame).count()).sum()
}

/// At the present of presented frame `frame` (`crate::queue`), of title
/// texture `shown` (its size is the screen's): a listed frame is dumped; the
/// dump is armed for the next listed frames.
pub(crate) fn presented(frame: u64, shown: Option<This>) {
    records::presented(frame);
    if !on() {
        return;
    }
    if let Some(texture) = shown.and_then(crate::resource::host_resource) {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        SCREEN.store(d.Width << 32 | u64::from(d.Height), Relaxed);
    }
    // A listed frame (or one a first bind armed) is finalized once every
    // list recorded in it has been submitted (the title submits a frame's
    // lists after its present), at the latest [`WAIT_PRESENTS`] presents on;
    // the dump's own submission then settles them all before its queries
    // are resolved.
    if listed(frame) {
        lock(&DUE).push((frame, 0));
    }
    let due: Vec<(u64, u32)> = lock(&DUE).clone();
    for (f, waited) in due {
        let left = pending_of(f);
        if left == 0 || waited >= WAIT_PRESENTS {
            lock(&DUE).retain(|d| d.0 != f);
            dump(f, frame, left);
            free_queries(f);
            if f == LIVE_FRAME.load(Relaxed) {
                LIVE_FRAME.store(0, Relaxed);
                *lock(&LIVE_PICK) = None;
            }
        } else {
            for d in lock(&DUE).iter_mut().filter(|d| d.0 == f) {
                d.1 += 1;
            }
        }
    }
    let after = frame + 2;
    if let Some(path) = &asked().request {
        take_live_request(path, after);
    }
    let armed = listed(frame + 1) || listed(after);
    if armed && !ARMED.swap(armed, Relaxed) {
        tracing::info!(frame, "frame dump: armed (the listed frame comes within two presents)");
    } else if !armed {
        ARMED.store(false, Relaxed);
    }
}

/// What was left to commit, in bytes.
fn commit_free() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    m.ullAvailPageFile
}

/// A readback buffer of `bytes`, in the copy-destination state.
fn readback_buffer(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut buffer) }
        .ok()?;
    buffer
}

/// An indirect draw's first record copied into a buffer of ours
/// ([`read_args`]).
struct ArgsRead(ID3D12Resource);

// SAFETY: D3D12 objects are free-threaded; the buffer is only mapped at the
// finalization, after the lists that write it ran.
unsafe impl Send for ArgsRead {}

/// Records in `list`, before the draw, a copy of the first three words of
/// the record at `at` of `args` into a readback buffer of ours: only when
/// `args` is the list's clamp scratch, readable as arguments (a clamp in
/// this list wrote it, `HostList::indirect_state`), so it is moved to the
/// copy source state and back with nothing else between.
fn read_args(list: &HostList, args: &ID3D12Resource, at: u64) -> Option<ArgsRead> {
    let readable = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
    if list.indirect_state(args) != readable {
        return None;
    }
    // SAFETY: a live resource.
    let width = unsafe { args.GetDesc() }.Width;
    if at.checked_add(12)? > width {
        return None;
    }
    let host = crate::host::host()?;
    let buffer = readback_buffer(&host.device, 256)?;
    let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: an open list; the scratch buffer is readable as arguments
    // (checked above), moved to the copy source state for the copy and back;
    // 12 bytes inside it into our buffer.
    unsafe {
        list.list.ResourceBarrier(&[crate::host::transition(args, readable, source)]);
        list.list.CopyBufferRegion(&buffer, 0, args, at, 12);
        list.list.ResourceBarrier(&[crate::host::transition(args, source, readable)]);
    }
    Some(ArgsRead(buffer))
}

/// The words [`read_args`] copied, for the records whose lists were
/// submitted (and not reset), by `seq`: after a list of ours ran on the
/// queue and was waited for, so the lists submitted before it ran.
fn read_args_back(records: &[Record]) -> HashMap<u64, [u32; 3]> {
    let mut out = HashMap::new();
    let wanted: Vec<&Record> = records.iter().filter(|r| r.args.is_some() && r.order.is_some() && !r.abandoned).collect();
    if wanted.is_empty() {
        return out;
    }
    let Some(host) = crate::host::host() else {
        return out;
    };
    let Ok(list) = host.new_list() else {
        return out;
    };
    list.close();
    host.execute(&[&list]);
    for r in wanted {
        let Some(ArgsRead(buffer)) = &r.args else { continue };
        let mut data = std::ptr::null_mut();
        // SAFETY: the list that wrote it ran (above); 12 bytes mapped.
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
                continue;
            }
            let w = std::slice::from_raw_parts(data.cast::<u32>(), 3);
            out.insert(r.seq, [w[0], w[1], w[2]]);
            buffer.Unmap(0, None);
        }
    }
    out
}

/// The sample counts of the queries of `records` (submitted already), by
/// query: resolved in a list of ours at the present, waited for.
fn resolve(records: &[Record], frame: u64) -> HashMap<u32, u64> {
    let mut out = HashMap::new();
    let mut used: Vec<u32> = records.iter().filter(|r| !r.abandoned).filter_map(|r| r.query).collect();
    used.sort_unstable();
    used.dedup();
    let base = slot_of(frame) as u32 * PER_SLOT;
    let (Some(host), Some(heap)) = (crate::host::host(), query_heap()) else {
        return out;
    };
    if used.is_empty() {
        return out;
    }
    let Some(buffer) = readback_buffer(&host.device, u64::from(PER_SLOT) * 8) else {
        return out;
    };
    let Ok(list) = host.new_list() else {
        return out;
    };
    let mut i = 0;
    while i < used.len() {
        let start = used[i];
        let mut end = start + 1;
        i += 1;
        while i < used.len() && used[i] == end {
            end += 1;
            i += 1;
        }
        // SAFETY: an open list of ours; queries of our heap that lists the
        // card has run (or runs before this one) ended; our buffer.
        unsafe {
            list.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_OCCLUSION, start, end - start, &buffer, u64::from(start - base) * 8)
        };
    }
    list.close();
    host.execute(&[&list]);
    let mut data = std::ptr::null_mut();
    // SAFETY: the list ran (the submission is waited for); the mapping spans
    // the buffer, `PER_SLOT` results of 8 bytes.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return out;
        }
        let results = std::slice::from_raw_parts(data.cast::<u64>(), PER_SLOT as usize);
        for q in used {
            if let Some(&n) = results.get((q - base) as usize) {
                out.insert(q, n);
            }
        }
        buffer.Unmap(0, None);
    }
    out
}

/// A host texture the dump reads back, and why.
struct Wanted {
    copy: Arc<crate::resource::HostTexture>,
    /// 0: a texture a passer samples that is not screen-sized; 1: a passer's
    /// target; 2: a screen-sized texture a passer samples. Then the later
    /// passers first.
    class: u8,
    order: u64,
    name: write::Name,
}

/// Reads back `wanted` (by key: the host texture) in order of class until
/// `budget`, in batches of [`BATCH`] bytes, each waited for: the reads, the
/// place of each key among them, the bytes, and how many were left out.
fn read_back(mut wanted: Vec<(usize, Wanted)>, budget: u64) -> (Vec<write::Readback>, HashMap<usize, usize>, u64, usize) {
    let mut reads = Vec::new();
    let mut at = HashMap::new();
    let (mut bytes, mut over) = (0u64, 0usize);
    let Some(host) = crate::host::host() else {
        return (reads, at, bytes, wanted.len());
    };
    wanted.sort_by_key(|(_, w)| (w.class, std::cmp::Reverse(w.order)));
    let mut list: Option<HostList> = None;
    let mut batch = 0u64;
    let flush = |list: &mut Option<HostList>, batch: &mut u64| {
        if let Some(l) = list.take() {
            l.close();
            host.execute(&[&l]);
        }
        *batch = 0;
    };
    for (key, w) in wanted {
        if at.contains_key(&key) {
            continue;
        }
        let texture = &w.copy.texture;
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            continue;
        }
        let mips = u32::from(d.MipLevels.max(1));
        let array = u32::from(d.DepthOrArraySize.max(1));
        let n = (mips * array) as usize;
        let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
        let mut rows = vec![0u32; n];
        let mut sizes = vec![0u64; n];
        let mut total = 0u64;
        // SAFETY: a description of a live texture; outputs for `n` subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                &d,
                0,
                n as u32,
                0,
                Some(fps.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                Some(sizes.as_mut_ptr()),
                Some(&mut total),
            );
        }
        if total == 0 || total == u64::MAX || bytes + total > budget {
            over += 1;
            continue;
        }
        let Some(buffer) = readback_buffer(&host.device, total) else {
            over += 1;
            continue;
        };
        if list.is_none() {
            match host.new_list() {
                Ok(l) => list = Some(l),
                Err(_) => break,
            }
        }
        let Some(l) = list.as_ref() else { break };
        let state = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, w.copy.state.load(Relaxed)) as i32);
        let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
        // SAFETY: an open list of ours, a live texture moved to the copy
        // source state and back, and our buffer laid out by the footprints.
        unsafe {
            if state != source {
                l.list.ResourceBarrier(&[crate::host::transition(texture, state, source)]);
            }
            for (i, fp) in fps.iter().enumerate() {
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&buffer),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
                };
                l.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            }
            if state != source {
                l.list.ResourceBarrier(&[crate::host::transition(texture, source, state)]);
            }
        }
        let subs = fps
            .iter()
            .zip(&rows)
            .zip(&sizes)
            .map(|((fp, &rows), &row)| write::Sub {
                offset: fp.Offset,
                pitch: u64::from(fp.Footprint.RowPitch),
                rows,
                row,
                depth: fp.Footprint.Depth.max(1),
            })
            .collect();
        at.insert(key, reads.len());
        reads.push(write::Readback {
            buffer,
            subs,
            // (The first subresource's format: a depth-stencil texture's
            // first plane, as it was copied.)
            format: fps[0].Footprint.Format.0 as u32,
            width: d.Width as u32,
            height: d.Height,
            mips,
            name: w.name,
        });
        bytes += total;
        batch += total;
        if batch >= BATCH {
            flush(&mut list, &mut batch);
        }
    }
    flush(&mut list, &mut batch);
    (reads, at, bytes, over)
}

/// Title texture `resource`'s title memory (address, bytes): its last
/// detiling's, else its layout's.
fn memory_range(resource: usize) -> Option<(u64, u64)> {
    if let Some(r) = crate::texexact::record(resource) {
        return Some((r.at, r.len));
    }
    let (at, desc) = crate::resource::texture_memory(resource as This)?;
    let t = crate::resource::texture_layout(&desc)?;
    Some((at as u64, t.planes.first()?.layout.size)).filter(|r| r.1 > 0)
}

/// The dump of presented frame `frame`, at the present of frame `finalized`: every
/// list recorded in it submitted, or `left` records' lists not submitted
/// after [`WAIT_PRESENTS`] presents.
fn dump(frame: u64, finalized: u64, left: usize) {
    let began = Instant::now();
    // This frame's records (older ones, of frames not dumped, let go).
    let mut sent: Vec<Record> = {
        let mut s = lock(&SUBMITTED);
        let all = std::mem::take(&mut *s);
        let (mine, rest): (Vec<Record>, Vec<Record>) = all.into_iter().filter(|r| r.frame >= frame).partition(|r| r.frame == frame);
        *s = rest;
        mine
    };
    let unsent: Vec<Record> = {
        let mut p = lock(&PENDING);
        let mut out = Vec::new();
        for v in p.values_mut() {
            let all = std::mem::take(v);
            let (mine, rest): (Vec<Record>, Vec<Record>) = all.into_iter().filter(|r| r.frame >= frame).partition(|r| r.frame == frame);
            *v = rest;
            out.extend(mine);
        }
        p.retain(|_, v| !v.is_empty());
        ANY_PENDING.store(!p.is_empty(), Relaxed);
        out
    };
    sent.sort_by_key(|r| r.order);
    let samples = resolve(&sent, frame);
    let args_read = read_args_back(&sent);
    let passer = |r: &Record| !r.abandoned && r.query.and_then(|q| samples.get(&q)).is_some_and(|&n| n > 0);
    let screen = screen();
    // The passers' textures: facts, title hashes, and what to read back.
    let mut wanted: Vec<(usize, Wanted)> = Vec::new();
    let mut title_hashes: HashMap<usize, Option<u64>> = HashMap::new();
    let mut hashed = 0u64;
    let mut draws: Vec<write::OutDraw> = Vec::new();
    let mut slot_keys: Vec<Vec<Option<usize>>> = Vec::new();
    let mut target_keys: Vec<Vec<Option<usize>>> = Vec::new();
    let live_ps = live_ps(frame);
    for r in sent.iter().chain(&unsent) {
        let is_passer = passer(r);
        let keep_inputs = is_passer
            || r.pick == Pick::Probed
                && r.order.is_some()
                && !r.abandoned
                && live_ps.as_deref().is_some_and(|ps| r.ps.starts_with(ps));
        let order = r.order.unwrap_or(0);
        let mut slots = Vec::new();
        let mut keys = Vec::new();
        if keep_inputs {
            for s in &r.slots {
                let seen = s.sync.or(s.record);
                let resource = s.sync.filter(|a| a.resource != 0).or(s.record).map_or(0, |a| a.resource);
                let real = seen.is_some_and(|a| a.real());
                if !is_passer && !real {
                    continue;
                }
                let audit = (resource != 0).then(|| crate::resource::audit_texture(resource as This)).flatten();
                let mips = audit.as_ref().map_or(0, |a| (a.0[7] >> 16).max(1));
                let gpu = super::bake_fresh::gpu_written(resource);
                let size = seen.map_or((0, 0), |a| (a.width, a.height));
                let title_hash = if is_passer && real && !gpu && resource != 0 {
                    *title_hashes.entry(resource).or_insert_with(|| {
                        let (at, len) = memory_range(resource)?;
                        hashed += len;
                        Some(crate::texexact::memory_hash(at, len).0)
                    })
                } else {
                    None
                };
                let expected = audit.as_ref().and_then(|a| a.2.clone());
                let host_of = match (&expected, &s.shown) {
                    (None, _) => "none (no host copy made)",
                    (Some(e), Some(shown)) if e != shown => "the texture's own host copy (the slot shows another resource)",
                    (Some(_), Some(_)) => "shown",
                    (Some(_), None) => "the texture's own host copy (the slot keeps no resource)",
                };
                let expected = expected.filter(|_| is_passer);
                let key = expected.as_ref().and_then(|e| {
                    let copy = crate::resource::host_copy(resource as This)?;
                    let key = e.as_raw() as usize;
                    let class = if screen_sized(size, screen) { 2 } else { 0 };
                    wanted.push((key, Wanted { copy, class, order, name: write::Name::Texture }));
                    Some(key)
                });
                keys.push(key);
                slots.push(write::OutSlot {
                    slot: s.slot,
                    source: s.source.clone(),
                    kind_record: s.record.map(|a| a.kind.name()),
                    kind_sync: s.sync.map(|a| a.kind.name()),
                    real,
                    addr: seen.map_or(0, |a| a.address),
                    format: seen.map_or(0, |a| a.format),
                    w: size.0,
                    h: size.1,
                    mips,
                    title_hash,
                    detiled_hash: (resource != 0).then(|| crate::texexact::record(resource)).flatten().map(|r| r.hash),
                    gpu_written: gpu,
                    writers: if gpu && real { writers_of(seen.map_or(0, |a| a.address)) } else { Vec::new() },
                    read: None,
                    host_of,
                });
            }
        }
        let mut tkeys = Vec::new();
        let out_target = |t: &Target, tkeys: &mut Vec<Option<usize>>, wanted: &mut Vec<(usize, Wanted)>| {
            let key = (is_passer).then(|| t.copy.clone()).flatten().map(|copy| {
                let key = copy.texture.as_raw() as usize;
                wanted.push((key, Wanted { copy, class: 1, order, name: write::Name::Target { order, addr: t.addr } }));
                key
            });
            tkeys.push(key);
            write::OutTarget { addr: t.addr, format: t.format, w: t.w, h: t.h, read: None }
        };
        let targets: Vec<write::OutTarget> = r.targets.iter().map(|t| out_target(t, &mut tkeys, &mut wanted)).collect();
        let depth = r.depth.as_ref().map(|t| out_target(t, &mut tkeys, &mut wanted));
        let samples_of = r.query.and_then(|q| samples.get(&q).copied());
        let pick = match r.pick {
            Pick::Probed if r.abandoned => "probed: its list was reset before its submission".to_owned(),
            Pick::Probed if r.order.is_none() => "probed: its list not submitted by the finalization".to_owned(),
            Pick::Probed => match samples_of {
                Some(n) if n > 0 => "passed".to_owned(),
                Some(_) => "failed".to_owned(),
                None => "not resolved".to_owned(),
            },
            Pick::Off => "off".to_owned(),
            Pick::Unprobed(why) => format!("unprobed: {why}"),
            Pick::Dispatch => "dispatch".to_owned(),
            Pick::Dropped => "dropped".to_owned(),
        };
        draws.push(write::OutDraw {
            order: r.order,
            seq: r.seq,
            list: r.list,
            ordinal: r.ordinal,
            kind: r.kind,
            vs: r.vs.clone(),
            ps: r.ps.clone(),
            cs: r.cs.clone(),
            state: if is_passer { r.state.clone() } else { String::new() },
            targets,
            depth,
            counts: args_read.get(&r.seq).copied().unwrap_or(r.counts),
            words: if is_passer { r.words.clone() } else { Vec::new() },
            word_slots: if is_passer { r.word_slots.clone() } else { Vec::new() },
            pick,
            submitted: r.order.is_some() && !r.abandoned,
            probe: (r.pick == Pick::Probed).then_some(if r.quiet { "quiet" } else { "doubled" }),
            passer: is_passer,
            samples: samples_of,
            area: r.area.map(|a| [a.left, a.top, a.right, a.bottom]),
            bake: r.bake,
            sig: r.sig(),
            slots,
        });
        slot_keys.push(keys);
        target_keys.push(tkeys);
    }
    // The passers' targets are named after the last passer that wrote them
    // (they hold the frame's end).
    let mut last_order: HashMap<usize, u64> = HashMap::new();
    for (key, w) in &wanted {
        if w.class == 1 {
            let o = last_order.entry(*key).or_insert(w.order);
            *o = (*o).max(w.order);
        }
    }
    for (key, w) in &mut wanted {
        if let write::Name::Target { order, .. } = &mut w.name {
            *order = last_order.get(&*key).copied().unwrap_or(*order);
        }
    }
    let free = commit_free();
    let mut notes = vec![if left == 0 {
        format!("finalized at the present of frame {finalized}, once every list recorded in it was submitted")
    } else {
        format!(
            "finalized at the present of frame {finalized} with {left} records' lists still not submitted (after {WAIT_PRESENTS} presents)"
        )
    }];
    let (reads, at, bytes, over) = if free < COMMIT_FLOOR {
        let line = format!(
            "nothing read back: {:.1} GB left to commit, under 2 GB (title-memory hashes only)",
            free as f64 / f64::from(1u32 << 30)
        );
        tracing::warn!("frame dump at presented frame {frame}: {line}");
        notes.push(line);
        let n = wanted.len();
        (Vec::new(), HashMap::new(), 0, n)
    } else {
        read_back(wanted, asked().budget)
    };
    for ((d, keys), tkeys) in draws.iter_mut().zip(&slot_keys).zip(&target_keys) {
        for (s, k) in d.slots.iter_mut().zip(keys) {
            s.read = k.and_then(|k| at.get(&k).copied());
        }
        for (t, k) in d.targets.iter_mut().chain(d.depth.as_mut()).zip(tkeys) {
            t.read = k.and_then(|k| at.get(&k).copied());
        }
    }
    let count = |f: &dyn Fn(&Record) -> bool| sent.iter().chain(&unsent).filter(|r| f(r)).count();
    let mut why: HashMap<&'static str, usize> = HashMap::new();
    for r in sent.iter().chain(&unsent) {
        if let Pick::Unprobed(w) = r.pick {
            *why.entry(w).or_default() += 1;
        }
    }
    let mut unprobed_why: Vec<(String, usize)> = why.into_iter().map(|(w, n)| (w.to_owned(), n)).collect();
    unprobed_why.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let [made, refused, made_us] = QUIET_MADE.each_ref().map(|c| c.load(Relaxed));
    let summary = write::Summary {
        records: sent.len() + unsent.len(),
        dispatches: count(&|r| r.pick == Pick::Dispatch),
        dropped: count(&|r| r.pick == Pick::Dropped),
        probed: count(&|r| r.pick == Pick::Probed),
        probed_quiet: count(&|r| r.pick == Pick::Probed && r.quiet),
        unprobed: count(&|r| matches!(r.pick, Pick::Unprobed(_))),
        unprobed_why,
        quiet_pipelines: (made, refused, made_us / 1000),
        abandoned: count(&|r| r.abandoned),
        unsent: unsent.len(),
        passers: draws.iter().filter(|d| d.passer).count(),
        read_bytes: bytes,
        over_budget: over,
        title_hashed: hashed,
        budget: asked().budget,
    };
    let pixel = live_pixel(frame).or(asked().pixel);
    let picture = pixel.and_then(|p| p.picture).unwrap_or(if screen.0 > 0 { (screen.0 / 2, screen.1 / 2) } else { (1920, 1080) });
    let dir = asked().root.join(format!("dump-{}-{frame}", asked().tag));
    tracing::info!(
        "frame dump at presented frame {frame}, finalized at the present of frame {finalized}: {} records ({} probed, {} of them \
         with a pipeline that writes nothing; {} unprobed: {:?}; {} not submitted by the finalization, {} of lists reset \
         before their submission), {} passers; {:.1} MB read back ({} textures over the {} MB cap), {:.1} MB of title \
         memory hashed, in {:.0} ms; written on its own thread to {}",
        summary.records,
        summary.probed,
        summary.probed_quiet,
        summary.unprobed,
        summary.unprobed_why,
        summary.unsent,
        summary.abandoned,
        summary.passers,
        bytes as f64 / f64::from(1u32 << 20),
        over,
        asked().budget >> 20,
        hashed as f64 / f64::from(1u32 << 20),
        began.elapsed().as_secs_f64() * 1e3,
        dir.display()
    );
    let job = write::Dump {
        dir,
        tag: asked().tag.clone(),
        frame,
        pixel: pixel.map(|p| (p.x, p.y)),
        picture,
        screen,
        summary,
        notes,
        draws,
        reads,
    };
    let spawned = std::thread::Builder::new().name("victory-frame-dump".into()).spawn(move || write::write(job));
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "frame dump: no thread to write it");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::host::slot_audit::Kind;

    fn rect(r: [i32; 4]) -> RECT {
        RECT { left: r[0], top: r[1], right: r[2], bottom: r[3] }
    }

    fn pick(r: Option<RECT>) -> Option<[i32; 4]> {
        r.map(|r| [r.left, r.top, r.right, r.bottom])
    }

    /// The box is the pixel of the capture's picture scaled to the target
    /// (or to a viewport of the picture's shape), 3x3 around it, clamped to
    /// the target and cut by the scissor; a target of another shape, or too
    /// small for the screen, does not cover the pixel.
    #[test]
    fn the_scissor_box_scales_with_the_target_and_its_viewport() {
        let picture = (1920, 1080);
        // The shirt's pixel in a 1920x1080 capture of a 3840x2160 frame.
        assert_eq!(pick(pixel_box((500.0, 800.0), picture, (3840, 2160), None, 3840)), Some([999, 1599, 1002, 1602]));
        // A half-size target, and the picture's own size.
        assert_eq!(pick(pixel_box((500.0, 800.0), picture, (1920, 1080), None, 3840)), Some([499, 799, 502, 802]));
        // A 2560x1440 viewport in a 3840x2160 target (lower resolution).
        assert_eq!(
            pick(pixel_box((500.0, 800.0), picture, (3840, 2160), Some((0.0, 0.0, 2560.0, 1440.0)), 3840)),
            Some([665, 1065, 668, 1068])
        );
        // A viewport of another shape (a portal's) is not scaled to.
        assert_eq!(
            pick(pixel_box((500.0, 800.0), picture, (3840, 2160), Some((100.0, 100.0, 300.0, 900.0)), 3840)),
            Some([999, 1599, 1002, 1602])
        );
        // A target padded to 2176 rows still has the shape; the corner clamps.
        assert_eq!(pick(pixel_box((0.0, 0.0), picture, (3840, 2176), None, 3840)), Some([0, 0, 2, 2]));
        // `x,y@WxH`: a pixel of a picture of another size.
        assert_eq!(pick(pixel_box((1000.0, 1600.0), (3840, 2160), (1920, 1080), None, 3840)), Some([499, 799, 502, 802]));
        // Another shape, too small, or outside the target.
        assert_eq!(pixel_box((500.0, 800.0), picture, (1024, 1024), None, 3840), None);
        assert_eq!(pixel_box((500.0, 800.0), picture, (384, 216), None, 3840), None);
        assert_eq!(pixel_box((5000.0, 800.0), picture, (3840, 2160), None, 3840), None);
        // The scissor cuts the box; one that misses it leaves it empty.
        let b = rect([999, 1599, 1002, 1602]);
        assert_eq!(pick(Some(cut(b, Some(rect([1000, 0, 3840, 2160]))))), Some([1000, 1599, 1002, 1602]));
        assert!(empty(&cut(b, Some(rect([0, 0, 900, 900])))));
        assert_eq!(pick(Some(cut(b, None))), Some([999, 1599, 1002, 1602]));
    }

    /// Screen-sized: the presented frame's shape and an eighth of its width
    /// or more; nothing before the first present.
    #[test]
    fn screen_sized_targets_have_the_frames_shape() {
        let screen = (3840, 2160);
        assert!(screen_sized((3840, 2160), screen));
        assert!(screen_sized((960, 540), screen));
        assert!(!screen_sized((1024, 1024), screen), "a bake target");
        assert!(!screen_sized((256, 144), screen), "too small");
        assert!(!screen_sized((3840, 2160), (0, 0)), "before the first present");
    }

    fn record(addr: u64, slot: u32, list: usize, seq: u64) -> Record {
        let seen = Seen { kind: Kind::Ok, address: addr + 0x10_0000, format: 71, width: 512, height: 512, resource: addr as usize };
        Record {
            quiet: false,
            abandoned: false,
            seq,
            frame: 2400,
            list,
            ordinal: seq,
            order: Some(seq),
            kind: "indexed",
            vs: "9c1d00aa11223344".into(),
            ps: "4f2a55667788aabb".into(),
            cs: String::new(),
            state: String::new(),
            targets: vec![Target { this: addr as usize, addr, format: 29, w: 3840, h: 2160, copy: None }],
            depth: Some(Target { this: addr as usize + 8, addr: addr + 0x8000, format: 40, w: 3840, h: 2160, copy: None }),
            counts: [3072, 1, 0],
            args: None,
            words: vec![slot, 7],
            word_slots: vec![(0, slot)],
            slots: vec![SlotRec { slot, handle: addr, source: "word s1+56+0x0".into(), record: Some(seen), sync: Some(seen), shown: None }],
            bake: false,
            pick: Pick::Probed,
            query: Some(slot),
            area: None,
            boxes: Vec::new(),
        }
    }

    /// The signature names a draw across runs: addresses, lists, slot
    /// numbers and record order do not change it; its shaders, targets'
    /// formats and sizes and counts do.
    #[test]
    fn the_signature_holds_no_address_or_slot_number() {
        let a = record(0x7ff0_0000_0000, 1234, 0x1000, 5);
        let b = record(0x2_0000_0000, 77, 0x9000, 9001);
        assert_eq!(a.sig(), b.sig());
        let mut c = record(0x2_0000_0000, 77, 0x9000, 9001);
        c.targets[0].format = 28;
        assert_ne!(a.sig(), c.sig());
        let mut d = record(0x2_0000_0000, 77, 0x9000, 9001);
        d.counts[0] = 3075;
        assert_ne!(a.sig(), d.sig());
        let mut e = record(0x2_0000_0000, 77, 0x9000, 9001);
        e.ps = "4f2a55667788aabc".into();
        assert_ne!(a.sig(), e.sig());
        let mut f = record(0x2_0000_0000, 77, 0x9000, 9001);
        f.depth = None;
        assert_ne!(a.sig(), f.sig());
        // A run of another day: the same value.
        assert_eq!(a.sig(), sig("indexed", &a.vs, &a.ps, "", &[(29, 3840, 2160)], Some((40, 3840, 2160)), [3072, 1, 0]));
    }

    /// The stencil check reads the short state: KEEP everywhere, the test
    /// off, or a write mask of 0 never write; any other operation does.
    #[test]
    fn the_stencil_check_reads_the_short_state() {
        let state = |on: bool, write: u32, pass: u32| {
            format!(
                "depth true write 1 func 4; stencil {on} read 0xff write {write:#x} front [fail 1 depth-fail 1 pass {pass} func 8] back [fail 1 depth-fail 1 pass 1 func 8]; cull 3 front-ccw false; blend false src 2 dst 1 op 1 mask 0xf"
            )
        };
        assert_eq!(stencil_writes(&state(true, 0xff, 1)), Some(false));
        assert_eq!(stencil_writes(&state(true, 0xff, 3)), Some(true));
        assert_eq!(stencil_writes(&state(false, 0xff, 3)), Some(false));
        assert_eq!(stencil_writes(&state(true, 0, 3)), Some(false));
        assert_eq!(stencil_writes(""), None, "a compute pipeline");
    }

    /// The switches: frames, and the pixel with or without its picture's
    /// size.
    #[test]
    fn the_switches_parse() {
        assert_eq!(parse_frames(Some("2380, 2400,x,0,2420")), [2380, 2400, 2420]);
        assert!(parse_frames(None).is_empty());
        assert_eq!(parse_pixel("500,800"), Some(Pixel { x: 500.0, y: 800.0, picture: None }));
        assert_eq!(parse_pixel(" 1000 , 1600 @ 3840x2160"), Some(Pixel { x: 1000.0, y: 1600.0, picture: Some((3840, 2160)) }));
        assert_eq!(parse_pixel("500"), None);
        assert_eq!(parse_pixel("500,800@0x10"), None);
        assert_eq!(parse_pixel("-1,800"), None);
        assert_eq!(clean_tag("PF6 boat/x"), "PF6_boat_x");
    }

    #[test]
    fn live_requests_select_a_pixel_and_optional_failed_draw_shader() {
        let pixel = Pixel { x: 780.0, y: 640.0, picture: Some((1568, 882)) };
        assert_eq!(parse_request("780,640@1568x882"), Some(LivePick { pixel, ps: None }));
        assert_eq!(
            parse_request("780,640@1568x882; A1B2\n"),
            Some(LivePick { pixel, ps: Some(Arc::from("a1b2")) })
        );
        assert!(parse_request("780,640;a1b2;33a5").is_none());
        assert!(parse_request("780,640;12").is_none());
        assert!(parse_request("780,640@1568x0;a1b2").is_none());
    }

    /// The on-bind switches: a hash prefix of 4 to 16 hex digits, then the
    /// dump's offsets or the capture's window.
    #[test]
    fn the_on_bind_switches_parse() {
        let b = |hash: &str, offsets: &[u64]| Some(OnBind { hash: hash.into(), offsets: offsets.to_vec() });
        assert_eq!(parse_on_bind(Some("c7e8d2105d2a5e58+3,+6")), b("c7e8d2105d2a5e58", &[3, 6]));
        assert_eq!(parse_on_bind(Some(" C7E8D210 + 3 , 6 ,+3, x, 0 ")), b("c7e8d210", &[3, 6]), "case, spaces, repeats");
        assert_eq!(parse_on_bind(Some("c7e8d2105d2a5e58ff+4")), b("c7e8d2105d2a5e58", &[4]), "cut to 16 digits");
        assert_eq!(parse_on_bind(Some("c7e8+1,2,3,4,5,6")), b("c7e8", &[1, 2, 3, 4]), "at most SLOTS");
        assert_eq!(parse_on_bind(Some("c7e+3")), None, "too short a prefix");
        assert_eq!(parse_on_bind(Some("c7g8d210+3")), None, "not hex");
        assert_eq!(parse_on_bind(Some("c7e8d210")), None, "no offset");
        assert_eq!(parse_on_bind(Some("c7e8d210+0,x")), None, "no usable offset");
        assert_eq!(parse_on_bind(None), None);
        let c = |hash: &str, from, to, step| Some(CaptureOnBind { hash: hash.into(), from, to, step });
        assert_eq!(parse_capture_on_bind(Some("c7e8d2105d2a5e58+0-24/2")), c("c7e8d2105d2a5e58", 0, 24, 2));
        assert_eq!(parse_capture_on_bind(Some("C7E8d210 + 4 - 12")), c("c7e8d210", 4, 12, 1), "step 1 unless said");
        assert_eq!(parse_capture_on_bind(Some("c7e8d210+5")), c("c7e8d210", 5, 5, 1), "one frame");
        assert_eq!(parse_capture_on_bind(Some("c7e8d210+24-0/2")), None, "backwards");
        assert_eq!(parse_capture_on_bind(Some("c7e8d210+0-24/0")), None, "step 0");
        assert_eq!(parse_capture_on_bind(Some("c7e8d210+0-24/x")), None);
        assert_eq!(parse_capture_on_bind(Some("c7e+0-24/2")), None);
        assert_eq!(parse_capture_on_bind(None), None);
    }

    /// A first bind arms its frames after the listed ones, matched by hash
    /// prefix; each frame takes the query slot of its place; the capture's
    /// window counts from the same frame.
    #[test]
    fn a_first_bind_arms_frames_after_the_listed_ones() {
        // The terrain block of a run (presented frame 2385 being recorded).
        let shaders = ["1fa95eef5c15717d", "c7e8d2105d2a5e58"];
        assert_eq!(bind_match("c7e8d2105d2a5e58", &shaders), Some("c7e8d2105d2a5e58"));
        assert_eq!(bind_match("1fa9", &shaders), Some("1fa95eef5c15717d"));
        assert_eq!(bind_match("d6c72a00", &shaders), None);
        assert_eq!(bind_frames(&[], &[3, 6], 2385), [2388, 2391]);
        assert_eq!(bind_frames(&[2391], &[3, 6], 2385), [2388], "a listed frame is not armed twice");
        let armed = [2388, 2391, 0, 0];
        assert_eq!(place_in(&[], &armed, 2388), Some(0));
        assert_eq!(place_in(&[], &armed, 2391), Some(1));
        assert_eq!(place_in(&[2380, 2400, 2420], &armed, 2391), Some(4), "after the listed frames");
        assert_eq!(place_in(&[2380, 2400, 2420], &armed, 2400), Some(1));
        assert_eq!(place_in(&[], &armed, 2389), None);
        assert_eq!(place_in(&[], &armed, 0), None, "an empty armed slot names no frame");
        let window = CaptureOnBind { hash: "c7e8".into(), from: 0, to: 24, step: 2 };
        let saved: Vec<u64> = (2380..2420).filter(|&n| in_capture_window(&window, 2385, n)).collect();
        assert_eq!(saved, (2385..=2409).step_by(2).collect::<Vec<u64>>());
        let late = CaptureOnBind { hash: "c7e8".into(), from: 3, to: 9, step: 3 };
        let saved: Vec<u64> = (2380..2420).filter(|&n| in_capture_window(&late, 2385, n)).collect();
        assert_eq!(saved, [2388, 2391, 2394]);
    }

    /// A listed frame holds its query slot until it is finalized: another
    /// frame of the same slot is refused meanwhile (its draws unprobed), and
    /// takes the slot from its first query once it is free. (No frame is
    /// listed in tests: every frame has slot 0.)
    #[test]
    fn a_query_slot_is_held_until_its_frame_is_finalized() {
        assert_eq!(take_query(2380), Ok(0));
        assert_eq!(take_query(2380), Ok(1));
        assert!(take_query(2400).is_err(), "2380 is not finalized yet");
        free_queries(2400);
        assert_eq!(take_query(2380), Ok(2), "another frame cannot free it");
        free_queries(2380);
        assert_eq!(take_query(2400), Ok(0));
        free_queries(2400);
    }

    /// The registry counts a row of draws of the same shaders, keeps the
    /// last [`WRITERS_MOST`] writers, and lets the target written longest
    /// ago go when full.
    #[test]
    fn the_writer_registry_keeps_the_last_writers() {
        let w = |frame: u64, ps: &str| Writer {
            frame,
            vs: "v".into(),
            ps: ps.into(),
            slots: vec![1],
            constants: 9,
            bake: ps == "bake",
            draws: 1,
            sources: Vec::new(),
        };
        let mut map = HashMap::new();
        note_in(&mut map, 0x100, &w(2065, "bake"));
        note_in(&mut map, 0x100, &w(2065, "bake"));
        note_in(&mut map, 0x100, &w(2066, "bake"));
        let got: Vec<(u64, u32)> = map[&0x100].writers.iter().map(|w| (w.frame, w.draws)).collect();
        assert_eq!(got, [(2065, 2), (2066, 1)]);
        for f in 0..20 {
            note_in(&mut map, 0x200, &w(f, "p"));
        }
        assert_eq!(map[&0x200].writers.len(), WRITERS_MOST);
        assert_eq!(map[&0x200].writers.front().map(|w| w.frame), Some(20 - WRITERS_MOST as u64));
        let mut full = HashMap::new();
        for a in 0..REGISTRY_MOST as u64 {
            note_in(&mut full, a, &w(1000 + a, "p"));
        }
        note_in(&mut full, 0xffff_ffff, &w(9000, "p"));
        assert_eq!(full.len(), REGISTRY_MOST);
        assert!(!full.contains_key(&0), "the oldest target let go");
        assert!(full.contains_key(&0xffff_ffff));
    }
}
