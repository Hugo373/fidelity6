//! Presented frames written to PNG files, to see what reaches the screen:
//! with `VICTORY_CAPTURE=<folder>`, every frame whose number is a power of
//! two (the frames the log reports) is saved as `frame-<n>.png`, at half
//! size. Only in builds with diagnostics.

use std::path::PathBuf;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// The folder frames go to, if capturing.
pub(crate) fn folder() -> Option<&'static PathBuf> {
    static FOLDER: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    FOLDER
        .get_or_init(|| std::env::var_os("VICTORY_CAPTURE").map(PathBuf::from))
        .as_ref()
}

/// Frames listed in `VICTORY_CAPTURE_FRAMES` (comma-separated): saved
/// too, and their draws traced at debug level.
pub(crate) fn listed(n: u64) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let named = LIST
        .get_or_init(|| {
            let list = std::env::var("VICTORY_CAPTURE_FRAMES").unwrap_or_default();
            list.split(',')
                .filter_map(|f| f.trim().parse().ok())
                .collect()
        })
        .contains(&n);
    // `VICTORY_CAPTURE_WORLD`: also the 2nd and the 6th frame after the first
    // one that ran 500 draws or more (a title's first 3D frames: their
    // numbers depend on how long the menus were shown), and the 30th and
    // the 80th (the title opens with a cutscene made in the
    // engine: later shots of it, in case the first is dark by design).
    //
    // `VICTORY_CAPTURE_WORLD_ALSO` (comma-separated): more frames counted
    // from that first one (the title's blue patches show from
    // about the 118th frame on, when the window's model has arrived and
    // the reflections hold values: none of the four above has them).
    static ALSO: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let also = ALSO.get_or_init(|| {
        let list = std::env::var("VICTORY_CAPTURE_WORLD_ALSO").unwrap_or_default();
        list.split(',')
            .filter_map(|f| f.trim().parse().ok())
            .collect()
    });
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let after = n.wrapping_sub(first);
    let soon = (SOON_FROM.load(std::sync::atomic::Ordering::Relaxed)..=SOON_TO.load(std::sync::atomic::Ordering::Relaxed)).contains(&n);
    named || soon || first != u64::MAX && ([2, 6, 30, 80].contains(&after) || also.contains(&after))
}

/// Frames asked for while running (`capture_soon`): from, to.
static SOON_FROM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static SOON_TO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Frames `from` to `to` are captured too, as [`listed`] ones (pictures and
/// operations): asked for while running (`VICTORY_CAPTURE_ON`,
/// `crate::pipeline::note_ran`). The last such request wins.
#[cfg(feature = "diagnostics")]
pub(crate) fn capture_soon(from: u64, to: u64) {
    SOON_TO.store(to, std::sync::atomic::Ordering::Relaxed);
    SOON_FROM.store(from, std::sync::atomic::Ordering::Relaxed);
}

/// With a capture folder, for the frames [`listed`]: `what` is added to
/// the frame's `frame-<n>-ops.txt`, one line per draw, dispatch, copy or
/// drop in the order recorded (the title records on several threads, so
/// lines of different lists interleave; each names its list). The file
/// says which pass writes which target, to find the pass whose output
/// stays empty.
#[cfg(feature = "diagnostics")]
pub(crate) fn op(list: usize, what: impl FnOnce() -> String) {
    use std::io::Write;
    let frame = crate::queue::presented() + 1;
    if !listed(frame) {
        // Before the world: the last lines are kept, and written out when
        // it starts (`before-world-ops.txt`): what the title drew just
        // before (the title shows a title card there, whose text
        // did not show).
        if world_on() && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX {
            // At most 300 lines of a frame: the world's first frame alone
            // (thousands of operations, recorded before it is known to be
            // the world's) pushed everything before it out.
            static IN_FRAME: std::sync::Mutex<(u64, u32)> = std::sync::Mutex::new((0, 0));
            {
                let mut in_frame = IN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
                if in_frame.0 != frame {
                    *in_frame = (frame, 0);
                }
                in_frame.1 += 1;
                if in_frame.1 > 300 {
                    return;
                }
            }
            let what = what();
            let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
            if ring.len() >= RING_LINES {
                ring.pop_front();
            }
            ring.push_back(format!("frame {frame} list {list:#x} {what}"));
        }
        return;
    }
    let Some(folder) = folder() else {
        return;
    };
    static FILE: std::sync::Mutex<Option<(u64, u64, std::fs::File)>> = std::sync::Mutex::new(None);
    let what = what();
    let mut file = FILE.lock().unwrap_or_else(|e| e.into_inner());
    if file.as_ref().is_none_or(|f| f.0 != frame) {
        let Ok(made) = std::fs::File::create(folder.join(format!("frame-{frame}-ops.txt"))) else {
            return;
        };
        *file = Some((frame, 0, made));
    }
    if let Some((_, n, f)) = file.as_mut() {
        *n += 1;
        let _ = writeln!(f, "{n} list {list:#x} {what}");
    }
}

/// The last lines of [`op`] before the world.
#[cfg(feature = "diagnostics")]
static RING: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
#[cfg(feature = "diagnostics")]
const RING_LINES: usize = 6000;

/// Whether `VICTORY_CAPTURE_WORLD` is set.
fn world_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CAPTURE_WORLD").is_some())
}

/// Every how many world frames a picture is saved with
/// `VICTORY_CAPTURE_WORLD` (`VICTORY_CAPTURE_WORLD_EVERY`, 8 unless said).
///
/// A saved frame is read back at once and written as a PNG inside the
/// present: run 225's frame log has every saved frame of the cell at 371 ms
/// against a usual 136 (the present's own copy and show 137 ms instead of
/// 2, and 123 ms more waiting for the card). At every 8th frame that was
/// the regular dip of every test run, and a fifth of its time. A run that
/// measures speed asks for 64 or more.
fn world_every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_CAPTURE_WORLD_EVERY").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(8)
    })
}

/// The first frame that ran 500 draws or more (`VICTORY_CAPTURE_WORLD`).
static WORLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// At the present of `frame`: the draws run on the host so far.
pub(crate) fn frame_drew(frame: u64, drawn: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let before = LAST.swap(drawn, Relaxed);
    if world_on()
        && drawn.saturating_sub(before) >= 500
        && WORLD.compare_exchange(u64::MAX, frame, Relaxed, Relaxed).is_ok()
    {
        tracing::info!(frame, "the first frame of 500 draws or more: frames {} and {} are captured", frame + 2, frame + 6);
        #[cfg(feature = "diagnostics")]
        if let Some(folder) = folder() {
            let lines: Vec<String> = std::mem::take(&mut *RING.lock().unwrap_or_else(|e| e.into_inner())).into();
            let _ = std::fs::write(folder.join("before-world-ops.txt"), lines.join("
"));
        }
    }
}

/// `VICTORY_CAPTURE_ON_BIND=<hash>+<from>-<to>/<step>`: every `step`th frame
/// from `from` to `to` frames after the one in which a pipeline with that
/// shader is first bound is saved (pictures only, as with
/// `VICTORY_CAPTURE_WORLD_EVERY`): a shot's frame numbers move from run to
/// run, its first binds do not.
fn on_bind() -> Option<&'static crate::draw::frame_dump::CaptureOnBind> {
    static ON_BIND: std::sync::OnceLock<Option<crate::draw::frame_dump::CaptureOnBind>> = std::sync::OnceLock::new();
    ON_BIND
        .get_or_init(|| {
            let v = std::env::var("VICTORY_CAPTURE_ON_BIND").ok();
            let on_bind = crate::draw::frame_dump::parse_capture_on_bind(v.as_deref());
            match &on_bind {
                Some(b) => tracing::info!(
                    hash = %b.hash,
                    from = b.from,
                    to = b.to,
                    step = b.step,
                    "capture on first bind: the first time a pipeline with this shader is bound, every step-th frame \
                     from..to frames after the frame being recorded is saved (VICTORY_CAPTURE_ON_BIND)"
                ),
                None if v.is_some() => tracing::warn!(
                    "VICTORY_CAPTURE_ON_BIND not understood (<hash>+<from>-<to>/<step>, a hash prefix of 4 to 16 hex digits)"
                ),
                None => {}
            }
            on_bind
        })
        .as_ref()
}

/// The frame in which [`on_bind`]'s shader was first bound (`presented + 1`;
/// `u64::MAX`: not yet).
static BOUND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// At the first bind of a title pipeline whose shaders have these hashes
/// (`crate::pipeline::bound`): the first with [`on_bind`]'s shader arms its
/// window. Once a run.
pub(crate) fn first_bind(hashes: &[&str]) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(b) = on_bind() else { return };
    let Some(hash) = crate::draw::frame_dump::bind_match(&b.hash, hashes) else { return };
    let bound = crate::queue::presented() + 1;
    if BOUND.compare_exchange(u64::MAX, bound, Relaxed, Relaxed).is_ok() {
        tracing::info!(
            hash,
            frame = bound,
            from = bound + b.from,
            to = bound + b.to,
            step = b.step,
            "capture on first bind: a pipeline with this shader is bound for the first time in this frame; every \
             step-th frame from..to is saved (VICTORY_CAPTURE_ON_BIND)"
        );
    }
}

/// Whether frame `n` is in [`on_bind`]'s armed window.
fn bind_window(n: u64) -> bool {
    let bound = BOUND.load(std::sync::atomic::Ordering::Relaxed);
    bound != u64::MAX && on_bind().is_some_and(|b| crate::draw::frame_dump::in_capture_window(b, bound, n))
}

/// Whether frame `n` is saved.
pub(crate) fn wanted(n: u64) -> bool {
    // Before the world, with `VICTORY_CAPTURE_WORLD`: every 16th frame too
    // (small pictures of menus, loading screens and title cards).
    let before_world = world_on() && n.is_multiple_of(16) && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX;
    // In the world: every 8th frame's picture, a timeline of the opening
    // cutscene (its shots do not fall on the same frame numbers from run to
    // run, so single frames cannot be compared between runs).
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let in_world = world_on() && first != u64::MAX && n > first && (n - first).is_multiple_of(world_every());
    folder().is_some() && (n.is_power_of_two() || listed(n) || before_world || in_world || bind_window(n))
}

/// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart) as frame `n`.
pub(crate) fn save(n: u64, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    save_as(&format!("frame-{n}"), width, height, pitch, bgra, rows);
}

/// Saves 8-bit RGBA or BGRA rows as `<name>.png`, at half size.
fn save_as(name: &str, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    let Some(folder) = folder() else { return };
    let png = png(width, height, pitch, bgra, rows, true);
    let path = folder.join(format!("{name}.png"));
    match std::fs::write(&path, png) {
        Ok(()) => tracing::info!(path = %path.display(), "frame saved"),
        Err(e) => tracing::warn!(error = %e, path = %path.display(), "frame not saved"),
    }
}

/// 8-bit RGBA or BGRA rows (`pitch` bytes apart) as the bytes of an 8-bit
/// RGB PNG file; at half size (every other pixel of every other row) if
/// `half`. (VIcky: also the frame dump's pictures, `crate::draw::frame_dump`.)
pub(crate) fn png(width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8], half: bool) -> Vec<u8> {
    let step: u32 = if half { 2 } else { 1 };
    let (w, h) = ((width / step).max(1), (height / step).max(1));
    let step = step as usize;
    // Filter byte 0 per row, then RGB of the pixels kept.
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        let row = &rows[(step * y).min(height as usize - 1) * pitch..];
        for x in 0..w as usize {
            let p = &row[(step * x).min(width as usize - 1) * 4..][..3];
            if bgra {
                raw.extend([p[2], p[1], p[0]]);
            } else {
                raw.extend_from_slice(p);
            }
        }
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]); // 8-bit RGB
    chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// Records a copy of `texture` (in the copy-source state) into a
/// readback buffer.
pub(crate) fn read_back(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    read_back_of(device, list, texture, 0)
}

/// As [`read_back`], of subresource `sub` (the stencil plane of a
/// one-level, one-slice depth-stencil texture is subresource 1).
fn read_back_of(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    sub: u32,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    // SAFETY: a live texture; outputs for one subresource.
    unsafe {
        let desc = texture.GetDesc();
        device.GetCopyableFootprints(
            &desc,
            sub,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        );
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total,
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
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: sub,
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Some((buffer, footprint))
    }
}

/// Saves a frame read back by [`read_back`] (8-bit color only).
///
/// VIcky (`VICTORY_LOG_BESIDE`, structural stage 0): with the switch on,
/// the rows are copied out of the read-back buffer here and the PNG is made
/// and written by [`crate::logbeside`]'s thread. The buffer is made for this
/// capture alone and its copy has run, so the bytes taken here are the
/// frame's.
pub(crate) fn save_read_back(
    frame: u64,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let f = footprint.Footprint;
    let bgra = match f.Format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => false,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => true,
        other => {
            tracing::warn!(format = other.0, "frame not saved: not 8-bit color");
            return;
        }
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished (every submission is waited for); the
    // mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let len = f.RowPitch as usize * f.Height as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
        if crate::logbeside::LOG_BESIDE.on() {
            let rows = rows.to_vec();
            let (width, height, pitch) = (f.Width, f.Height, f.RowPitch as usize);
            crate::logbeside::run(move || save(frame, width, height, pitch, bgra, &rows));
        } else {
            save(frame, f.Width, f.Height, f.RowPitch as usize, bgra, rows);
        }
        buffer.Unmap(0, None);
    }
}

/// With `VICTORY_DUMP_TARGETS` set: title textures the frames listed in
/// `VICTORY_CAPTURE_FRAMES` render to or write, in first-use order, saved
/// at that frame's present as `frame-<n>-<i>-<resource>-<w>x<h>-f<format>.png`
/// (what each holds at the end of the frame; formats normalized to show
/// structure: floats scaled by their largest value, depth by its range).
/// The host copies are held: the title may release a target before the
/// frame is presented.
static TARGETS: std::sync::Mutex<Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)>> =
    std::sync::Mutex::new(Vec::new());

fn dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| folder().is_some() && std::env::var_os("VICTORY_DUMP_TARGETS").is_some())
}

/// Notes a title texture the frame being built renders to or writes.
pub(crate) fn note_target(resource: crate::object::This) {
    if resource.is_null() || !dump_on() || !listed(crate::queue::presented() + 1) {
        return;
    }
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if !targets.iter().any(|&(r, _)| r == resource as usize)
        && let Some(copy) = crate::resource::host_copy(resource)
    {
        targets.push((resource as usize, copy));
    }
}

/// At the present of frame `frame`: saves the noted targets.
pub(crate) fn dump_targets(frame: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let targets = std::mem::take(&mut *TARGETS.lock().unwrap_or_else(|e| e.into_inner()));
    let Some(host) = crate::host::host() else { return };
    for (i, (resource, copy)) in targets.iter().enumerate() {
        let texture = &copy.texture;
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            continue;
        }
        // Every submission has run; the dump's list moves it there and back.
        let state = copy.state.load(Relaxed);
        dump_one(host, texture, state, frame, i, *resource as crate::object::This, &d);
    }
}

fn dump_one(
    host: &crate::host::Host,
    texture: &ID3D12Resource,
    state: u32,
    frame: u64,
    i: usize,
    resource: crate::object::This,
    d: &D3D12_RESOURCE_DESC,
) {
    let Ok(list) = host.new_list() else { return };
    let state = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, state) as i32);
    let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: an open list of ours and a live texture.
    let read = unsafe {
        if state != copy {
            list.list
                .ResourceBarrier(&[crate::host::transition(texture, state, copy)]);
        }
        let read = read_back(&host.device, &list.list, texture);
        // The stencil plane of a depth-stencil target, which the title's
        // lighting reads (material class in the low bits; 0x08 "inside a
        // room", which the lamps of a room are multiplied by): the plane
        // after the depth plane of a one-level, one-slice texture.
        let stencil = (matches!(d.Format.0, 19..=22 | 44..=47)
            && d.MipLevels == 1
            && d.DepthOrArraySize == 1)
            .then(|| read_back_of(&host.device, &list.list, texture, 1))
            .flatten();
        if state != copy {
            list.list
                .ResourceBarrier(&[crate::host::transition(texture, copy, state)]);
        }
        (read, stencil)
    };
    let (read, stencil) = read;
    list.close();
    host.execute(&[&list]);
    if let Some((buffer, footprint)) = stencil {
        stencil_values(&buffer, &footprint, frame, resource);
    }
    let Some((buffer, footprint)) = read else { return };
    let f = footprint.Footprint;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let pitch = f.RowPitch as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * f.Height as usize);
        // A 24-bit depth plane comes back as 32-bit words: which depth values
        // (low 24 bits) and which top bytes it holds, the most common first.
        if matches!(d.Format.0, 44..=47) {
            let mut depths = std::collections::HashMap::<u32, u32>::new();
            let mut tops = std::collections::HashMap::<u32, u32>::new();
            for y in 0..f.Height as usize {
                for x in 0..f.Width as usize {
                    let at = y * pitch + x * 4;
                    let w = u32::from_le_bytes(rows[at..at + 4].try_into().unwrap_or([0; 4]));
                    *depths.entry(w & 0xff_ffff).or_default() += 1;
                    *tops.entry(w >> 24).or_default() += 1;
                }
            }
            let most = |m: std::collections::HashMap<u32, u32>| {
                let mut v: Vec<(u32, u32)> = m.into_iter().collect();
                v.sort_by_key(|e| std::cmp::Reverse(e.1));
                (v.len(), v.into_iter().take(12).collect::<Vec<_>>())
            };
            tracing::info!(?resource, depths = ?most(depths), top_bytes = ?most(tops), "24-bit depth plane values (value, texels)");
        }
        if let Some(rgba) = to_rgba(f.Format.0 as u32, f.Width as usize, f.Height as usize, pitch, rows) {
            let name = format!(
                "frame-{frame}-{i:02}-{resource:?}-{}x{}-f{}",
                d.Width, d.Height, d.Format.0
            );
            save_as(&name, f.Width, f.Height, f.Width as usize * 4, false, &rgba);
        } else {
            tracing::info!(format = f.Format.0, ?resource, "target not dumped: format");
        }
        buffer.Unmap(0, None);
    }
}

/// Logs which values a stencil plane read back by [`read_back_of`] holds
/// (the most common first), how many texels have each of its bits, and the
/// box of the texels with bit 3 (0x08).
fn stencil_values(
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    frame: u64,
    resource: crate::object::This,
) {
    let f = footprint.Footprint;
    let (w, h, pitch) = (f.Width as usize, f.Height as usize, f.RowPitch as usize);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows of
    // one byte a texel, the last row without its padding.
    unsafe {
        if h == 0 || w == 0 || buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * (h - 1) + w);
        let mut values = [0u32; 256];
        let mut bits = [0u32; 8];
        // Left, top, right, bottom of the texels with bit 3.
        let mut inside = [u32::MAX, u32::MAX, 0, 0];
        for y in 0..h {
            for (x, &v) in rows[y * pitch..y * pitch + w].iter().enumerate() {
                values[usize::from(v)] += 1;
                for (bit, count) in bits.iter_mut().enumerate() {
                    *count += u32::from(v >> bit & 1);
                }
                if v & 8 != 0 {
                    inside = [
                        inside[0].min(x as u32),
                        inside[1].min(y as u32),
                        inside[2].max(x as u32),
                        inside[3].max(y as u32),
                    ];
                }
            }
        }
        let mut most: Vec<(usize, u32)> = values
            .iter()
            .copied()
            .enumerate()
            .filter(|v| v.1 != 0)
            .collect();
        most.sort_by_key(|v| std::cmp::Reverse(v.1));
        most.truncate(16);
        tracing::info!(
            frame,
            ?resource,
            width = w,
            height = h,
            values = ?most,
            texels_with_bit = ?bits,
            bit3_box = ?inside,
            "stencil plane values (value, texels)"
        );
        buffer.Unmap(0, None);
    }
}

fn half(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

/// A float packed in `bits` with a 5-bit exponent and `man` mantissa bits
/// (the 11- and 10-bit floats of R11G11B10).
fn small_float(bits: u32, man: u32) -> f32 {
    let (exp, m) = ((bits >> man) & 0x1f, (bits & ((1 << man) - 1)) as f32);
    match exp {
        0 => m / (1 << man) as f32 * 2f32.powi(-14),
        31 => f32::INFINITY,
        e => (1.0 + m / (1 << man) as f32) * 2f32.powi(e as i32 - 15),
    }
}

/// Rows of a host format as 8-bit RGBA: 8-bit color as is, everything else
/// as channel values scaled so the largest finite one is white (single
/// channels: lowest black, highest white, as grey). `None` for formats not
/// handled.
pub(crate) fn to_rgba(format: u32, w: usize, h: usize, pitch: usize, rows: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(w * h * 4);
    let px = |x: usize, y: usize, n: usize| &rows[y * pitch + x * n..][..n];
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap_or([0; 4]));
    // Channel values as floats, then scaled.
    type Decode = Box<dyn Fn(&[u8]) -> [f32; 3]>;
    let (n, decode): (usize, Decode) = match format {
        27..=32 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[0], p[1], p[2], 255]);
                }
            }
            return Some(out);
        }
        // B8G8R8A8 and B8G8R8X8 (89 is R10G10B10_XR_BIAS_A2, below).
        87 | 88 | 90..=93 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[2], p[1], p[0], 255]);
                }
            }
            return Some(out);
        }
        23..=25 | 89 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [(v & 0x3ff) as f32, (v >> 10 & 0x3ff) as f32, (v >> 20 & 0x3ff) as f32]
        })),
        26 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [small_float(v & 0x7ff, 6), small_float(v >> 11 & 0x7ff, 6), small_float(v >> 22, 5)]
        })),
        9..=10 => (8, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), half(u16_at(b, 2))])),
        11..=14 => (8, Box::new(move |b| [0, 1, 2].map(|i| f32::from(u16_at(b, i))))),
        33..=34 => (4, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), 0.0])),
        1..=2 => (16, Box::new(move |b| {
            [0, 1, 2].map(|i| f32::from_bits(u32_at(b, i)))
        })),
        15..=16 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)), f32::from_bits(u32_at(b, 1)), 0.0])),
        35..=38 => (4, Box::new(move |b| [f32::from(u16_at(b, 0)), f32::from(u16_at(b, 1)), 0.0])),
        48..=52 => (2, Box::new(move |b| [f32::from(b[0]), f32::from(b[1]), 0.0])),
        // Single channels (and depth planes): shown as grey.
        39..=43 => (4, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        19..=22 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        44..=47 => (4, Box::new(move |b| [(u32_at(b, 0) & 0xff_ffff) as f32; 3])),
        53..=54 => (2, Box::new(move |b| [half(u16_at(b, 0)); 3])),
        55..=59 => (2, Box::new(move |b| [f32::from(u16_at(b, 0)); 3])),
        60..=65 => (1, Box::new(move |b| [f32::from(b[0]); 3])),
        _ => return None,
    };
    let values: Vec<[f32; 3]> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| decode(px(x, y, n)))
        .collect();
    let grey = matches!(format, 19..=22 | 39..=47 | 53..=65);
    let finite = values.iter().flatten().copied().filter(|v| v.is_finite());
    let (low, high) = if grey {
        finite.fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)))
    } else {
        (0.0, finite.fold(0.0f32, f32::max))
    };
    let range = (high - low).max(1e-20);
    // How much of the target holds anything: a lit scene and one bright
    // lamp on black have the same highest value.
    let above = values.iter().filter(|v| v.iter().any(|c| c.is_finite() && *c > low)).count();
    let nonzero_percent = above as f32 * 100.0 / values.len().max(1) as f32;
    // Width and height with the values: without them a target's `nonzero_percent`
    // cannot be attributed, because the dump blocks do not align one-to-one with
    // frames and a dozen targets share a format. G4 needs to name the
    // ray-tracing targets by size (1280x720 for the raytrace outputs,
    // 2560x1440 for the scene).
    tracing::info!(format, width = w, height = h, low, high, nonzero_percent, "target values");
    // Small float colour targets (the 1x1 luminance and exposure targets):
    // every texel's four channels as numbers. The picture has no alpha and
    // eight bits a channel.
    if matches!(format, 1..=2 | 9..=10) && w * h <= 16 {
        for y in 0..h {
            for x in 0..w {
                let b = px(x, y, n);
                let texel: [f32; 4] = if n == 16 {
                    [0, 1, 2, 3].map(|i| f32::from_bits(u32_at(b, i)))
                } else {
                    [0, 1, 2, 3].map(|i| half(u16_at(b, i)))
                };
                tracing::info!(format, x, y, ?texel, "target texel");
            }
        }
    }
    // R32_UINT targets hold packed light (the title reads them back as
    // R9G9B9E5): as floats their low, high and share above the lowest say
    // nothing. How many texels hold any bit, and the highest channel value
    // of the packed reading.
    if format == 42 {
        let (mut set, mut packed_high) = (0usize, 0f32);
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                set += usize::from(v != 0);
                let scale = 2f32.powi((v >> 27) as i32 - 24);
                for k in 0..3 {
                    packed_high = packed_high.max((v >> (9 * k) & 0x1ff) as f32 * scale);
                }
            }
        }
        let nonzero_bits_percent = set as f32 * 100.0 / (w * h).max(1) as f32;
        tracing::info!(format, nonzero_bits_percent, packed_high, "target values as packed light");
        // The same words as plain numbers, by class. Tables of indices and
        // masks say nothing as floats or as packed light: in the title's
        // shadow-mask table 0 is a block in full shadow, a word up to 255
        // one value for the block, above that a block of the atlas, and all
        // ones a texel never written.
        let mut classes = [0usize; 6];
        let mut highest_below_ones = 0u32;
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                classes[match v {
                    0 => 0,
                    1..=15 => 1,
                    16..=255 => 2,
                    256..=0x00ff_ffff => 3,
                    u32::MAX => 5,
                    _ => 4,
                }] += 1;
                if v != u32::MAX {
                    highest_below_ones = highest_below_ones.max(v);
                }
            }
        }
        tracing::info!(
            format,
            width = w,
            height = h,
            zero = classes[0],
            one_to_15 = classes[1],
            to_255 = classes[2],
            to_24_bits = classes[3],
            larger = classes[4],
            all_ones = classes[5],
            highest_below_ones,
            "target values as words"
        );
    }
    // Float colours (scene light) go through a cube root: scaled linearly,
    // a night scene under one lamp of 50 units came out all black.
    let curved = matches!(format, 1..=2 | 9..=10 | 26);
    for v in values {
        let c = v.map(|c| {
            let t = ((c - low) / range).clamp(0.0, 1.0);
            ((if curved { t.cbrt() } else { t }) * 255.0) as u8
        });
        out.extend([c[0], c[1], c[2], 255]);
    }
    Some(out)
}

/// Pixels per side of the grid [`probe`] reads.
const GRID: u32 = 4;
/// Bytes between the grid's pixels in the readback buffer (placement
/// alignment).
const SLOT: u64 = 512;

/// Records copies of a grid of pixels of `texture` (8-bit color, in the
/// copy-source state) into a readback buffer, to tell black frames.
pub(crate) fn probe(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<ID3D12Resource> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !matches!(d.Format.0, 27..=29 | 87 | 90 | 91) {
        // Phase 0.1: say why, once per format. Without this, a present whose probe
        // declines is indistinguishable from one that was never probed, which is
        // exactly what the verdict counter's `not probed` bucket reports.
        static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::BTreeSet<i32>>> =
            std::sync::OnceLock::new();
        let seen = SEEN.get_or_init(|| std::sync::Mutex::new(std::collections::BTreeSet::new()));
        let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert(d.Format.0) {
            tracing::info!(
                format = d.Format.0,
                width = d.Width,
                height = d.Height,
                "probe: the presented texture's format is not one this probe reads"
            );
        }
        return None;
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: SLOT * u64::from(GRID * GRID),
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
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        // Phase 0.1: `.ok()?` used to swallow this silently, which is how a run
        // could report every present as "not probed" with no reason anywhere.
        if let Err(e) = device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut buffer,
        ) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(error = %e, "probe: the read-back buffer could not be created");
            });
            return None;
        }
        let buffer = buffer?;
        for i in 0..GRID * GRID {
            let (x, y) = (
                (2 * (i % GRID) + 1) * d.Width as u32 / (2 * GRID),
                (2 * (i / GRID) + 1) * d.Height / (2 * GRID),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * u64::from(i),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: d.Format,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let pixel = D3D12_BOX {
                left: x,
                top: y,
                front: 0,
                right: x + 1,
                bottom: y + 1,
                back: 1,
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
        Some(buffer)
    }
}

/// Whether every pixel [`probe`] read is (near) black.
pub(crate) fn black(buffer: &ID3D12Resource) -> bool {
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished (every submission is waited for).
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return false;
        }
        let bytes =
            std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * u64::from(GRID * GRID)) as usize);
        let level = bytes
            .chunks(SLOT as usize)
            .flat_map(|pixel| pixel[..3].iter().copied())
            .max()
            .unwrap_or(0);
        buffer.Unmap(0, None);
        let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
        if levels.len() == 12 {
            levels.pop_front();
        }
        levels.push_back(level);
        level < 8
    }
}

/// The brightest probed channel of the last frames, oldest first: a fade
/// darkens over several, a glitch drops at once.
static LEVELS: std::sync::Mutex<std::collections::VecDeque<u8>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

pub(crate) fn recent_levels() -> Vec<u8> {
    let levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    levels.iter().copied().collect()
}

/// What the presented frames were since the last [`take_verdicts`]: lit,
/// black, and not probed at all.
///
/// Why this exists. [`queue::blinks`] logs only a *black frame after a frame
/// that was not*, so a run in which every frame is lit and a run in which the
/// probe never ran both produce no line: before this counter there was no way
/// to tell "the picture is fine" from "nothing was measured".
///
/// `not probed` is counted at present time; `lit` and `black` are counted
/// when a probe's buffer is read, which for a present sent ahead is a frame or
/// two later. The three therefore need not sum to the number of presents.
static VERDICTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Counts a presented frame as lit or black.
pub(crate) fn noted(lit: bool) {
    VERDICTS[usize::from(!lit)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Counts a presented frame whose probe did not run: the present was sent
/// ahead without `VICTORY_PRESENT_PROBE`, or the presented texture is not of a
/// format [`probe`] reads.
pub(crate) fn unprobed() {
    VERDICTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Phase 2, G1 / Phase 3: how the address a shader was handed for a table-derived
/// buffer view was produced, since the last [`take_address_sources`].
///
/// `[from a placed view, from a buffer object created at a title address, not
/// there at all]`.
///
/// **All three are title addresses.** `title_buffer_range` refuses anything whose
/// backing has no title address, so nothing here is ever a host pointer. The
/// middle class used to be the defect: `buffer_range`'s `View::Shader` arm
/// returned `buffer_bytes(..).0`, which is `Resource::data()` -- a HOST pointer
/// for a committed or placed buffer. A shader then looked it up in the title's
/// page directory, never found it, read zeros, and a zero node is not a clean
/// miss: `bvh::boxes` (`victory-shader/src/bvh.rs:222-244`) accepts an all-zero
/// box as a **hit at distance 0**. After the Phase 2.2 fix, and after Phase 3
/// made a `Backing::Address` buffer resolvable, that class can no longer occur
/// here at all -- a view that cannot give a title address is counted as
/// [`note_refused_address`] instead.
///
/// This only counts. It changes nothing about what the shader is given.
static ADDRESS_SOURCES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(crate) fn note_address_source(placed: bool, nonzero: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = if !nonzero {
        2
    } else if placed {
        0
    } else {
        1
    };
    ADDRESS_SOURCES[class].fetch_add(1, Relaxed);
}

/// `[placed view, buffer object at a title address, zero]` since the last call.
pub(crate) fn take_address_sources() -> [u64; 3] {
    let take = |v: &std::sync::atomic::AtomicU64| v.swap(0, std::sync::atomic::Ordering::Relaxed);
    [take(&ADDRESS_SOURCES[0]), take(&ADDRESS_SOURCES[1]), take(&ADDRESS_SOURCES[2])]
}

/// Phase 2.2: table-derived buffer view addresses **refused** because this tree
/// cannot give a title address for them. After the G1 fix this is the expected
/// outcome for a view of a buffer object: the shader reads 0 (a clean miss)
/// instead of a host pointer that would descend a zero structure. A non-zero
/// count here is correct behaviour, not a failure -- it is the count of shots
/// that no longer hit at distance 0.
static REFUSED_ADDRESSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn note_refused_address() {
    REFUSED_ADDRESSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn take_refused_addresses() -> u64 {
    REFUSED_ADDRESSES.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Phase 0.1 diagnostics: how many times [`probe`] was called on a sent-ahead
/// present, and how many of those calls produced a buffer. Reported with the
/// verdicts, so "probe never called" and "probe called and declined" are
/// different numbers.
static PROBE_CALLS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn probe_called(made: bool) {
    PROBE_CALLS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if made {
        PROBE_CALLS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `[called, made a buffer]` since the last call.
pub(crate) fn take_probe_calls() -> [u64; 2] {
    let take = |v: &std::sync::atomic::AtomicU64| v.swap(0, std::sync::atomic::Ordering::Relaxed);
    [take(&PROBE_CALLS[0]), take(&PROBE_CALLS[1])]
}

/// Reads a probe's buffer ([`black`]) and counts the frame. The buffer's copy
/// must have run: for a present sent ahead, call this once the flight that
/// carried it has landed (`FINISHED`), never before.
pub(crate) fn read_probe(buffer: &ID3D12Resource) -> bool {
    let black = black(buffer);
    noted(!black);
    black
}

/// [`read_probe`] for a presented frame the benchmark is counting.
pub(crate) fn read_probe_bench(buffer: &ID3D12Resource, frame: u64) -> bool {
    let black = black(buffer);
    noted(!black);
    noted_bench(frame, !black);
    black
}

/// 4.21: the benchmark's own verdict counters, counted beside [`VERDICTS`] and never taken
/// by the frame meter.
///
/// Why separate: the meter drains [`VERDICTS`] every five seconds for its line, so a
/// benchmark that read them at the end of its window would see only the last few seconds --
/// and would under-report black frames, which is exactly what the gate must not do.
static BENCH_VERDICTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The presented-frame number each bench verdict was taken at, oldest first: `(frame, kind)`
/// with kind 0 lit, 1 black, 2 not probed. Frame-stamped so the benchmark's gate can count
/// only the frames inside its measured window -- a verdict taken during boot or the world
/// entry must stay informational.
static BENCH_LOG: std::sync::Mutex<Vec<(u64, u8)>> = std::sync::Mutex::new(Vec::new());

fn note_bench(frame: u64, kind: u8) {
    BENCH_VERDICTS[kind as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut log = BENCH_LOG.lock().unwrap_or_else(|e| e.into_inner());
    // Bounded: a benchmark window is a few hundred frames, and a run that never flushes
    // must not grow this without limit.
    if log.len() >= 8192 {
        log.remove(0);
    }
    log.push((frame, kind));
}

/// Counts a presented frame for the benchmark as well as for the meter ([`noted`]).
pub(crate) fn noted_bench(frame: u64, lit: bool) {
    note_bench(frame, u8::from(!lit));
}

/// A presented frame that was not probed, for the benchmark as well as for the meter.
pub(crate) fn unprobed_bench(frame: u64) {
    note_bench(frame, 2);
}

/// `[lit, black, not probed]` since the last call, for the benchmark only.
pub(crate) fn take_bench_verdicts() -> [u64; 3] {
    let take = |v: &std::sync::atomic::AtomicU64| v.swap(0, std::sync::atomic::Ordering::Relaxed);
    [take(&BENCH_VERDICTS[0]), take(&BENCH_VERDICTS[1]), take(&BENCH_VERDICTS[2])]
}

/// `[lit, black, not probed]` over presented frames in `[first, last]`, drained. Frames
/// outside the window are counted apart (`outside`) so a run still says how many boot or
/// entry frames it saw without them tripping the gate.
pub(crate) fn take_bench_verdicts_in(first: Option<u64>, last: u64) -> ([u64; 3], u64) {
    let mut log = BENCH_LOG.lock().unwrap_or_else(|e| e.into_inner());
    let mut inside = [0u64; 3];
    let mut outside = 0u64;
    for &(frame, kind) in log.iter() {
        let in_window = frame <= last && first.is_none_or(|f| frame >= f);
        if in_window {
            inside[kind as usize] += 1;
        } else {
            outside += 1;
        }
    }
    log.clear();
    (inside, outside)
}

/// `[lit, black, not probed]` since the last call.
pub(crate) fn take_verdicts() -> [u64; 3] {
    let take = |v: &std::sync::atomic::AtomicU64| v.swap(0, std::sync::atomic::Ordering::Relaxed);
    [take(&VERDICTS[0]), take(&VERDICTS[1]), take(&VERDICTS[2])]
}

/// `VICTORY_PRESENT_PROBE=1`: also probe presents that were sent ahead.
///
/// Off by default, so a run with no arguments is the reference and behaves as
/// it did. With it on, a present sent ahead records its probe on its own copy
/// list and the buffer is read once that flight has landed: nothing is settled
/// and no extra work reaches the submitting thread, so the frame time and the
/// present order are unchanged. The cost is one read-back buffer per present.
pub(crate) fn probe_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESENT_PROBE").is_some_and(|v| v == "1"))
}

/// Probes recorded on a present's copy list that flew as a flight of its own,
/// each with the submission it flew as. They may only be read once that
/// submission has landed (`crate::host::FINISHED`), never before.
static PARKED: std::sync::Mutex<Vec<(u64, ID3D12Resource)>> =
    std::sync::Mutex::new(Vec::new());

/// Parks a probe's buffer with the submission it flew as.
pub(crate) fn park_probe(buffer: ID3D12Resource, flown: u64) {
    let mut parked = PARKED.lock().unwrap_or_else(|e| e.into_inner());
    // A leak guard: a flight that never lands would otherwise grow this without
    // bound. 64 presents in the air is far more than this machine ever holds.
    if parked.len() >= 64 {
        parked.remove(0);
    }
    parked.push((flown, buffer));
}

/// Reads and counts every parked probe whose flight has landed (`finished` is
/// `crate::host::FINISHED`). Returns how many were read.
pub(crate) fn drain_probes(finished: u64) -> usize {
    let ready: Vec<(u64, ID3D12Resource)> = {
        let mut parked = PARKED.lock().unwrap_or_else(|e| e.into_inner());
        let mut ready = Vec::new();
        let mut i = 0;
        while i < parked.len() {
            if parked[i].0 <= finished {
                ready.push(parked.remove(i));
            } else {
                i += 1;
            }
        }
        ready
    };
    let n = ready.len();
    for (_, buffer) in ready {
        read_probe(&buffer);
    }
    n
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc_matches_the_png_check_value() {
        assert_eq!(super::crc32(b"IEND"), 0xae42_6082);
    }

    /// R16G16B16A16_UNORM is integers, not half floats; 89 is 10:10:10:2,
    /// not B8G8R8A8.
    #[test]
    fn unorm16_and_xr_bias_targets_decode_as_their_formats() {
        // Red 0x8000 (a half-float -0), green 0x4000, blue 0.
        let unorm16 = [0x00, 0x80, 0x00, 0x40, 0, 0, 0xff, 0xff];
        assert_eq!(super::to_rgba(11, 1, 1, 8, &unorm16), Some(vec![255, 127, 0, 255]));
        // Red 0x3ff, green 0x1ff, blue 0, alpha 3.
        let xr = (0x3ffu32 | 0x1ff << 10 | 3 << 30).to_le_bytes();
        assert_eq!(super::to_rgba(89, 1, 1, 4, &xr), Some(vec![255, 127, 0, 255]));
        // B8G8R8A8 still swaps to RGBA.
        assert_eq!(super::to_rgba(87, 1, 1, 4, &[1, 2, 3, 4]), Some(vec![3, 2, 1, 255]));
    }
}
