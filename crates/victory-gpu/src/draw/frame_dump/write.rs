//! The frame dump's files (`super`), written on a thread of its own. First
//! each read back is mapped and hashed (the bytes of every level, without the
//! rows' padding), and `draws.json`, `chain.txt` and the passers' constants
//! (`buf-<hash>.bin`) are written; then the pictures (PNG through
//! `crate::capture` in builds with diagnostics, else and for block-compressed
//! formats DDS: the bytes as they are behind a DX10 header). A picture that
//! fails is written as DDS, and the two files again if a name changed: the
//! first run's dump at its third frame died in a picture, before them.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::Writer;

/// What a read back is.
pub(super) enum Name {
    /// A texture a passer samples: `tex-<host hash>`.
    Texture,
    /// A passer's target at the frame's end: `rt-<order>-<title address>`,
    /// after the last passer that wrote it.
    Target { order: u64, addr: u64 },
}

/// One subresource in a read back: where it begins, the bytes between rows,
/// its rows (of blocks, for block-compressed formats), the bytes of a row
/// without padding, and its slices.
pub(super) struct Sub {
    pub(super) offset: u64,
    pub(super) pitch: u64,
    pub(super) rows: u32,
    pub(super) row: u64,
    pub(super) depth: u32,
}

/// A host texture's every subresource (levels, then slices) in a readback
/// buffer the card has filled.
pub(super) struct Readback {
    pub(super) buffer: ID3D12Resource,
    pub(super) subs: Vec<Sub>,
    /// The format of its first subresource as copied (DXGI; a depth-stencil
    /// texture's first plane), its size and levels.
    pub(super) format: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) mips: u32,
    pub(super) name: Name,
}

/// A target of a draw: its title memory, title format and size, and its read
/// back (passers only).
pub(super) struct OutTarget {
    pub(super) addr: u64,
    pub(super) format: u32,
    pub(super) w: u64,
    pub(super) h: u32,
    pub(super) read: Option<usize>,
}

/// A passer's texture slot.
pub(super) struct OutSlot {
    pub(super) slot: u32,
    pub(super) source: String,
    pub(super) kind_record: Option<&'static str>,
    pub(super) kind_sync: Option<&'static str>,
    /// Names a title texture (else a candidate word that names none).
    pub(super) real: bool,
    pub(super) addr: u64,
    pub(super) format: u32,
    pub(super) w: u64,
    pub(super) h: u32,
    pub(super) mips: u32,
    /// Its title memory's hash now, and its last detiling's.
    pub(super) title_hash: Option<u64>,
    pub(super) detiled_hash: Option<u64>,
    pub(super) gpu_written: bool,
    pub(super) writers: Vec<Writer>,
    pub(super) read: Option<usize>,
    /// Which host resource was read.
    pub(super) host_of: &'static str,
}

/// One record of the frame.
pub(super) struct OutDraw {
    pub(super) order: Option<u64>,
    pub(super) seq: u64,
    pub(super) list: usize,
    pub(super) ordinal: u64,
    pub(super) kind: &'static str,
    pub(super) vs: String,
    pub(super) ps: String,
    pub(super) cs: String,
    pub(super) state: String,
    pub(super) targets: Vec<OutTarget>,
    pub(super) depth: Option<OutTarget>,
    pub(super) counts: [u32; 3],
    pub(super) words: Vec<u32>,
    pub(super) word_slots: Vec<(usize, u32)>,
    pub(super) pick: String,
    /// Its list was submitted by the finalization (and not reset before).
    pub(super) submitted: bool,
    /// How it was probed: `doubled` (drawn twice) or `quiet` (with a
    /// pipeline like its own that writes nothing).
    pub(super) probe: Option<&'static str>,
    pub(super) passer: bool,
    pub(super) samples: Option<u64>,
    pub(super) area: Option<[i32; 4]>,
    pub(super) bake: bool,
    pub(super) sig: u64,
    pub(super) slots: Vec<OutSlot>,
}

/// The dump's counts.
pub(super) struct Summary {
    pub(super) records: usize,
    pub(super) dispatches: usize,
    pub(super) dropped: usize,
    pub(super) probed: usize,
    pub(super) probed_quiet: usize,
    pub(super) unprobed: usize,
    /// Why, the most common first.
    pub(super) unprobed_why: Vec<(String, usize)>,
    /// Pipelines that write nothing since the start: made, refused, and the
    /// milliseconds their making took.
    pub(super) quiet_pipelines: (u64, u64, u64),
    /// Records of lists reset before their submission, and records whose
    /// list was not submitted by the finalization.
    pub(super) abandoned: usize,
    pub(super) unsent: usize,
    pub(super) passers: usize,
    pub(super) read_bytes: u64,
    pub(super) over_budget: usize,
    pub(super) title_hashed: u64,
    pub(super) budget: u64,
}

/// Everything the dump's thread writes.
pub(super) struct Dump {
    pub(super) dir: PathBuf,
    pub(super) tag: String,
    pub(super) frame: u64,
    pub(super) pixel: Option<(f64, f64)>,
    pub(super) picture: (u32, u32),
    pub(super) screen: (u32, u32),
    pub(super) summary: Summary,
    pub(super) notes: Vec<String>,
    pub(super) draws: Vec<OutDraw>,
    pub(super) reads: Vec<Readback>,
}

/// What a read back came to: the hash of its bytes, whether its first level
/// is one value throughout, and its picture's file.
struct Done {
    hash: u64,
    uniform: bool,
    file: Option<String>,
}

/// Writes the dump.
pub(super) fn write(d: Dump) {
    let began = std::time::Instant::now();
    if let Err(e) = std::fs::create_dir_all(&d.dir) {
        tracing::warn!(error = %e, folder = %d.dir.display(), "frame dump: folder not made");
        return;
    }
    let Dump { dir, tag, frame, pixel, picture, screen, summary, notes, draws, reads } = d;
    if cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_TRACE_PORCH_SAMPLE").is_some_and(|v| v == "1") {
        porch_samples(&dir, &draws, &reads);
    }
    // Hashes first, with the pictures' planned names.
    let mut done: Vec<Option<Done>> = reads.iter().map(|r| mapped(r, |bytes| hash_of(r, bytes))).collect();
    let mut files = 0;
    // The passers' constants.
    let mut constants: Vec<Option<(u64, u64, String)>> = Vec::with_capacity(draws.len());
    for draw in &draws {
        if !draw.passer || draw.words.is_empty() {
            constants.push(None);
            continue;
        }
        let raw = super::words_hash(&draw.words);
        let name = format!("buf-{raw:016x}.bin");
        let bytes: Vec<u8> = draw.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        if std::fs::write(dir.join(&name), bytes).is_ok() {
            files += 1;
        }
        constants.push(Some((raw, normalised(draw, &done), name)));
    }
    let head = Head { tag: &tag, frame, pixel, picture, screen, summary: &summary, notes: &notes };
    let both = |done: &[Option<Done>]| {
        std::fs::write(dir.join("draws.json"), json(&head, &draws, done, &constants))
            .and_then(|()| std::fs::write(dir.join("chain.txt"), chain(&head, &draws, done, &constants)))
    };
    let mut wrote = both(&done);
    // Then the pictures; the two files again if one came out under another
    // name than planned.
    let mut renamed = false;
    for (r, d) in reads.iter().zip(done.iter_mut()) {
        let Some(d) = d else { continue };
        let file = mapped(r, |bytes| save(&dir, r, bytes, d)).flatten();
        files += usize::from(file.is_some());
        if file != d.file {
            d.file = file;
            renamed = true;
        }
    }
    drop(reads);
    if renamed {
        wrote = both(&done);
    }
    match wrote {
        Ok(()) => tracing::info!(
            folder = %dir.display(),
            pictures_and_buffers = files,
            passers = summary.passers,
            ms = began.elapsed().as_millis() as u64,
            "frame dump written (draws.json, chain.txt)"
        ),
        Err(e) => tracing::warn!(error = %e, folder = %dir.display(), "frame dump not written"),
    }
}

/// Block-compressed formats: bytes of a 4x4 block. Pure, for testing.
pub(super) fn block_bytes(format: u32) -> Option<u32> {
    match format {
        70..=72 | 79..=81 => Some(8),
        73..=78 | 82..=84 | 94..=99 => Some(16),
        _ => None,
    }
}

/// A DDS reader wants a typed format: typeless families as their plain
/// format. Pure, for testing.
pub(super) fn dds_format(format: u32) -> u32 {
    match format {
        1 | 5 | 9 | 15 | 23 | 27 | 33 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 94 | 97 => format + 1,
        19 => 20,
        39 => 41,
        44 => 45,
        90 => 87,
        92 => 88,
        other => other,
    }
}

/// A DDS file's header for `mips` levels of a `w` by `h` 2D texture of DXGI
/// `format` (the DX10 header, which names any format): 148 bytes. `row` is
/// the first level's row of bytes (of blocks for block-compressed formats).
/// Pure, for testing.
pub(super) fn dds_header(format: u32, w: u32, h: u32, mips: u32, row: u32) -> [u8; 148] {
    const CAPS: u32 = 0x1;
    const HEIGHT: u32 = 0x2;
    const WIDTH: u32 = 0x4;
    const PITCH: u32 = 0x8;
    const PIXEL_FORMAT: u32 = 0x1000;
    const MIPMAP_COUNT: u32 = 0x2_0000;
    const LINEAR_SIZE: u32 = 0x8_0000;
    const FOURCC: u32 = 0x4;
    const TEXTURE: u32 = 0x1000;
    const COMPLEX: u32 = 0x8;
    const MIPMAP: u32 = 0x40_0000;
    const TEXTURE2D: u32 = 3;
    let mut out = [0u8; 148];
    let mut put = |at: usize, v: u32| out[at..at + 4].copy_from_slice(&v.to_le_bytes());
    let mips = mips.max(1);
    let block = block_bytes(format);
    let (size_flag, size) = match block {
        Some(b) => (LINEAR_SIZE, b * w.div_ceil(4).max(1) * h.div_ceil(4).max(1)),
        None => (PITCH, row),
    };
    let levels = if mips > 1 { MIPMAP_COUNT } else { 0 };
    put(0, u32::from_le_bytes(*b"DDS "));
    put(4, 124);
    put(8, CAPS | HEIGHT | WIDTH | PIXEL_FORMAT | levels | size_flag);
    put(12, h);
    put(16, w);
    put(20, size);
    put(28, mips);
    put(76, 32);
    put(80, FOURCC);
    put(84, u32::from_le_bytes(*b"DX10"));
    put(108, TEXTURE | if mips > 1 { COMPLEX | MIPMAP } else { 0 });
    put(128, dds_format(format));
    put(132, TEXTURE2D);
    put(140, 1);
    out
}

/// `f` of a read back's bytes (mapped for the call); none if it cannot be
/// mapped.
fn mapped<T>(r: &Readback, f: impl FnOnce(&[u8]) -> T) -> Option<T> {
    // (The buffer ends with the last row's bytes: no padding after it.)
    let len = r
        .subs
        .iter()
        .map(|s| s.offset + s.pitch * (u64::from(s.rows) * u64::from(s.depth)).saturating_sub(1) + s.row)
        .max()? as usize;
    let mut data = std::ptr::null_mut();
    // SAFETY: the card has filled the buffer (its list was waited for); the
    // mapping spans the subresources' footprints.
    unsafe {
        r.buffer.Map(0, None, Some(&mut data)).ok()?;
    }
    if data.is_null() {
        return None;
    }
    // SAFETY: as above; unmapped below, after the last use.
    let out = f(unsafe { std::slice::from_raw_parts(data.cast::<u8>(), len) });
    // SAFETY: mapped above.
    unsafe { r.buffer.Unmap(0, None) };
    Some(out)
}

/// The encoded indices are byte-exact; full-surface PNGs can be scaled or
/// drop alpha. Save the five original G-buffer texels at the query center.
fn porch_samples(dir: &Path, draws: &[OutDraw], reads: &[Readback]) {
    let mut out = String::from("order\tmrt\tx\ty\tformat\tlittle-endian bytes\n");
    for draw in draws.iter().filter(|d| d.passer && d.ps == "43e24028d4a1faef") {
        let (Some(order), Some([x, y, _, _])) = (draw.order, draw.area) else { continue };
        let (x, y) = ((x + 1) as u32, (y + 1) as u32);
        for (rt, t) in draw.targets.iter().take(5).enumerate() {
            let Some(r) = t.read.and_then(|i| reads.get(i)) else { continue };
            let Some(sub) = r.subs.first().filter(|s| x < r.width && y < s.rows && s.row == u64::from(r.width) * 4) else {
                continue;
            };
            let index = (sub.offset + u64::from(y) * sub.pitch + u64::from(x) * 4) as usize;
            let _ = mapped(r, |bytes| {
                if let Some(b) = bytes.get(index..index + 4) {
                    let _ = writeln!(out, "{order}\t{rt}\t{x}\t{y}\t{}\t{:02x}{:02x}{:02x}{:02x}", r.format, b[0], b[1], b[2], b[3]);
                }
            });
        }
    }
    if let Err(error) = std::fs::write(dir.join("porch-samples.tsv"), out) {
        tracing::warn!(%error, "porch sample texels not written");
    }
}

/// The rows of subresource `s` of `bytes`, without padding.
fn rows_of<'a>(bytes: &'a [u8], s: &Sub) -> impl Iterator<Item = &'a [u8]> {
    let (rows, depth) = (u64::from(s.rows), u64::from(s.depth));
    (0..rows * depth).filter_map(move |i| {
        let at = (s.offset + i * s.pitch) as usize;
        bytes.get(at..at + s.row as usize)
    })
}

/// Whether the first level's rows are all one value (the first row a
/// repeated element and every row the same): a cleared or never-written
/// texture. Pure, for testing.
pub(super) fn uniform(bytes: &[u8], s: &Sub, format: u32, width: u32) -> bool {
    let elements = match block_bytes(format) {
        Some(_) => width.div_ceil(4).max(1),
        None => width.max(1),
    } as usize;
    let mut rows = rows_of(bytes, s);
    let Some(first) = rows.next() else { return false };
    if first.is_empty() || !first.len().is_multiple_of(elements) {
        return false;
    }
    let unit = first.len() / elements;
    first.chunks_exact(unit).all(|e| e == &first[..unit]) && rows.all(|r| r == first)
}

/// Formats whose first level `crate::capture::to_rgba` turns into a picture
/// with the texel size it reads (not the depth-stencil formats, whose planes
/// are copied apart). Pure, for testing.
pub(super) fn png_format(format: u32) -> bool {
    cfg!(feature = "diagnostics") && matches!(format, 1..=2 | 9..=16 | 23..=47 | 48..=65 | 87..=93) && !matches!(format, 19..=22)
}

/// A read back's hash, whether its first level is uniform, and its picture's
/// planned file.
fn hash_of(r: &Readback, bytes: &[u8]) -> Done {
    let mut hasher = blake3::Hasher::new();
    for s in &r.subs {
        for row in rows_of(bytes, s) {
            hasher.update(row);
        }
    }
    let hash = crate::texexact::h64(&hasher.finalize());
    let uniform = r.subs.first().is_some_and(|s| uniform(bytes, s, r.format, r.width));
    let png = png_format(r.format) && r.subs.first().is_some_and(|s| s.rows >= r.height);
    let file = Some(format!("{}.{}", base_of(r, hash), if png { "png" } else { "dds" }));
    Done { hash, uniform, file }
}

/// A read back's file name without its extension.
fn base_of(r: &Readback, hash: u64) -> String {
    match r.name {
        Name::Texture => format!("tex-{hash:016x}"),
        Name::Target { order, addr } => format!("rt-{order}-{addr:x}"),
    }
}

/// Saves a read back's picture as planned in `d`: a PNG, or DDS (also when
/// the PNG fails: a panic in it is caught); the file written.
fn save(dir: &Path, r: &Readback, bytes: &[u8], d: &Done) -> Option<String> {
    let s = r.subs.first()?;
    let base = base_of(r, d.hash);
    if d.file.as_deref().is_some_and(|f| f.ends_with(".png")) {
        let first = bytes.get(s.offset as usize..)?;
        let png = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| picture(r.format, r.width, r.height, s, first)));
        match png {
            Ok(Some(png)) => {
                let name = format!("{base}.png");
                return std::fs::write(dir.join(&name), png).ok().map(|()| name);
            }
            Ok(None) => {}
            Err(_) => tracing::warn!(format = r.format, file = %base, "frame dump: a picture failed; written as DDS"),
        }
    }
    let mut dds = dds_header(r.format, r.width, r.height, r.mips, s.row as u32).to_vec();
    for level in r.subs.iter().take(r.mips.max(1) as usize) {
        for row in rows_of(bytes, level) {
            dds.extend_from_slice(row);
        }
    }
    let name = format!("{base}.dds");
    std::fs::write(dir.join(&name), dds).ok().map(|()| name)
}

/// Every other texel of every other row of a first level whose texels are
/// `texel` bytes (`w` by `h` texels, rows `pitch` apart): the level at half
/// size, rows tight. Pure, for testing.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) fn halved(rows: &[u8], w: usize, h: usize, pitch: usize, texel: usize) -> Option<Vec<u8>> {
    let (hw, hh) = ((w / 2).max(1), (h / 2).max(1));
    let mut out = Vec::with_capacity(hw * hh * texel);
    for y in 0..hh {
        let row = rows.get(2 * y * pitch..)?;
        for x in 0..hw {
            out.extend_from_slice(row.get(2 * x * texel..2 * x * texel + texel)?);
        }
    }
    Some(out)
}

/// The first level as a PNG (`crate::capture`'s colours; half size past
/// 2048 wide), if its format has a picture.
#[cfg(feature = "diagnostics")]
fn picture(format: u32, w: u32, h: u32, s: &Sub, first: &[u8]) -> Option<Vec<u8>> {
    if !png_format(format) || s.rows < h || w == 0 || h == 0 {
        return None;
    }
    let need = (s.pitch * u64::from(h - 1) + s.row) as usize;
    let rows = first.get(..need)?;
    // Past 2048 wide, halved before it is decoded (the decoding is per
    // texel, and a screen-sized float target is millions of them).
    if w > 2048 && s.row.is_multiple_of(u64::from(w)) {
        let texel = (s.row / u64::from(w)) as usize;
        let small = halved(rows, w as usize, h as usize, s.pitch as usize, texel)?;
        let (hw, hh) = ((w / 2).max(1), (h / 2).max(1));
        let rgba = crate::capture::to_rgba(format, hw as usize, hh as usize, hw as usize * texel, &small)?;
        return Some(crate::capture::png(hw, hh, hw as usize * 4, false, &rgba, false));
    }
    let rgba = crate::capture::to_rgba(format, w as usize, h as usize, s.pitch as usize, rows)?;
    Some(crate::capture::png(w, h, w as usize * 4, false, &rgba, false))
}

#[cfg(not(feature = "diagnostics"))]
fn picture(_: u32, _: u32, _: u32, _: &Sub, _: &[u8]) -> Option<Vec<u8>> {
    None
}

/// The constants' hash with each word that names a slot replaced by what the
/// slot holds (its host hash, else its title hash, else 0): equal across
/// runs when only slot numbers differ.
fn normalised(draw: &OutDraw, done: &[Option<Done>]) -> u64 {
    let at: HashMap<usize, u32> = draw.word_slots.iter().copied().collect();
    let content = |slot: u32| {
        draw.slots
            .iter()
            .find(|s| s.slot == slot)
            .and_then(|s| s.read.and_then(|i| done.get(i)?.as_ref().map(|d| d.hash)).or(s.title_hash))
            .unwrap_or(0)
    };
    let mut bytes = Vec::with_capacity(draw.words.len() * 4);
    for (i, w) in draw.words.iter().enumerate() {
        match at.get(&i) {
            Some(&slot) => {
                bytes.push(b'S');
                bytes.extend(content(slot).to_le_bytes());
            }
            None => bytes.extend(w.to_le_bytes()),
        }
    }
    crate::texexact::h64(&blake3::hash(&bytes))
}

/// The dump's own facts, for both files.
struct Head<'a> {
    tag: &'a str,
    frame: u64,
    pixel: Option<(f64, f64)>,
    picture: (u32, u32),
    screen: (u32, u32),
    summary: &'a Summary,
    notes: &'a [String],
}

/// A JSON string.
fn q(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn hex(v: u64) -> String {
    format!("\"{v:016x}\"")
}

fn opt_hex(v: Option<u64>) -> String {
    v.map_or_else(|| "null".into(), hex)
}

fn addr(v: u64) -> String {
    format!("\"{v:#x}\"")
}

fn opt<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map_or_else(|| "null".into(), |v| v.to_string())
}

fn file_of(read: Option<usize>, done: &[Option<Done>]) -> Option<&Done> {
    done.get(read?)?.as_ref()
}

fn writer_json(w: &Writer) -> String {
    let sources: Vec<String> = w
        .sources
        .iter()
        .map(|s| {
            format!(
                "{{\"slot\":{},\"kind\":{},\"format\":{},\"w\":{},\"h\":{},\"detiled_hash\":{},\"gpu_written\":{}}}",
                s.slot,
                q(s.kind),
                s.format,
                s.w,
                s.h,
                opt_hex(s.detiled),
                s.gpu
            )
        })
        .collect();
    format!(
        "{{\"frame\":{},\"vs\":{},\"ps\":{},\"slots\":{:?},\"constants_hash\":{},\"bake\":{},\"draws\":{},\"sources\":[{}]}}",
        w.frame,
        q(&w.vs),
        q(&w.ps),
        w.slots,
        hex(w.constants),
        w.bake,
        w.draws,
        sources.join(",")
    )
}

fn target_json(t: &OutTarget, done: &[Option<Done>]) -> String {
    let d = file_of(t.read, done);
    format!(
        "{{\"addr\":{},\"format\":{},\"w\":{},\"h\":{},\"host_hash\":{},\"uniform\":{},\"image\":{}}}",
        addr(t.addr),
        t.format,
        t.w,
        t.h,
        opt_hex(d.map(|d| d.hash)),
        opt(d.map(|d| d.uniform)),
        d.and_then(|d| d.file.as_deref()).map_or_else(|| "null".into(), q)
    )
}

fn slot_json(s: &OutSlot, done: &[Option<Done>]) -> String {
    let d = file_of(s.read, done);
    let writers: Vec<String> = s.writers.iter().map(writer_json).collect();
    let matches = match (s.title_hash, s.detiled_hash) {
        (Some(t), Some(u)) => Some(t == u),
        _ => None,
    };
    format!(
        "{{\"slot\":{},\"source\":{},\"kind_record\":{},\"kind_sync\":{},\"real\":{},\"addr\":{},\"format\":{},\"w\":{},\"h\":{},\"mips\":{},\
         \"host_hash\":{},\"title_hash\":{},\"detiled_hash\":{},\"title_matches_upload\":{},\"gpu_written\":{},\"uniform\":{},\
         \"image\":{},\"host_of\":{},\"writers\":[{}]}}",
        s.slot,
        q(&s.source),
        s.kind_record.map_or_else(|| "null".into(), q),
        s.kind_sync.map_or_else(|| "null".into(), q),
        s.real,
        addr(s.addr),
        s.format,
        s.w,
        s.h,
        s.mips,
        opt_hex(d.map(|d| d.hash)),
        opt_hex(s.title_hash),
        opt_hex(s.detiled_hash),
        opt(matches),
        s.gpu_written,
        opt(d.map(|d| d.uniform)),
        d.and_then(|d| d.file.as_deref()).map_or_else(|| "null".into(), q),
        q(s.host_of),
        writers.join(",")
    )
}

/// `draws.json`: the dump's facts, then every record (fields of the design;
/// a passer's slots and constants in full).
fn json(h: &Head, draws: &[OutDraw], done: &[Option<Done>], constants: &[Option<(u64, u64, String)>]) -> String {
    let s = h.summary;
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"version\":2,\"tag\":{},\"frame\":{},\"pixel\":{},\"picture\":[{},{}],\"screen\":[{},{}],\"records\":{},\"dispatches\":{},\
         \"dropped\":{},\"probed\":{},\"probed_quiet\":{},\"unprobed\":{},\"unprobed_why\":{{{}}},\"quiet_pipelines\":{{\"made\":{},\
         \"refused\":{},\"ms\":{}}},\"abandoned\":{},\"not_submitted\":{},\"passers\":{},\"read_bytes\":{},\"budget_bytes\":{},\
         \"over_budget\":{},\"title_hashed_bytes\":{},\"notes\":[{}],\n\"draws\":[",
        q(h.tag),
        h.frame,
        h.pixel.map_or_else(|| "null".into(), |(x, y)| format!("[{x},{y}]")),
        h.picture.0,
        h.picture.1,
        h.screen.0,
        h.screen.1,
        s.records,
        s.dispatches,
        s.dropped,
        s.probed,
        s.probed_quiet,
        s.unprobed,
        s.unprobed_why.iter().map(|(w, n)| format!("{}:{n}", q(w))).collect::<Vec<_>>().join(","),
        s.quiet_pipelines.0,
        s.quiet_pipelines.1,
        s.quiet_pipelines.2,
        s.abandoned,
        s.unsent,
        s.passers,
        s.read_bytes,
        s.budget,
        s.over_budget,
        s.title_hashed,
        h.notes.iter().map(|n| q(n)).collect::<Vec<_>>().join(",")
    );
    for (i, (d, c)) in draws.iter().zip(constants).enumerate() {
        let targets: Vec<String> = d.targets.iter().map(|t| target_json(t, done)).collect();
        let slots: Vec<String> = d.slots.iter().map(|s| slot_json(s, done)).collect();
        let _ = write!(
            out,
            "{}\n{{\"order\":{},\"seq\":{},\"list\":{},\"ordinal\":{},\"kind\":{},\"vs\":{},\"ps\":{},\"cs\":{},\"state\":{},\
             \"targets\":[{}],\"depth\":{},\"counts\":[{},{},{}],\"constants_hash\":{},\"constants_norm\":{},\"constants_file\":{},\
             \"pick\":{},\"pick_passed\":{},\"submitted\":{},\"probe\":{},\"samples\":{},\"box\":{},\"bake\":{},\"sig\":{},\
             \"slots\":[{}]}}",
            if i == 0 { "" } else { "," },
            opt(d.order),
            d.seq,
            addr(d.list as u64),
            d.ordinal,
            q(d.kind),
            q(&d.vs),
            q(&d.ps),
            q(&d.cs),
            q(&d.state),
            targets.join(","),
            d.depth.as_ref().map_or_else(|| "null".into(), |t| target_json(t, done)),
            d.counts[0],
            d.counts[1],
            d.counts[2],
            opt_hex(c.as_ref().map(|c| c.0)),
            opt_hex(c.as_ref().map(|c| c.1)),
            c.as_ref().map_or_else(|| "null".into(), |c| q(&c.2)),
            q(&d.pick),
            if d.samples.is_some() { d.passer.to_string() } else { "null".into() },
            d.submitted,
            d.probe.map_or_else(|| "null".into(), q),
            opt(d.samples),
            d.area.map_or_else(|| "null".into(), |a| format!("[{},{},{},{}]", a[0], a[1], a[2], a[3])),
            d.bake,
            hex(d.sig),
            slots.join(",")
        );
    }
    out.push_str("\n]}\n");
    out
}

/// A format's name for the chain.
fn format_name(format: u32) -> String {
    crate::texexact::audit::format_name(format)
}

/// The value after `key ` in a short state, if any.
fn state_word<'a>(state: &'a str, part: &str, key: &str) -> Option<&'a str> {
    let p = state.split("; ").find(|p| p.starts_with(part))?;
    let mut words = p.split_whitespace();
    while let Some(w) = words.next() {
        if w == key {
            return words.next();
        }
    }
    None
}

/// `chain.txt`: the passers in submission order, readable, with their
/// pictures' files; then the last passer of each target.
fn chain(h: &Head, draws: &[OutDraw], done: &[Option<Done>], constants: &[Option<(u64, u64, String)>]) -> String {
    let s = h.summary;
    let mb = |b: u64| b as f64 / f64::from(1u32 << 20);
    let mut out = String::new();
    let pixel = h.pixel.map_or_else(|| "none (VICTORY_FRAME_DUMP_PIXEL not set)".into(), |(x, y)| format!("{x},{y}"));
    let _ = writeln!(
        out,
        "frame dump of presented frame {} (tag {}): pixel {pixel} of a {}x{} picture of a {}x{} frame",
        h.frame, h.tag, h.picture.0, h.picture.1, h.screen.0, h.screen.1
    );
    let _ = writeln!(
        out,
        "records {} ({} dispatches, {} dropped); probed {} under a 3x3 box inside our occlusion query ({} drawn twice, {} with a \
         pipeline like their own that writes nothing: their stencil test writes); unprobed {} (covering the pixel, not probed); \
         not submitted by the finalization {}, of lists reset before their submission {}",
        s.records,
        s.dispatches,
        s.dropped,
        s.probed,
        s.probed - s.probed_quiet,
        s.probed_quiet,
        s.unprobed,
        s.unsent,
        s.abandoned
    );
    for (why, n) in &s.unprobed_why {
        let _ = writeln!(out, "   unprobed {n}: {why}");
    }
    let (made, refused, ms) = s.quiet_pipelines;
    let _ = writeln!(out, "pipelines that write nothing since the start: {made} made, {refused} refused, {ms} ms making them");
    let _ = writeln!(
        out,
        "read back {:.1} MB of the {:.0} MB cap ({} left out over it: title hash only); title memory hashed {:.1} MB",
        mb(s.read_bytes),
        mb(s.budget),
        s.over_budget,
        mb(s.title_hashed)
    );
    for n in h.notes {
        let _ = writeln!(out, "note: {n}");
    }
    let _ = writeln!(out, "\npassers (draws whose box at the pixel passed depth and stencil), in submission order: {}\n", s.passers);
    let mut last: Vec<(u64, u32, u64, u32, usize)> = Vec::new();
    for (n, (d, c)) in draws.iter().zip(constants).enumerate().filter(|(_, (d, _))| d.passer) {
        let blend = state_word(&d.state, "blend", "blend").unwrap_or("?");
        let depth_write = state_word(&d.state, "depth", "write").unwrap_or("?");
        let _ = writeln!(
            out,
            "#{n} order {} {} {}x{}x{} vs {} ps {}{} samples {} ({}) blend {blend} depth-write {depth_write} sig {:016x}",
            opt(d.order),
            d.kind,
            d.counts[0],
            d.counts[1],
            d.counts[2],
            d.vs,
            d.ps,
            if d.bake { " (bake program)" } else { "" },
            opt(d.samples),
            d.probe.unwrap_or("-"),
            d.sig
        );
        for (i, t) in d.targets.iter().enumerate() {
            let file = file_of(t.read, done).and_then(|d| d.file.clone()).unwrap_or_else(|| "not read".into());
            let _ = writeln!(out, "   target {i}: {:#x} {} {}x{} -> {file}", t.addr, format_name(t.format), t.w, t.h);
            last.retain(|l| l.0 != t.addr);
            last.push((t.addr, t.format, t.w, t.h, n));
        }
        if let Some(t) = &d.depth {
            let _ = writeln!(out, "   depth: {:#x} {} {}x{}", t.addr, format_name(t.format), t.w, t.h);
        }
        if let Some((raw, norm, file)) = c {
            let _ = writeln!(out, "   constants {raw:016x} (normalised {norm:016x}) -> {file}");
        }
        for sl in d.slots.iter().filter(|s| s.real) {
            let dn = file_of(sl.read, done);
            let after = sl.kind_sync.unwrap_or("not looked at");
            let upload = match (sl.title_hash, sl.detiled_hash) {
                (Some(t), Some(u)) if t == u => " (title memory = last upload)",
                (Some(_), Some(_)) => " (TITLE MEMORY DIFFERS FROM THE LAST UPLOAD)",
                _ => "",
            };
            let _ = writeln!(
                out,
                "   slot {} ({}) {}/{after} {} {}x{} x{} @{:#x}: host {} title {} detiled {}{upload}{}{} -> {}",
                sl.slot,
                sl.source,
                sl.kind_record.unwrap_or("?"),
                format_name(sl.format),
                sl.w,
                sl.h,
                sl.mips,
                sl.addr,
                dn.map_or_else(|| "-".into(), |d| format!("{:016x}", d.hash)),
                sl.title_hash.map_or_else(|| "-".into(), |v| format!("{v:016x}")),
                sl.detiled_hash.map_or_else(|| "-".into(), |v| format!("{v:016x}")),
                if sl.gpu_written { " gpu-written" } else { "" },
                if dn.is_some_and(|d| d.uniform) { " UNIFORM" } else { "" },
                dn.and_then(|d| d.file.clone()).unwrap_or_else(|| format!("not read ({})", sl.host_of)),
            );
            if sl.gpu_written && sl.writers.is_empty() {
                let _ = writeln!(out, "      writers: none known (screen-sized, or written before the registry's window)");
            }
            for w in &sl.writers {
                let sources: Vec<String> = w
                    .sources
                    .iter()
                    .map(|s| {
                        format!(
                            "{} {} {}x{} {}{}",
                            s.slot,
                            format_name(s.format),
                            s.w,
                            s.h,
                            s.kind,
                            s.detiled.map_or_else(String::new, |h| format!(" detiled {h:016x}"))
                        )
                    })
                    .collect();
                let _ = writeln!(
                    out,
                    "      writer: frame {} vs {} ps {}{} x{} constants {:016x} slots {:?}{}",
                    w.frame,
                    w.vs,
                    w.ps,
                    if w.bake { " (bake)" } else { "" },
                    w.draws,
                    w.constants,
                    w.slots,
                    if sources.is_empty() { String::new() } else { format!(" sources [{}]", sources.join("; ")) }
                );
            }
        }
        let noise = d.slots.iter().filter(|s| !s.real).count();
        if noise > 0 {
            let _ = writeln!(out, "   ({noise} candidate words name no title texture)");
        }
    }
    let _ = writeln!(out, "\nlast passer of each target (the shirt's draw: the last opaque passer into the albedo target):");
    for (a, f, w, hh, n) in &last {
        let d = &draws[*n];
        let _ = writeln!(out, "   {a:#x} {} {w}x{hh}: #{n} order {} ps {}", format_name(*f), opt(d.order), d.ps);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The DDS header: magic, the 124-byte header with height, width, the
    /// first level's size and the level count, the DX10 pixel format, then
    /// the format (typeless as its plain format), a 2D texture, one slice.
    #[test]
    fn the_dds_header_names_size_levels_and_format() {
        let h = dds_header(98, 1024, 512, 11, 4096);
        let at = |i: usize| u32::from_le_bytes(h[i..i + 4].try_into().unwrap());
        assert_eq!(h.len(), 148);
        assert_eq!(&h[..4], b"DDS ");
        assert_eq!((at(4), at(12), at(16), at(28)), (124, 512, 1024, 11));
        assert_eq!(at(20), 16 * 256 * 128, "BC7: the first level's linear size");
        assert_ne!(at(8) & 0x8_0000, 0, "linear size");
        assert_ne!(at(8) & 0x2_0000, 0, "levels");
        assert_eq!((at(76), at(80)), (32, 4));
        assert_eq!(&h[84..88], b"DX10");
        assert_eq!(at(108), 0x1000 | 0x8 | 0x40_0000);
        assert_eq!((at(128), at(132), at(136), at(140), at(144)), (98, 3, 0, 1, 0));
        // BC1, typeless, one level: 8-byte blocks, its unorm format.
        let h = dds_header(70, 6, 6, 1, 16);
        let at = |i: usize| u32::from_le_bytes(h[i..i + 4].try_into().unwrap());
        assert_eq!((at(20), at(28), at(128), at(108)), (8 * 2 * 2, 1, 71, 0x1000));
        assert_eq!(at(8) & 0x2_0000, 0);
        // Not compressed: the row's bytes as its pitch.
        let h = dds_header(10, 64, 64, 1, 512);
        let at = |i: usize| u32::from_le_bytes(h[i..i + 4].try_into().unwrap());
        assert_eq!((at(20), at(8) & 0x8, at(128)), (512, 0x8, 10));
        assert_eq!((dds_format(27), dds_format(90), dds_format(29)), (28, 87, 29));
        assert_eq!((block_bytes(71), block_bytes(80), block_bytes(98), block_bytes(28)), (Some(8), Some(8), Some(16), None));
    }

    /// A big level is halved before it is decoded: every other texel of
    /// every other row, rows tight; the depth-stencil formats (whose planes
    /// are copied apart) get no picture.
    #[test]
    fn a_big_level_is_halved_and_depth_stencil_formats_get_no_picture() {
        // 4x2 texels of 2 bytes, rows 12 bytes apart (4 of padding).
        let rows: Vec<u8> = (0..24u8).collect();
        assert_eq!(halved(&rows, 4, 2, 12, 2), Some(vec![0, 1, 4, 5]));
        assert_eq!(halved(&rows[..10], 4, 2, 12, 2), Some(vec![0, 1, 4, 5]), "only the rows kept are read");
        assert_eq!(halved(&rows[..3], 4, 2, 12, 2), None);
        for f in 19..=22 {
            assert!(!png_format(f), "format {f}");
        }
        assert!(!png_format(98), "BC7: DDS");
        assert_eq!(png_format(28), cfg!(feature = "diagnostics"));
    }

    /// A cleared texture is uniform; one texel or row apart is not; the rows'
    /// padding is not looked at.
    #[test]
    fn a_cleared_level_is_uniform_and_padding_is_left_out() {
        let s = Sub { offset: 0, pitch: 16, rows: 2, row: 8, depth: 1 };
        // Two rows of two RGBA texels, 8 bytes of padding each.
        let mut bytes = vec![0u8; 32];
        for r in 0..2 {
            for t in 0..2 {
                bytes[r * 16 + t * 4..r * 16 + t * 4 + 4].copy_from_slice(&[1, 2, 3, 4]);
            }
            bytes[r * 16 + 8..r * 16 + 16].copy_from_slice(&[r as u8 + 9; 8]);
        }
        assert!(uniform(&bytes, &s, 28, 2));
        let mut other = bytes.clone();
        other[20] = 7;
        assert!(!uniform(&other, &s, 28, 2), "one texel apart");
        assert_eq!(rows_of(&bytes, &s).map(<[u8]>::len).sum::<usize>(), 16, "padding left out");
    }
}
