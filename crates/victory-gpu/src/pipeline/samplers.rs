//! Static samplers given to the card's driver in one order in every process.
//!
//! The driver (NVIDIA; measured upstream on a 4070 SUPER) keeps static
//! samplers in a table of its own, in the order in which a process first
//! makes each, and a compiled pipeline holds its samplers' places in that
//! table (`library::with_static_samplers`). The title's pipelines are made
//! by several threads in the order the title asks for them, so the places
//! differ from run to run. Upstream measured what that costs the driver's
//! own cache on disk, which finds a pipeline again only where those places
//! are the same: 120 pipelines made from a folder never used before took
//! 13.6 s, 0.6 s again in the same order, 2.5 s in the reverse order
//! (compiled again); the title started to its menu compiled 15 pipelines a
//! second for 13 s on every start, and the driver's cache grew by 46 MB
//! with every such start.
//!
//! So every distinct static sampler is written to a list in the cache
//! ([`FILE`], beside the pipeline library, one line each, in the order
//! first met), and every process makes them all in that order when its
//! device is made ([`prime`]), in root signatures of their own that live as
//! long as the process: a sampler's place is then its line in the list,
//! whoever asks first. A sampler met later ([`know`]) is added at the end,
//! by one process at a time. Upstream counted 28 in the title (the driver's
//! table holds 2,032).
//!
//! `VICTORY_SAMPLER_ORDER=0`: in the order each process makes them, as
//! before.
//!
//! A pipeline whose static samplers were all made by [`prime`] ([`primed`])
//! is stored in and loaded from the pipeline library again: their places
//! are the same in every process that primed with the same list (port of
//! tshadofr/Leila patch 0006, their commit `bce676ee9`).

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use victory_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

/// The list, beside the pipeline library.
const FILE: &str = "static-samplers.txt";

/// A sampler as the host is given it: filter, the three address modes, the
/// LOD bias (bits), the anisotropy, the comparison, the border, the least
/// and the greatest LOD (bits).
type Words = [u32; 10];

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Those made so far in this process, for [`know`]'s quick answer.
static SEEN: RwLock<Option<HashSet<Words>>> = RwLock::new(None);

struct Made {
    known: HashSet<Words>,
    /// The root signatures that hold them: kept, so that the driver keeps
    /// their places.
    kept: Vec<ID3D12RootSignature>,
}

// SAFETY: D3D12 objects are free-threaded; these are only held.
unsafe impl Send for Made {}

static MADE: Mutex<Option<Made>> = Mutex::new(None);

/// On unless `VICTORY_SAMPLER_ORDER=0`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SAMPLER_ORDER").is_none_or(|v| v != "0"))
}

/// The list is kept in `dir` (the pipelines' folder of the cache) from now on.
pub(crate) fn use_folder(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// Makes the samplers of the list, in its order: called when the device is
/// made, before anything else has a static sampler.
pub(crate) fn prime(device: &ID3D12Device) {
    if on() {
        let made = sync(device, &[]);
        tracing::info!(samplers = made.len(), "static samplers made in the order of the cache's list (VICTORY_SAMPLER_ORDER)");
        let _ = AT_START.set(made.into_iter().zip(0u32..).collect());
    }
}

/// The samplers [`prime`] made, with their order among them: the list as it
/// was when the device was made, before anything else had a static
/// sampler. Their places in the driver's table follow that order, in this
/// process and in every other that primed with the same lines. (A sampler
/// added later lands after whatever our own passes made meanwhile, which
/// differs from run to run: not counted.)
static AT_START: OnceLock<HashMap<Words, u32>> = OnceLock::new();

/// Where every one of `samplers` was made by [`prime`]: their places among
/// the primed ones, in the same order, so that a pipeline with these may
/// be stored in the pipeline library and loaded by another process
/// (`library::with_static_samplers`; the places go into its name there).
/// `None` if one was not, without a list (`VICTORY_SAMPLER_ORDER=0`), or
/// with `VICTORY_LIBRARY_PRIMED=0` (pipelines with static samplers never
/// in the library, as before). Port of tshadofr/Leila patch 0006
/// (`bce676ee9`).
///
/// Measured there on an RTX 2060 SUPER, driver 617.42 (upstream's
/// `lut3d_probe`): a pipeline stored after ten other static samplers and
/// loaded in a process that made the same ten first filtered as when made
/// in the process (0.3855 to 0.3899 along the diagonal); loaded in one that
/// made none first, it sampled nearest (0.3750 throughout). Why it matters:
/// in a run with the library holding none of them, 1,463 of the 2,842
/// pipelines started early were compiled in the run, by workers at a low
/// priority beside the title's threads, the last of them nine minutes in,
/// with 74 to 319 draws a frame dropped until then.
pub(crate) fn primed(samplers: &[D3D12_STATIC_SAMPLER_DESC]) -> Option<Vec<u32>> {
    static ON: OnceLock<bool> = OnceLock::new();
    if !on() || !*ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_PRIMED").is_none_or(|v| v != "0")) {
        return None;
    }
    let at_start = AT_START.get()?;
    samplers.iter().map(|s| at_start.get(&desc_words(s)).copied()).collect()
}

/// For the library's line (`library::sampler_line`): the samplers [`prime`]
/// made, and those made since (added to the list in this run).
pub(crate) fn counts() -> (usize, usize) {
    let primed = AT_START.get().map_or(0, HashMap::len);
    let made = MADE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |m| m.kept.len());
    (primed, made.saturating_sub(primed))
}

/// The host's description of `s`, at register `register` of `space` for
/// the stages `visibility` names (`host::HostPipeline::new`).
pub(crate) fn host_desc(
    s: &StaticSampler,
    register: u32,
    space: u32,
    visibility: D3D12_SHADER_VISIBILITY,
) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(s.filter as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
        MipLODBias: s.mip_lod_bias,
        MaxAnisotropy: s.max_anisotropy,
        ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
        MinLOD: s.min_lod,
        MaxLOD: s.max_lod,
        ShaderRegister: register,
        RegisterSpace: space,
        ShaderVisibility: visibility,
    }
}

/// [`words`] of a sampler as the host was given it.
fn desc_words(s: &D3D12_STATIC_SAMPLER_DESC) -> Words {
    [
        s.Filter.0 as u32,
        s.AddressU.0 as u32,
        s.AddressV.0 as u32,
        s.AddressW.0 as u32,
        s.MipLODBias.to_bits(),
        s.MaxAnisotropy,
        s.ComparisonFunc.0 as u32,
        s.BorderColor.0 as u32,
        s.MinLOD.to_bits(),
        s.MaxLOD.to_bits(),
    ]
}

/// A shader with these static samplers was translated, or is about to get a
/// pipeline: those not yet in the list are added to it and made.
pub(crate) fn know(samplers: &[StaticSampler]) {
    if samplers.is_empty() || !on() {
        return;
    }
    // Not `host()`: a translation must not open the device.
    let Some(host) = crate::host::host_if_made() else { return };
    let words: Vec<Words> = samplers.iter().map(words).collect();
    {
        let seen = SEEN.read().unwrap_or_else(|e| e.into_inner());
        if seen.as_ref().is_some_and(|seen| words.iter().all(|w| seen.contains(w))) {
            return;
        }
    }
    sync(&host.device, &words);
}

/// A sampler's [`Words`], as `host::HostPipeline::new` gives it to the host.
fn words(s: &StaticSampler) -> Words {
    let [u, v, w] = s.address;
    [
        s.filter,
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

fn line(w: &Words) -> String {
    w.iter().map(|v| format!("{v:x}")).collect::<Vec<_>>().join(" ")
}

fn parse(line: &str) -> Option<Words> {
    let mut words = [0u32; 10];
    let mut given = line.split_ascii_whitespace();
    for w in &mut words {
        *w = u32::from_str_radix(given.next()?, 16).ok()?;
    }
    given.next().is_none().then_some(words)
}

/// The list's file, open for this process alone (others wait in their own
/// call of this), or `None` without a folder or after ten seconds.
fn open_alone() -> Option<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    let dir = DIR.get()?;
    let _ = std::fs::create_dir_all(dir);
    let began = Instant::now();
    loop {
        match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .share_mode(0)
            .open(dir.join(FILE))
        {
            Ok(file) => return Some(file),
            // (Another process has it open.)
            Err(_) if began.elapsed() < Duration::from_secs(10) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => {
                tracing::warn!(error = %e, "the list of static samplers could not be opened; their order is this process's own");
                return None;
            }
        }
    }
}

/// What a process that has made `known` makes now, in order: the samplers
/// of the `listed` text it has not made yet, in the list's order, then
/// `mine` where new; and the lines that add `mine`'s new ones to the list.
/// `known` takes them all.
fn merge(listed: &str, known: &mut HashSet<Words>, mine: &[Words]) -> (Vec<Words>, String) {
    let mut new = Vec::new();
    for w in listed.lines().filter_map(parse) {
        if known.insert(w) {
            new.push(w);
        }
    }
    let mut added = String::new();
    for w in mine {
        if known.insert(*w) {
            new.push(*w);
            added.push_str(&line(w));
            added.push('\n');
        }
    }
    if !added.is_empty() && !listed.is_empty() && !listed.ends_with('\n') {
        added.insert(0, '\n');
    }
    (new, added)
}

/// Makes what the list holds and this process has not made yet, in the
/// list's order, then `mine` where new (added to the list). Those made now,
/// in the order made (the host refused none of them).
fn sync(device: &ID3D12Device, mine: &[Words]) -> Vec<Words> {
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(|| Made { known: HashSet::new(), kept: Vec::new() });
    let mut file = open_alone();
    let mut listed = String::new();
    if let Some(file) = &mut file {
        let _ = file.read_to_string(&mut listed);
    }
    let (new, added) = merge(&listed, &mut made.known, mine);
    let mut made_now = Vec::with_capacity(new.len());
    for w in &new {
        match root_with(device, w) {
            Ok(root) => {
                made.kept.push(root);
                made_now.push(*w);
            }
            Err(e) => tracing::warn!(error = %e, sampler = line(w), "a static sampler of the list was refused"),
        }
    }
    if let Some(file) = &mut file
        && !added.is_empty()
        && let Err(e) = file.seek(SeekFrom::End(0)).and_then(|_| file.write_all(added.as_bytes()))
    {
        tracing::warn!(error = %e, "the list of static samplers was not written");
    }
    drop(file);
    let mut seen = SEEN.write().unwrap_or_else(|e| e.into_inner());
    seen.get_or_insert_default().extend(new);
    made_now
}

/// A root signature with the one static sampler `w`.
fn root_with(device: &ID3D12Device, w: &Words) -> windows::core::Result<ID3D12RootSignature> {
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(w[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[3] as i32),
        MipLODBias: f32::from_bits(w[4]),
        MaxAnisotropy: w[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(w[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(w[7] as i32),
        MinLOD: f32::from_bits(w[8]),
        MaxLOD: f32::from_bits(w[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumStaticSamplers: 1,
                pStaticSamplers: &sampler,
                ..Default::default()
            },
        },
    };
    // SAFETY: the description points at `sampler`, which lives through the
    // call; the blob is read in full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_reads_back_as_its_sampler() {
        let w: Words = [0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0x4140_0000];
        assert_eq!(parse(&line(&w)), Some(w));
        assert_eq!(parse("15 3 3"), None);
        assert_eq!(parse("15 3 3 3 0 1 1 0 0 41400000 7"), None);
        assert_eq!(parse(""), None);
    }

    /// The list's samplers come first, in its order; a process's own come
    /// after, once each, and only those the list lacks are added to it.
    #[test]
    fn the_list_comes_first_and_grows_at_its_end() {
        let a: Words = [0x14, 3, 3, 3, 0, 1, 0, 0, 0, 0];
        let b: Words = [0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0x4140_0000];
        let c: Words = [0x55, 1, 1, 1, 0, 16, 0, 0, 0, 0x7f7f_ffff];
        let listed = format!("{}\n{}", line(&b), line(&a));
        let mut known = HashSet::new();
        let (new, added) = merge(&listed, &mut known, &[c, a, c]);
        assert_eq!(new, [b, a, c]);
        // The list had no final line break: one goes before the new line.
        assert_eq!(added, format!("\n{}\n", line(&c)));
        // Made already: nothing again, nothing added.
        let (new, added) = merge(&format!("{listed}{added}"), &mut known, &[a, b, c]);
        assert!(new.is_empty() && added.is_empty());
        // A line that does not read is passed over.
        let mut fresh = HashSet::new();
        let (new, _) = merge("not a sampler\n15 3 3\n", &mut fresh, &[]);
        assert!(new.is_empty());
    }

    /// A sampler as the host is given it has the words of its list line:
    /// what [`primed`] compares is what the list holds.
    #[test]
    fn a_host_sampler_has_the_words_of_its_line() {
        // (The console's four words: clamp in all three, a linear filter.)
        let s = StaticSampler::from_words([0x0000_0492, 0x0000_0000, 0x0550_0000, 0x0000_0000]);
        let d = host_desc(&s, 3, 1, D3D12_SHADER_VISIBILITY_PIXEL);
        assert_eq!(desc_words(&d), words(&s));
        assert_eq!(parse(&line(&desc_words(&d))), Some(words(&s)));
        // Another register, space or stage: the same sampler.
        assert_eq!(desc_words(&host_desc(&s, 0, 0, D3D12_SHADER_VISIBILITY_ALL)), words(&s));
    }

    /// A list line makes a root signature on the host (with a host GPU).
    #[test]
    fn a_listed_sampler_makes_a_root_signature() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let s = StaticSampler::from_words([0x0000_0492, 0x0000_0000, 0x0550_0000, 0x0000_0000]);
        assert!(root_with(&host.device, &words(&s)).is_ok());
    }
}
