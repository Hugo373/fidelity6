//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// Whether its code walks the ray-tracing structures, once looked at
    /// ([`Shader::walks`]).
    #[cfg(windows)]
    walks: OnceLock<bool>,
    /// A pixel shader translated for draws under the console's sample mask
    /// ([`Shader::masked`]).
    #[cfg(windows)]
    masked: bool,
    #[cfg(windows)]
    masked_twin: OnceLock<Arc<Shader>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                walks: OnceLock::new(),
                #[cfg(windows)]
                masked: false,
                #[cfg(windows)]
                masked_twin: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Every possible buffer store uses a named root UAV, not a heap index
    /// or the title's GPU address directory.
    pub(crate) root_uav_only: bool,
    /// Compute thread-group dimensions `[x, y, z]` (`[0; 3]` for non-compute).
    pub(crate) threads: [u32; 3],
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = translate(&self.container, self.masked);
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }

    /// This pixel shader as translated for draws under the console's sample
    /// mask (`victory_shader::emit::with_pixel_mask`): another shader to
    /// pipelines and the pipeline library (its hash ends in "-mask").
    pub(crate) fn masked(&self) -> Arc<Shader> {
        self.masked_twin
            .get_or_init(|| {
                Arc::new(Shader {
                    stage: self.stage,
                    hash: format!("{}-mask", self.hash),
                    container: self.container.clone(),
                    translated: OnceLock::new(),
                    walks: OnceLock::new(),
                    masked: true,
                    masked_twin: OnceLock::new(),
                })
            })
            .clone()
    }

    /// The 16-hex console shader hash without any `-mask` twin suffix.
    pub(crate) fn base_hash(&self) -> &str {
        self.hash.strip_suffix("-mask").unwrap_or(&self.hash)
    }
}

#[cfg(windows)]
fn translate(container: &[u8], masked: bool) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = if masked {
        crate::shader_cache::host_shader_masked(container)?
    } else {
        crate::shader_cache::host_shader(container)?
    };
    let stores = programs.is_empty() || programs.iter().any(stores);
    let root_uav_only = stores && !programs.is_empty() && explicit_uav_bindings(&host);
    let main = programs.into_iter().find(|p| {
        matches!(
            p.stage,
            HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
        )
    });
    let threads = match main.as_ref().map(|p| &p.io) {
        Some(victory_shader::native::StageIo::Cs(cs)) => cs.threads,
        _ => [0; 3],
    };
    let used = main.map(|p| p.used).unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views, &host.half_views);
    Ok(Translated {
        host,
        used,
        tables,
        stores,
        root_uav_only,
        threads,
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). Host pipeline creation failures are
/// cached by `make::Pending` and stop the builder. A dispatch that cannot
/// bind is retried after a rest, without requiring a new pipeline.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    state: BuilderState,
}

#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum BuilderState {
    Unchecked,
    Running,
    Resting(u64),
    Unavailable,
}

#[cfg(windows)]
impl BuilderState {
    fn after_rest(self, frame: u64) -> Self {
        match self {
            Self::Resting(until) if frame >= until => Self::Unchecked,
            state => state,
        }
    }
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    state: BuilderState::Unchecked,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

#[cfg(windows)]
impl Shader {
    /// Whether the program walks the ray-tracing structures: its code has
    /// an `image_bvh_intersect_ray` or `image_bvh64_intersect_ray`. Looked
    /// at once, when a dispatch first asks.
    fn walks(&self) -> bool {
        *self.walks.get_or_init(|| container_walks(&self.container))
    }
}

/// Whether a console container's code tests rays against the nodes of a
/// ray-tracing structure.
#[cfg(windows)]
fn container_walks(container: &[u8]) -> bool {
    use victory_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(|p| code_walks(&p.code)))
}

/// Whether native code has a ray-tracing node test.
#[cfg(windows)]
fn code_walks(code: &[u8]) -> bool {
    victory_shader::gfx10::decode(code).is_ok_and(|code| code.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh"))))
}

/// Dispatches held back by [`walk_held`] since the last frame line.
#[cfg(windows)]
pub(crate) static WALKS_HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a dispatch with the title's pipeline `this` is held back
/// because its program walks ray-tracing structures nothing has built
/// (`VICTORY_BVH_HOLD=1`; off by default).
///
/// The structure builder does not run (see [`Builder`]: only with
/// `VICTORY_BVH_BUILDER=1`, and then only whole, which a host of 32-lane
/// waves does not manage yet). The title's ray-traced passes run all the
/// same: 64 programs of its shader pack test rays against structure nodes
/// (ray-traced shadows, screen probes, reflections, the irradiance cache;
/// one of them, `CS_IrradianceCache_ShadowTrace_WithFar` f607780aa8e502d0,
/// from the first world frame on in every run). Each walks, in a loop the
/// title bounds at 65,535 steps a wave, whatever bytes lie where the
/// structure would be: what it returns is not a picture of the scene, and
/// how long it runs depends on those bytes. Upstream's pull request 2311
/// measured a card hung in exactly that dispatch on an NVIDIA card, every
/// run, and both card losses of ours since the draw windows' own fault was
/// fixed (runs 208 and 224) came within a second of the first use of the
/// programs that shade those rays' hits (`CS_RaytracingResolve`).
///
/// With the switch such a dispatch is dropped until the builder has run
/// whole. What the passes would have written stays as the title left it
/// (their targets are not cleared by us): the picture has to be looked at.
#[cfg(windows)]
pub(crate) fn walk_held(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if this.is_null() || !*ON.get_or_init(|| std::env::var_os("VICTORY_BVH_HOLD").is_some_and(|v| v == "1")) {
        return false;
    }
    let p = pipeline(this);
    if !p.shaders.iter().any(|s| s.stage == "compute" && s.walks()) {
        return false;
    }
    // (Asked only for the few programs that walk: the lock is the builder's.)
    if BUILDER.lock().unwrap_or_else(|e| e.into_inner()).state == BuilderState::Running {
        return false;
    }
    if WALKS_HELD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                shaders = ?p.shaders,
                "a dispatch of a program that walks ray-tracing structures is held back: the structure builder has not                  built them (VICTORY_BVH_HOLD=1); the first one"
            );
        });
    }
    true
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs until it can be
/// tried again.
#[cfg(windows)]
pub(crate) fn builder_off(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if matches!(b.state, BuilderState::Unchecked | BuilderState::Running) {
        b.state = BuilderState::Resting(crate::frame::current() + BUILDER_REST);
        tracing::warn!(why, "the ray-tracing structure builder is turned off until it can be tried again: its stages run all or none");
    }
}

/// How many frames the builder rests after a failed attempt before it is tried
/// again (upstream `cd9355206d` rests it too; the exact interval is ours).
#[cfg(windows)]
const BUILDER_REST: u64 = 64;

/// For the window caption: `RT on`, `RT off` (`VICTORY_BVH_BUILDER` is not
/// `1`) or `RT stopped` (allowed, but one of its programs had no host
/// pipeline, so it rests).
#[cfg(windows)]
fn builder_allowed() -> bool {
    static ALLOWED: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"));
    *ALLOWED
}

#[cfg(windows)]
pub(crate) fn builder_caption() -> &'static str {
    if !builder_allowed() {
        return "RT off";
    }
    if matches!(
        BUILDER.lock().unwrap_or_else(|e| e.into_inner()).state,
        BuilderState::Resting(_) | BuilderState::Unavailable
    ) {
        "RT stopped"
    } else {
        "RT on"
    }
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    if !builder_allowed() {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.state = b.state.after_rest(crate::frame::current());
    match b.state {
        BuilderState::Running => return true,
        BuilderState::Resting(_) | BuilderState::Unavailable => return false,
        BuilderState::Unchecked => {}
    }
    let missing = b.pipelines.iter().filter(|p| !make::now(p)).count();
    if missing != 0 {
        b.state = BuilderState::Unavailable;
        #[cfg(feature = "diagnostics")]
        tracing::info!(
            which = ?b.pipelines.iter().filter_map(|p| make::missing(p)).collect::<Vec<_>>(),
            "missing ray-tracing structure builder pipelines"
        );
        tracing::warn!(
            missing,
            of = b.pipelines.len(),
            "the ray-tracing structure builder stopped: not all of its programs have a host pipeline"
        );
        return false;
    }
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.state = BuilderState::Running;
    true
}

/// The emitter uses the resource-heap feature for every non-root resource
/// handle. No feature record is not proof; neither is a guessed list of
/// currently bound descriptors for a heap-indexed shader.
#[cfg(windows)]
fn explicit_uav_bindings(host: &victory_shader::emit::HostShader) -> bool {
    use victory_shader::{Container, FourCC, emit::SLOT_MEMORY};
    const RESOURCE_HEAP: u64 = 0x0200_0000; // DXIL SFI0: resource descriptor heap indexing.
    !host.root_srvs.contains(&SLOT_MEMORY)
        && Container::parse(&host.dxil).ok()
            .and_then(|container| container.part(FourCC::SFI0).map(|part| part.data))
            .and_then(|data| <[u8; 8]>::try_from(data).ok())
            .is_some_and(|bits| u64::from_le_bytes(bits) & RESOURCE_HEAP == 0)
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// The host pipeline with its pixel shader translated for the console's
    /// sample mask, made on the first draw under one ([`host_pipeline_masked`]);
    /// `None` without a pixel shader.
    #[cfg(windows)]
    masked: OnceLock<Option<Arc<make::Pending>>>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// Whether any skip rule (`VICTORY_SKIP_PIPELINES`, `VICTORY_BVH_SKIP`)
    /// matches this pipeline, avoiding per-draw shader scans.
    #[cfg(all(windows, feature = "diagnostics"))]
    skip_candidate: bool,
    /// Its place among the builder's pipelines, in creation order
    /// (`VICTORY_BVH_SKIP`, diagnostics).
    #[cfg(windows)]
    builder_index: usize,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
    // VIcky: `VICTORY_FRAME_DUMP_ON_BIND` and `VICTORY_CAPTURE_ON_BIND` arm
    // their frames at a shader's first bind.
    #[cfg(windows)]
    {
        let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
        crate::host::trail(|| format!("first bind, frame {frame}: [{}]", hashes.join(", ")));
        crate::draw::frame_dump::first_bind(&hashes);
        #[cfg(feature = "diagnostics")]
        crate::capture::first_bind(&hashes);
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The host pipeline of a title pipeline for a draw under the console's
/// sample mask: its pixel shader discards the pixels the mask leaves out
/// (`victory_shader::emit::with_pixel_mask`). `None` while it is being made
/// (its first use starts that) or when there is none; the draw then takes
/// [`host_pipeline`].
#[cfg(windows)]
pub(crate) fn host_pipeline_masked<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let masked = p
        .masked
        .get_or_init(|| {
            let ps = p.shaders.iter().position(|s| s.stage == "pixel")?;
            let mut shaders = p.shaders.clone();
            shaders[ps] = shaders[ps].masked();
            let graphics = p.host.graphics.as_deref().map(|g| Box::new(g.clone()));
            Some(Arc::new(make::Pending::new(shaders, graphics)))
        })
        .as_ref()?;
    make::made_or_start(masked)
}

/// VIcky (`VICTORY_FRAME_DUMP`, `crate::draw::frame_dump`): a pipeline like
/// title pipeline `this`'s host pipeline that writes nothing
/// ([`host::quiet_pipeline`]), made now on this thread; `Err` says why not.
#[cfg(windows)]
pub(crate) fn quiet_pipeline(this: This) -> Result<windows::Win32::Graphics::Direct3D12::ID3D12PipelineState, String> {
    let p = host_pipeline(this).ok_or("no host pipeline")?;
    if p.compute {
        return Err("a compute pipeline".into());
    }
    let g = pipeline(this).host.graphics.as_deref().ok_or("no graphics state kept")?;
    host::quiet_pipeline(p, g).map_err(|e| format!("the host refused it ({e})"))
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
#[cfg(all(windows, feature = "diagnostics"))]
static DROPPED_BUILDER_OFF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(all(windows, feature = "diagnostics"))]
static DROPPED_WALK_HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(all(windows, feature = "diagnostics"))]
const WHY_BUILDER_OFF: &str = "a stage of the ray-tracing structure builder, which is off";
#[cfg(all(windows, feature = "diagnostics"))]
const WHY_WALK_HELD: &str = "a walk of ray-tracing structures that are not built (VICTORY_BVH_HOLD=1)";

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    parse_skips(value).into_iter().map(|s| s.hash).collect()
}

/// One entry of `VICTORY_SKIP_PIPELINES`: the draws and dispatches of the
/// pipelines with this shader are dropped, all of them or (`<hash>@<n>`)
/// all after the first `n` (since the start: whether what a program wrote
/// once stays wrong, or what it writes each frame).
#[cfg(all(windows, feature = "diagnostics"))]
struct Skip {
    hash: String,
    after: Option<u64>,
    seen: std::sync::atomic::AtomicU64,
}

/// `VICTORY_SKIP_PIPELINES=<hash>[@<n>],...` (16-digit shader hashes).
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skips(value: &str) -> Vec<Skip> {
    value
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .filter_map(|entry| {
            let (hash, after) = match entry.split_once('@') {
                Some((hash, n)) => match n.trim().parse::<u64>() {
                    Ok(n) => (hash.trim(), Some(n)),
                    Err(_) => {
                        tracing::warn!(entry, "VICTORY_SKIP_PIPELINES expects <hash>@<count>");
                        return None;
                    }
                },
                None => (entry, None),
            };
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(Skip { hash: hash.to_ascii_lowercase(), after, seen: std::sync::atomic::AtomicU64::new(0) })
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

/// The shader of `p` whose draws and dispatches `VICTORY_SKIP_PIPELINES`
/// drops, if any. `count`: this is a draw or dispatch about to run (a
/// `<hash>@<n>` entry counts it), not a question about the last one.
#[cfg(all(windows, feature = "diagnostics"))]
fn skip_pipelines() -> &'static [Skip] {
    static SKIPS: LazyLock<Vec<Skip>> = LazyLock::new(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skips(&value)
    });
    &SKIPS
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline, count: bool) -> Option<&str> {
    use std::sync::atomic::Ordering::Relaxed;
    let skips = skip_pipelines();
    if skips.is_empty() {
        return None;
    }
    p.shaders.iter().find_map(|shader| {
        let skip = skips.iter().find(|s| s.hash == shader.base_hash())?;
        let skipped = match skip.after {
            None => true,
            Some(n) if count => {
                let before = skip.seen.fetch_add(1, Relaxed);
                if before == n {
                    tracing::info!(
                        hash = %skip.hash,
                        runs = n,
                        frame = crate::queue::presented() + 1,
                        "VICTORY_SKIP_PIPELINES: its draws and dispatches dropped from now on"
                    );
                }
                before >= n
            }
            Some(n) => skip.seen.load(Relaxed) > n,
        };
        skipped.then_some(shader.hash.as_str())
    })
}

/// `VICTORY_CAPTURE_ON=<hash>,...` (diagnostics, with `VICTORY_CAPTURE`):
/// the first time a dispatch of a pipeline with one of these shaders
/// is recorded, the next two frames are captured, pictures and operations
/// (`frame-<n>-ops.txt`: the program's own lines, with the views it is
/// bound to). For a program that starts to run late, after the frames
/// `VICTORY_CAPTURE_WORLD` captures (its host pipeline made late).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_ran(this: This) {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if this.is_null() || DONE.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let hashes = HASHES.get_or_init(|| parse_skip_hashes(&std::env::var("VICTORY_CAPTURE_ON").unwrap_or_default()));
    if hashes.is_empty() {
        DONE.store(true, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    let p = pipeline(this);
    if let Some(shader) = p.shaders.iter().find(|s| hashes.contains(&s.hash))
        && !DONE.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        let frame = crate::queue::presented() + 1;
        crate::capture::capture_soon(frame + 1, frame + 2);
        tracing::info!(
            hash = %shader.hash,
            frame,
            "VICTORY_CAPTURE_ON: the program runs; frames {} and {} are captured",
            frame + 1,
            frame + 2
        );
    }
}


/// `VICTORY_BVH_SKIP=3,10-12`: the builder pipelines (by creation order,
/// logged as "ray-tracing structure builder pipeline") whose dispatches are
/// dropped. Bisects which stage of the builder leaves the title with bad
/// data; the other stages still run, so this is not a way to run the builder.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_indices(value: &str) -> Vec<std::ops::RangeInclusive<usize>> {
    value
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .filter_map(|part| {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            match (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                (Ok(a), Ok(b)) if a <= b => Some(a..=b),
                _ => {
                    tracing::warn!(part, "VICTORY_BVH_SKIP expects indices or ranges like 3,10-12");
                    None
                }
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skip_builder_ranges() -> &'static [std::ops::RangeInclusive<usize>] {
    static RANGES: LazyLock<Vec<std::ops::RangeInclusive<usize>>> =
        LazyLock::new(|| parse_skip_indices(&std::env::var("VICTORY_BVH_SKIP").unwrap_or_default()));
    &RANGES
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_builder_index(p: &Pipeline) -> Option<usize> {
    if !p.builder {
        return None;
    }
    skip_builder_ranges().iter().any(|r| r.contains(&p.builder_index)).then_some(p.builder_index)
}

/// Precompute `(skip_candidate, always_skipped)` once at pipeline creation so
/// `is_skipped` is a single byte load on unskipped draws and `make::early` skips
/// pipelines that can never run.
#[cfg(all(windows, feature = "diagnostics"))]
fn pipeline_skip_flags(shaders: &[Arc<Shader>], builder: bool, builder_index: usize) -> (bool, bool) {
    let mut candidate = false;
    let mut always = false;
    for skip in skip_pipelines() {
        if shaders.iter().any(|s| skip.hash == s.base_hash()) {
            candidate = true;
            if skip.after.is_none() {
                always = true;
            }
        }
    }
    if builder && skip_builder_ranges().iter().any(|r| r.contains(&builder_index)) {
        candidate = true;
        always = true;
    }
    (candidate, always)
}

/// Whether the draws and dispatches of the title's pipeline `this` are
/// dropped on purpose (diagnostics): `VICTORY_SKIP_PIPELINES` or `VICTORY_BVH_SKIP`.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && {
        let p = pipeline(this);
        p.skip_candidate && (skipped_shader(p, true).is_some() || skipped_builder_index(p).is_some())
    }
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p, false)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| skipped_builder_index(p).map(|i| format!("skipped builder pipeline {i}")))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Lock-free fast counter for builder-off dispatches (`VICTORY_BVH_BUILDER=0`).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_builder_off() {
    crate::capture::op(0, || format!("DROPPED {WHY_BUILDER_OFF}"));
    DROPPED_BUILDER_OFF.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Lock-free fast counter for held ray-walk dispatches (`VICTORY_BVH_HOLD=1`).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_walk_held() {
    crate::capture::op(0, || format!("DROPPED {WHY_WALK_HELD}"));
    DROPPED_WALK_HELD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    for (why, counter) in [
        (WHY_BUILDER_OFF, &DROPPED_BUILDER_OFF),
        (WHY_WALK_HELD, &DROPPED_WALK_HELD),
    ] {
        let n = counter.swap(0, Relaxed);
        if n > 0 {
            if let Some(existing) = drops.iter_mut().find(|(k, _)| k == why) {
                existing.1 += n;
            } else {
                drops.push((why.to_owned(), n));
            }
        }
    }
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    let mut builder_index = usize::MAX;
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        builder_index = b.pipelines.len();
        b.pipelines.push(host.clone());
        if b.state == BuilderState::Running {
            b.state = BuilderState::Unchecked;
        }
        #[cfg(feature = "diagnostics")]
        tracing::info!(
            index = builder_index,
            shaders = ?shaders.iter().map(|s| s.hash.as_str()).collect::<Vec<_>>(),
            "ray-tracing structure builder pipeline"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    let (skip_candidate, always_skipped) = pipeline_skip_flags(&shaders, builder, builder_index);
    #[cfg(all(windows, not(feature = "diagnostics")))]
    let always_skipped = false;
    #[cfg(windows)]
    if (!builder || builder_allowed()) && !always_skipped {
        make::early(&host);
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        masked: OnceLock::new(),
        #[cfg(windows)]
        builder,
        #[cfg(all(windows, feature = "diagnostics"))]
        skip_candidate,
        #[cfg(windows)]
        builder_index,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
mod library;

/// Host pipelines created and loaded from the library since the start
/// (`crate::framelog`).
#[cfg(windows)]
pub(crate) fn frame_log_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (library::MADE.load(Relaxed), library::LOADED.load(Relaxed))
}
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub(crate) mod samplers;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    // The list of static samplers lives beside the library (`samplers`).
    samplers::use_folder(dir.clone());
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

#[cfg(all(test, windows))]
mod rejected_bind_tests;

#[cfg(test)]
mod tests {
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_take_a_count_of_runs_before_the_skip() {
        let skips = super::parse_skips("f133e35efed2a48a@1, 0011223344556677, 0123456789abcdef@x, 0123456789abcdef@0");
        let got: Vec<(&str, Option<u64>)> = skips.iter().map(|s| (s.hash.as_str(), s.after)).collect();
        assert_eq!(got, [("f133e35efed2a48a", Some(1)), ("0011223344556677", None), ("0123456789abcdef", Some(0))]);
        assert_eq!(super::parse_skip_hashes("f133e35efed2a48a@3"), ["f133e35efed2a48a"]);
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_indices_take_numbers_and_ranges() {
        assert!(super::parse_skip_indices(" , ").is_empty());
        assert_eq!(
            super::parse_skip_indices("3, 10-12, 5-2, x, 7"),
            [3..=3, 10..=12, 7..=7]
        );
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn builder_off_and_walk_held_fold_into_take_drops() {
        let _ = super::take_drops();
        super::note_builder_off();
        super::note_builder_off();
        super::note_walk_held();
        let got = super::take_drops();
        assert!(got.contains(&(super::WHY_BUILDER_OFF.to_owned(), 2)));
        assert!(got.contains(&(super::WHY_WALK_HELD.to_owned(), 1)));
        assert!(super::take_drops().is_empty());
    }

    use super::*;
    use crate::object::{S_OK, slot};

    #[cfg(windows)]
    #[test]
    fn only_a_binding_failure_becomes_retryable() {
        use BuilderState::*;
        let until = 100 + BUILDER_REST;
        assert!(Resting(until).after_rest(until - 1) == Resting(until));
        assert!(Resting(until).after_rest(until) == Unchecked);
        assert!(Unavailable.after_rest(until) == Unavailable);
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// D3D12.X pipeline state stream layout: root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }
}
