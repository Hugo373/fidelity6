//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod alt;
pub mod bench;

#[cfg(windows)]
mod benchstage;
#[cfg(windows)]
mod helpers;
#[cfg(all(windows, feature = "diagnostics"))]
mod bvhcheck;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod hdrpresent;
#[cfg(windows)]
mod cardmeter;
#[cfg(windows)]
mod copy_ahead;
#[cfg(windows)]
mod copykeep;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod drvwatch;
#[cfg(windows)]
mod spread;
#[cfg(windows)]
mod draw;
#[cfg(windows)]
mod entrymem;
pub mod dxgi;
pub mod fence;
pub mod frame;
#[cfg(windows)]
pub mod framelog;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod over;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
/// VIcky, structural stage 0: log lines and capture saves off the title's
/// render thread (`VICTORY_LOG_BESIDE`).
#[cfg(windows)]
mod logbeside;
pub mod list;
/// Lot 4's probes (`VICTORY_LOT4_PROBE=1`): the host side's P1-P7 and the
/// device's P0 and P8 ([`lot4::device`]); public for the entry of the
/// device probe's child processes ([`lot4::child`]).
#[cfg(windows)]
pub mod lot4;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod perthread;
#[cfg(windows)]
mod pickown;
#[cfg(windows)]
mod plaincopy;
#[cfg(windows)]
mod primitive;
#[cfg(all(windows, feature = "diagnostics"))]
mod profile;
pub mod query;
#[cfg(windows)]
mod reaper;
pub mod queue;
#[cfg(windows)]
mod queue2;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod census;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod miplevels;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod stripes;
#[cfg(windows)]
mod tiles;
pub mod signature;
#[cfg(windows)]
mod texalias;
#[cfg(windows)]
mod texbake;
#[cfg(windows)]
mod texexact;
#[cfg(windows)]
mod texstale;
#[cfg(windows)]
mod texture;
#[cfg(all(windows, feature = "diagnostics"))]
mod wait_trace;
#[cfg(all(windows, feature = "diagnostics"))]
mod settle_timeline;
#[cfg(feature = "diagnostics")]
mod timeline;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use census::title_memory_reserved;
#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use inplace::{
    title_memory_freeing, title_memory_placement, title_memory_section, title_memory_section_closed, title_memory_view,
};
#[cfg(windows)]
pub use shadow::{
    gpu_readonly_freed, gpu_readonly_noted, title_memory_gpu_readonly, title_memory_gpu_writable,
};
#[cfg(windows)]
pub use texstale::{WritePending, title_memory_write_pending};
#[cfg(windows)]
pub use watch::{
    title_memory_reading, title_memory_remapped, title_memory_remapping, title_memory_written,
    writing as kernel_will_write,
};
#[cfg(all(windows, feature = "diagnostics"))]
pub use watch::{TitlePlaceholder, title_placeholder_change};

/// Tests: the software adapter (WARP), one test on it at a time, its device
/// kept for the whole run.
///
/// The crate's tests crashed the process now and then in parallel runs: an
/// access violation on one of WARP's own threads, inside `d3d10warp.dll`,
/// reading or writing a freed address. Measured 2026-11-29: 3 runs of 20 of
/// the test binary on main 6fb4e4094 as on `fx-main-struct4`; 5 of 30 with
/// the WARP tests alone; none of 40 for each group of them alone, such as
/// the five `bvh_copy` tests (one at a time among themselves already) or the
/// frame dump's probe test, which crashed 5 runs of 30 together. So two
/// tests on WARP at once are enough, whichever they are. D3D12 keeps one
/// device per adapter in a process: the tests' own WARP devices are one
/// device, made and let go by one test while another's queue runs on it.
/// Every test that makes or uses a device of the software adapter takes
/// [`hold`] for as long as it does (the harnesses keep it in a field), and
/// the device is made once and never let go while the tests run. (Tests on
/// the host's device, `crate::host::host`, are on the card here and not
/// held; with `VICTORY_D3D12_WARP=1` they are on WARP and are run one at a
/// time, as `queue2_tests` says.)
#[cfg(all(test, windows))]
pub(crate) mod test_warp {
    use std::sync::{Mutex, MutexGuard, OnceLock};

    /// One test on the software adapter: held for as long as it uses it.
    pub(crate) type Hold = MutexGuard<'static, ()>;

    static ONE: Mutex<()> = Mutex::new(());

    /// The software adapter's device, made at the first hold and kept.
    struct Kept(#[allow(dead_code)] Option<windows::Win32::Graphics::Direct3D12::ID3D12Device>);
    // SAFETY: D3D12 devices are free-threaded; this one is only held.
    unsafe impl Send for Kept {}
    // SAFETY: as above.
    unsafe impl Sync for Kept {}

    /// Waits for the software adapter to be free, and keeps its device for
    /// the run (it never goes while tests run, so it is never made again).
    pub(crate) fn hold() -> Hold {
        let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        static DEVICE: OnceLock<Kept> = OnceLock::new();
        DEVICE.get_or_init(|| {
            use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
            use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
            use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
            // SAFETY: plain DXGI and D3D12 creation calls on the software adapter.
            Kept(unsafe {
                (|| {
                    let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                    let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                    let mut device: Option<ID3D12Device> = None;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
                    device
                })()
            })
        });
        one
    }
}
