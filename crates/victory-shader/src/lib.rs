//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

/// Tests: one test on a D3D12 device at a time, the software adapter's
/// (WARP's) device kept for the whole run; `victory-gpu`'s `test_warp`.
///
/// `cargo test -p victory-shader` crashed the process with an access
/// violation (exit 0xc0000005), or failed a WARP check such as
/// `memory_tests`' "warp: no copy touched", in about 2 parallel runs of 3,
/// and passed one test at a time. D3D12 keeps one device per adapter in a
/// process, so the tests' own WARP devices are one device, made and let go
/// by one test while another's queue runs on it (as `victory-gpu` found
/// inside `d3d10warp.dll`). Most GPU tests took a lock of `valu_tests`
/// (`ONE_AT_A_TIME`, now this), but the two `filter3d_tests` (2026-11-28),
/// which run on WARP, and the tests on the default adapter (`diff_tests`,
/// `stub_pipeline_is_created`, `rect`, part of `wave64_tests`) did not. Now
/// every [`emit::host::Host`] holds [`hold`] for its lifetime, the tests
/// that took the old lock hold it for the same span (their whole body or
/// their run of devices), and the WARP device is made once and never let
/// go while the tests run. On the default adapter too: tests there and on
/// WARP from several threads at once now and then never saw their
/// dispatches complete and the binary hung (the old lock's note), and the
/// default device is WARP on a machine without a card or with
/// `VICTORY_WARP=1`.
#[cfg(all(test, windows))]
pub(crate) mod test_gpu {
    use std::cell::{Cell, RefCell};
    use std::marker::PhantomData;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};

    static ONE: Mutex<()> = Mutex::new(());

    thread_local! {
        /// This thread's holds: a test may hold for its whole body and each
        /// `Host` it makes holds too, so a thread holds again freely.
        static HELD: Cell<usize> = const { Cell::new(0) };
        /// The lock, while this thread holds: let go with its last hold,
        /// whichever hold goes last.
        static GUARD: RefCell<Option<MutexGuard<'static, ()>>> = const { RefCell::new(None) };
    }

    /// One test on a device: held for as long as it uses one. Stays on its
    /// thread (the count is the thread's).
    pub(crate) struct Hold(PhantomData<*const ()>);

    impl Drop for Hold {
        fn drop(&mut self) {
            let left = HELD.with(|held| {
                held.set(held.get() - 1);
                held.get()
            });
            if left == 0 {
                drop(GUARD.with(|guard| guard.borrow_mut().take()));
            }
        }
    }

    /// The software adapter's device, made at the first hold and kept.
    struct Kept(#[allow(dead_code)] Option<ID3D12Device>);
    // SAFETY: D3D12 devices are free-threaded; this one is only held.
    unsafe impl Send for Kept {}
    // SAFETY: as above.
    unsafe impl Sync for Kept {}

    /// Waits for the devices to be free (at once if this thread holds
    /// already), and keeps the software adapter's device for the run (it
    /// never goes while tests run, so it is never made again).
    pub(crate) fn hold() -> Hold {
        if HELD.with(Cell::get) == 0 {
            let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            GUARD.with(|guard| *guard.borrow_mut() = Some(one));
        }
        HELD.with(|held| held.set(held.get() + 1));
        static DEVICE: OnceLock<Kept> = OnceLock::new();
        DEVICE.get_or_init(|| {
            // Before any device: the debug layer turned on later removes
            // the devices there are.
            crate::emit::host::debug_layer();
            // SAFETY: plain DXGI and D3D12 creation calls on the software adapter.
            Kept(unsafe {
                (|| {
                    let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                    let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                    let mut device: Option<ID3D12Device> = None;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                    device
                })()
            })
        });
        Hold(PhantomData)
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}
