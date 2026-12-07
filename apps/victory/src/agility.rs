//! The D3D12 Agility SDK: which `D3D12Core.dll` the D3D12 runtime loads.
//! Only compiled with `--features agility-sdk`.
//!
//! Translated shaders use Shader Model 6.6 bindless heaps
//! (`CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`), which Windows 10's inbox D3D12
//! runtime does not support (`E_INVALIDARG` on root-signature creation).
//! With these two exports, D3D12 loads `D3D12Core.dll` from `D3D12\` beside
//! `victory.exe`, fetched from NuGet via `scripts/get-agility-sdk.ps1`.
//!
//! Opt-in because when these symbols are exported and `D3D12\D3D12Core.dll` is
//! absent, Windows D3D12 fails immediately with `D3D12_ERROR_INVALID_REDIST`
//! (`0x887E0003`) instead of falling back to the inbox runtime.

/// Must match the middle version number of the NuGet `Microsoft.Direct3D.D3D12`
/// package fetched by `scripts/get-agility-sdk.ps1` (`1.619.6`).
#[unsafe(no_mangle)]
#[used]
#[allow(non_upper_case_globals)]
pub static D3D12SDKVersion: u32 = 619;

/// Null-terminated relative directory pointer read by the D3D12 loader.
#[repr(transparent)]
pub struct SdkPath(*const u8);

// SAFETY: points to an immutable static NUL-terminated byte literal.
unsafe impl Sync for SdkPath {}

/// Relative path to `D3D12Core.dll` beside `victory.exe`.
#[unsafe(no_mangle)]
#[used]
#[allow(non_upper_case_globals)]
pub static D3D12SDKPath: SdkPath = SdkPath(c".\\D3D12\\".as_ptr().cast());

/// Linker directives exporting `D3D12SDKVersion` and `D3D12SDKPath` as DATA
/// from the executable image (read by MSVC `link.exe` and `lld-link`).
#[unsafe(link_section = ".drectve")]
#[used]
static EXPORTS: [u8; 57] = *b" /EXPORT:D3D12SDKVersion,DATA /EXPORT:D3D12SDKPath,DATA  ";
