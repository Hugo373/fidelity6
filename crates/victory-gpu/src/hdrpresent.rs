//! Presents a floating-point scene target through an 8-bit swap chain.
//!
//! WHY THIS EXISTS. The finished, lit frame sits in a 2560x1440
//! `R16G16B16A16_FLOAT` target (100 % of pixels lit). The presented 3840x2160 texture
//! is 8-bit and stays black, and the title's own step between them produces nothing.
//!
//! So the 1440p present fallback could never work as ported: its eligibility filter
//! admits only formats 28/29/87/91, because a float texture cannot be `CopyResource`d
//! into an 8-bit back buffer. It therefore presented masks, depth and normals -- the
//! only 8-bit targets there are -- and three selection strategies all produced a debug
//! buffer for that one reason.
//!
//! This resolves the float target instead: one full-screen pass that reads it and
//! writes the back buffer, tone mapped. The picture appears at its own resolution
//! rather than not at all.
//!
//! WHAT IT IS NOT. A diagnostic. It does not make the title's upscale work, and it is
//! not the fix upstream #841 asks for. It establishes that the scene is there, which no
//! measurement on this machine had shown before.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::{Host, compile};

/// A root signature with one SRV table and a static sampler, a pipeline per
/// back-buffer format, and a ring of SRV slots for the targets read.
pub(crate) struct HdrPresent {
    root: ID3D12RootSignature,
    pipelines: Mutex<Vec<(i32, ID3D12PipelineState)>>,
    heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
}

/// Slots in the ring. One or two presents a frame; it is far from coming round.
const VIEWS: u32 = 64;

/// One oversized triangle over the target, tone mapped.
///
/// The curve is Reinhard then sRGB. A linear copy of an HDR target reads far too dark:
/// the measured target holds a sunlit wall that must land near white. Reinhard
/// compresses values above 1 instead of clipping them, so a bright sky keeps its shape.
const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter = FILTER_MIN_MAG_MIP_LINEAR, addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)"
Texture2D<float4> scene : register(t0);
SamplerState linearClamp : register(s0);
struct Vertex { float4 pos : SV_Position; float2 st : TEXCOORD0; };
[RootSignature(RS)] Vertex vs(uint i : SV_VertexID) {
    float2 st = float2(i == 1 ? 2.0 : 0.0, i == 2 ? 2.0 : 0.0);
    Vertex o;
    o.pos = float4(st.x * 2.0 - 1.0, 1.0 - st.y * 2.0, 0.0, 1.0);
    o.st = st;
    return o;
}
[RootSignature(RS)] float4 ps(Vertex v) : SV_Target {
    float3 c = scene.SampleLevel(linearClamp, v.st, 0).rgb;
    c = c / (1.0 + c);
    c = pow(max(c, 0.0), 1.0 / 2.2);
    return float4(c, 1.0);
}
"#;

impl HdrPresent {
    /// Makes the pass. `None` if the device refuses the heap, the root or a shader.
    pub(crate) fn new(host: &Host) -> Option<Self> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: VIEWS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        };
        let heap: ID3D12DescriptorHeap = {
            // SAFETY: `desc` is a valid shader-visible CBV/SRV/UAV heap description on a live D3D12 device.
            unsafe { host.device.CreateDescriptorHeap(&desc) }.ok()?
        };
        // SAFETY: a live heap.
        let (cpu, gpu) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                heap.GetGPUDescriptorHandleForHeapStart().ptr,
            )
        };
        // SAFETY: a plain descriptor-increment query on a live D3D12 device.
        let step = unsafe { host.device.GetDescriptorHandleIncrementSize(kind) };

        // The root signature is taken from the pixel shader, as the plane pass does.
        let ps = compile(SOURCE, s!("ps"), s!("ps_5_1")).ok()?;
        // SAFETY: the blob outlives the call.
        let root = unsafe { host.device.CreateRootSignature(0, &ps) }.ok()?;

        Some(HdrPresent {
            root,
            pipelines: Mutex::new(Vec::new()),
            heap,
            cpu,
            gpu,
            step,
            next: AtomicU32::new(0),
        })
    }

    /// The pipeline for a back buffer of `format`, made once.
    fn pipeline(&self, host: &Host, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
        let mut made = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, p)) = made.iter().find(|(f, _)| *f == format.0) {
            return Some(p.clone());
        }
        let vs = compile(SOURCE, s!("vs"), s!("vs_5_1")).ok()?;
        let ps = compile(SOURCE, s!("ps"), s!("ps_5_1")).ok()?;
        let bytecode = |v: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: v.as_ptr().cast(),
            BytecodeLength: v.len(),
        };
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: the root outlives the call.
            pRootSignature: unsafe { std::mem::transmute_copy(&self.root) },
            VS: bytecode(&vs),
            PS: bytecode(&ps),
            NumRenderTargets: 1,
            SampleMask: u32::MAX,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            ..Default::default()
        };
        desc.RTVFormats[0] = format;
        let pso: ID3D12PipelineState = {
            // SAFETY: `desc` references a live root signature and shader bytecode slices that outlive `CreateGraphicsPipelineState`.
            unsafe { host.device.CreateGraphicsPipelineState(&desc) }.ok()?
        };
        made.push((format.0, pso.clone()));
        Some(pso)
    }

    /// Draws `source` over the whole of `back`, tone mapped. The caller must have put
    /// `source` in `PIXEL_SHADER_RESOURCE` and `back` in `RENDER_TARGET`, and owns both
    /// transitions. `false` if the pipeline could not be made.
    pub(crate) fn draw(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        source: &ID3D12Resource,
        back: &ID3D12Resource,
    ) -> bool {
        // SAFETY: live resources.
        let (src, dst) = unsafe { (source.GetDesc(), back.GetDesc()) };
        let Some(pipeline) = self.pipeline(host, dst.Format) else {
            return false;
        };
        let slot = self.next.fetch_add(1, Ordering::Relaxed) % VIEWS;
        let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + (slot * self.step) as usize };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu + u64::from(slot * self.step) };
        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: src.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        let rtv = host.rtv(Some(back), None);
        // SAFETY: an open list; a slot of our heap; live resources and objects.
        unsafe {
            host.device.CreateShaderResourceView(source, Some(&view), cpu);
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(&pipeline);
            list.SetGraphicsRootDescriptorTable(0, gpu);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: dst.Width as f32,
                Height: dst.Height as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: dst.Width as i32,
                bottom: dst.Height as i32,
            }]);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.DrawInstanced(3, 1, 0, 0);
        }
        true
    }
}
