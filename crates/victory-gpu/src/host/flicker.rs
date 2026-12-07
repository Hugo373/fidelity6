//! Optional composed-image detector, from VIctory-NVIDIA #4376 (5c4a74c2).
//! The present list downsamples to 192×108 luminance. Six fence-tracked slots
//! keep descriptors and buffers alive; a full ring skips rather than waits.

use std::collections::VecDeque;
use std::sync::LazyLock;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const WIDTH: usize = 192;
const HEIGHT: usize = 108;
const BYTES: usize = WIDTH * HEIGHT;
const ACROSS: usize = 16;
const TILE: usize = 12;
const TILES: usize = ACROSS * 9;
const RING: usize = 6;

pub(super) fn enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_FLICKER_DETECT").is_some_and(|v| v == "1"));
    *ON
}

struct Limits {
    delta: f32,
    revert: f32,
    tiles: usize,
    black: f32,
    black_tiles: usize,
    still: f32,
    matched: f32,
}

impl Limits {
    const DEFAULT: Self = Self { delta: 24.0, revert: 8.0, tiles: 3, black: 10.0, black_tiles: 2, still: 0.25, matched: 8.0 };

    fn from_env() -> Self {
        fn read<T: std::str::FromStr>(name: &str, default: T) -> T {
            std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
        }
        let d = Self::DEFAULT;
        Self {
            delta: read("VICTORY_FLICKER_DELTA", d.delta),
            revert: read("VICTORY_FLICKER_REVERT", d.revert),
            tiles: read("VICTORY_FLICKER_TILES", d.tiles).max(1),
            black: read("VICTORY_FLICKER_BLACK", d.black),
            black_tiles: read("VICTORY_FLICKER_BLACK_TILES", d.black_tiles).max(1),
            still: read("VICTORY_FLICKER_STILL", d.still),
            matched: read("VICTORY_FLICKER_MATCH", d.matched),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape(DXGI_FORMAT, (u32, u32));

struct Frame {
    number: u64,
    shape: Shape,
    pixels: Vec<u8>,
    tiles: [f32; TILES],
    change: Option<f32>,
}

pub(super) struct Middle {
    pub frame: u64,
    pub flicker: bool,
    pub black_flash: bool,
}

pub(super) struct Sample {
    pub frame: u64,
    pub middle: Option<Middle>,
    pub double_black_at: Option<u64>,
    pub frozen_at: Option<u64>,
}

struct Classifier {
    limits: Limits,
    recent: VecDeque<Frame>,
}

impl Classifier {
    fn new(limits: Limits) -> Self {
        Self { limits, recent: VecDeque::with_capacity(4) }
    }

    fn push(&mut self, frame: u64, shape: Shape, pixels: &[u8]) -> Sample {
        if self.recent.back().is_some_and(|prev| prev.number + 1 != frame || prev.shape != shape) {
            self.recent.clear();
        }
        let change = self.recent.back().map(|prev| {
            let sum: u32 = prev.pixels.iter().zip(pixels).map(|(&a, &b)| u32::from(a.abs_diff(b))).sum();
            sum as f32 / BYTES as f32
        });
        let mut copy = if self.recent.len() == 4 {
            self.recent.pop_front().unwrap().pixels
        } else {
            Vec::with_capacity(BYTES)
        };
        copy.clear();
        copy.extend_from_slice(pixels);
        let mut sums = [0u32; TILES];
        for (row, line) in pixels.chunks_exact(WIDTH).enumerate() {
            for (across, tile) in line.chunks_exact(TILE).enumerate() {
                sums[row / TILE * ACROSS + across] += tile.iter().map(|&v| u32::from(v)).sum::<u32>();
            }
        }
        self.recent.push_back(Frame {
            number: frame, shape, pixels: copy,
            tiles: sums.map(|s| s as f32 / (TILE * TILE) as f32), change,
        });
        let mut sample = Sample { frame, middle: None, double_black_at: None, frozen_at: None };
        let l = &self.limits;
        let bright = l.black + l.delta;
        let n = self.recent.len();
        if n >= 3 {
            let (a, b, c) = (&self.recent[n - 3], &self.recent[n - 2], &self.recent[n - 1]);
            let (mut black, mut flicker) = (0, 0);
            for t in 0..TILES {
                let (ya, yb, yc) = (a.tiles[t], b.tiles[t], c.tiles[t]);
                if yb <= l.black && ya >= bright && yc >= bright {
                    black += 1;
                } else if (yb - ya).abs() > l.delta && (yc - ya).abs() <= l.revert
                    && (yc - yb).abs() > l.delta && tile_difference(&a.pixels, &c.pixels, t) <= l.matched
                {
                    flicker += 1;
                }
            }
            sample.middle = Some(Middle { frame: b.number, flicker: flicker >= l.tiles, black_flash: black >= l.black_tiles });
        }
        if n == 4 {
            let r = &self.recent;
            let (a, b, c, d) = (&r[0], &r[1], &r[2], &r[3]);
            let double_black = (0..TILES).filter(|&t| {
                b.tiles[t] <= l.black && c.tiles[t] <= l.black && a.tiles[t] >= bright && d.tiles[t] >= bright
            }).take(l.black_tiles).count() == l.black_tiles;
            let moved = |f: &Frame| f.change.is_some_and(|change| change > l.still);
            if double_black {
                sample.double_black_at = Some(b.number);
            } else if c.change == Some(0.0) && moved(b) && moved(d) {
                // An isolated repeat while the scene otherwise moved, not a still camera.
                sample.frozen_at = Some(c.number);
            }
        }
        sample
    }
}

fn tile_difference(a: &[u8], b: &[u8], tile: usize) -> f32 {
    let (down, across) = (tile / ACROSS, tile % ACROSS);
    let mut sum = 0u32;
    for row in down * TILE..(down + 1) * TILE {
        let at = row * WIDTH + across * TILE;
        sum += a[at..at + TILE].iter().zip(&b[at..at + TILE]).map(|(&x, &y)| u32::from(x.abs_diff(y))).sum::<u32>();
    }
    sum as f32 / (TILE * TILE) as f32
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0)), UAV(u0)"
cbuffer Size : register(b0) { uint width; uint height; uint linear_light; uint unused; };
Texture2D<float4> src : register(t0);
RWByteAddressBuffer dst : register(u0);

float luma(float3 c) {
    c = saturate(c);
    // A float back buffer holds linear light; the others, the display's encoding.
    if (linear_light != 0) c = pow(c, 1.0 / 2.2);
    return dot(c, float3(0.299, 0.587, 0.114));
}

[RootSignature(RS)]
[numthreads(8, 4, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= 48 || id.y >= 108) return;
    uint y0 = id.y * height / 108;
    uint y1 = max(y0 + 1, (id.y + 1) * height / 108);
    uint sy = max(1, (y1 - y0) / 5);
    uint packed = 0;
    for (uint k = 0; k < 4; k++) {
        uint ox = id.x * 4 + k;
        uint x0 = ox * width / 192;
        uint x1 = max(x0 + 1, (ox + 1) * width / 192);
        uint sx = max(1, (x1 - x0) / 5);
        float sum = 0;
        float n = 0;
        for (uint y = y0; y < y1; y += sy) {
            for (uint x = x0; x < x1; x += sx) {
                sum += luma(src.Load(int3(x, y, 0)).rgb);
                n += 1;
            }
        }
        packed |= (uint)round(saturate(sum / n) * 255.0) << (8 * k);
    }
    dst.Store((id.y * 48 + id.x) * 4, packed);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
}

// SAFETY: free-threaded D3D12 objects.
unsafe impl Send for Pass {}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let code = super::compile(SOURCE, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
        // SAFETY: the code's own bytes, with the root signature inside;
        // plain object creation.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            let views = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: RING as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            Ok(Self { root, pso, views, step })
        }
    }

    /// Records into `list` the shrinking of `source` (`format`, `size`,
    /// in `PRESENT`, where it is left) into `out` (in `COMMON`, where it
    /// is left) and the copy of that into `readback`, through view `slot`,
    /// which no list in the air may still be reading.
    ///
    /// # Safety
    /// `list` is open; the resources are live; `out` is [`out_buffer`]'s
    /// and `readback` [`readback_buffer`]'s.
    #[allow(clippy::too_many_arguments)]
    unsafe fn record(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        slot: usize,
        source: &ID3D12Resource,
        format: DXGI_FORMAT,
        size: (u32, u32),
        out: &ID3D12Resource,
        readback: &ID3D12Resource,
    ) {
        use super::transition;
        let offset = slot * self.step as usize;
        // SAFETY: as the caller promises; the view's slot is ours and idle.
        unsafe {
            let mut cpu = self.views.GetCPUDescriptorHandleForHeapStart();
            cpu.ptr += offset;
            let mut gpu = self.views.GetGPUDescriptorHandleForHeapStart();
            gpu.ptr += offset as u64;
            device.CreateShaderResourceView(
                source,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
                    },
                }),
                cpu,
            );
            list.ResourceBarrier(&[
                transition(source, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                transition(out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            let linear = u32::from(format == DXGI_FORMAT_R16G16B16A16_FLOAT);
            let constants = [size.0, size.1, linear, 0];
            list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, gpu);
            list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
            list.Dispatch(6, 27, 1);
            list.ResourceBarrier(&[
                transition(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(source, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT),
            ]);
            list.CopyBufferRegion(readback, 0, out, 0, BYTES as u64);
            list.ResourceBarrier(&[transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        }
    }
}

fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: BYTES as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: flags,
                    ..Default::default()
                },
                state,
                None,
                &mut made,
            )
            .ok()?;
    }
    made
}

/// The pass's output, on the card (`COMMON`).
fn out_buffer(device: &ID3D12Device) -> Option<ID3D12Resource> {
    buffer(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)
}

/// Where it is copied for the PC to read (`COPY_DEST`).
fn readback_buffer(device: &ID3D12Device) -> Option<ID3D12Resource> {
    buffer(device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)
}

struct Slot {
    out: ID3D12Resource,
    readback: ID3D12Resource,
    shape: Shape,
    busy: bool,
}

struct Pending {
    slot: usize,
    flight: u64,
    frame: u64,
    shown: bool,
}

pub(super) struct Detector {
    pass: Pass,
    ring: Vec<Slot>,
    pending: VecDeque<Pending>,
    classifier: Classifier,
}

impl Detector {
    pub(super) fn new(device: &ID3D12Device) -> Option<Self> {
        let pass = Pass::new(device).inspect_err(|error| tracing::warn!(%error, "flicker downsample pass refused")).ok()?;
        let mut ring = Vec::with_capacity(RING);
        for _ in 0..RING {
            ring.push(Slot {
                out: out_buffer(device)?,
                readback: readback_buffer(device)?,
                shape: Shape(DXGI_FORMAT_UNKNOWN, (0, 0)),
                busy: false,
            });
        }
        Some(Self { pass, ring, pending: VecDeque::with_capacity(RING), classifier: Classifier::new(Limits::from_env()) })
    }

    pub(super) fn record(
        &mut self, device: &ID3D12Device, list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource, format: DXGI_FORMAT, size: (u32, u32),
    ) -> Option<usize> {
        let i = self.ring.iter().position(|s| !s.busy)?;
        let slot = &mut self.ring[i];
        // SAFETY: the open present list and an idle fence-tracked SRV and readback slot.
        unsafe { self.pass.record(device, list, i, back, format, size, &slot.out, &slot.readback) };
        slot.shape = Shape(format, size);
        slot.busy = true;
        Some(i)
    }

    pub(super) fn submitted(&mut self, slot: usize, flight: u64, frame: u64, shown: bool) {
        self.pending.push_back(Pending { slot, flight, frame, shown });
    }

    pub(super) fn drain(&mut self, finished: u64, mut observe: impl FnMut(Sample)) {
        while self.pending.front().is_some_and(|p| p.flight <= finished) {
            let p = self.pending.pop_front().unwrap();
            let slot = &mut self.ring[p.slot];
            slot.busy = false;
            if !p.shown {
                continue;
            }
            // SAFETY: the fence retired this copy; the readback is BYTES long and is
            // not reused until after the classification and Unmap below.
            unsafe {
                let mut data = std::ptr::null_mut();
                if slot.readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: BYTES }), Some(&mut data)).is_ok() {
                    let pixels = std::slice::from_raw_parts(data.cast::<u8>(), BYTES);
                    let sample = self.classifier.push(p.frame, slot.shape, pixels);
                    slot.readback.Unmap(0, Some(&D3D12_RANGE::default()));
                    observe(sample);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: Shape = Shape(DXGI_FORMAT_R8G8B8A8_UNORM, (1920, 1080));

    fn solid(c: &mut Classifier, frame: u64, y: u8) -> Sample {
        c.push(frame, SHAPE, &[y; BYTES])
    }

    #[test]
    fn flicker_requires_the_pixels_to_return_not_just_tile_means() {
        for return_pixels in [true, false] {
            let a: Vec<u8> = (0..BYTES).map(|i| if i % 2 == 0 { 20 } else { 120 }).collect();
            let other: Vec<u8> = a.iter().copied().map(|v| 140 - v).collect();
            let mut c = Classifier::new(Limits::DEFAULT);
            c.push(1, SHAPE, &a);
            solid(&mut c, 2, 160);
            let middle = c.push(3, SHAPE, if return_pixels { &a } else { &other }).middle.unwrap();
            assert_eq!(middle.frame, 2);
            assert_eq!(middle.flicker, return_pixels);
            assert!(!middle.black_flash);
        }
    }

    #[test]
    fn dark_single_and_double_flashes_are_not_frozen_frames() {
        let mut c = Classifier::new(Limits::DEFAULT);
        solid(&mut c, 1, 100);
        solid(&mut c, 2, 0);
        let flash = solid(&mut c, 3, 100).middle.unwrap();
        assert!(flash.black_flash);
        assert!(!flash.flicker);
        solid(&mut c, 4, 0);
        solid(&mut c, 5, 0);
        let event = solid(&mut c, 6, 100);
        assert_eq!(event.double_black_at, Some(4));
        assert_eq!(event.frozen_at, None);
    }

    #[test]
    fn freeze_is_an_isolated_repeat_and_missing_frames_or_resizes_break_history() {
        let mut c = Classifier::new(Limits::DEFAULT);
        solid(&mut c, 1, 100);
        solid(&mut c, 2, 120);
        solid(&mut c, 3, 120);
        assert_eq!(solid(&mut c, 4, 130).frozen_at, Some(3));
        assert!(solid(&mut c, 6, 130).middle.is_none());
        solid(&mut c, 7, 130);
        assert!(c.push(8, Shape(SHAPE.0, (3840, 2160)), &[130; BYTES]).middle.is_none());
        let mut still = Classifier::new(Limits::DEFAULT);
        for frame in 1..=5 {
            assert!(solid(&mut still, frame, 100).frozen_at.is_none());
        }
    }
}
