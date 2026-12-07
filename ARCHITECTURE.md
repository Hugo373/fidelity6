# Architecture, Verification Gates & Hardware Limits

## 1. Runtime Pipeline

```text
Title PE32+ / DLLs ──► victory-loader (prepare, map, TLS slot-0 redirect, Zen 2 #UD trap emulation)
                             │
                             ▼
                       victory-hle (Xbox OS, xmem, xgameruntime, dstorage, gameinput, audio)
                             │ D3D12.X unified memory & command streams
                             ▼
                       victory-gpu (shadow memory, 64-shard page guards, 1M-view SlotMap, async submit)
                             │ shader creation & pipeline library
                             ▼
                       victory-shader (RDNA2 GFX10 → SSA → structurized CF → DXIL) + victory-formats
```

- **PE Mapping & Zen 2 ISA Emulation (`victory-loader`):** Patches console PE32+ executables into loadable Windows modules (preserving unwind tables, symbols, and static TLS), redirects TLS slot-0 accesses, and emulates Zen 2 user-mode instructions absent on some PC CPUs (`CLZERO` with 12-byte/15-byte loop fusion and per-thread `VirtualQuery` caching, `MONITORX`/`MWAITX`, `RDPRU`, `CLWB`, `RDPID`, SSE4a `EXTRQ`/`INSERTQ`).
- **Import Resolution (`victory-hle`):** Resolves imports in strict priority: (1) `victory-hle` modules, (2) allowed host Windows DLLs (`HostPolicy`), (3) title-shipped companion DLLs, (4) diagnostic trap/zero thunks. Virtual console drives (`G:`, `T:`) map strictly to `game_dir` and `%LOCALAPPDATA%\victory\data`.
- **Unified-to-Split Memory & Mapped-Run Windows (`victory-gpu`):** Reconciles console unified memory onto host D3D12 upload/default/readback heaps via 64-shard `WordSet` page guards (`2 MiB` batched `VirtualProtect`), `4 MiB` `frontwide` parallel slicing, AVX2 `slices_differ`, and `WINDOW_RUNS` (scoping non-buffer windows to contiguous mapped guest view runs aligned to `64 KiB` with `WINDOW_REACH_KB=2560` cross-cell stream safety).
- **1M-View Bindless Heap Mapper (`descriptor/host.rs`):** Fits `~1.24M` guest bindless descriptors into standard D3D12's `1,000,000` shader-visible view cap without driver-profile hacks (`0..131,071` identity window + `606,782` `SlotMap` pool + `262,144` dynamic ring with `112 Ki` settle watermark).
- **RDNA2-to-DXIL & Hardware-Emulated Ray Tracing (`victory-shader`):**
  - Lifts GFX10 machine code to SSA, structurizes `EXEC` masks into lane predicates, and traces waterfall `v_readfirstlane_b32` descriptor loops to `NonUniformResourceIndex`.
  - **Paired Wave64-on-Wave32:** Lowers Wave64 compute shaders onto 32-lane host waves by executing two guest lanes per thread (`emit/paired.rs`, `paired_fp32.rs`) before any approximate half-wave fallback.
  - **Inline BVH4 Traversal:** Translates GDK `XboxBvhBuilder.dll` compute builders/refitters, routes raw 40-bit guest GPU virtual addresses through a 64 KiB page directory, and lowers `image_bvh64_intersect_ray` / `image_bvh_intersect_ray` to DXIL slab + sorting-network box tests and watertight ray-triangle tests (`bvh.rs`, `emit/intersect.rs`).
- **Static-Sampler Pipeline Library Priming (`pipeline/samplers.rs`, `library.rs`):** Host D3D12 drivers assign internal static-sampler indices in process creation order, causing colour-grading LUT posterization when loading cached PSOs across sessions. VIctory persists `pipelines\static-samplers.txt`, primes all known samplers in deterministic order at device creation, and keys library PSOs by their primed sampler slots.

---

## 2. Verification Gates & Deterministic Telemetry

### Critical-Path Measurement Rule
Never sum elapsed worker microseconds across threads. Measure per-thread wall spans (`framelog.rs`):
1. Parallel command-list recording wall (steered to fast P-cores on hybrid CPUs via `EfficiencyClass`).
2. Single-threaded `victory-submit` (`prepare` + `card_wait`), which serializes memory reconciliation and governs `ASYNC_PRESENT` (`cap=1`) pacing when `prepare + card_wait` exceeds GPU frame time.
3. Host D3D12 GPU busy span (`cardmeter.rs`).

### Gate 1: A/A-Calibrated Statistical Frame-Time Gate (`tools/gate6.py`)
Open-world scenes exhibit `6–16%` run-to-run variance; a fixed `2%` threshold causes false positives on identical code. `gate6.py` discards the first 120 world frames (`> 4,000` draws), aligns matched **250-draw bins** (`n >= 30` frames/bin), and calibrates against two runs of identical code:

$$\text{gate} = \max(2.0\%, \; 1.5 \times \max_b |\Delta_{\text{A/A}}(b)|)$$

A change earns **KEEP** (`exit 0`) only when the median bin delta exceeds `gate` and a strict majority of bins agree in sign. Always clone an unmutated save directory per arm and isolate shader caches (`VICTORY_CACHE_DIR`).

### Gate 2: Deterministic Fidelity & Flicker Gate (`tools/phase0_gate.py`)
Validates `--profile diag --features diagnostics` logs and captures (`exit 0` pass, `exit 1` fail):
- **`G0` / `G1`:** Fidelity purity (`VICTORY_BVH_BUILDER=1`, 0 omission switches), `0` crashes / device removals, valid table-derived guest buffer addresses.
- **`G2` / `G3` / `G4`:** BVH structure validity (`with_wrong == 0`), interior RT bounce-light floor (`luma p50 >= 14.0`, near-black `<= 35%`), G-buffer/MRT frame-dump completeness, and RT/scene target presence.
- **`G5` / `G5b` / `G6`:** `0.0` dropped PSOs/frame on warm cache, `0` null/refused buffer views, `0` settled texture upload waits.
- **`G7` / `G8` / `G8b` / `G9` / `G10`:** Exposure sanity, `100%` lit world presents, camera-motion-filtered `16x9` tile **A-B-A temporal flicker** (`0` flickers / black flashes), capture completeness, and reference SSIM parity (`>= 0.70`).

### Gate 3: World-Frame Input Replay & Structured JSON (`victory-gpu::bench`)
For unattended route replay across frame rates, record or replay input keyed to `world_frame` (`>= 500` draws) and emit atomic JSON reports (all paths must reside **outside** the repository):
- `VICTORY_INPUT_RECORD=<outside_path.jsonl>` / `VICTORY_INPUT_REPLAY=<outside_path.jsonl>`
- `VICTORY_BENCH_OUT=<outside_report.json>`, `VICTORY_BENCH_WARMUP=30`, `VICTORY_BENCH_EXIT_FRAMES=180`, `VICTORY_FLICKER_DETECT=1`

---

## 3. Hardware Walls & Refuted Optimizations (Closed Traps)

Do not re-introduce these mechanisms without resolving the underlying root cause measured below:

- **NVIDIA `1,000,000` Shader-Visible View Cap:** Mapping root tables `>= 131k` directly into `SlotMap` without a pool-eviction redesign overflows the `606,782` pool (`~89.5%` live peak) and invalidates cached DXIL PSOs.
- **Blanket `MEM_WRITE_WATCH` on All `VirtualAlloc` / `xmem` Arenas (`VICTORY_XMEM_WATCH`):** Measured `+5.26%` slower with `+2.12 GB` working-set growth; `~88%` of unwatched `0x220...` copies originate in guest CRT `malloc` heaps without decommit recycling.
- **Single-Shadow GPU Copy Promotion:** Promoted `0 / 775` `WHY_READ` `Step::Copy` stalls live due to overlapping `BUFFERS` / `524 MB` `WINDOW_RUNS` shadows and whole-window hazard guards; requires innermost-shadow lookup plus byte-ranged hazard tracking.
- **Post-Fetch Merge Withholding (`NO_LANDING`) & Readback Skipping (`NO_FETCH`):** `NO_LANDING` regressed `+12.3 ms/frame` (retains GPU readback cost while adding fault-repair overhead); `NO_FETCH` matched `0` `WHY_WRITES` batches because `74.3%` of readbacks overlap guarded views/holes.
- **Cross-Queue Fence Batching (`VICTORY_JOIN_SIGNALS`) & `SUBMIT_SPLIT` on 8P Non-SMT CPUs:** Regressed `+6.44%` and `+12 ms/frame` (`72–82 MB/frame` extra copy contention across saturated P-cores).
- **Hybrid CPU E-Core Offloading of D3D12 Driver Calls:** Running `CommandAllocator::Reset` or lock-holding workers on E-cores regressed `+19.6 to +22 ms/frame` due to user-mode driver (`nvwgf2umx.dll`) lock convoys stalling P-cores.
- **Aggressive Host Window Retention (`KEEP_RAM_GB`):** Retaining `22–27 GB` of host windows triggers `0x887A0007` / `0x8007000E` WDDM commit exhaustion on 32 GB systems; use coordinated `VICTORY_ENTRY_TRIM_RAM_MB=4096 > VICTORY_TEXTURES_IN_PC_FLOOR_MB=2560`.
