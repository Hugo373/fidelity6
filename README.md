# VIctory (Fidelity Reference Runtime)

Upstream engineering reference, RDNA2-to-DXIL shader compiler, and deterministic verification harness for running Xbox Series (Scarlett / GDK) x86-64 titles on Windows Direct3D 12 at **uncompromised visual fidelity** (Series X profile, native `3840x2160`, emulated ray-tracing builder ON, zero omitted passes).

> **Legal Notice:** This repository contains **no copyrighted game code, keys, assets, shader dumps, saves, screenshots, or executables** (enforced statically by `cargo xtask policy`; see [`CONTRIBUTING.md`](CONTRIBUTING.md)). It does not bypass DRM or encryption and is not affiliated with or endorsed by Microsoft or any game publisher. Licensed under **GPL-3.0-or-later** ([`LICENSE`](LICENSE), [`THIRD_PARTY.md`](THIRD_PARTY.md)).

---

## Developer Scope & Non-Goals

Built specifically for **compatibility-layer and shader-compiler developers**—not as an end-user gamer package:
- **Downstream Reuse:** Pure clean-room **GPL-3.0-or-later** codebase (`0` `GPL-2.0-only` files), A/A-calibrated statistical frametime gate (`tools/gate6.py`), `G0–G10` + `G8b` visual/flicker gate (`tools/phase0_gate.py`), and documented negative results ([`ARCHITECTURE.md`](ARCHITECTURE.md) §3).
- **Explicit Non-Goals:** No prebuilt binary releases, no external upscaler or synthetic frame-generation wrappers, no in-game trainer/mod UI, and no administrator driver-profile registry overrides.
- **Built-In Fidelity Preset:** `victory run` automatically applies all Gate-6-promoted baseline settings (Series X, native 4K, `VICTORY_BVH_BUILDER=1`, 1M-view `SlotMap`, `0` dropped mips/passes; pass `--no-preset` for raw ablation).

### Reference Baseline & Reusable Subsystems

Measured on a heavy open-world retail GDK workload (`~9.1k` draws/frame, `~1.24M` bindless views, `26,503`-shader RDNA2 archive, native `3840x2160`, traced BVH4 RT ON) on `RTX 5080 Laptop 16 GB` + `Core Ultra 7 255HX` + `32 GB RAM`:
- **Progression:** `297.0 ms` → **`119.4 ms` median** (`framelog` p50 **`107.0 ms`**, usual **`103.0 ms`**; `-59.8%` frametime, `0` dropped PSOs, `11/11` visual gates PASS).
- **Critical-path split:** 5-P-core command recording (`77–83 ms` wall) and 4K RT GPU busy (`75.8–77.7 ms`) clear `<85 ms`; the serial bottleneck is single-threaded `victory-submit` (`93.2 ms` `prepare` + `15.2 ms` `card_wait` = `108.4 ms`).

| Subsystem | Location | Downstream Value |
|---|---|---|
| **1M-View Bindless Heap Mapper** | `crates/victory-gpu/src/descriptor/host.rs` | Fits `~1.24M` guest views into standard D3D12 `1,000,000` heap cap (`131k` identity + `606.8k` `SlotMap` + `262 Ki` dynamic ring) without driver-profile hacks |
| **Pre-Dispatch `LiveGather`** | `crates/victory-gpu/src/indirect.rs`, `draw.rs` | Batches `~6,685` indirect draws into `~68` passes while halting prelude gather at first compute dispatch to prevent indirect-argument races |
| **64-Shard Page Guards & Sync** | `crates/victory-gpu/src/watch.rs`, `shadow.rs` | `WordSet` bitmaps, `2 MiB` `VirtualProtect` batching, AVX2 `slices_differ`, `4 MiB` `frontwide` slicing, and `WINDOW_RUNS` (`WINDOW_REACH_KB=2560`) |
| **Coordinated VRAM / Commit Trim** | `crates/victory-gpu/src/resource.rs`, `entrymem.rs` | `ROOM_REAL` (`+1.82 GiB` VRAM), `ENTRY_TRIM_RAM_MB=4096 > FLOOR=2560`, and `severe_pressure` eviction (`0` pool wipes on 16 GB VRAM / 32 GB RAM) |
| **Clean-Room Zen 2 Trap Emulation** | `crates/victory-loader/src/zen2_insn.rs` | Pure GPLv3 `CLZERO` (12B/15B loop fusion + `VirtualQuery` cache), `MONITORX`/`MWAITX`, `RDPRU`, `CLWB`, `RDPID`, and SSE4a `EXTRQ`/`INSERTQ` |
| **Deterministic Regression Gates** | `tools/gate6.py`, `tools/phase0_gate.py` | A/A-calibrated 250-draw-bin frametime gate and `G0–G10` + `G8b` motion-filtered temporal flicker gate |

---

## Build, Run & Verify

**Requirements:** Windows 11 x64 (or Windows 10 x64 with `--features agility-sdk` + `scripts\get-agility-sdk.ps1`), AVX2 x86-64 CPU, Direct3D 12 GPU with **Shader Model 6.6** & **Mesh Shaders**, Rust toolchain (`rust-toolchain.toml`), MSVC Build Tools & Windows SDK, Python 3.10+ (`numpy`, `Pillow` for `phase0_gate.py`).

```powershell
# 1. Configure outside-repo game_dir and install pre-commit policy hook
copy victory.example.toml victory.toml
cargo xtask install-hooks

# 2. Build release or diagnostics binary (diagnostics required for gate6 / phase0_gate)
cargo build --release --locked -p victory
cargo build --profile diag --locked -p victory --features diagnostics

# 3. Run directly (applies promoted Fidelity preset; --no-preset disables defaults)
target\diag\victory.exe run <path\to\title.exe> --console series-x --execute

# Or run via benchmark wrapper (isolates cache and writes tee'd log + .launcher.txt)
powershell -ExecutionPolicy Bypass -File scripts\launch.ps1 -Manual -LogPath logs\run.log

# 4. Evaluate A/A + A/B frametime and visual regression gates
python tools\gate6.py --aa logs\aa1.log logs\aa2.log --ab logs\base.log logs\cand.log
python tools\phase0_gate.py logs\cand.log --shots shots\cand --ref-log logs\base.log --ref-shots shots\base
```

### CLI Subcommands
```text
victory inspect <exe|dll> [--imports] [--exports]
victory census [paths...] [--missing] [--strict]
victory lib-exports <import.lib> [--list]
victory shader-info [paths...] [--verbose] [--disasm]
victory translate [paths...] [--validate] [--pipelines] [--list] [--jobs N] [--warm <hashes.txt>]
victory run <exe> [--execute] [--no-preset] [--unimplemented trap|zero] [--strict] [--console series-x|series-s]
victory config
```

---

## Repository Map

| Path | Role |
|---|---|
| `apps/victory` | CLI front end (`inspect`, `census`, `translate`, `run`, `config`) and promoted Fidelity preset defaults |
| `crates/victory-core`, `victory-pe`, `victory-loader` | Config/outside-repo guard, PE32+ parser, module mapper, TLS redirect, Zen 2 instruction trap emulator, crash unwinder |
| `crates/victory-hle` | Xbox OS, `xmem`, `xgameruntime`, `xgamesave`, `dstorage`, `gameinput`, and audio HLE |
| `crates/victory-gpu` | D3D12.X command stream, shadow memory, page-guard coherency, 1M-view `SlotMap`, async submit, benchmark telemetry |
| `crates/victory-shader`, `victory-formats`, `victory-pipeline`, `victory-game` | RDNA2 → DXIL compiler (paired Wave64, emulated BVH4), GFX10 tiling, BCPack/XMA2/Opus codecs, cache, `sgd5` container parser |
| `xtask`, `tools/`, `scripts/` | Static asset/license policy (`cargo xtask policy`), frame-dump diffing, `gate6.py`, `phase0_gate.py`, benchmark launcher |
| [`ARCHITECTURE.md`](ARCHITECTURE.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`THIRD_PARTY.md`](THIRD_PARTY.md) | Architecture & refuted traps, asset/PR/security rules, and GPLv3 upstream attribution |
