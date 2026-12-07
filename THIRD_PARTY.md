# Credits & Third-Party Notices

This project is licensed under **GNU General Public License v3.0 or later** ([`LICENSE`](LICENSE)). In accordance with **GNU GPL v3 §5**, we credit the upstream projects, contributors, and permissively licensed specifications incorporated into this tree.

---

## 1. Upstream GPL-3.0-or-later Lineage

- **VIctory** — originally created by **Marvisak** and contributors (PE32+ loader, HLE runtime services, D3D12.X backend, RDNA2-to-DXIL SSA shader compiler, BCPack & GFX10 format decoders, and static asset-policy enforcement).
- **victory-fork** — maintained by **fxceless** and contributors (paired Wave64-on-Wave32 lowering, emulated `image_bvh*_intersect_ray` traversal, asynchronous submission & copy-back pipelines, draw windows, indirect gathering, and page-guard coherency).
- **VIcky** — maintained by **xeltax** and contributors (1M-view `SlotMap` mapper for capped D3D12 hosts, per-program Wave64 controls, `frontwide` / `underwide` / `made_pieces` / `made_read` parallel preparation, `window_runs`, and `texexact` staleness fixes).
- **Community GPL-3.0-or-later Contributors:**
  - **myokex** (`victory-amd`), **Spexivus**, **joroyt**, **tightfall** — multi-view page write-guard tracking.
  - **Joshua Odom** — kernel read-beside shadow memory synchronization.
  - **TrustNo1** (`Darner`) — `BufferIndex` range lookup and descriptor heap hygiene.
  - **DoubleGhosty** (`cool_fox`) — `underwide` shadow merging and Windows 10 Agility SDK export wiring.
  - **foxhound / mandy** (`readmet3xt-lab`), **tshadofr** (`Leila`) — `TEXTURES_IN_PC` RAM spill, diagnostic panel, `0x470` sample-mask twins, and static-sampler pipeline library priming.
  - **ByFxbian**, **brunofgmag**, **DrTardis1963**, **sagouindupm**, **UNYTIX**, **Flyander**, **CwWwWwW**, **avatarmanz**, **spk-c**, **Kelvaroq**, **spacede**, **cuebert**, and all contributors to the open-source VIctory ecosystem.

---

## 2. Ported Tables, Specifications & Crate Dependencies

| Source | License | Location | Usage |
|---|---|---|---|
| **FFmpeg** (`libavcodec/wmaprodec.c`, `wmaprodata.h`) | `LGPL-2.1-or-later` | `crates/victory-formats/src/xma*` | WMA Pro / XMA2 Huffman, run/level, scale-factor, and bark tables ported to safe Rust (GPLv3-compatible per LGPL-2.1 §3) |
| **Mesa / AMD `addrlib`** (`gfx10SwizzlePattern.h`, `Gfx10Lib`) | `MIT` | `crates/victory-formats/src/texture.rs` | GFX10 micro-tiling swizzle patterns and macro-tiled mipmap addressing equations (Copyright © Advanced Micro Devices, Inc.) |
| **AMD RDNA2 ISA / Mesa RADV tables** | `MIT` | `crates/victory-shader/src/gfx10/opcodes.rs` | GFX10 hardware instruction encodings and opcode tables |
| **BCPack Format Constant Tables** (matching Microsoft `silicon-rans`) | Format constants / `MIT` | `crates/victory-formats/src/bcpack-tables.bin` | Fixed rANS entropy models and per-format dictionaries required by the BCPack specification (`CONTRIBUTING.md` §1) |
| **AMD64 Architecture Programmer's Manual** (Vol. 3 & Vol. 4) | Public ISA specification | `crates/victory-loader/src/zen2_insn.rs` | Clean-room `CLZERO`, `MONITORX`/`MWAITX`, `RDPRU`, `CLWB`, `RDPID`, and SSE4a `EXTRQ`/`INSERTQ` trap emulation |
| **Rust Crates** (`anyhow`, `thiserror`, `clap`, `serde`, `toml`, `object`, `windows*`, `blake3`, `tempfile`, `tracing*`, `memchr`, `walkdir`, `zlib-rs`, `opus-pure`) | `MIT` / `Apache-2.0` / `Unlicense` / `Zlib` / `BSD-3-Clause` | `Cargo.toml` / `Cargo.lock` | Statically linked workspace dependencies (all compatible with `GPL-3.0-or-later`) |

---

## 3. External System Redistributables & Clean-Room Rule

- **Not Distributed in This Repo:** Host Windows system DLLs (`d3d12.dll`, `dxgi.dll`, `xaudio2_9.dll`, etc.; GPLv3 §1 System Libraries exception), Microsoft D3D12 Agility SDK (`fetched optionally from nuget.org via scripts/get-agility-sdk.ps1`), and `dxcompiler.dll` / `dxil.dll` (loaded from host Windows SDK).
- **Strict Clean-Room Rule:** **Zero `GPL-2.0-only` code** (such as `ivall/xcl` or `AnyPS5`, which are legally incompatible with `GPL-3.0-or-later`) and **zero unlicensed code** exist in or may be added to this repository (enforced statically by `cargo xtask policy`).
