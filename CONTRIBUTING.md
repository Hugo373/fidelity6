# Contributing, Asset Policy & Security

## 1. Asset & Clean-Room Policy (Hard Rule #1)

**Nothing from any proprietary title or console SDK is ever stored in this repository.** Everything is generated at runtime on the developer's machine from user-supplied files outside the repository.

### Strictly Prohibited (Code, Comments, Tests, Issues, PRs)
- Proprietary executables, DLLs, archives, saves, carved shaders (`.dxbc`, `.dxil`, `.bc`, `.ll`), extracted tables, audio/video, or disassembly/decompilation of proprietary binaries.
- Uncropped gameplay screenshots or videos (for rendering defects that logs cannot express, attach only a tight artifact crop alongside timestamped diagnostics logs).
- Hardcoded retail executable filenames, leaked build labels, per-title RVA callsite comments, save container IDs, download links, or personal machine paths (`C:\Users\...`, local proxy IPs).
- **Incompatible Licenses:** Never copy code from `GPL-2.0-only` (e.g. `ivall/xcl`, `AnyPS5`) or unlicensed repositories (`THIRD_PARTY.md` §4).

### Static & Runtime Enforcement
1. **Allowlist Gate (`cargo xtask policy`):** Enforces text-only allowlisted extensions, `< 1 MiB` file size, zero binary magic headers, zero long hex/base64 payloads, and zero `GPL-2.0-only` source attributions. Install the pre-commit hook once before committing:
   ```powershell
   cargo xtask install-hooks
   ```
2. **Format-Constant Exception:** `crates/victory-formats/src/bcpack-tables.bin` (~78 KB fixed rANS entropy/dictionary tables required by the BCPack format specification) is the sole allowlisted binary file in `xtask/src/policy.rs`. No other binary exceptions are accepted.
3. **Runtime Output Guard:** Derived caches and logs call `victory_core::ensure_outside_repo` and refuse paths inside any directory containing `.victory-root`.
4. **Accidental Leak Remediation:** A revert commit is insufficient; rewrite history (`git filter-repo --invert-paths`) and force-push immediately.

---

## 2. Engineering & PR Discipline

- **Pure Fidelity Scope:** This repository targets Series X native-4K ray-traced execution (`VICTORY_BVH_BUILDER=1`). Optimizations that drop passes, drop mip levels, substitute fake ambient lighting, or inject synthetic frame generation are out of scope.
- **Minimal, Surgical Diffs:** One logical change per PR (`< 400` lines preferred). Never run `cargo fmt` across untouched files or rename unrelated symbols.
- **`unsafe` & Environment Hygiene:**
  - Every `unsafe` block and `unsafe impl` must carry an accurate preceding `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks` is enforced).
  - Risky runtime levers must default to opt-in off until promoted by both **Gate 6** and **Phase 0** gates.
  - Production modules cache `VICTORY_*` variables in `LazyLock`/`OnceLock` statics; unit tests must call pure helper functions rather than mutating process-wide `std::env` in parallel test binaries.
- **AI-Assisted Contributions:** Permitted under the invariants above. The human submitter is 100% accountable for reviewing every line and running real verification—never extrapolate or fabricate benchmark numbers.

---

## 3. Required Verification

Every PR must report exact outputs from its `HEAD` commit:

```powershell
cargo xtask policy
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked --features diagnostics -- --test-threads=1
python tools\test_phase0_gate.py
```

### Runtime & Performance Claims (`victory-gpu`, `victory-shader`, `xmem`)
State all four qualifiers (**console profile**, **rendered/output resolution**, **traced RT builder state**, **0 omitted passes/FG**) plus hardware (`GPU + VRAM`, `CPU`, `RAM`, `OS + driver`), scene `draws/frame`, and run length. Check [`ARCHITECTURE.md`](ARCHITECTURE.md) §3 ("Closed Traps") first, then run both gates on `--profile diag --features diagnostics` logs with isolated caches and cloned pristine saves:

```powershell
python tools\gate6.py --aa logs\aa1.log logs\aa2.log --ab logs\base.log logs\cand.log
python tools\phase0_gate.py logs\cand.log --shots shots\cand --ref-log logs\base.log --ref-shots shots\base
```

---

## 4. Security & Vulnerability Reporting

- **Execution Model:** `victory-loader` maps and executes user-supplied x86-64 binaries in-process without sandboxing. Never run untrusted or modified binaries, and never run `victory.exe` as Administrator.
- **Boundaries:** `victory-hle` stubs console networking offline (`127.0.0.1`), blocks external URI launches, and confines virtual console drives (`G:`, `T:`) to configured host directories. Unintended network egress, virtual-drive path traversal, or parser memory unsafety in offline tools (`inspect`, `translate`) are treated as security bugs.
- **Private Disclosure:** Do **not** open public issues for security vulnerabilities. Report them via **GitHub Security Advisories** ("Report a vulnerability") with the affected crate/function and a minimal synthetic reproduction (zero proprietary files).
