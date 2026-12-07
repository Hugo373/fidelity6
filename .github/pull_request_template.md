## Summary

<!-- What changes and why (one logical change per PR). Link the issue if applicable: Fixes #N -->

## Verification

- [ ] `cargo xtask policy` passes (zero proprietary or binary artifacts)
- [ ] `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings` passes
- [ ] Scoped / workspace unit tests with `--features diagnostics` pass
- [ ] Every new `unsafe` block has an accurate `// SAFETY:` comment

### Tested Commands & Output
```text
<paste exact cargo test / gate6.py / phase0_gate.py results run on this PR's HEAD commit>
```

### Runtime / Performance Qualifiers (if touching `victory-gpu`, `victory-shader`, or `xmem`)
- **Hardware & OS:**
- **Profile (`series-x` / `series-s`, resolution, RT builder state):**
- **Scene Draw Count & Duration:**
- **Gate 6 (`tools/gate6.py`) & Visual Gate (`tools/phase0_gate.py`) Result:**

## AI Assistance
- None / `<tool & model used, and confirm human review + real hardware execution>`
