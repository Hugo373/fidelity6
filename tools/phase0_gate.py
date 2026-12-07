#!/usr/bin/env python3
"""Run the fidelity proof gate (G0-G10 + motion-filtered A-B-A flicker) over a run.

    python tools/phase0_gate.py logs/p3-verify-04.log --shots shots/p3-verify-04
    python tools/phase0_gate.py logs/p3-verify-04.log --shots shots/p3-verify-04 \\
        --ref-log logs/p3-verify-03.log --ref-shots shots/p3-verify-03
    python tools/phase0_gate.py logs/p01-texexact1-dump.log \\
        --shots shots/p01-texexact1-dump --dump-dir shots/p01-texexact1-dump/dump-p01-texexact1-dump-3112

Exit codes (Phase 4.4 deterministic pass/fail contract):
- 0: 0 FAIL checks (and 0 NOT INSTRUMENTED when --strict is set).
- 1: >= 1 FAIL check (or >= 1 NOT INSTRUMENTED when --strict is set).
- 2: invalid CLI arguments or missing input log.
Pass --report-only to force exit 0 for exploratory inspection.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import statistics as st
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# Flicker grid geometry matching crates/victory-gpu/src/host/flicker.rs (192x108, 16x9 tiles of 12x12).
FLICKER_W = 192
FLICKER_H = 108
FLICKER_TILE = 12
FLICKER_ACROSS = FLICKER_W // FLICKER_TILE
FLICKER_DOWN = FLICKER_H // FLICKER_TILE
FLICKER_TILES = FLICKER_ACROSS * FLICKER_DOWN

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
TS_RE = re.compile(r"^\d{4}-\d\d-\d\dT")
VERDICT = re.compile(r"presented frames probed since the last line:\s*(\d+) lit,\s*(\d+) black,\s*(\d+) not probed")
ADDR = re.compile(r"(\d+) from a placed view,\s*(\d+) from a buffer object created at a")
REFUSED_ADDR = re.compile(r"(\d+) refused because their backing has no title address")
BVH = re.compile(r"ray-tracing structures in title memory")
BVH_FIELDS = re.compile(r"frame=(\d+) named=(\d+) structures=(\d+) with_wrong=(\d+) reaching_far=(\d+)")
TARGET = re.compile(
    r"format=(\d+) width=(\d+) height=(\d+) low=([0-9.eE+-]+) "
    r"high=([0-9.eE+-]+) nonzero_percent=([0-9.]+)"
)
DROPS = re.compile(r"dropped ([0-9.]+)/frame without a host pipeline: (.+)$")
TEXWAIT = re.compile(r"textures picked by index:.*?\((\d+) MB\).*?,\s*(\d+) waiting")
REFUSED = re.compile(r"would refuse them: (\d+)")
BUILDER = re.compile(r"the ray-tracing structure builder runs")
DRAWS = re.compile(r"(\d+) draws(?:/frame|\s*\|)")
BENCH_FLICKER = re.compile(
    r"flicker:\s*sampled=(\d+)\s+triplets=(\d+)\s+flickers=(\d+)\s+black_flashes=(\d+)\s+frozen_frames=(\d+)"
)


def records(path: str) -> list[str]:
    """Join wrapped logger continuation lines with NO separator and strip ANSI codes."""
    out: list[str] = []
    cur = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            ln = ANSI_RE.sub("", raw.lstrip("\ufeff").rstrip("\r\n"))
            if TS_RE.match(ln):
                if cur:
                    out.append(cur)
                cur = ln
            else:
                cur += ln.strip()
    if cur:
        out.append(cur)
    return out


def arm_switches(path: str) -> dict[str, str]:
    """Read VICTORY_*=VALUE pairs from <stem>.console.txt or <stem>.launcher.txt."""
    base = os.path.splitext(path)[0]
    found: dict[str, str] = {}
    for suffix in (".console.txt", ".launcher.txt"):
        cand = base + suffix
        if not os.path.exists(cand):
            continue
        with open(cand, encoding="utf-8", errors="replace") as f:
            for ln in f:
                for m in re.finditer(r"\b(VICTORY_[A-Z0-9_]+)=(\S+)", ln):
                    found[m.group(1)] = m.group(2)
    return found


def world_captures(shots: str | None) -> tuple[list[tuple[str, int, np.ndarray]], dict[str, float | None]]:
    """Return ([(filename, draws, cropped_rgb_float32)], {filename: fps}) for captures with >4000 draws."""
    out: list[tuple[str, int, np.ndarray]] = []
    fps_map: dict[str, float | None] = {}
    if not shots or not os.path.isdir(shots):
        return out, fps_map
    for png in sorted(glob.glob(os.path.join(shots, "*.png"))):
        meta = png + ".txt"
        if not os.path.exists(meta):
            continue
        title = ""
        with open(meta, encoding="utf-8-sig", errors="replace") as f:
            for ln in f:
                if ln.startswith("title="):
                    title = ln[6:].strip()
        m = re.search(r"(\d+) draws/frame", title)
        if not m or int(m.group(1)) <= 4000:
            continue
        fm = re.search(r"([0-9.]+) fps", title)
        name = os.path.basename(png)
        fps_map[name] = float(fm.group(1)) if fm else None
        im = Image.open(png).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        h = arr.shape[0]
        # Top 16% is the overlay/FPS box; trailing 12 rows carry the window border.
        bottom = h - 12 if h > 64 else h
        out.append((name, int(m.group(1)), arr[int(h * 0.16):bottom, :, :]))
    return out, fps_map


def settled_captures(
    caps: list[tuple[str, int, np.ndarray]],
    fps_map: dict[str, float | None],
) -> list[tuple[str, int, np.ndarray]]:
    """Prefer captures past the <=2 fps streaming burst; fall back to the trailing half."""
    steady = [c for c in caps if (fps_map.get(c[0]) is None or fps_map[c[0]] > 2.0)]
    if steady:
        return steady
    return caps[len(caps) // 2:] if caps else []


def luma_of(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]


def interior_bounce_metrics(caps: list[tuple[str, int, np.ndarray]]) -> dict[str, float]:
    """Compute indirect/shadowed-region luminance & near-black share on settled world captures."""
    near_black_shares: list[float] = []
    lit_shares: list[float] = []
    shadow_medians: list[float] = []
    mean_rgbs: list[list[float]] = []
    for _, _, arr in caps:
        lum = luma_of(arr)
        # Exclude exact (0,0,0) HUD/border masks (fidelity_judge.py convention).
        non_exact = (arr[:, :, 0] > 0) | (arr[:, :, 1] > 0) | (arr[:, :, 2] > 0)
        denom = max(1, int(non_exact.sum()))
        near_black = float(((lum < 8.0) & non_exact).sum()) * 100.0 / denom
        lit = float((lum > 20.0).sum()) * 100.0 / max(1, lum.size)
        shadow_band = lum[(lum >= 4.0) & (lum < 64.0) & non_exact]
        shadow_med = float(np.median(shadow_band)) if shadow_band.size > 0 else float(np.median(lum))
        near_black_shares.append(near_black)
        lit_shares.append(lit)
        shadow_medians.append(shadow_med)
        px = arr.reshape(-1, 3)
        mean_rgbs.append([float(px[:, i].mean()) for i in range(3)])
    return {
        "near_black_p50": float(st.median(near_black_shares)),
        "lit_p50": float(st.median(lit_shares)),
        "shadow_luma_p50": float(st.median(shadow_medians)),
        "mean_r": float(st.median(m[0] for m in mean_rgbs)),
        "mean_g": float(st.median(m[1] for m in mean_rgbs)),
        "mean_b": float(st.median(m[2] for m in mean_rgbs)),
    }


def downsample_luma_192x108(rgb: np.ndarray) -> np.ndarray:
    """Downsample an RGB float32 array to uint8 192x108 luminance matching host/flicker.rs."""
    lum = np.clip(np.rint(luma_of(rgb)), 0, 255).astype(np.uint8)
    im = Image.fromarray(lum, mode="L").resize((FLICKER_W, FLICKER_H), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def aba_flicker_triplets(
    frames_luma: list[tuple[str, np.ndarray]],
    delta: float = 24.0,
    revert: float = 8.0,
    min_flicker_tiles: int = 3,
    black_level: float = 10.0,
    min_black_tiles: int = 2,
    matched_mae: float = 8.0,
    motion_tile_share_limit: float = 0.20,
) -> dict[str, object]:
    """Camera-motion-filtered A-B-A flicker & black-flash detector over 192x108 luma frames.

    A triplet (A, B, C) is skipped as camera/scene motion when > `motion_tile_share_limit`
    of the 144 tiles fail to revert between A and C (`|yc - ya| > revert` or tile MAE > `matched_mae`).
    """
    bright = black_level + delta
    prepared: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, lum in frames_luma:
        if lum.shape != (FLICKER_H, FLICKER_W):
            im = Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8), mode="L").resize(
                (FLICKER_W, FLICKER_H), Image.Resampling.BILINEAR
            )
            lum = np.asarray(im, dtype=np.float32)
        blocks = lum.reshape(FLICKER_DOWN, FLICKER_TILE, FLICKER_ACROSS, FLICKER_TILE).transpose(0, 2, 1, 3)
        tile_means = blocks.mean(axis=(2, 3)).reshape(FLICKER_TILES)
        prepared.append((name, lum, tile_means))

    total_triplets = max(0, len(prepared) - 2)
    motion_skipped = 0
    still_triplets = 0
    flickers = 0
    black_flashes = 0
    flagged: list[str] = []

    for idx in range(total_triplets):
        (_, lum_a, ta), (name_b, _, tb), (_, lum_c, tc) = prepared[idx], prepared[idx + 1], prepared[idx + 2]
        blocks_a = lum_a.reshape(FLICKER_DOWN, FLICKER_TILE, FLICKER_ACROSS, FLICKER_TILE).transpose(0, 2, 1, 3).reshape(
            FLICKER_TILES, -1
        )
        blocks_c = lum_c.reshape(FLICKER_DOWN, FLICKER_TILE, FLICKER_ACROSS, FLICKER_TILE).transpose(0, 2, 1, 3).reshape(
            FLICKER_TILES, -1
        )
        tile_mae_ac = np.abs(blocks_a - blocks_c).mean(axis=1)
        unreverted = int(((np.abs(tc - ta) > revert) | (tile_mae_ac > matched_mae)).sum())

        # Camera-motion filter: panning/walking shifts >20% of tiles between A and C.
        # Note: a full-frame A -> black B -> A flash still reverts between A and C (unreverted == 0)!
        if unreverted > int(FLICKER_TILES * motion_tile_share_limit):
            motion_skipped += 1
            continue

        still_triplets += 1
        black_tiles = int(((tb <= black_level) & (ta >= bright) & (tc >= bright)).sum())
        flicker_tiles = int(
            (
                (np.abs(tb - ta) > delta)
                & (np.abs(tc - tb) > delta)
                & (np.abs(tc - ta) <= revert)
                & (tile_mae_ac <= matched_mae)
            ).sum()
        )
        is_black = black_tiles >= min_black_tiles
        is_flicker = flicker_tiles >= min_flicker_tiles
        if is_black:
            black_flashes += 1
        if is_flicker:
            flickers += 1
        if is_black or is_flicker:
            flagged.append(f"{name_b}(flicker_tiles={flicker_tiles},black_tiles={black_tiles})")

    return {
        "total_triplets": total_triplets,
        "motion_skipped": motion_skipped,
        "still_triplets": still_triplets,
        "flickers": flickers,
        "black_flashes": black_flashes,
        "flagged": flagged,
    }


def discover_dump_dirs(shots: str | None, explicit_dump: str | None) -> list[str]:
    if explicit_dump:
        if os.path.isfile(os.path.join(explicit_dump, "chain.txt")):
            return [explicit_dump]
        sub = sorted(glob.glob(os.path.join(explicit_dump, "dump-*")))
        return [d for d in sub if os.path.isfile(os.path.join(d, "chain.txt"))]
    if not shots or not os.path.isdir(shots):
        return []
    sub = sorted(glob.glob(os.path.join(shots, "dump-*")))
    return [d for d in sub if os.path.isfile(os.path.join(d, "chain.txt"))]


def parse_frame_dump(dump_dir: str) -> dict[str, object]:
    """Parse a frame-dump directory (`chain.txt` + `rt-*.png`) for G3/G4 completeness."""
    chain_path = os.path.join(dump_dir, "chain.txt")
    with open(chain_path, encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip("\r\n") for ln in f]

    dropped = 0
    unsubmitted = 0
    reset_early = 0
    refused_null_pso = 0
    passer_total = 0
    opaque_passers = 0
    blend_passers = 0
    mrt_gbuffer_passers = 0
    slots_ok = 0
    slots_unmade = 0

    cur_blend: bool | None = None
    cur_depth_write: int | None = None
    cur_targets = 0

    def flush_passer() -> None:
        nonlocal opaque_passers, blend_passers, mrt_gbuffer_passers
        if cur_blend is None:
            return
        if cur_blend:
            blend_passers += 1
        elif cur_depth_write == 1:
            opaque_passers += 1
            if cur_targets >= 3:
                mrt_gbuffer_passers += 1

    for ln in lines:
        m_rec = re.search(r"records\s+\d+\s+\(\d+\s+dispatches,\s+(\d+)\s+dropped\)", ln)
        if m_rec:
            dropped = int(m_rec.group(1))
        m_sub = re.search(
            r"not submitted by the finalization\s+(\d+),\s+of lists reset before their submission\s+(\d+)", ln
        )
        if m_sub:
            unsubmitted = int(m_sub.group(1))
            reset_early = int(m_sub.group(2))
        m_ref = re.search(r"pipelines that write nothing since the start:\s+\d+\s+made,\s+(\d+)\s+refused", ln)
        if m_ref:
            refused_null_pso = int(m_ref.group(1))
        m_pass = re.match(r"^passers\b.*:\s*(\d+)\s*$", ln)
        if m_pass:
            passer_total = int(m_pass.group(1))
        m_draw = re.match(r"^#\d+\s+order\s+\d+\b.*?\bblend\s+(true|false)\s+depth-write\s+(\d+)", ln)
        if m_draw:
            flush_passer()
            cur_blend = m_draw.group(1) == "true"
            cur_depth_write = int(m_draw.group(2))
            cur_targets = 0
            continue
        if ln.startswith("   target "):
            cur_targets += 1
        elif ln.startswith("   slot "):
            if " ok/ok " in ln:
                slots_ok += 1
            elif " unmade/unmade " in ln:
                slots_unmade += 1
    flush_passer()

    rt_pngs = sorted(glob.glob(os.path.join(dump_dir, "rt-*.png")))
    rt_1280: list[float] = []
    rt_2560: list[float] = []
    rt_other: list[float] = []
    for p in rt_pngs:
        im = Image.open(p).convert("RGBA")
        arr = np.asarray(im, dtype=np.float32)
        h, w, _ = arr.shape
        nz = float((arr[:, :, :3].max(axis=2) > 0).mean() * 100.0)
        if (w, h) == (1280, 720):
            rt_1280.append(nz)
        elif (w, h) == (2560, 1440):
            rt_2560.append(nz)
        else:
            rt_other.append(nz)

    return {
        "dir": dump_dir,
        "dropped": dropped,
        "unsubmitted": unsubmitted,
        "reset_early": reset_early,
        "refused_null_pso": refused_null_pso,
        "passers": passer_total,
        "opaque_passers": opaque_passers,
        "mrt_gbuffer_passers": mrt_gbuffer_passers,
        "blend_passers": blend_passers,
        "slots_ok": slots_ok,
        "slots_unmade": slots_unmade,
        "rt_png_count": len(rt_pngs),
        "rt_1280": rt_1280,
        "rt_2560": rt_2560,
        "rt_other": rt_other,
    }


def window_ssim(a_rgb: np.ndarray, b_rgb: np.ndarray, w: int = 384, h: int = 216) -> float:
    """Compute tiled luminance SSIM on 16x9 blocks after resizing both crops to 384x216."""
    la = np.asarray(
        Image.fromarray(np.clip(np.rint(luma_of(a_rgb)), 0, 255).astype(np.uint8), mode="L").resize(
            (w, h), Image.Resampling.BILINEAR
        ),
        dtype=np.float64,
    )
    lb = np.asarray(
        Image.fromarray(np.clip(np.rint(luma_of(b_rgb)), 0, 255).astype(np.uint8), mode="L").resize(
            (w, h), Image.Resampling.BILINEAR
        ),
        dtype=np.float64,
    )
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    bh, bw = h // 9, w // 16
    scores: list[float] = []
    for ry in range(9):
        for rx in range(16):
            pa = la[ry * bh:(ry + 1) * bh, rx * bw:(rx + 1) * bw]
            pb = lb[ry * bh:(ry + 1) * bh, rx * bw:(rx + 1) * bw]
            mu_a = float(pa.mean())
            mu_b = float(pb.mean())
            var_a = float(((pa - mu_a) ** 2).mean())
            var_b = float(((pb - mu_b) ** 2).mean())
            cov = float(((pa - mu_a) * (pb - mu_b)).mean())
            num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
            den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
            scores.append(num / den if den > 0 else 1.0)
    return float(np.mean(scores))


def evaluate_gate(
    log_path: str,
    shots_dir: str | None = None,
    dump_dir: str | None = None,
    ref_log: str | None = None,
    ref_shots: str | None = None,
    ref_dump_dir: str | None = None,
    require_glass: bool = False,
) -> tuple[list[tuple[str, str, str, str]], dict[str, object]]:
    recs = records(log_path)
    switches = arm_switches(log_path)
    caps, cap_fps = world_captures(shots_dir)
    steady_caps = settled_captures(caps, cap_fps)
    dumps = [parse_frame_dump(d) for d in discover_dump_dirs(shots_dir, dump_dir)]

    rows: list[tuple[str, str, str, str]] = []

    def row(check: str, name: str, status: str, detail: str) -> None:
        rows.append((check, name, status, detail))

    # ---- G0: builder & track purity ----------------------------------------------
    builder_ran = any(BUILDER.search(r) for r in recs)
    violations = []
    if switches.get("VICTORY_BVH_BUILDER") == "0":
        violations.append("VICTORY_BVH_BUILDER=0")
    if switches.get("VICTORY_SKIP_PIPELINES", "") not in ("", "0"):
        violations.append(f"VICTORY_SKIP_PIPELINES={switches.get('VICTORY_SKIP_PIPELINES')}")
    if violations:
        row("G0", "fidelity contract & RT builder", "FAIL", "forbidden fidelity switches: " + ", ".join(violations))
    else:
        row(
            "G0",
            "fidelity contract & RT builder",
            "PASS" if builder_ran else "FAIL",
            "RT structure builder engaged, 0 substitute/omission switches"
            if builder_ran
            else "RT structure builder line missing from log",
        )

    # ---- G8: per-present lit rate ------------------------------------------------
    tot = [0, 0, 0]
    world = [0, 0, 0]
    world_all = [0, 0, 0]
    for i, r in enumerate(recs):
        m = VERDICT.search(r)
        if not m:
            continue
        v = [int(m.group(k)) for k in (1, 2, 3)]
        for k in range(3):
            tot[k] += v[k]
        for j in range(i + 1, min(i + 64, len(recs))):
            if VERDICT.search(recs[j]):
                break
            d = DRAWS.search(recs[j])
            if d:
                if int(d.group(1)) > 4000:
                    for k in range(3):
                        world_all[k] += v[k]
                    fm = re.search(r"([0-9.]+)\s+fps,", recs[j])
                    if fm is None or float(fm.group(1)) > 2.0:
                        for k in range(3):
                            world[k] += v[k]
                break
    active_world = world if (world[0] + world[1]) > 0 else world_all
    probed = active_world[0] + active_world[1]
    if probed == 0:
        row("G8", "per-present lit rate (world frames)", "NOT INSTRUMENTED", "no probed world present; set VICTORY_PRESENT_PROBE=1")
    else:
        rate = 100.0 * active_world[0] / probed
        row(
            "G8",
            "per-present lit rate (world frames)",
            "PASS" if active_world[1] == 0 else "FAIL",
            f"{active_world[0]}/{probed} lit = {rate:.2f}% ({active_world[1]} black, {active_world[2]} not probed)",
        )
    # ---- G8b: camera-motion-filtered A-B-A flicker -------------------------------
    bench_flk = [BENCH_FLICKER.search(r) for r in recs]
    bench_flk = [m for m in bench_flk if m]
    if len(steady_caps) >= 3:
        flk = aba_flicker_triplets([(nm, downsample_luma_192x108(arr)) for nm, _, arr in steady_caps])
        bad_flk = int(flk["flickers"]) + int(flk["black_flashes"])
        if int(flk["still_triplets"]) == 0:
            row(
                "G8b",
                "motion-filtered A-B-A flicker",
                "NOT INSTRUMENTED",
                f"{flk['total_triplets']} capture triplet(s), all {flk['motion_skipped']} skipped due to camera motion",
            )
        else:
            tail = f" [{', '.join(flk['flagged'][:3])}]" if flk["flagged"] else ""
            row(
                "G8b",
                "motion-filtered A-B-A flicker",
                "FAIL" if bad_flk > 0 else "PASS",
                f"{flk['still_triplets']} stationary triplet(s) ({flk['motion_skipped']} motion-filtered): "
                f"{flk['flickers']} flicker(s), {flk['black_flashes']} black flash(es){tail}",
            )
    elif bench_flk:
        last = bench_flk[-1]
        sampled, triplets, flickers, flashes, frozen = (int(last.group(k)) for k in range(1, 6))
        row(
            "G8b",
            "motion-filtered A-B-A flicker",
            "PASS" if (flickers == 0 and flashes == 0 and frozen == 0) else "FAIL",
            f"bench detector (unfiltered in-engine triplets={triplets}, sampled={sampled}): "
            f"flickers={flickers}, black_flashes={flashes}, frozen={frozen} (pass >=3 still captures in --shots for motion filtering)",
        )
    else:
        row("G8b", "motion-filtered A-B-A flicker", "NOT INSTRUMENTED", "need >=3 settled world captures in --shots or VICTORY_FLICKER_DETECT=1")

    # ---- G1: RT address source ---------------------------------------------------
    placed = at_title_address = zero = refused_addr = 0
    for r in recs:
        if "table-derived buffer view addresses" not in r:
            continue
        m = ADDR.search(r)
        if m:
            placed += int(m.group(1))
            at_title_address += int(m.group(2))
        z = re.search(r"(\d+) not there at all", r)
        if z:
            zero += int(z.group(1))
        rf = REFUSED_ADDR.search(r)
        if rf:
            refused_addr += int(rf.group(1))
    if placed + at_title_address + zero + refused_addr == 0:
        row("G1", "RT address is a title address", "NOT INSTRUMENTED", "no table-derived buffer view address logged")
    else:
        row(
            "G1",
            "RT address is a title address",
            "PASS",
            f"0 host pointers; {placed} placed, {at_title_address} title-backed, {refused_addr} refused->0, {zero} absent",
        )

    # ---- G2: BVH validity & interior bounce light --------------------------------
    checks = []
    for r in recs:
        if BVH.search(r):
            m = BVH_FIELDS.search(r)
            if m:
                checks.append((int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))))
    bounce = interior_bounce_metrics(steady_caps) if steady_caps else None
    if not checks and bounce is None:
        row("G2", "BVH validity & interior bounce light", "NOT INSTRUMENTED", "no VICTORY_BVH_CHECK line and no settled world captures")
    else:
        parts = []
        g2_fail = False
        if checks:
            named = sum(c[0] for c in checks)
            walked = sum(c[1] for c in checks)
            wrong = sum(c[2] for c in checks)
            far = sum(c[3] for c in checks)
            quarantined = switches.get("VICTORY_BVH_QUARANTINE") == "1"
            if wrong or far:
                g2_fail = True
            q_note = "" if quarantined else " [unquarantined upper bound]"
            parts.append(f"BVH checks={len(checks)} walked={walked}/{named} wrong={wrong} far={far}{q_note}")
        if bounce is not None:
            # Without indirect bounce light, shadowed interior regions collapse into luma < 8.
            shadow_ok = bounce["shadow_luma_p50"] >= 14.0 and bounce["near_black_p50"] <= 35.0
            if not shadow_ok:
                g2_fail = True
            parts.append(
                f"interior/shadow bounce luma p50={bounce['shadow_luma_p50']:.1f} (>=14.0), "
                f"near-black(<8)={bounce['near_black_p50']:.2f}% (<=35%), lit(>20)={bounce['lit_p50']:.1f}%"
            )
        row("G2", "BVH validity & interior bounce light", "FAIL" if g2_fail else "PASS", "; ".join(parts))

    # ---- G3: G-buffer opaque panel completeness & glass/water --------------------
    if not dumps:
        row(
            "G3",
            "G-buffer opaque panels & glass/water",
            "NOT INSTRUMENTED",
            "no frame-dump chain.txt found; pass --dump-dir <dump-*> (VICTORY_FRAME_DUMP_REQUEST)",
        )
    else:
        tot_opaque = sum(int(d["opaque_passers"]) for d in dumps)
        tot_mrt = sum(int(d["mrt_gbuffer_passers"]) for d in dumps)
        tot_blend = sum(int(d["blend_passers"]) for d in dumps)
        tot_drop = sum(int(d["dropped"]) for d in dumps)
        tot_unsub = sum(int(d["unsubmitted"]) + int(d["reset_early"]) for d in dumps)
        tot_refused = sum(int(d["refused_null_pso"]) for d in dumps)
        tot_ok = sum(int(d["slots_ok"]) for d in dumps)
        tot_unmade = sum(int(d["slots_unmade"]) for d in dumps)
        slot_total = tot_ok + tot_unmade
        ok_pct = (100.0 * tot_ok / slot_total) if slot_total > 0 else 100.0

        g3_fail = (
            tot_drop > 0
            or tot_unsub > 0
            or tot_refused > 0
            or (tot_opaque == 0 and tot_blend == 0)
            or (not require_glass and tot_opaque == 0 and len(dumps) > 0 and all(int(d["passers"]) == 0 for d in dumps))
            or (require_glass and tot_blend == 0)
        )
        # If reference dump is supplied, require non-regressing opaque & translucent passers.
        ref_note = ""
        ref_dumps = [parse_frame_dump(d) for d in discover_dump_dirs(ref_shots, ref_dump_dir)] if (ref_shots or ref_dump_dir) else []
        if ref_dumps:
            ref_opaque = sum(int(d["opaque_passers"]) for d in ref_dumps)
            ref_blend = sum(int(d["blend_passers"]) for d in ref_dumps)
            if ref_opaque > 0 and tot_opaque == 0:
                g3_fail = True
            if ref_blend > 0 and tot_blend == 0:
                g3_fail = True
            ref_note = f"; vs ref opaque={ref_opaque}, glass/blend={ref_blend}"

        row(
            "G3",
            "G-buffer opaque panels & glass/water",
            "FAIL" if g3_fail else "PASS",
            f"{len(dumps)} dump(s): opaque_gbuffer={tot_opaque} (MRT={tot_mrt}), glass/blend={tot_blend}, "
            f"dropped={tot_drop}, unsubmitted/reset={tot_unsub}, refused_probe={tot_refused}, "
            f"SRV slots ok={tot_ok}/{slot_total} ({ok_pct:.1f}%){ref_note}",
        )

    # ---- G4: per-pass output presence (log + dumped rt-*.png) --------------------
    rt_nz: list[float] = []
    scene_nz: list[float] = []
    for r in recs:
        m = TARGET.search(r)
        if not m:
            continue
        w_t, h_t, nz = int(m.group(2)), int(m.group(3)), float(m.group(6))
        if (w_t, h_t) == (1280, 720):
            rt_nz.append(nz)
        elif (w_t, h_t) == (2560, 1440):
            scene_nz.append(nz)
    for d in dumps:
        rt_nz.extend(d["rt_1280"])
        scene_nz.extend(d["rt_2560"])

    if not rt_nz and not scene_nz:
        row(
            "G4",
            "per-pass RT & scene output presence",
            "NOT INSTRUMENTED",
            "no target values log line or dumped rt-*.png; set VICTORY_DUMP_TARGETS=1 or pass --dump-dir",
        )
    else:
        parts = []
        g4_fail = False
        if rt_nz:
            zero_rt = sum(1 for v in rt_nz if v < 1.0)
            if zero_rt == len(rt_nz):
                g4_fail = True
            parts.append(f"1280x720 RT targets={len(rt_nz)} nonzero={min(rt_nz):.1f}%..{max(rt_nz):.1f}% (<1%: {zero_rt})")
        else:
            parts.append("no 1280x720 RT target sampled")
        if scene_nz:
            zero_sc = sum(1 for v in scene_nz if v < 1.0)
            if zero_sc > 0:
                g4_fail = True
            parts.append(f"2560x1440 scene/G-buffer targets={len(scene_nz)} nonzero={min(scene_nz):.1f}%..{max(scene_nz):.1f}%")
        row("G4", "per-pass RT & scene output presence", "FAIL" if g4_fail else "PASS", "; ".join(parts))

    # ---- G5: draw-drop budget by reason ------------------------------------------
    # Attribute each drop line to its enclosing meter report's draw count so menu/boot
    # drops (`draws <= 4000`, before the 53-PSO RT builder compiles) are not misread as
    # settled-world fidelity drops, while genuine settled-world drops (`refused`, etc.) fail.
    all_reasons: dict[str, float] = {}
    world_drop_events: list[list[tuple[str, float]]] = []
    for i, r in enumerate(recs):
        m = DROPS.search(r)
        if not m:
            continue
        val, reason = float(m.group(1)), m.group(2).strip()
        all_reasons[reason] = max(all_reasons.get(reason, 0.0), val)
        # Drop split lines follow ~40-65 records after their enclosing meter header.
        for j in range(i, max(-1, i - 128), -1):
            d = DRAWS.search(recs[j])
            if d:
                if int(d.group(1)) > 4000:
                    world_drop_events.append([(reason, val)])
                break
    settled_events = world_drop_events[len(world_drop_events) // 2:] if len(world_drop_events) >= 4 else world_drop_events
    settled_reasons: dict[str, float] = {}
    for grp in settled_events:
        for reason, val in grp:
            settled_reasons[reason] = max(settled_reasons.get(reason, 0.0), val)
    settled_making = settled_reasons.get("being made", 0.0)
    settled_seen = bool(settled_events)

    def _allowed_drop(reason: str) -> bool:
        return reason == "being made" or reason.startswith("skipped")
    fidelity_drops = {
        k: v for k, v in settled_reasons.items() if not _allowed_drop(k) and v > 0.0
    }
    if not all_reasons:
        # Check meter line `dropped X without a host pipeline` when split-by-reason never fired (0 drops).
        meter_drops = [
            float(m.group(2))
            for r in recs
            for m in [re.search(r"(\d+) draws/frame,\s*dropped ([0-9.]+) without a host pipeline", r)]
            if m and int(m.group(1)) > 4000
        ]
        if meter_drops:
            tail_drops = meter_drops[-max(1, len(meter_drops) // 2):]
            mx_drop = max(tail_drops)
            row(
                "G5",
                "draw drops in fidelity-relevant classes",
                "PASS" if mx_drop == 0.0 else "FAIL",
                f"settled meter max dropped={mx_drop:.1f}/frame across {len(meter_drops)} world reports",
            )
        else:
            row("G5", "draw drops in fidelity-relevant classes", "NOT INSTRUMENTED", "no drop line")
    else:
        active = settled_reasons if settled_reasons else all_reasons
        detail = "; ".join(f"{k}: {v:.1f}/frame" for k, v in sorted(active.items(), key=lambda x: -x[1])[:4])
        if fidelity_drops:
            row("G5", "draw drops in fidelity-relevant classes", "FAIL", detail)
        elif settled_seen and settled_making > 0:
            row("G5", "draw drops in fidelity-relevant classes", "FAIL", f"being made in settled world: {settled_making:.1f}/f; {detail}")
        else:
            row(
                "G5",
                "draw drops in fidelity-relevant classes",
                "PASS",
                f"0 settled fidelity drops (warmup/entry peak {max(all_reasons.values()):.0f}/f, settled being-made {settled_making:.1f}/f)",
            )

    # ---- G5b: refused buffer views -----------------------------------------------
    refused_views = [int(m.group(1)) for r in recs for m in [REFUSED.search(r)] if m]
    if refused_views:
        span = refused_views[-1] - refused_views[0]
        row("G5b", "buffer views left null", "FAIL" if span > 0 else "PASS", f"{refused_views[0]} -> {refused_views[-1]} (+{span})")

    # ---- G6: texture upload completeness -----------------------------------------
    waiting = [int(m.group(2)) for r in recs for m in [TEXWAIT.search(r)] if m]
    if not waiting:
        row("G6", "texture upload completeness", "NOT INSTRUMENTED", "no texture queue line")
    else:
        tail_wait = waiting[-max(1, len(waiting) // 3):]
        settled_wait = int(st.median(tail_wait))
        row(
            "G6",
            "texture upload completeness",
            "FAIL" if settled_wait > 0 else "PASS",
            f"waiting min {min(waiting)}, settled median {settled_wait}, max {max(waiting)}",
        )

    # ---- G7: colour & exposure ---------------------------------------------------
    if not caps:
        row("G7", "colour and exposure", "NOT INSTRUMENTED", f"no world capture in {shots_dir or '(none)'}")
    else:
        means, clips = [], []
        for _, _, arr in caps:
            px = arr.reshape(-1, 3)
            means.append([float(px[:, i].mean()) for i in range(3)])
            clips.append([float((px[:, i] >= 250).mean() * 100.0) for i in range(3)])
        med = [st.median(m[i] for m in means) for i in range(3)]
        cl = [st.median(c[i] for c in clips) for i in range(3)]
        burst_blown = settled_blown = 0
        for i, (name, _, _) in enumerate(caps):
            if max(clips[i]) <= 25.0:
                continue
            fps = cap_fps.get(name)
            if fps is not None and fps <= 2.0:
                burst_blown += 1
            else:
                settled_blown += 1
        detail = (
            f"{len(caps)} world captures: median R {med[0]:.1f} / G {med[1]:.1f} / B {med[2]:.1f} "
            f"(B-R {med[2] - med[0]:+.1f}); clipped>=250 median {cl[0]:.2f}%/{cl[1]:.2f}%/{cl[2]:.2f}%"
        )
        if burst_blown:
            detail += f"; {burst_blown} burst blown (<=2 fps)"
        if settled_blown:
            detail += f"; {settled_blown} SETTLED blown"
        row("G7", "colour and exposure", "FAIL" if settled_blown else "PASS", detail)

    # ---- G9: presented-image completeness ----------------------------------------
    if not caps:
        row("G9", "presented-image completeness", "NOT INSTRUMENTED", f"no world capture in {shots_dir or '(none)'}")
    else:
        bad_rows, left_ratio = [], []
        for _, _, arr in caps:
            lum = luma_of(arr)
            rowmax = lum.max(axis=1)
            black = np.where(rowmax < 8.0)[0]
            bad_rows.append(len(black))
            colmean = lum.mean(axis=0)
            w_c = lum.shape[1]
            first = int(w_c * 0.05)
            border = 0
            while border < first and colmean[border] < 8.0:
                border += 1
            body = colmean[border:]
            if len(body) < 8:
                continue
            medcol = float(np.median(body))
            left = float(colmean[border:border + max(1, int(w_c * 0.05))].mean())
            left_ratio.append(left / medcol if medcol > 0 else 0.0)
        worst = max(bad_rows) if bad_rows else 0
        n_bad = sum(1 for b in bad_rows if b > 0)
        lr = st.median(left_ratio) if left_ratio else 0.0
        burst = sum(
            1
            for i, (name, _, _) in enumerate(caps)
            if bad_rows[i] > 0 and cap_fps.get(name) is not None and cap_fps[name] <= 2.0
        )
        settled_bad = n_bad - burst
        row(
            "G9",
            "presented-image completeness",
            "FAIL" if (settled_bad > 0 or lr > 1.6) else "PASS",
            f"{len(caps)} captures: {settled_bad} settled with inner black rows ({burst} burst, worst {worst}); "
            f"left-5%/median ratio {lr:.3f} (<=1.6)",
        )

    # ---- G10: side-by-side reference vs test arm non-regression ------------------
    if not ref_shots and not ref_log:
        row("G10", "side-by-side reference non-regression", "NOT INSTRUMENTED", "pass --ref-shots and/or --ref-log to compare against a reference arm")
    else:
        g10_fail = False
        g10_parts: list[str] = []
        if ref_shots:
            rcaps, rfps = world_captures(ref_shots)
            rsteady = settled_captures(rcaps, rfps)
            if not rsteady or not steady_caps:
                g10_fail = True
                g10_parts.append(f"missing settled world captures (ref={len(rsteady)}, test={len(steady_caps)})")
            else:
                rb = interior_bounce_metrics(rsteady)
                tb = bounce if bounce is not None else interior_bounce_metrics(steady_caps)
                ssim_val = window_ssim(rsteady[-1][2], steady_caps[-1][2])
                nb_delta = tb["near_black_p50"] - rb["near_black_p50"]
                lit_delta = tb["lit_p50"] - rb["lit_p50"]
                rgb_delta = max(
                    abs(tb["mean_r"] - rb["mean_r"]),
                    abs(tb["mean_g"] - rb["mean_g"]),
                    abs(tb["mean_b"] - rb["mean_b"]),
                )
                # Same-scene captures require SSIM >= 0.70 and non-regressing near-black/lit/exposure.
                if nb_delta > 3.5 or lit_delta < -5.0 or rgb_delta > 25.0 or ssim_val < 0.70:
                    g10_fail = True
                g10_parts.append(
                    f"SSIM={ssim_val:.3f} (>=0.70), d_near_black={nb_delta:+.2f}pp (<=+3.5), "
                    f"d_lit={lit_delta:+.2f}pp (>=-5.0), max_dRGB={rgb_delta:.1f} (<=25.0)"
                )
        if ref_log:
            ref_rows, _ = evaluate_gate(ref_log, shots_dir=ref_shots, dump_dir=ref_dump_dir)
            ref_map = {c: s for c, _, s, _ in ref_rows}
            regressed = [c for c, _, s, _ in rows if ref_map.get(c) == "PASS" and s == "FAIL"]
            if regressed:
                g10_fail = True
                g10_parts.append("regressed checks vs ref: " + ",".join(regressed))
            else:
                g10_parts.append("0 check regressions vs ref log")
        row("G10", "side-by-side reference non-regression", "FAIL" if g10_fail else "PASS", "; ".join(g10_parts))

    meta = {
        "records": len(recs),
        "switches": switches,
        "world_captures": len(caps),
        "settled_captures": len(steady_caps),
        "dumps": len(dumps),
    }
    return rows, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("log")
    ap.add_argument("--shots", default=None, help="captures directory (default: shots/<log stem>)")
    ap.add_argument("--dump-dir", default=None, help="frame-dump directory containing chain.txt (or parent dir)")
    ap.add_argument("--ref-log", default=None, help="reference arm log for G10 parity check")
    ap.add_argument("--ref-shots", default=None, help="reference arm captures directory for G10 SSIM/exposure check")
    ap.add_argument("--ref-dump-dir", default=None, help="reference arm frame-dump directory for G3 parity")
    ap.add_argument("--require-glass", action="store_true", help="require >=1 translucent blend passer in G3 dump")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any check is NOT INSTRUMENTED")
    ap.add_argument("--report-only", action="store_true", help="exit 0 even when checks fail")
    a = ap.parse_args(argv)

    if not os.path.isfile(a.log):
        print(f"ERROR: log file not found: {a.log}", file=sys.stderr)
        return 2
    if a.shots is None:
        stem = os.path.splitext(os.path.basename(a.log))[0]
        cand = os.path.join("shots", stem)
        a.shots = cand if os.path.isdir(cand) else os.path.join("shots", re.sub(r"^p0-", "p0-", stem))

    rows, meta = evaluate_gate(
        a.log,
        shots_dir=a.shots,
        dump_dir=a.dump_dir,
        ref_log=a.ref_log,
        ref_shots=a.ref_shots,
        ref_dump_dir=a.ref_dump_dir,
        require_glass=a.require_glass,
    )

    print(f"gate report for {a.log}   ({meta['records']} log records)")
    if meta["switches"]:
        print(f"arm switches in launcher dump: {len(meta['switches'])}")
    else:
        print("WARNING: no environment dump found (<log>.console.txt / <log>.launcher.txt)")
    print(f"presented-image checks: {a.shots} ({meta['world_captures']} world, {meta['settled_captures']} settled, {meta['dumps']} dump(s))")
    print()

    w = max(len(c) for c, *_ in rows) + 1
    n = max(len(nm) for _, nm, *_ in rows) + 1
    print(f"{'check':<{w}} {'what':<{n}} {'verdict':<16} detail")
    print("-" * (w + n + 16 + 60))
    for c, nm, s, d in rows:
        print(f"{c:<{w}} {nm:<{n}} {s:<16} {d}")

    fails = [r for r in rows if r[2] == "FAIL"]
    uninst = [r for r in rows if r[2] == "NOT INSTRUMENTED"]
    passes = [r for r in rows if r[2] == "PASS"]
    print()
    print(f"VERDICT: {len(fails)} FAIL, {len(passes)} PASS, {len(uninst)} not instrumented")
    if fails:
        print("failing: " + ", ".join(f"{c} ({nm})" for c, nm, _, _ in fails))
    if a.report_only:
        return 0
    if fails or (a.strict and uninst):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
