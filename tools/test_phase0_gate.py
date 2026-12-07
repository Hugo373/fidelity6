#!/usr/bin/env python3
"""Unit tests for Phase 4.4 fidelity proof gate (`phase0_gate.py`)."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase0_gate as pg


def _write_world_shot(folder: str, name: str, arr: np.ndarray, draws: int = 8900, fps: float = 6.5) -> str:
    os.makedirs(folder, exist_ok=True)
    png = os.path.join(folder, name)
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(png)
    with open(png + ".txt", "w", encoding="utf-8") as f:
        f.write(f"title=TestTitle | VIctory Series X, RT on | {fps:.0f} fps 150.0 ms/frame {draws} draws/frame\n")
    return png


def _base_world_image(h: int = 360, w: int = 640, shadow_val: int = 28, lit_val: int = 110) -> np.ndarray:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    y, x = np.ogrid[:h, :w]
    # Rich spatial texture with shadowed interior region (luma ~28) + lit exterior region (luma ~110).
    pattern = ((x * 7 + y * 13) % 16).astype(np.uint8)
    arr[:, : w // 2, :] = shadow_val + pattern[:, : w // 2, None] // 2
    arr[:, w // 2 :, 0] = lit_val + pattern[:, w // 2 :]
    arr[:, w // 2 :, 1] = lit_val - 10 + pattern[:, w // 2 :]
    arr[:, w // 2 :, 2] = lit_val - 25 + pattern[:, w // 2 :]
    return arr


class Phase0GateTests(unittest.TestCase):
    def test_motion_filter_ignores_camera_pan_but_catches_stationary_aba_flicker(self) -> None:
        # 1. Stationary A-B-A flicker on 6 tiles (row 2..3, col 4..6): MUST flag flicker!
        base = np.full((pg.FLICKER_H, pg.FLICKER_W), 80.0, dtype=np.float32)
        b_flicker = base.copy()
        b_flicker[24:48, 48:84] = 160.0  # 2x3 = 6 tiles jump by +80 then revert to 80
        still_res = pg.aba_flicker_triplets([("f1", base), ("f2", b_flicker), ("f3", base.copy())])
        self.assertEqual(still_res["motion_skipped"], 0)
        self.assertEqual(still_res["still_triplets"], 1)
        self.assertEqual(still_res["flickers"], 1)

        # 2. Camera pan across >20% of tiles between A and C: MUST skip as camera motion, 0 flickers!
        yy, xx = np.mgrid[: pg.FLICKER_H, : pg.FLICKER_W]
        pan_a = ((xx * 3 + yy * 2) % 180 + 30).astype(np.float32)
        pan_b = np.roll(pan_a, shift=18, axis=1)
        pan_c = np.roll(pan_a, shift=36, axis=1)
        pan_res = pg.aba_flicker_triplets([("p1", pan_a), ("p2", pan_b), ("p3", pan_c)])
        self.assertEqual(pan_res["motion_skipped"], 1)
        self.assertEqual(pan_res["still_triplets"], 0)
        self.assertEqual(pan_res["flickers"], 0)

        # 3. Full-frame black flash A -> black B -> A: A and C match so it is NOT skipped as motion!
        black_b = np.zeros_like(base)
        flash_res = pg.aba_flicker_triplets([("b1", base), ("b2", black_b), ("b3", base.copy())])
        self.assertEqual(flash_res["motion_skipped"], 0)
        self.assertEqual(flash_res["black_flashes"], 1)

    def test_end_to_end_gate_exit_codes_g2_g3_g4_g10_and_track_purity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref_shots = os.path.join(tmp, "ref_shots")
            good_shots = os.path.join(tmp, "good_shots")
            dark_shots = os.path.join(tmp, "dark_shots")
            dump_dir = os.path.join(good_shots, "dump-test-100")
            os.makedirs(dump_dir, exist_ok=True)

            img = _base_world_image()
            for i in range(3):
                _write_world_shot(ref_shots, f"p0{i+1}.png", img)
                _write_world_shot(good_shots, f"p0{i+1}.png", img)
            # Collapse interior bounce light to near-black (luma ~3) for dark_shots:
            dark = img.copy()
            dark[:, : dark.shape[1] // 2, :] = 3
            for i in range(3):
                _write_world_shot(dark_shots, f"p0{i+1}.png", dark)

            # Frame dump with opaque G-buffer MRT passer + glass blend passer + non-zero 1280x720 & 2560x1440 RTs:
            with open(os.path.join(dump_dir, "chain.txt"), "w", encoding="utf-8") as f:
                f.write(
                    "frame dump of presented frame 100 (tag t): pixel 10,10 of a 1280x720 picture\n"
                    "records 5000 (800 dispatches, 0 dropped); probed 100; not submitted by the finalization 0, of lists reset before their submission 0\n"
                    "pipelines that write nothing since the start: 20 made, 0 refused, 50 ms making them\n"
                    "passers (draws whose box at the pixel passed depth and stencil), in submission order: 2\n"
                    "#10 order 20 mesh 1x1x1 vs aa ps bb samples 9 (quiet) blend false depth-write 1 sig cc\n"
                    "   target 0: 0x100 R8G8B8A8_UNORM_SRGB (29) 2560x1440 -> rt-1-100.png\n"
                    "   target 1: 0x200 R8G8B8A8_UNORM (28) 2560x1440 -> not read\n"
                    "   target 2: 0x300 R8G8B8A8_UNORM (28) 2560x1440 -> not read\n"
                    "   slot 1 (table s0+0) ok/ok BC7_UNORM (98) 512x512 x1 @0x1000: host aa -> tex-aa.dds\n"
                    "#11 order 30 mesh 1x1x1 vs dd ps ee samples 9 (quiet) blend true depth-write 0 sig ff\n"
                    "   target 0: 0x100 R8G8B8A8_UNORM_SRGB (29) 2560x1440 -> rt-1-100.png\n"
                )
            Image.fromarray(np.full((720, 1280, 4), 64, dtype=np.uint8), mode="RGBA").save(
                os.path.join(dump_dir, "rt-0-rt720.png")
            )
            Image.fromarray(np.full((1440, 2560, 4), 96, dtype=np.uint8), mode="RGBA").save(
                os.path.join(dump_dir, "rt-1-100.png")
            )

            good_log = os.path.join(tmp, "good.log")
            with open(good_log, "w", encoding="utf-8") as f:
                f.write(
                    "2026-12-04T00:00:01.000000Z INFO victory_gpu::pipeline: the ray-tracing structure builder runs pipelines=53\n"
                    "2026-12-04T00:00:02.000000Z INFO victory_gpu::draw: table-derived buffer view addresses: 120 from a placed view, 4 from a buffer object created at a title address, 0 refused because their backing has no title address, 0 not there at all\n"
                    "2026-12-04T00:00:03.000000Z INFO victory_gpu::host::meter: presented frames probed since the last line: 30 lit, 0 black, 0 not probed\n"
                    + "".join(
                        f"2026-12-04T00:00:03.0000{k:02d}Z INFO victory_gpu::host::meter: filler meter line {k}\n"
                        for k in range(1, 20)
                    )
                    + "2026-12-04T00:00:03.000100Z INFO victory_gpu::framelog: usual frame (the mean of 25 not long): 139 ms | 8900 draws | 2400 MB free\n"
                    + "2026-12-04T00:00:03.000200Z INFO victory_gpu::host::meter: 7.2 fps, 139.0 ms/frame, 8900 draws/frame, dropped 0 without a host pipeline: none; textures picked by index: 500 uploaded so far (1200 MB), 0 waiting; buffer views left null as the host would refuse them: 0\n"
                )
            with open(os.path.join(tmp, "good.launcher.txt"), "w", encoding="utf-8") as f:
                f.write("  VICTORY_BVH_BUILDER=1\n  VICTORY_PRESENT_PROBE=1\n")

            # Clean fidelity run against matching reference MUST exit 0 with --strict!
            rc_pass = pg.main(
                [
                    good_log,
                    "--shots",
                    good_shots,
                    "--ref-log",
                    good_log,
                    "--ref-shots",
                    ref_shots,
                    "--require-glass",
                    "--strict",
                ]
            )
            self.assertEqual(rc_pass, 0)

            # Collapsed interior bounce light MUST fail G2 & G10 and exit 1!
            rc_dark = pg.main([good_log, "--shots", dark_shots, "--ref-shots", ref_shots])
            self.assertEqual(rc_dark, 1)

            # Disabling RT builder (`VICTORY_BVH_BUILDER=0`) MUST fail G0 and exit 1!
            tainted_log = os.path.join(tmp, "tainted.log")
            with open(good_log, encoding="utf-8") as src_f, open(tainted_log, "w", encoding="utf-8") as f:
                f.write(src_f.read())
            with open(os.path.join(tmp, "tainted.launcher.txt"), "w", encoding="utf-8") as f:
                f.write("  VICTORY_BVH_BUILDER=0\n")
            rc_tainted = pg.main([tainted_log, "--shots", good_shots])
            self.assertEqual(rc_tainted, 1)

    def test_g5_distant_drop_lookback_catches_refused_and_builder_off_drops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shots = os.path.join(tmp, "shots")
            img = _base_world_image()
            for i in range(3):
                _write_world_shot(shots, f"p0{i+1}.png", img, draws=8900, fps=9.5)

            filler = "".join(
                f"2026-12-06T00:00:03.{k:06d}Z INFO victory_gpu::copystat: filler stat line {k}\n"
                for k in range(1, 50)
            )
            dropped_log = os.path.join(tmp, "dropped.log")
            with open(dropped_log, "w", encoding="utf-8") as f:
                f.write(
                    "2026-12-06T00:00:01.000000Z INFO victory_gpu::dxgi: display mode reported to the title width=3840 height=2160\n"
                    "2026-12-06T00:00:01.200000Z INFO victory_gpu::pipeline: the ray-tracing structure builder runs\n"
                    "2026-12-06T00:00:02.000000Z INFO victory_gpu::draw: table-derived buffer view addresses: 100 from a placed view, 4 from a buffer object created at a title address, 0 refused because their backing has no title address, 0 not there at all\n"
                    "2026-12-06T00:00:03.000000Z INFO victory_gpu::host::meter: presented frames probed since the last line: 30 lit, 0 black, 0 not probed\n"
                    "2026-12-06T00:00:03.000000Z INFO victory_gpu::host::meter: 9.5 fps, 105.0 ms/frame, 8900 draws/frame, dropped 1 without a host pipeline (0 being made) and 0 indirect; textures picked by index: 500 uploaded so far (1200 MB), 0 waiting; buffer views left null as the host would refuse them: 0\n"
                    + filler
                    + "2026-12-06T00:00:04.000003Z INFO victory_gpu::host::meter: dropped 1.0/frame without a host pipeline: refused [compute 2cc4c197ee29e291]\n"
                )
            # Genuine `refused` shader drop 50 records after meter header MUST fail G5!
            self.assertEqual(pg.main([dropped_log, "--shots", shots]), 1)

if __name__ == "__main__":
    unittest.main()
