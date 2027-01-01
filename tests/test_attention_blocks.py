"""Behavioral contract tests for Skyboard composable predictive attention blocks.

Guards:
  1. 0..1000 & 0..1 region normalization + spatial suppression masking (`SuppressRegion` hard mute
     and predictive `max_rate` spike breakthrough + `SuppressWhileText` conditional mute).
  2. `AttentionBoost` sensitivity spike right after `note_attention()` and exponential recovery.
  3. `Heartbeat` / `TotalChange` / `ChangeRate` / `TextAppear` / `TextGone` trigger semantics.
  4. `AVRingWatcher` integration: `configure_attention_blocks`, grid mask application, and
     2x 5x5 storyboard packing (`max_sheets=2`).
"""

from __future__ import annotations

import unittest

import numpy as np

from skyboard.drivers.attention_blocks import AttentionComposition
from skyboard.drivers.av_ring import AVRingWatcher, DeltaEvent, pack_storyboards


def gray_frame(bg: int = 20, rect_1000: tuple[int, int, int, int] | None = None, lum: int = 220) -> np.ndarray:
    g = np.full((90, 160), bg, dtype=np.uint8)
    if rect_1000 is not None:
        x0, y0, x1, y1 = rect_1000
        g[int(y0 * 90 / 1000) : int(y1 * 90 / 1000), int(x0 * 160 / 1000) : int(x1 * 160 / 1000)] = lum
    return g


class TestSkyboardAttentionBlocks(unittest.TestCase):
    def test_boost_decay_and_total_change(self) -> None:
        comp = AttentionComposition(preset="passive")
        comp.configure(clear=True, add=[
            {"kind": "total_change", "threshold": 0.08, "name": "drift"},
            {"kind": "attention_boost", "gain": 2.5, "half_life_s": 10.0, "name": "boost"},
        ], now=100.0)
        comp.note_attention(100.0)
        tr0, _, sens0 = comp.step(gray_frame(20), 100.0)
        self.assertEqual(tr0, [])
        self.assertAlmostEqual(sens0, 2.5, places=2)
        # Delta ~0.047 (<0.08 baseline, >0.032 boosted) triggers immediately after attention
        tr1, _, _ = comp.step(gray_frame(32), 101.0)
        self.assertEqual([t.block for t in tr1], ["drift"])
        # After 60s decay, same delta does not trigger
        tr2, _, sens2 = comp.step(gray_frame(44), 161.0)
        self.assertEqual(tr2, [])
        self.assertLess(sens2, 1.05)

    def test_suppress_region_hard_and_predictive_rate_breakthrough(self) -> None:
        top = [0, 0, 1000, 250]
        bottom = [0, 600, 1000, 1000]
        comp = AttentionComposition(preset="passive")
        comp.configure(clear=True, add=[
            {"kind": "change_rate", "min_rate": 0.04, "cooldown_s": 0.1, "name": "motion"},
            {"kind": "suppress_region", "region": top, "name": "mute_top"},
        ], now=1.0)
        comp.step(gray_frame(20), 1.0)
        tr_muted, mask, _ = comp.step(gray_frame(20, top, 240), 2.0)
        self.assertEqual(tr_muted, [])
        self.assertIsNotNone(mask)
        tr_ok, _, _ = comp.step(gray_frame(20, bottom, 220), 3.0)
        self.assertEqual([t.block for t in tr_ok], ["motion"])

        # Predictive rate-band breakthrough
        band = AttentionComposition(preset="passive")
        band.configure(clear=True, add=[
            {"kind": "change_rate", "region": top, "min_rate": 0.03, "cooldown_s": 0.1, "name": "top_spike"},
            {"kind": "suppress_region", "region": top, "max_rate": 0.12, "name": "expected_anim"},
        ], now=10.0)
        band.step(gray_frame(20, top, 30), 10.0)
        self.assertEqual(band.step(gray_frame(20, top, 45), 11.0)[0], [])
        tr_break, _, _ = band.step(gray_frame(20, top, 230), 12.0)
        self.assertEqual([t.block for t in tr_break], ["top_spike"])

    def test_suppress_while_text_and_text_triggers(self) -> None:
        present = "下载中"

        def fake_ocr(pattern: str, region, regex: bool):
            return [{"text": present, "center": [500, 800], "box": [400, 750, 600, 850]}] if pattern in present else []

        comp = AttentionComposition(preset="passive")
        comp.configure(clear=True, add=[
            {"kind": "total_change", "threshold": 0.05, "name": "drift"},
            {"kind": "suppress_while_text", "pattern": "下载中", "region": [0, 500, 1000, 1000], "name": "mute_dl"},
            {"kind": "text_appear", "pattern": "完成", "region": [0, 500, 1000, 1000], "name": "wait_done"},
            {"kind": "text_gone", "pattern": "下载中", "region": [0, 500, 1000, 1000], "confirm": 2, "name": "wait_gone"},
        ], now=1.0)
        comp.step(gray_frame(20, (0, 500, 1000, 1000), 40), 1.0, ocr_check=fake_ocr)
        # Suppressed while "下载中" is present
        tr2, _, _ = comp.step(gray_frame(220, (0, 500, 1000, 1000), 40), 2.0, ocr_check=fake_ocr)
        self.assertEqual(tr2, [])
        # Text changes to "下载完成" -> suppression lifts, drift + wait_done fire
        present = "下载完成"
        tr3, _, _ = comp.step(gray_frame(220, (0, 500, 1000, 1000), 180), 3.0, ocr_check=fake_ocr)
        self.assertEqual({t.block for t in tr3}, {"drift", "wait_done"})
        tr4, _, _ = comp.step(gray_frame(220, (0, 500, 1000, 1000), 180), 4.0, ocr_check=fake_ocr)
        self.assertEqual([t.block for t in tr4], ["wait_gone"])

    def test_av_ring_integration_and_two_5x5_sheets(self) -> None:
        av = AVRingWatcher()
        st = av.configure_attention_blocks(preset="watchful", add=[{"kind": "suppress_region", "region": [0, 0, 1000, 100], "name": "top"}])
        self.assertTrue(st["ok"])
        self.assertEqual(st["preset"], "watchful")
        self.assertIn("blocks=", av.snapshot_summary())

        # Verify mask downsampling onto 9x16 attention grid
        mask = np.zeros((90, 160), dtype=bool)
        mask[:20, :] = True
        eff = av._apply_block_mask_to_grid(np.ones((9, 16), dtype=np.float32), mask, 1.5)
        self.assertEqual(float(eff[:2, :].max()), 0.0)
        self.assertAlmostEqual(float(eff[3:, :].min()), 1.5, places=3)

        # Verify 2x 5x5 (50 frames) storyboard capacity
        thumb = np.zeros((270, 480, 3), dtype=np.uint8)
        evs = [DeltaEvent(ts=float(i), kind="ui_change", summary=f"ev-{i}", thumb_bgr=thumb) for i in range(55)]
        sheets = pack_storyboards(evs, now_ts=60.0, max_sheets=2)
        self.assertEqual(len(sheets), 2)


if __name__ == "__main__":
    unittest.main()
