"""Minimal CPU-only unit tests for CIRL retrieval pipeline."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from src.cirl_model import cirl_score_all, marginalize_piece_scores
from src.config import FS, SR, T_FRAMES, WIN_SEC
from src.dtw_baseline import dtw_baseline_batch
from src.experiments import (
    evaluate_retrieval,
    plot_benchmark_bars,
    plot_real_diagnostics,
    run_baseline_and_inner_voice,
)
from src.state_space import extract_track_features, slice_track_windows
from src.synth_queries import _parse_optional_float, _parse_optional_int, synthesize_vocal_waveform


def _make_note(start: float, end: float, pitch: int) -> SimpleNamespace:
    return SimpleNamespace(start=start, end=end, pitch=pitch)


def _contour_to_feat(semi: np.ndarray, onsets: np.ndarray) -> dict:
    voiced = semi > 0
    cent = np.zeros_like(semi, dtype=np.float32)
    hz = np.zeros_like(semi, dtype=np.float32)
    if voiced.sum() > 0:
        cent[voiced] = semi[voiced] - np.median(semi[voiced])
        hz[voiced] = 440.0 * (2.0 ** ((semi[voiced] - 69.0) / 12.0))
    return {"pitch_cent": cent, "voiced": voiced, "onsets": onsets.astype(np.float32), "hz": hz}


def _build_dummy_state_space() -> tuple[dict, list[np.ndarray], list[np.ndarray]]:
    """Create a 4-window state space across 2 pieces and primary/inner tracks."""
    # Window 0: Piece A, track 0 (ascending melody around C5=72)
    notes_a0 = [_make_note(i * 1.0, i * 1.0 + 0.9, 72 + i) for i in range(10)]
    # Window 1: Piece A, track 1 (inner bass voice descending around C4=60)
    notes_a1 = [_make_note(i * 1.0, i * 1.0 + 0.9, 64 - i) for i in range(10)]
    # Window 2: Piece B, track 0 (flat-ish melody near C4=60, close in Hz to transposed query)
    notes_b0 = [_make_note(i * 1.0, i * 1.0 + 0.9, 60 + (i % 2)) for i in range(10)]
    # Window 3: Piece B, track 1 (arpeggio)
    notes_b1 = [_make_note(i * 1.0, i * 1.0 + 0.9, 55 + (i % 4) * 3) for i in range(10)]

    specs = [
        ("pieceA", 0, notes_a0),
        ("pieceA", 1, notes_a1),
        ("pieceB", 0, notes_b0),
        ("pieceB", 1, notes_b1),
    ]

    all_cent, all_on, all_hz, all_meta = [], [], [], []
    raw_semis, raw_ons = [], []
    for pid, tidx, notes in specs:
        inst = SimpleNamespace(notes=notes)
        semi, onsets = extract_track_features(inst, T_FRAMES, fs=FS)
        raw_semis.append(semi)
        raw_ons.append(onsets)
        c, o, h, m = slice_track_windows(semi, onsets, pid, f"{pid}.mid", tidx, fs=FS, hop_sec=2.0, t_frames=T_FRAMES)
        all_cent.extend(c)
        all_on.extend(o)
        all_hz.extend(h)
        all_meta.extend(m)

    hz_arr = np.asarray(all_hz, dtype=np.float16)
    ss = {
        "pitch_cent": torch.tensor(np.asarray(all_cent, dtype=np.float16), dtype=torch.float16),
        "voiced": torch.tensor(hz_arr > 0, dtype=torch.bool),
        "onsets": torch.tensor(np.asarray(all_on, dtype=np.float16), dtype=torch.float16),
        "hz": torch.tensor(hz_arr, dtype=torch.float16),
        "meta": all_meta,
    }
    return ss, raw_semis, raw_ons


class TestPipelineCPU(unittest.TestCase):
    def test_state_space_shapes_and_flags(self):
        ss, _, _ = _build_dummy_state_space()
        self.assertEqual(len(ss["meta"]), 4)
        self.assertEqual(ss["pitch_cent"].shape, (4, T_FRAMES))
        self.assertTrue(ss["meta"][0]["is_primary"])
        self.assertFalse(ss["meta"][1]["is_primary"])

    def test_cirl_transposition_invariance_beats_dtw(self):
        ss, raw_semis, raw_ons = _build_dummy_state_space()
        # Transpose Piece A Track 0 down by 12 semitones (into Piece B's Hz register)
        transposed = np.where(raw_semis[0] > 0, raw_semis[0] - 12, 0.0)
        q_feat = _contour_to_feat(transposed, raw_ons[0])

        _, post, ent = cirl_score_all(q_feat, ss, beta=2.0, device="cpu")
        self.assertAlmostEqual(float(post.sum()), 1.0, places=5)
        self.assertGreater(ent, 0.0)
        self.assertEqual(int(np.argmax(post)), 0)

        # Raw Hz DTW should be confused by register offset (prefers closer Hz window 2 over window 0)
        dists = dtw_baseline_batch(q_feat["hz"][::2], ss["hz"][:, ::2].numpy().astype(np.float32))
        self.assertNotEqual(int(np.argmin(dists)), 0)

    def test_cirl_entropy_decreases_with_beta_and_handles_silent_query(self):
        ss, raw_semis, raw_ons = _build_dummy_state_space()
        q_feat = _contour_to_feat(raw_semis[1], raw_ons[1])

        _, _, ent_low = cirl_score_all(q_feat, ss, beta=0.5, device="cpu")
        _, _, ent_high = cirl_score_all(q_feat, ss, beta=8.0, device="cpu")
        self.assertGreater(ent_low, ent_high)

        silent = _contour_to_feat(np.zeros(T_FRAMES), np.zeros(T_FRAMES))
        _, post_s, ent_s = cirl_score_all(silent, ss, beta=2.0, device="cpu")
        self.assertFalse(np.isnan(ent_s))
        self.assertAlmostEqual(float(post_s.sum()), 1.0, places=5)

    def test_piece_marginalization(self):
        ss, raw_semis, raw_ons = _build_dummy_state_space()
        q_feat = _contour_to_feat(raw_semis[0], raw_ons[0])
        _, post, _ = cirl_score_all(q_feat, ss, beta=2.0, device="cpu")
        p_scores = marginalize_piece_scores(post, ss["meta"])
        self.assertAlmostEqual(sum(p_scores.values()), 1.0, places=5)
        self.assertGreater(p_scores["pieceA"], p_scores["pieceB"])

    def test_synthesize_vocal_waveform(self):
        notes = [(i * 1.0, i * 1.0 + 0.8, 72 + i) for i in range(10)]
        rng = np.random.default_rng(0)
        wav_c = synthesize_vocal_waveform(notes, 0.0, strip_consonants=False, rng=rng)
        wav_s = synthesize_vocal_waveform(notes, 0.0, strip_consonants=True, rng=rng)
        self.assertEqual(wav_c.shape, (int(WIN_SEC * SR),))
        self.assertEqual(wav_s.shape, (int(WIN_SEC * SR),))
        self.assertTrue(np.all(np.isfinite(wav_c)))
        self.assertLessEqual(float(np.max(np.abs(wav_c))), 1.0)

    def test_evaluation_harness(self):
        ss, raw_semis, raw_ons = _build_dummy_state_space()
        queries = []
        for idx, (semi, ons) in enumerate(zip(raw_semis[:2], raw_ons[:2])):
            transposed = np.where(semi > 0, semi - 12, 0.0)
            m = ss["meta"][idx]
            queries.append(
                {
                    "qid": f"q_{idx}",
                    "feat": _contour_to_feat(transposed, ons),
                    "piece_id": m["piece_id"],
                    "track_idx": m["track_idx"],
                    "start_time": m["start_time"],
                    "is_primary": m["is_primary"],
                    "db_idx": idx,
                }
            )

        df = run_baseline_and_inner_voice(queries, ss, beta=6.0, device="cpu")
        cirl_all = df[(df["Subset"] == "All") & (df["Method"] == "CIRL")].iloc[0]
        dtw_all = df[(df["Subset"] == "All") & (df["Method"] == "DTW")].iloc[0]
        self.assertEqual(cirl_all["win_MRR"], 1.0)
        self.assertGreater(cirl_all["win_MRR"], dtw_all["win_MRR"])

        res_single = evaluate_retrieval(queries, ss, mode="cirl", beta=6.0, device="cpu")
        self.assertEqual(res_single["piece_R@5"], 1.0)

    def test_real_query_optional_window_labels(self):
        self.assertIsNone(_parse_optional_int(float("nan")))
        self.assertIsNone(_parse_optional_float(""))
        self.assertEqual(_parse_optional_int("2"), 2)
        self.assertEqual(_parse_optional_float("0.0"), 0.0)

        ss, raw_semis, raw_ons = _build_dummy_state_space()
        m = ss["meta"][0]
        q_partial = [
            {
                "qid": "real_0",
                "feat": _contour_to_feat(raw_semis[0], raw_ons[0]),
                "piece_id": m["piece_id"],
                "track_idx": None,
                "start_time": 0.0,
                "is_primary": True,
                "is_real": True,
                "db_idx": 0,
            }
        ]
        res = evaluate_retrieval(q_partial, ss, mode="cirl", beta=6.0, device="cpu")
        self.assertEqual(res["piece_MRR"], 1.0)
        self.assertTrue(np.isnan(res["win_MRR"]))

    def test_plotting_helpers(self):
        import os
        import tempfile
        import matplotlib
        import pandas as pd

        matplotlib.use("Agg")
        df_res = pd.DataFrame(
            [
                {"Subset": "All", "Method": "DTW", "piece_MRR": 0.15, "piece_R@5": 0.21},
                {"Subset": "All", "Method": "CIRL", "piece_MRR": 0.61, "piece_R@5": 0.71},
            ]
        )
        df_diag = pd.DataFrame(
            [
                {"piece_id": "p1", "voice": "primary", "piece_rank": 1},
                {"piece_id": "p2", "voice": "inner", "piece_rank": 7},
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "bars.png")
            p2 = os.path.join(tmp, "diag.png")
            plot_benchmark_bars(df_res, save_path=p1)
            plot_real_diagnostics(df_diag, save_path=p2)
            self.assertTrue(os.path.exists(p1))
            self.assertTrue(os.path.exists(p2))


if __name__ == "__main__":
    unittest.main()
