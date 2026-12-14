"""Single-Shot Bayesian Assistance Game (CIRL) for Classical Music Retrieval."""

from src.config import FS, HOP_SEC, SR, T_FRAMES, WIN_SEC
from src.cirl_model import build_query_variants, cirl_score_all, marginalize_piece_scores
from src.dtw_baseline import dtw_baseline_batch
from src.experiments import evaluate_retrieval, run_baseline_and_inner_voice, run_robustness_sweep
from src.state_space import build_full_state_space, extract_track_features

__all__ = [
    "FS",
    "HOP_SEC",
    "SR",
    "T_FRAMES",
    "WIN_SEC",
    "build_full_state_space",
    "build_query_variants",
    "cirl_score_all",
    "dtw_baseline_batch",
    "evaluate_retrieval",
    "extract_track_features",
    "marginalize_piece_scores",
    "run_baseline_and_inner_voice",
    "run_robustness_sweep",
]
