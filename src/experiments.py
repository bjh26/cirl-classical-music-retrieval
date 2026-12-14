"""Evaluation harness (MRR & Recall@5 via pytrec_eval) and experiment runners."""

import os
from typing import Any

import numpy as np
import pandas as pd

from src.cirl_model import cirl_score_all, marginalize_piece_scores
from src.config import DEFAULT_DEVICE
from src.dtw_baseline import dtw_baseline_batch


def _compute_metrics(qrel: dict[str, dict[str, int]], run: dict[str, dict[str, float]]) -> tuple[float, float]:
    """Compute mean MRR and Recall@5 using pytrec_eval if available, else exact Python fallback."""
    try:
        import pytrec_eval

        evaluator = pytrec_eval.RelevanceEvaluator(qrel, {"recip_rank", "recall_5"})
        res = evaluator.evaluate(run)
        mrr = float(np.mean([v["recip_rank"] for v in res.values()]))
        r5 = float(np.mean([v["recall_5"] for v in res.values()]))
        return mrr, r5
    except ImportError:
        mrrs, r5s = [], []
        for qid, rels in qrel.items():
            rel_set = {d for d, r in rels.items() if r > 0}
            ranked = sorted(run.get(qid, {}).items(), key=lambda kv: (-kv[1], kv[0]))
            rr = 0.0
            for rank, (doc_id, _) in enumerate(ranked, start=1):
                if doc_id in rel_set:
                    rr = 1.0 / rank
                    break
            top5 = {doc_id for doc_id, _ in ranked[:5]}
            r5 = len(top5 & rel_set) / max(1, len(rel_set))
            mrrs.append(rr)
            r5s.append(r5)
        return float(np.mean(mrrs)), float(np.mean(r5s))


def evaluate_retrieval(
    queries: list[dict[str, Any]],
    state_space: dict[str, Any],
    mode: str = "cirl",
    beta: float = 6.0,
    w_onset: float = 1.5,
    top_k_eval: int = 200,
    device: str = DEFAULT_DEVICE,
) -> dict[str, float]:
    """Evaluate window-level and piece-level MRR & Recall@5 for CIRL or DTW baselines."""
    meta = state_space["meta"]
    db_hz_10hz = state_space["hz"][:, ::2].numpy().astype(np.float32)
    db_cent_10hz = state_space["pitch_cent"][:, ::2].numpy().astype(np.float32)

    qrel_win, run_win = {}, {}
    qrel_piece, run_piece = {}, {}
    entropies: list[float] = []

    for q in queries:
        qid = q["qid"]
        has_win_label = q.get("track_idx") is not None and q.get("start_time") is not None
        if has_win_label:
            rel_wins = {
                f"w_{i}": 1
                for i, m in enumerate(meta)
                if m["piece_id"] == q["piece_id"]
                and m["track_idx"] == q["track_idx"]
                and abs(m["start_time"] - q["start_time"]) <= (1.5 if q.get("is_real") else 0.99)
            }
            if not rel_wins:
                if q.get("is_real"):
                    raise ValueError(
                        f"No matching state_space window found for real query {qid}: "
                        f"{q['piece_id']} track {q['track_idx']} @ {q['start_time']}s"
                    )
                rel_wins = {f"w_{q['db_idx']}": 1}
            qrel_win[qid] = rel_wins
        qrel_piece[qid] = {q["piece_id"]: 1}

        if mode == "cirl":
            scores, post, ent = cirl_score_all(
                q["feat"], state_space, beta=beta, w_onset=w_onset, device=device
            )
            entropies.append(ent)
            run_piece[qid] = marginalize_piece_scores(post, meta)
        elif mode in ("dtw", "dtw_centered"):
            if mode == "dtw":
                q_arr = q["feat"]["hz"][::2].astype(np.float32)
                scores = -dtw_baseline_batch(q_arr, db_hz_10hz)
            else:
                q_arr = q["feat"]["pitch_cent"][::2].astype(np.float32)
                scores = -dtw_baseline_batch(q_arr, db_cent_10hz)
            piece_scores: dict[str, float] = {}
            for i, m in enumerate(meta):
                pid = m["piece_id"]
                s = float(scores[i])
                if pid not in piece_scores or s > piece_scores[pid]:
                    piece_scores[pid] = s
            run_piece[qid] = piece_scores
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if has_win_label:
            k = min(top_k_eval, len(scores))
            top_idx = np.argpartition(scores, -k)[-k:]
            run_win[qid] = {f"w_{i}": float(scores[i]) for i in top_idx}

    win_mrr, win_r5 = _compute_metrics(qrel_win, run_win) if qrel_win else (float("nan"), float("nan"))
    piece_mrr, piece_r5 = _compute_metrics(qrel_piece, run_piece)
    return {
        "win_MRR": win_mrr,
        "win_R@5": win_r5,
        "piece_MRR": piece_mrr,
        "piece_R@5": piece_r5,
        "mean_entropy": float(np.mean(entropies)) if entropies else float("nan"),
    }


def run_baseline_and_inner_voice(
    queries: list[dict[str, Any]],
    state_space: dict[str, Any],
    beta: float = 6.0,
    device: str = DEFAULT_DEVICE,
) -> pd.DataFrame:
    """Experiment 1 & 2: CIRL vs DTW (Raw Hz & Centered) across All, Primary, and Inner Voices."""
    subsets = [
        ("All", queries),
        ("Primary Voice", [q for q in queries if q["is_primary"]]),
        ("Inner Voice", [q for q in queries if not q["is_primary"]]),
    ]
    rows = []
    for name, qset in subsets:
        if not qset:
            continue
        for mode in ("dtw", "dtw_centered", "cirl"):
            res = evaluate_retrieval(qset, state_space, mode=mode, beta=beta, device=device)
            res.update({"Subset": name, "Method": mode.upper()})
            rows.append(res)
    return pd.DataFrame(rows)[["Subset", "Method", "piece_MRR", "piece_R@5", "win_MRR", "win_R@5"]]


def run_robustness_sweep(
    base_queries: list[dict[str, Any]],
    state_space: dict[str, Any],
    synth_dir: str,
    betas: tuple[float, ...] = (0.5, 1.0, 2.0, 6.0, 12.0, 25.0),
    device: str = DEFAULT_DEVICE,
) -> pd.DataFrame:
    """Experiment 3: Sweep rationality parameter beta under intervallic noise & stripped phonetics."""
    from src.audio_features import extract_query_features
    from src.synth_queries import synthesize_human_query

    os.makedirs(synth_dir, exist_ok=True)
    conditions = [
        ("Clean (std=0.4)", 0.4, False, 1.5),
        ("High Pitch Noise (std=1.5)", 1.5, False, 1.5),
        ("Stripped Phonetics", 0.4, True, 1.5),
    ]
    rng = np.random.default_rng(123)
    rows = []

    for cond_name, noise_std, strip_c, w_on in conditions:
        cond_queries = []
        for q in base_queries:
            wav = os.path.join(synth_dir, f"sweep_{q['qid']}.wav")
            m = state_space["meta"][q["db_idx"]]
            synthesize_human_query(
                m["midi_path"],
                q["track_idx"],
                q["start_time"],
                wav,
                pitch_noise_std=noise_std,
                strip_consonants=strip_c,
                rng=rng,
            )
            cond_queries.append({**q, "feat": extract_query_features(wav, device=device)})

        for b in betas:
            res = evaluate_retrieval(cond_queries, state_space, mode="cirl", beta=b, w_onset=w_on, device=device)
            res.update({"Condition": cond_name, "beta": b})
            rows.append(res)

    return pd.DataFrame(rows)


def plot_robustness_sweep(df_sweep: pd.DataFrame, save_path: str | None = None) -> None:
    """Plot Piece MRR and Belief Entropy vs rationality beta."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for cond_name, grp in df_sweep.groupby("Condition"):
        axes[0].plot(grp["beta"], grp["piece_MRR"], marker="o", label=cond_name)
        axes[1].plot(grp["beta"], grp["mean_entropy"], marker="s", label=cond_name)

    axes[0].set_xscale("log")
    axes[0].set_title("Piece MRR vs. Rationality (β)")
    axes[0].set_xlabel("β")
    axes[0].set_ylabel("MRR")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].set_xscale("log")
    axes[1].set_title("Belief Entropy vs. Rationality (β)")
    axes[1].set_xlabel("β")
    axes[1].set_ylabel("Entropy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_benchmark_bars(
    df_results: pd.DataFrame,
    title: str = "Retrieval Performance",
    metrics: tuple[str, ...] = ("piece_MRR", "piece_R@5"),
    save_path: str | None = None,
) -> None:
    """Plot grouped bar charts comparing DTW, DTW_CENTERED, and CIRL across subsets."""
    import matplotlib.pyplot as plt

    subsets = list(dict.fromkeys(df_results["Subset"]))
    methods = list(dict.fromkeys(df_results["Method"]))
    colors = {"DTW": "#9aa0a6", "DTW_CENTERED": "#f2994a", "CIRL": "#2f80ed"}

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 4.5), sharey=True)
    if len(metrics) == 1:
        axes = [axes]

    x = np.arange(len(subsets))
    width = 0.8 / max(1, len(methods))

    for ax, metric in zip(axes, metrics):
        for m_idx, method in enumerate(methods):
            vals = []
            for sub in subsets:
                row = df_results[(df_results["Subset"] == sub) & (df_results["Method"] == method)]
                vals.append(float(row[metric].iloc[0]) if not row.empty else 0.0)
            offset = (m_idx - (len(methods) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width, label=method, color=colors.get(method))
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(subsets)
        ax.set_ylim(0, 1.05)
        ax.set_title(metric.replace("_", " "))
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Score")
    axes[-1].legend(frameon=False)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_real_diagnostics(df_diag: pd.DataFrame, save_path: str | None = None) -> None:
    """Plot per-recording piece rank (log scale) for all real human hums."""
    import matplotlib.pyplot as plt

    df_p = df_diag.sort_values("piece_rank", ascending=True).reset_index(drop=True)
    labels = [f"{r['piece_id']} ({r['voice'][0].upper()})" for _, r in df_p.iterrows()]
    ranks = df_p["piece_rank"].astype(float).values
    bar_colors = ["#27ae60" if r == 1 else ("#2f80ed" if r <= 5 else "#eb5757") for r in ranks]

    fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(df_p))))
    y = np.arange(len(df_p))
    ax.barh(y, ranks, color=bar_colors)
    ax.axvline(5.5, color="#2f80ed", linestyle="--", linewidth=1, label="Top-5 cutoff")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Piece Rank out of 330 Pieces (log scale, lower = better)")
    ax.set_title("CIRL Per-Recording Retrieval Rank (Real Human Hums)")
    for yi, r in zip(y, ranks):
        ax.text(r * 1.1, yi, f"#{int(r)}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(frameon=False)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
