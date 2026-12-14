"""Single-Shot Bayesian Assistance Game (CIRL) observation model and posterior inference."""

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.audio_features import blur_onsets_1d
from src.config import DEFAULT_DEVICE


def _shift_zero_pad(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Shift a 1D tensor by `shift` frames with zero-padding (no wrap-around)."""
    if shift == 0:
        return x
    out = torch.zeros_like(x)
    if shift > 0:
        out[shift:] = x[:-shift]
    else:
        out[:shift] = x[-shift:]
    return out


def build_query_variants(
    q_feat: dict[str, Any],
    scales: tuple[float, ...] = (0.90, 0.95, 1.0, 1.05, 1.10),
    shifts: tuple[int, ...] = (-20, -10, -4, 0, 4, 10, 20),
    device: str = DEFAULT_DEVICE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate tempo-warped and time-shifted variants (V, T) of a single vocal query."""
    t_frames = len(q_feat["pitch_cent"])
    pc = torch.tensor(q_feat["pitch_cent"], device=device, dtype=torch.float32).view(1, 1, -1)
    vo = torch.tensor(q_feat["voiced"], device=device, dtype=torch.float32).view(1, 1, -1)
    on = torch.tensor(q_feat["onsets"], device=device, dtype=torch.float32).view(1, 1, -1)

    pcs, vos, ons = [], [], []
    for s in scales:
        new_len = max(10, int(round(t_frames * s)))
        pc_s = F.interpolate(pc, size=new_len, mode="linear", align_corners=False)
        vo_s = F.interpolate(vo, size=new_len, mode="nearest")
        on_s = F.interpolate(on, size=new_len, mode="linear", align_corners=False)

        if new_len < t_frames:
            pad = t_frames - new_len
            pc_s = F.pad(pc_s, (0, pad))
            vo_s = F.pad(vo_s, (0, pad))
            on_s = F.pad(on_s, (0, pad))
        else:
            pc_s, vo_s, on_s = pc_s[..., :t_frames], vo_s[..., :t_frames], on_s[..., :t_frames]

        pc_1d = pc_s.view(-1)
        vo_1d = vo_s.view(-1)
        on_1d = on_s.view(-1)
        for sh in shifts:
            pcs.append(_shift_zero_pad(pc_1d, sh))
            vos.append(_shift_zero_pad(vo_1d, sh) > 0.5)
            ons.append(_shift_zero_pad(on_1d, sh))

    return torch.stack(pcs), torch.stack(vos), blur_onsets_1d(torch.stack(ons))


@torch.no_grad()
def cirl_score_all(
    q_feat: dict[str, Any],
    state_space: dict[str, Any],
    beta: float = 6.0,
    w_pitch: float = 1.0,
    w_int: float = 0.8,
    w_onset: float = 1.5,
    w_miss: float = 2.0,
    chunk_size: int = 8192,
    device: str = DEFAULT_DEVICE,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Boltzmann-rational utilities, Bayesian posterior P(C | q), and belief entropy."""
    n_windows = len(state_space["meta"])
    if int(np.sum(q_feat["voiced"])) == 0:
        utilities = torch.zeros(n_windows, dtype=torch.float32)
        log_post = torch.log_softmax(utilities, dim=0)
        post = torch.exp(log_post)
        entropy = -(post * log_post).sum().item()
        return utilities.numpy(), post.numpy(), entropy

    q_pc, q_vo, q_on = build_query_variants(q_feat, device=device)
    step = 4  # 200ms stride smooths 5 Hz vibrato jitter
    q_dp = q_pc[:, step:] - q_pc[:, :-step]
    q_dvo = q_vo[:, step:] & q_vo[:, :-step]
    q_vo_sum = q_vo.float().sum(dim=-1).clamp(min=1.0)
    q_on_norm = q_on / q_on.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    utilities = torch.empty(n_windows, dtype=torch.float32)

    for i in range(0, n_windows, chunk_size):
        j = min(i + chunk_size, n_windows)
        c_pc = state_space["pitch_cent"][i:j].to(device, dtype=torch.float32)
        c_vo = state_space["voiced"][i:j].to(device)
        c_on = blur_onsets_1d(state_space["onsets"][i:j].to(device))

        c_dp = c_pc[:, step:] - c_pc[:, :-step]
        c_dvo = c_vo[:, step:] & c_vo[:, :-step]
        c_vo_sum = c_vo.float().sum(dim=-1).clamp(min=1.0)

        # Mutual voiced contour error with 2-step outlier-robust transposition alignment
        mutual = c_vo.unsqueeze(1) & q_vo.unsqueeze(0)
        mutual_sum = mutual.float().sum(dim=-1)
        raw_diff = c_pc.unsqueeze(1) - q_pc.unsqueeze(0)
        opt_shift = (raw_diff * mutual).sum(dim=-1, keepdim=True) / mutual_sum.clamp(min=1.0).unsqueeze(-1)
        inliers = mutual & (torch.abs(raw_diff - opt_shift) < 5.0)
        inlier_sum = inliers.float().sum(dim=-1, keepdim=True)
        opt_shift = torch.where(
            inlier_sum >= 5.0,
            (raw_diff * inliers).sum(dim=-1, keepdim=True) / inlier_sum.clamp(min=1.0),
            opt_shift,
        )
        p_err = torch.clamp(torch.abs(raw_diff - opt_shift), max=8.0)
        d_contour = (p_err * mutual).sum(dim=-1) / mutual_sum.clamp(min=1.0)
        d_contour = torch.where(mutual_sum < 1.0, torch.full_like(d_contour, 8.0), d_contour)

        # Relative interval contour error
        mutual_d = c_dvo.unsqueeze(1) & q_dvo.unsqueeze(0)
        mutual_d_sum = mutual_d.float().sum(dim=-1)
        dp_err = torch.clamp(torch.abs(c_dp.unsqueeze(1) - q_dp.unsqueeze(0)), max=6.0)
        d_interval = (dp_err * mutual_d).sum(dim=-1) / mutual_d_sum.clamp(min=1.0)
        d_interval = torch.where(mutual_d_sum < 1.0, torch.full_like(d_interval, 6.0), d_interval)

        # Symmetric voicing overlap mismatch (1 - Dice/F1)
        d_voicing = 1.0 - (2.0 * mutual_sum) / (c_vo_sum.unsqueeze(1) + q_vo_sum.unsqueeze(0))

        # Phonetic / articulation alignment
        c_on_norm = c_on / c_on.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        s_onset = torch.matmul(c_on_norm, q_on_norm.T)

        u_bv = -(w_pitch * d_contour + w_int * d_interval + w_miss * d_voicing - w_onset * s_onset)
        utilities[i:j] = u_bv.amax(dim=1).cpu()

    log_posterior = torch.log_softmax(beta * utilities, dim=0)
    posterior = torch.exp(log_posterior)
    entropy = -(posterior * log_posterior).sum().item()
    return utilities.numpy(), posterior.numpy(), entropy


def marginalize_piece_scores(posterior: np.ndarray, meta: list[dict[str, Any]]) -> dict[str, float]:
    """Length-normalized Bayesian marginalization P(piece | q) under uniform piece prior."""
    piece_sums: dict[str, float] = {}
    piece_counts: dict[str, int] = {}
    for idx, m in enumerate(meta):
        pid = m["piece_id"]
        piece_sums[pid] = piece_sums.get(pid, 0.0) + float(posterior[idx])
        piece_counts[pid] = piece_counts.get(pid, 0) + 1
    piece_scores = {pid: piece_sums[pid] / piece_counts[pid] for pid in piece_sums}
    total = sum(piece_scores.values())
    if total > 0:
        piece_scores = {pid: v / total for pid, v in piece_scores.items()}
    return piece_scores
