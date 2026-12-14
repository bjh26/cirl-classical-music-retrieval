"""Vocal query audio preprocessing and feature extraction (torchcrepe + librosa)."""

import os
import subprocess
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.config import DEFAULT_DEVICE, FS, SR, T_FRAMES, WIN_SEC


def convert_m4a_to_wav(m4a_path: str) -> str:
    """Convert an .m4a recording to .wav via ffmpeg."""
    if not m4a_path.lower().endswith(".m4a"):
        return m4a_path
    wav_path = m4a_path.rsplit(".", 1)[0] + ".wav"
    if os.path.exists(wav_path):
        return wav_path
    cmd = ["ffmpeg", "-y", "-i", m4a_path, wav_path]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or not os.path.exists(wav_path):
        raise RuntimeError(f"FFmpeg conversion failed for {m4a_path}")
    return wav_path


def blur_onsets_1d(onsets_tensor: torch.Tensor, sigma: float = 1.5, k: int = 7) -> torch.Tensor:
    """Gaussian-smooth 1D onset impulses along time so minor timing jitter still matches."""
    x = torch.arange(k, device=onsets_tensor.device, dtype=torch.float32) - k // 2
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, k)
    out = F.conv1d(onsets_tensor.float().unsqueeze(1), kernel, padding=k // 2).squeeze(1)
    max_v = out.amax(dim=-1, keepdim=True).clamp(min=1e-6)
    return out / max_v


def extract_query_features(
    audio_path: str,
    sr: int = SR,
    fs: int = FS,
    t_frames: int = T_FRAMES,
    win_sec: float = WIN_SEC,
    period_thresh: float = 0.25,
    device: str = DEFAULT_DEVICE,
) -> dict[str, Any]:
    """Extract centered semitone contour, voiced mask, onset envelope, and raw Hz via torchcrepe + librosa."""
    import librosa
    import torchcrepe

    wav_path = convert_m4a_to_wav(audio_path)
    y, _ = librosa.load(wav_path, sr=sr)
    # Trim leading/trailing room silence on human recordings
    y_trim, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trim) > int(0.5 * sr):
        y = y_trim
    target_len = int(win_sec * sr)
    y = y[:target_len] if len(y) >= target_len else np.pad(y, (0, target_len - len(y)))

    hop = sr // fs
    audio_t = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        f0, periodicity = torchcrepe.predict(
            audio_t,
            sr,
            hop,
            fmin=65.0,
            fmax=1050.0,
            model="full",
            batch_size=512,
            device=device,
            return_periodicity=True,
        )

    f0_np = f0.squeeze(0).cpu().numpy()[:t_frames]
    per_np = periodicity.squeeze(0).cpu().numpy()[:t_frames]

    voiced = per_np > period_thresh
    hz = np.where(voiced, f0_np, 0.0).astype(np.float32)
    semi = np.zeros(t_frames, dtype=np.float32)
    cent = np.zeros(t_frames, dtype=np.float32)
    if voiced.sum() > 0:
        semi[voiced] = 69.0 + 12.0 * np.log2(np.maximum(hz[voiced], 1e-3) / 440.0)
        cent[voiced] = semi[voiced] - np.median(semi[voiced])

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)[:t_frames]
    if len(onset_env) < t_frames:
        onset_env = np.pad(onset_env, (0, t_frames - len(onset_env)))
    if onset_env.max() > 0:
        onset_env = onset_env / onset_env.max()

    return {
        "pitch_cent": cent,
        "voiced": voiced,
        "onsets": onset_env.astype(np.float32),
        "hz": hz,
    }
