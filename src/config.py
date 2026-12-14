"""Shared constants for state space, audio extraction, and evaluation."""

import torch

FS: int = 20          # Contour sampling rate (Hz)
WIN_SEC: float = 10.0  # Candidate window length (seconds)
HOP_SEC: float = 2.0   # Sliding window hop (seconds)
T_FRAMES: int = int(WIN_SEC * FS)  # 200 frames per window
SR: int = 16000       # Audio sample rate (Hz)

DEFAULT_DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
