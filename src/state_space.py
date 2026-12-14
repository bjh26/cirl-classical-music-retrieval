"""Build and cache MusicNet multi-track 10-second sliding-window state space."""

import os
from typing import Any

import numpy as np
import torch

from src.config import FS, HOP_SEC, T_FRAMES


def extract_track_features(inst: Any, total_frames: int, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """Extract highest-pitch semitone contour (0=unvoiced) and onset impulses for one MIDI track."""
    semi = np.zeros(total_frames, dtype=np.float32)
    onsets = np.zeros(total_frames, dtype=np.float32)
    for note in inst.notes:
        s = max(0, int(note.start * fs))
        e = min(total_frames, int(note.end * fs))
        if e > s:
            mask = semi[s:e] < note.pitch
            semi[s:e][mask] = note.pitch
            if s < total_frames:
                onsets[s] = 1.0
    return semi, onsets


def slice_track_windows(
    semi: np.ndarray,
    onsets: np.ndarray,
    piece_id: str,
    midi_path: str,
    track_idx: int,
    fs: int = FS,
    hop_sec: float = HOP_SEC,
    t_frames: int = T_FRAMES,
    min_voiced_frac: float = 0.25,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[dict[str, Any]]]:
    """Slice a single track contour into median-centered semitone, onset, and Hz windows."""
    hop_frames = int(hop_sec * fs)
    min_voiced = int(min_voiced_frac * t_frames)

    cents, onset_wins, hzs, meta = [], [], [], []
    for s in range(0, len(semi) - t_frames + 1, hop_frames):
        w_semi = semi[s : s + t_frames]
        voiced = w_semi > 0
        if int(voiced.sum()) < min_voiced:
            continue

        w_cent = np.zeros_like(w_semi)
        w_cent[voiced] = w_semi[voiced] - np.median(w_semi[voiced])

        w_hz = np.zeros_like(w_semi)
        w_hz[voiced] = 440.0 * (2.0 ** ((w_semi[voiced] - 69.0) / 12.0))

        cents.append(w_cent)
        onset_wins.append(onsets[s : s + t_frames])
        hzs.append(w_hz)
        meta.append(
            {
                "piece_id": piece_id,
                "midi_path": midi_path,
                "track_idx": track_idx,
                "is_primary": track_idx == 0,
                "start_time": s / fs,
            }
        )
    return cents, onset_wins, hzs, meta


def build_full_state_space(
    midi_files: list[str],
    cache_path: str | None = None,
    fs: int = FS,
    hop_sec: float = HOP_SEC,
    t_frames: int = T_FRAMES,
) -> dict[str, Any]:
    """Build (or load cached) multi-track state space across all MusicNet MIDI files."""
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached state space from {cache_path}...")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    import pretty_midi
    from tqdm import tqdm

    all_cent, all_onsets, all_hz, all_meta = [], [], [], []
    for mpath in tqdm(midi_files, desc="Building MusicNet state space"):
        piece_id = os.path.splitext(os.path.basename(mpath))[0]
        try:
            pm = pretty_midi.PrettyMIDI(mpath)
        except Exception:
            continue

        for t_idx, inst in enumerate(pm.instruments):
            if inst.is_drum or len(inst.notes) < 10:
                continue
            total_frames = int(max(n.end for n in inst.notes) * fs)
            if total_frames < t_frames:
                continue

            semi, onsets = extract_track_features(inst, total_frames, fs=fs)
            c, o, h, m = slice_track_windows(
                semi, onsets, piece_id, mpath, t_idx, fs=fs, hop_sec=hop_sec, t_frames=t_frames
            )
            all_cent.extend(c)
            all_onsets.extend(o)
            all_hz.extend(h)
            all_meta.extend(m)

    if not all_meta:
        raise RuntimeError("No valid melodic windows extracted from midi_files.")

    hz_arr = np.asarray(all_hz, dtype=np.float16)
    data = {
        "pitch_cent": torch.tensor(np.asarray(all_cent, dtype=np.float16), dtype=torch.float16),
        "voiced": torch.tensor(hz_arr > 0, dtype=torch.bool),
        "onsets": torch.tensor(np.asarray(all_onsets, dtype=np.float16), dtype=torch.float16),
        "hz": torch.tensor(hz_arr, dtype=torch.float16),
        "meta": all_meta,
    }
    if cache_path:
        torch.save(data, cache_path)
        print(f"Saved {len(all_meta)} windows to {cache_path}")
    return data
