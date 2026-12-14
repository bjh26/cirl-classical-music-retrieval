"""Synthetic boundedly-rational vocal query generator and real-recording loader."""

import os
from typing import Any

import numpy as np
import pandas as pd

from src.audio_features import extract_query_features
from src.config import DEFAULT_DEVICE, SR, WIN_SEC


def synthesize_vocal_waveform(
    notes: list[tuple[float, float, int]],
    start_time: float,
    pitch_noise_std: float = 0.6,
    slip_prob: float = 0.05,
    strip_consonants: bool = False,
    tempo_warp: float | None = None,
    transpose_semis: int | None = None,
    win_sec: float = WIN_SEC,
    sr: int = SR,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a degraded vocal-like 10s waveform from MIDI (start, end, pitch) notes."""
    rng = rng or np.random.default_rng()
    if tempo_warp is None:
        tempo_warp = float(rng.uniform(0.90, 1.10))

    dur_src = win_sec / tempo_warp
    window_pitches = [
        n_pitch for n_start, n_end, n_pitch in notes
        if n_end > start_time and n_start < start_time + dur_src
    ]
    if transpose_semis is None:
        # Transpose into singable human vocal register (approx A2=45 to C5=72)
        med_pitch = float(np.median(window_pitches)) if window_pitches else 60.0
        target_med = float(rng.integers(48, 67))
        transpose_semis = int(round(target_med - med_pitch))

    n_samples = int(win_sec * sr)
    semi_curve = np.zeros(n_samples, dtype=np.float32)
    onset_samples: list[int] = []

    for n_start, n_end, n_pitch in sorted(notes, key=lambda x: (x[0], x[2])):
        if n_end > start_time and n_start < start_time + dur_src:
            s_idx = max(0, int(((n_start - start_time) / dur_src) * n_samples))
            e_idx = min(n_samples, int(((n_end - start_time) / dur_src) * n_samples))
            if e_idx > s_idx:
                # Match state_space skyline: keep highest active pitch on chords
                mask = semi_curve[s_idx:e_idx] < (n_pitch + transpose_semis)
                semi_curve[s_idx:e_idx][mask] = n_pitch + transpose_semis
                if not onset_samples or abs(s_idx - onset_samples[-1]) > int(0.05 * sr):
                    onset_samples.append(s_idx)

    voiced = semi_curve > 0
    drift = np.cumsum(rng.normal(0, 0.002, n_samples))
    vibrato = 0.15 * np.sin(2 * np.pi * 5.2 * np.linspace(0, win_sec, n_samples))
    step_noise = np.zeros(n_samples, dtype=np.float32)
    for o in onset_samples:
        err = float(rng.normal(0, pitch_noise_std))
        if rng.random() < slip_prob:
            err += float(rng.choice([-3.0, -2.0, 2.0, 3.0]))
        step_noise[o:] = err

    semi_noisy = np.where(voiced, semi_curve + vibrato + drift * 0.3 + step_noise * 0.5, 0.0)
    hz = np.where(voiced, 440.0 * (2.0 ** ((semi_noisy - 69.0) / 12.0)), 0.0)
    phase = 2 * np.pi * np.cumsum(hz) / sr
    audio = np.where(
        voiced,
        0.6 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase),
        0.0,
    )

    if not strip_consonants:
        burst_len = int(0.03 * sr)
        for o in onset_samples:
            e = min(n_samples, o + burst_len)
            audio[o:e] = rng.normal(0, 0.25, e - o)

    audio += rng.normal(0, 0.02, n_samples)
    audio = audio / (np.max(np.abs(audio)) + 1e-6) * 0.8
    return audio.astype(np.float32)


def synthesize_human_query(
    midi_path: str,
    track_idx: int,
    start_time: float,
    out_wav: str,
    sr: int = SR,
    **kwargs: Any,
) -> str:
    """Synthesize a degraded vocal query from a MIDI file track and save to WAV."""
    import pretty_midi
    import soundfile as sf

    pm = pretty_midi.PrettyMIDI(midi_path)
    inst = pm.instruments[track_idx]
    notes = [(n.start, n.end, n.pitch) for n in inst.notes]
    audio = synthesize_vocal_waveform(notes, start_time, sr=sr, **kwargs)
    sf.write(out_wav, audio, sr)
    return out_wav


def generate_benchmark_queries(
    state_space: dict[str, Any],
    out_dir: str,
    n_primary: int = 50,
    n_inner: int = 50,
    seed: int = 42,
    device: str = DEFAULT_DEVICE,
) -> list[dict[str, Any]]:
    """Generate a balanced benchmark query set across primary and inner voices."""
    from tqdm import tqdm

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    meta = state_space["meta"]
    prim_idx = [i for i, m in enumerate(meta) if m["is_primary"]]
    inner_idx = [i for i, m in enumerate(meta) if not m["is_primary"]]

    chosen = list(rng.choice(prim_idx, size=min(n_primary, len(prim_idx)), replace=False)) + list(
        rng.choice(inner_idx, size=min(n_inner, len(inner_idx)), replace=False)
    )

    queries = []
    for k, idx in enumerate(tqdm(chosen, desc="Generating benchmark queries")):
        m = meta[idx]
        wav = os.path.join(out_dir, f"q_{k}.wav")
        synthesize_human_query(m["midi_path"], m["track_idx"], m["start_time"], wav, rng=rng)
        feat = extract_query_features(wav, device=device)
        queries.append(
            {
                "qid": f"q_{k}",
                "wav": wav,
                "feat": feat,
                "piece_id": m["piece_id"],
                "track_idx": m["track_idx"],
                "start_time": m["start_time"],
                "is_primary": m["is_primary"],
                "db_idx": int(idx),
            }
        )
    return queries


def _parse_optional_int(val: Any) -> int | None:
    if pd.isna(val) or str(val).strip() == "":
        return None
    return int(float(val))


def _parse_optional_float(val: Any) -> float | None:
    if pd.isna(val) or str(val).strip() == "":
        return None
    return float(val)


def load_real_queries(
    project_path: str,
    csv_name: str = "real_queries.csv",
    device: str = DEFAULT_DEVICE,
) -> list[dict[str, Any]]:
    """Load custom human hum recordings listed in `real_queries.csv`."""
    csv_path = os.path.join(project_path, csv_name)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}")

    df = pd.read_csv(csv_path)
    queries = []
    for idx, row in df.iterrows():
        fname = str(row["filename"]).strip() if pd.notna(row.get("filename")) else ""
        # Preserve intentional trailing space in filename stem before extension (e.g. '2104_op64n5_1 .m4a')
        raw_fname = str(row["filename"])
        fpath = os.path.join(project_path, raw_fname)
        if not os.path.exists(fpath):
            fpath = os.path.join(project_path, fname)

        if "voice_type" in row and pd.notna(row["voice_type"]):
            is_primary = str(row["voice_type"]).strip().lower() == "primary"
        elif "is_primary" in row and pd.notna(row["is_primary"]):
            is_primary = bool(row["is_primary"])
        else:
            is_primary = True

        queries.append(
            {
                "qid": f"real_{idx}",
                "filename": raw_fname,
                "feat": extract_query_features(fpath, device=device),
                "piece_id": str(row["piece_id"]).strip(),
                "track_idx": _parse_optional_int(row.get("track_idx")),
                "start_time": _parse_optional_float(row.get("start_time")),
                "is_primary": is_primary,
                "is_real": True,
                "db_idx": 0,
            }
        )
    return queries


def inspect_real_query_targets(
    real_queries: list[dict[str, Any]],
    state_space: dict[str, Any],
    beta: float = 6.0,
    device: str = DEFAULT_DEVICE,
) -> pd.DataFrame:
    """List available MIDI tracks and CIRL's top within-piece match for each real recording."""
    import pretty_midi
    from src.cirl_model import cirl_score_all, marginalize_piece_scores

    meta = state_space["meta"]
    rows = []
    for q in real_queries:
        pid = q["piece_id"]
        piece_win_idx = [i for i, m in enumerate(meta) if m["piece_id"] == pid]
        track_desc = "not_in_state_space"
        if piece_win_idx:
            mpath = meta[piece_win_idx[0]]["midi_path"]
            try:
                pm = pretty_midi.PrettyMIDI(mpath)
                parts = [
                    f"{ti}:{inst.name or pretty_midi.program_to_instrument_name(inst.program)}"
                    for ti, inst in enumerate(pm.instruments)
                    if not inst.is_drum
                ]
                track_desc = ", ".join(parts)
            except Exception:
                track_desc = "midi_read_error"

        _, post, _ = cirl_score_all(q["feat"], state_space, beta=beta, device=device)
        p_scores = marginalize_piece_scores(post, meta)
        ranked_pieces = sorted(p_scores.items(), key=lambda kv: -kv[1])
        piece_rank = next((r for r, (p, _) in enumerate(ranked_pieces, 1) if p == pid), -1)

        best_in_piece_t, best_in_piece_tr = None, None
        if piece_win_idx:
            best_i = max(piece_win_idx, key=lambda i: post[i])
            best_in_piece_t = meta[best_i]["start_time"]
            best_in_piece_tr = meta[best_i]["track_idx"]

        top_global_i = int(np.argmax(post))
        rows.append(
            {
                "qid": q["qid"],
                "piece_id": pid,
                "voice": "primary" if q["is_primary"] else "inner",
                "piece_rank": piece_rank,
                "top_global": f"{meta[top_global_i]['piece_id']} (tr {meta[top_global_i]['track_idx']} @ {meta[top_global_i]['start_time']:.1f}s)",
                "best_in_piece": f"tr {best_in_piece_tr} @ {best_in_piece_t:.1f}s" if best_in_piece_t is not None else "N/A",
                "tracks_in_midi": track_desc,
            }
        )
    return pd.DataFrame(rows)
