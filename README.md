# CIRL Classical Music Retrieval

Zero-shot polyphonic query-by-humming retrieval for classical music framed as a **Single-Shot Bayesian Assistance Game** (1-turn Cooperative Inverse Reinforcement Learning).

Instead of treating an out-of-tune, tempo-drifted vocal hum as a literal acoustic target (like standard Dynamic Time Warping), the agent models a **boundedly rational** human singer ($\beta$) with register invariance, memory-slip outlier clamping, voiced-masking over breaths/rests, tempo/shift tolerance, and consonant onset alignment—performing exact vectorized Bayesian belief updates across ~150,000 10-second MIDI track windows from MusicNet (330 pieces).

---

## Key Results

### 1. Synthetic Benchmark ($N = 100$: 50 Primary + 50 Inner Voices)
| Subset | Method | Piece MRR | Piece R@5 | Window MRR | Window R@5 |
|---|---|---:|---:|---:|---:|
| All | DTW (Raw Hz) | 0.048 | 0.06 | 0.016 | 0.02 |
| All | DTW (Centered) | 0.241 | 0.30 | 0.200 | 0.24 |
| All | **CIRL ($\beta=6.0$)** | **0.626** | **0.71** | **0.570** | **0.63** |
| Primary Voice | **CIRL ($\beta=6.0$)** | **0.618** | **0.68** | **0.567** | **0.64** |
| Inner Voice | **CIRL ($\beta=6.0$)** | **0.635** | **0.74** | **0.573** | **0.62** |

### 2. Real Human Hums ($N = 14$: 9 Primary + 5 Inner Voices, Unseen Microphone Audio)
| Subset | Method | Piece MRR | Piece R@5 | Window MRR | Window R@5 |
|---|---|---:|---:|---:|---:|
| All | DTW (Raw Hz) | 0.156 | 0.214 | 0.014 | 0.071 |
| All | DTW (Centered) | 0.171 | 0.214 | 0.036 | 0.107 |
| All | **CIRL ($\beta=6.0$)** | **0.609** | **0.714** | **0.318** | **0.393** |
| Primary Voice | **CIRL ($\beta=6.0$)** | **0.686** | **0.778** | **0.472** | **0.500** |
| Inner Voice | **CIRL ($\beta=6.0$)** | **0.471** | **0.600** | **0.040** | **0.200** |

<p align="center">
  <img src="plots/real_bars.png" width="49%" alt="Real Human Hums Benchmark"/>
  <img src="plots/robustness_sweep.png" width="49%" alt="Rationality Sweep"/>
</p>
<p align="center">
  <img src="plots/alignment_example.png" width="49%" alt="Raw Hz vs CIRL Contour Alignment"/>
  <img src="plots/belief_calibration.png" width="49%" alt="Bayesian Belief Calibration"/>
</p>

---

## Method Overview

Because the interaction horizon is 1 turn, the optimal retrieval policy reduces to a Bayesian posterior over candidate track-windows $C \in \mathcal{C}$:

$$P(C \mid q) = \operatorname{softmax}_{C \in \mathcal{C}}\big(\beta \, U(q, C)\big)$$

where $U(q, C)$ maximizes over latent tempo scales $\alpha \in [0.90, 1.10]$ and time shifts $\delta \in [-1\text{s}, +1\text{s}]$:

$$U(q, C) = \max_{\alpha, \delta} \Big[-w_{\text{pitch}}\, d_{\text{contour}} - w_{\text{int}}\, d_{\text{interval}} - w_{\text{miss}}\, d_{\text{voicing}} + w_{\text{onset}}\, s_{\text{onset}}\Big]$$

- **$d_{\text{contour}}$**: Clamped L1 pitch error ($\le 8$ semitones) on mutual voiced frames after 2-step inlier transposition centering.
- **$d_{\text{interval}}$**: Clamped L1 error ($\le 6$ semitones) on 200ms melodic intervals (smooths vibrato).
- **$d_{\text{voicing}}$**: Symmetric voiced-frame Dice mismatch.
- **$s_{\text{onset}}$**: Cosine similarity between Gaussian-blurred `librosa` onset strength and MIDI note attacks.
- **Piece marginalization**: $P(\text{piece } m \mid q) \propto \frac{1}{|m|} \sum_{C \in m} P(C \mid q)$.

---

## Repository Structure

```text
├── cirl_classical_music_retrieval.ipynb  # Colab T4 notebook with saved outputs & figures
├── src/
│   ├── config.py          # Shared frame rate (20 Hz), window length (10s), and device config
│   ├── state_space.py     # Multi-track MusicNet MIDI state-space builder & cache
│   ├── audio_features.py  # torchcrepe f0/periodicity + librosa onset extraction
│   ├── cirl_model.py      # Vectorized GPU Boltzmann-rational likelihood & Bayesian inference
│   ├── dtw_baseline.py    # Parallel Sakoe-Chiba DTW baseline (Numba + Python fallback)
│   ├── synth_queries.py   # Boundedly-rational vocal query synthesizer & CSV query loader
│   └── experiments.py     # pytrec_eval MRR / Recall@5 harness, sweeps, and plotting
├── tests/
│   └── test_pipeline.py   # CPU unit tests for core model, DTW, and evaluation math
├── demo midis/            # 14 MusicNet MIDI files corresponding to real query targets
├── plots/                 # Saved evaluation figures (Exp 1–3, real hums, alignment, calibration)
├── real_queries.csv       # Ground-truth annotations for the 14 evaluation pieces
├── real_results.csv       # Aggregate evaluation metrics on the 14 real recordings
└── recordings.md          # Descriptions of the 14 test fragments (voice & section notes)
```

---

## Running the Project

### Local CPU Tests
```bash
python3 -m unittest discover -s tests -v
```

### Full Colab T4 Pipeline
1. Open `cirl_classical_music_retrieval.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Upload `src/` (and optionally `real_queries.csv` + your own audio recordings) to your `project_path` directory on Google Drive.
3. Run the notebook cells to download MusicNet MIDIs, build/cache `musicnet_state_space.pt`, and run Experiments 1–3. *(Raw private vocal recordings in `human_recordings/` are excluded from this repository.)*
