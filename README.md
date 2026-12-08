# Symbolic-to-Acoustic Piano Studio

**Decoupling Neural Music Intelligence from Zero-AI Acoustic Piano Rendering**

End-to-end neural audio generators often suffer from phase artifacts, spectral smearing, and zero note-level editability. **Symbolic-to-Acoustic Piano Studio** solves this by strictly separating **symbolic musical intelligence (AI)** from **deterministic acoustic synthesis (Zero-AI)**. All neural components operate exclusively in the symbolic domain (pitch, velocity, micro-timing, sustain pedal) and feed into a unified sample-based Yamaha C5 grand piano engine (`SalC5Light2.sf2`) paired with pure DSP dual-band concert-hall convolution mastering (24-bit / 48 kHz WAV, `-1.0 dBFS` peak ceiling).

---

## System Architecture

```text
[Mode A] Flat MIDI (e.g. Interstellar) ----> Bidirectional Transformer Encoder -------+
                                             (Velocity + 3-Class Sustain Pedal)       |
                                                                                      |
[Mode B] Prompt / Seed --------------------> Causal Decoder Transformer v2 -----------+--> [Zero-AI Acoustic Engine]
                                             (25.9M params, 1024 ctx, ±5 key aug)     |    1. FluidSynth Yamaha C5
                                                                                      |       (-R 0 -C 0, polyphony=256)
[Mode C] AI Solo Piano Audio (.mp3/.wav) --> High-Res Piano AMT (PyTorch) ------------+    2. Pure DSP Hall Convolution
                                             + Deterministic MIDI Denoiser                 3. Wet-Path 180Hz HPF &
                                             + Optional Mode A Re-Humanizer                   -1.0 dBFS Mastering
                                                                                                    |
                                                                                                    v
                                                                                       Lossless 24-bit / 48kHz WAV
```

### Three Operational Modes
* **Mode A — Expressive Humanizer (`humanize`):** Transforms mechanical, flat-velocity, zero-pedal MIDI scores into expressive pianist performances via a multi-task Bidirectional Pre-LN Transformer Encoder trained self-supervised on MAESTRO v3.0.0.
* **Mode B — Symbolic Composer & Variation (`compose`):** Generates piano compositions and prompted variations using a FlashAttention-enabled Causal Decoder Transformer (`TSD` tokenization, 358 vocab) chained into Mode A expression.
* **Mode C — Neural Audio-to-Acoustic Resynthesis (`resynthesize`):** Converts compressed AI-generated solo piano MP3s into artifact-free studio grand piano masters by combining neural piano transcription (AMT), deterministic harmonic ghost-note denoising, and the Zero-AI acoustic engine.

---

## Data Integrity & Leakage Prevention

During automated split validation (`tests/test_data_leakage.py`), we discovered **composition-level data leakage** inside the official `maestro-v3.0.0.csv` splits (identical `(canonical_composer, canonical_title)` works appearing across both `train` and `validation`/`test`).
* Implemented strict composition-level disjoint filtering (`test > validation > train` priority) in `src/data/humanizer_dataset.py`.
* Clean leakage-free corpus: **958 train / 135 validation / 177 test** pieces (**21.95M train / 2.48M val / 2.86M test** `TSD` tokens).
* Enforced automated unit tests covering split disjointness, MIDI-to-token roundtrip integrity (`>98%` note retention), deterministic MIDI denoising, CLI routing, and zero digital clipping (`peak < 0 dBFS`, `>=2.0s` reverb tail preservation).

---

## Benchmarks

### Mode A: Expressive Humanizer (MAESTRO Clean Validation — 2,428 Windows)
| Model / Stage | Val Loss (↓) | Velocity MAE (MIDI 0–127, ↓) | Pedal Macro F1 (↑) | F1 (`UP`) | F1 (`HOLD`) | F1 (`RE-PEDAL`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dumb Baseline (Mean Vel + Always `HOLD`) | — | `15.45` | `0.2285` | `0.0000` | `0.6854` | `0.0000` |
| Smoke Test (150 files, 8 epochs, CPU) | `1.7275` | `13.49` | `0.4974` | `0.3628` | `0.7472` | `0.3821` |
| **Full Mode A (958 files, 15 epochs, RTX 2060 `fp16`)** | **`1.3731`** | **`10.53`** | **`0.6087`** | **`0.6481`** | **`0.7316`** | **`0.4465`** |

* **Key result:** Reduced velocity error by **31.8%** and improved 3-class sustain pedal Macro F1 by **2.66x** over the naive baseline using inverse-sqrt class weighting (`[0.702, 0.613, 1.685]`) and gradient-balanced multi-task loss (`10.0 * SmoothL1 + CrossEntropy`).

### Mode B: Symbolic Composer (MAESTRO Clean Validation — 2.48M Tokens)
| Model / Stage | Parameters | Context (`block_size`) | Augmentation | Val Loss (↓) | Val Perplexity (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Uniform Random Baseline | — | — | None | `5.8805` | `358.00` |
| Mode B v1 (6L / 384d, 3.5k steps, `bf16`) | `10.97M` | `512` | None | `2.1718` | `8.77` |
| **Mode B v2 (8L / 512d, 5.0k steps, `bf16`)** | **`25.91M`** | **`1024`** | **±5 Semitones (11 keys)** | **`1.9777`** | **`7.23`** |

### Mode C & Pure DSP Mastering Verification
* **Deterministic MIDI Denoiser:** On a 3-minute solo piano transcription (`2,823` raw notes), pruned `47` sub-45ms ghost notes and `1` low-velocity overtone (`<18`), preserving `2,775` clean notes with `SalC5` soft-knee velocity shaping (`<=106`).
* **Acoustic Studio Engine:** Output verified at `184.87s` (`2.4s` full-convolution concert-hall tail preserved), `final_peak_linear = 0.89125` (`-1.0 dBFS`), zero digital clipping.

---

## Error Analysis & Engineering Trade-offs

1. **Unit-Mismatch Bug in Symbolic Evaluation:** Early `IOI` comparisons between raw MAESTRO files (`384–480 TPQ`) and `TSD`-reconstructed MIDIs (`12 TPQ`) produced a 10x distortion. Switching `src/evaluation/metrics.py` to tempo-mapped real seconds (`score.to("second")`) and length-normalized `pedals_per_100_notes` eliminated the measurement bias.
2. **Marginal Metrics vs. Musical Coherence:** A 2nd-order Markov baseline matched human `pitch_class_entropy` (`3.53` vs `3.526`) and `velocity_std` (`22.18` vs `20.35`) while sounding completely incoherent—proving marginal statistics cannot replace sequence perplexity and listening tests.
3. **Decoding & Macro-Form Limits in Mode B:** Cold-start `[BOS]` generation caused degenerate 3-note loops (`entropy = 1.58`) due to train/inference positional mismatch; pitch-only repetition penalty preserved rhythmic stability while breaking melodic loops. Even at `block_size=1024` (`val_ppl=7.23`), 3+ minute compositions drift in macro A–B–A structure due to classical competition domain bias in MAESTRO—motivating **Mode C** for long-form YouTube production.
4. **Information Asymmetry in Mode C (`--rehumanize`):** Because the pretrained AMT model reads velocity and pedal directly from the waveform (`note_F1=0.9677`, `pedal_F1=0.9186`), overriding it with score-only Mode A offered negligible audible gain on expressive solo audio; `--rehumanize` is therefore kept optional for flat/robotic inputs.

---

## Quick Start & Reproduction

### 1. Local Setup
```bash
# System dependencies (Ubuntu/WSL)
sudo apt-get update && sudo apt-get install -y fluidsynth ffmpeg libsndfile1

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```
Place `SalC5Light2.sf2` under `data/soundfonts/` and MAESTRO v3.0.0 MIDI under `data/raw/maestro-v3.0.0/`.

### 2. Unified CLI Workflows
```bash
# Mode A: Humanize a flat MIDI (e.g., Interstellar) and render studio WAV
python3 main.py humanize data/raw/interstellar.mid --strip-input

# Mode B: Prompted piano variation (Mode B v2 -> Mode A -> Yamaha C5 + DSP Hall)
python3 main.py compose --prompt-midi data/processed/mode_a_out/B_ai_humanized.mid --max-new-tokens 2400

# Mode C: Resynthesize an AI solo piano MP3 into a 24-bit/48kHz acoustic grand piano WAV
python3 main.py resynthesize data/raw/track.mp3
```

### 3. Docker
```bash
docker build -t symbolic-acoustic-piano .
docker run --rm -v "$(pwd)/data:/app/data" -v "$(pwd)/checkpoints:/app/checkpoints" \
  symbolic-acoustic-piano resynthesize data/raw/track.mp3
```