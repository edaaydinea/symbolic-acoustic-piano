# Symbolic-to-Acoustic Piano Studio

**Decoupling Neural Music Intelligence from Zero-AI Acoustic Piano Rendering**

End-to-end neural audio generators often suffer from phase artifacts, spectral smearing, and zero note-level editability. **Symbolic-to-Acoustic Piano Studio** solves this by strictly separating **symbolic musical intelligence (AI)** from **deterministic acoustic synthesis (Zero-AI)**. All neural components operate exclusively in the symbolic domain (pitch, velocity, micro-timing, sustain pedal) and feed into a unified sample-based Yamaha C5 grand piano engine (`SalC5Light2.sf2`) paired with pure DSP dual-band concert-hall convolution mastering (24-bit / 48 kHz WAV, `-1.0 dBFS` peak ceiling).

---

## Audio Demos

Short, losslessly-mastered (`-1.0 dBFS`, Yamaha C5 + Pure DSP Concert Hall) excerpts rendered as inline waveform videos for direct playback inside GitHub:

### Mode A — Expressive Humanizer (A/B Comparison, `00:55–01:25`)
* **Before (`A_dead_flat`, 30s):** Mechanical flat-velocity, zero-pedal MIDI rendered dry.
[https://github.com/user-attachments/files/36130347/mode_a_before_dead_flat.mp3](https://github.com/user-attachments/files/36130347/mode_a_before_dead_flat.mp3)
`[Drag & drop mode_a_before_dead_flat.mp4 here in GitHub web editor]`

* **After (`C_studio_master`, 30s):** Same MIDI humanized by the Bidirectional Transformer Encoder + Pure DSP Concert Hall.
<!-- Paste GitHub drag-and-drop URL for assets/audio/mode_a_after_studio_master.mp4 below -->
`[Drag & drop mode_a_after_studio_master.mp4 here in GitHub web editor]`

### Mode B (v3) — Zero-Seed Emotional Composer (`Q2` Dramatic Opening, `00:00–00:25`)
* **Zero-Seed `v3_Q2_master` (25s):** Generated from only 4 control tokens (`[BOS] [MOOD_Q2] [SEC_INTRO] [DENS_LOW]`) with RoPE + EMOPIA fine-tuning, chained through Mode A and Yamaha C5.
<!-- Paste GitHub drag-and-drop URL for assets/audio/mode_b_v3_epic_opening.mp4 below -->
`[Drag & drop mode_b_v3_epic_opening.mp4 here in GitHub web editor]`

### Mode C — Neural Audio-to-Acoustic Resynthesis (`04_studio_master`, 45s Excerpt)
* **Studio Master (`04_studio_master`, 45s):** Compressed AI solo piano MP3 transcribed via high-res AMT, cleaned by the deterministic MIDI denoiser, and resynthesized on the Zero-AI Yamaha C5 engine.
<!-- Paste GitHub drag-and-drop URL for assets/audio/mode_c_acoustic_resynthesis.mp4 below -->
`[Drag & drop mode_c_acoustic_resynthesis.mp4 here in GitHub web editor]`

---

## System Architecture

```text
[Mode A] Flat MIDI (e.g. Interstellar) ----> Bidirectional Transformer Encoder -------+
                                             (Velocity + 3-Class Sustain Pedal)       |
                                                                                      |
[Mode B] Zero-Seed Mood / Prompt ----------> RoPE Causal Decoder Transformer v3 ------+--> [Zero-AI Acoustic Engine]
         (Q1..Q4 + INTRO->CLIMAX->OUTRO)     (25.4M params, 1024 ctx, MAESTRO+EMOPIA) |    1. FluidSynth Yamaha C5
                                             + Optional Mode A Humanizer              |       (-R 0 -C 0, polyphony=256)
                                                                                      |    2. Pure DSP Hall Convolution
[Mode C] AI Solo Piano Audio (.mp3/.wav) --> High-Res Piano AMT (PyTorch) ------------+    3. Wet-Path 180Hz HPF &
                                             + Deterministic MIDI Denoiser                    -1.0 dBFS Mastering
                                             + Optional Mode A Re-Humanizer                         |
                                                                                                    v
                                                                                       Lossless 24-bit / 48kHz WAV
```

### Three Operational Modes & Pipeline Diagrams

#### Mode A — Expressive Humanizer (`humanize`)

Transforms mechanical, flat-velocity, zero-pedal MIDI scores into expressive pianist performances via a multi-task Bidirectional Pre-LN Transformer Encoder trained self-supervised on MAESTRO v3.0.0.

```text
Flat / Mechanical MIDI (.mid)
   |  (flat velocity, zero sustain pedal, 0.000s quantized grid)
   v
[1. Overlapping-Window Feature Extraction] -> seq_len=256, stride=128 (eliminates boundary seams)
   |
   v
[2. Bidirectional Pre-LN Transformer Encoder] -> Trained on RTX 2060 (fp16, 42,715 clean MAESTRO windows)
   |  - Velocity head (SmoothL1 * 10.0)
   |  - 3-Class Sustain Pedal head: UP / HOLD / RE-PEDAL (inverse-sqrt weighted CrossEntropy)
   v
[3. Micro-Timing & Soft-Knee Shaping] -> 3-10ms chord asynchrony + tanh velocity ceiling (<=106)
   |
   v
[4. Zero-AI Acoustic Piano Engine] -> SalC5Light2.sf2 + Pure DSP Concert Hall (post_fx.py)
      -> Expressive 24-bit / 48kHz Studio Master (.wav)
```

#### Mode B (v3) — Zero-Seed Emotional & Structured Composer (`compose` / `compose-v3`)

Evolved across three iterations (`v1 -> v2 -> v3`) from an absolute-positional MAESTRO model to a **RoPE Causal Transformer** pre-trained on MAESTRO and fine-tuned on **EMOPIA** with periodic `[MOOD]`, `[SECTION]`, and `[DENSITY]` control tokens for 2.5–3 minute zero-seed compositions (`INTRO -> BUILD -> CLIMAX -> OUTRO`).

```text
[Stage 1: Pre-Training (Colab Pro — NVIDIA A100, 605s)]
  Clean MAESTRO (22.36M v3 tokens, ±5 key aug)
  + RoPE Attention + 25% BOS Oversampling + Periodic [SECTION] & [DENSITY] Control Tokens
        |
        v  (Model learns piano physics, counterpoint, hand coordination & cold-start openings)
[Stage 2: Cinematic/Emotional Fine-Tuning (Colab Pro — NVIDIA A100, 41s)]
  Song-Grouped EMOPIA Dataset (903 train / 175 val movie, pop & anime solo piano clips)
  + Periodic [MOOD_Q1..Q4] + [SECTION] + [DENSITY] Control Tokens
        |
        v
[Zero-Seed Directed Generation]
  Prompt = ONLY 4 control tokens (NO external MIDI, NO synthetic chord seed):
  [BOS] [MOOD_Q3_SAD] [SEC_INTRO] [DENS_LOW]
    -> 0:45 [SEC_BUILD] [DENS_MED] -> 1:30 [SEC_CLIMAX] [DENS_HIGH] -> 2:15 [SEC_OUTRO] [DENS_LOW]
        |
        v
  [Mode A Humanizer] -> [Zero-AI Yamaha C5 + Pure DSP Concert Hall] -> 2.5–3 min Studio WAV
```

#### Mode C — Neural Audio-to-Acoustic Resynthesis (`resynthesize`)

Converts compressed AI-generated solo piano MP3s into artifact-free studio grand piano masters by combining neural piano transcription (AMT), deterministic harmonic ghost-note denoising, and the Zero-AI acoustic engine.

```text
AI-Generated Solo Piano (.mp3 / .wav)
   |
   v
[1. High-Res Piano Transcription (AMT)]   -> ByteDance PyTorch model (MAESTRO-trained, RTX 2060)
   |  (01_raw_transcribed.mid: Onsets + Offsets + Velocity + CC64 Pedal)
   v
[2. Deterministic MIDI Denoiser]          -> src/data/midi_denoiser.py (Zero-AI filtering)
   |  - Ghost note pruning (<45ms or velocity <18)
   |  - Micro-retrigger pruning (<40ms same-key double triggers)
   |  - 88-key bounds [21..108] + SalC5 soft-knee velocity ceiling (<=106)
   v
[3. Optional Mode A Re-Humanizer]         -> --rehumanize flag via checkpoints/humanizer_best.pt
   |
   v
[4. Zero-AI Acoustic Piano Engine]        -> SalC5Light2.sf2 + Pure DSP Concert Hall (post_fx.py)
      -> Lossless 24-bit / 48kHz YouTube Studio Master (.wav)
```

---

## Data Integrity & Leakage Prevention

1. **MAESTRO v3.0.0 Composition-Level Leakage Fix:** Automated split validation (`tests/test_data_leakage.py`) uncovered identical `(canonical_composer, canonical_title)` works appearing across both `train` and `validation`/`test` in the official CSV. Strict disjoint filtering (`test > validation > train` priority) in `src/data/humanizer_dataset.py` produced a clean corpus of **958 train / 135 validation / 177 test** pieces (**22.36M train / 2.53M val** v3 control-annotated tokens).
2. **EMOPIA Song-Level Leakage Fix:** Because EMOPIA clips share source YouTube video IDs, `src/data/prepare_composer_v3_tokens.py` groups clips by video ID before splitting (**329 train / 58 validation videos**; **903 train / 175 validation clips**; **937k train / 193k val** tokens), guaranteeing zero song-level leakage.
3. **Automated Verification (`pytest -v`):** Unit tests enforce split disjointness, MIDI-to-token roundtrip integrity (`>98%` note retention), deterministic MIDI denoising, unified CLI routing, and zero digital clipping (`peak < 0 dBFS`, `>=2.0s` reverb tail preservation).

---

## Benchmarks

### Mode A: Expressive Humanizer (MAESTRO Clean Validation — 2,428 Windows)

| Model / Stage | Hardware | Val Loss (↓) | Velocity MAE (MIDI 0–127, ↓) | Pedal Macro F1 (↑) | F1 (`UP`) | F1 (`HOLD`) | F1 (`RE-PEDAL`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dumb Baseline (Mean Vel + Always `HOLD`) | — | — | `15.45` | `0.2285` | `0.0000` | `0.6854` | `0.0000` |
| Smoke Test (150 files, 8 epochs) | Local CPU | `1.7275` | `13.49` | `0.4974` | `0.3628` | `0.7472` | `0.3821` |
| **Full Mode A (958 files, 15 epochs)** | **RTX 2060 (`fp16`)** | **`1.3731`** | **`10.53`** | **`0.6087`** | **`0.6481`** | **`0.7316`** | **`0.4465`** |

* **Key result:** Reduced velocity error by **31.8%** and improved 3-class sustain pedal Macro F1 by **2.66x** over the naive baseline using inverse-sqrt class weighting (`[0.702, 0.613, 1.685]`) and gradient-balanced multi-task loss (`10.0 * SmoothL1 + CrossEntropy`).

### Mode B: Symbolic Composer Evolution (`v1 -> v2 -> v3`)

| Model / Stage | Architecture & Data | Params | Context | Hardware & Wall Time | MAESTRO `val_ppl` (↓) | EMOPIA `val_ppl` (↓) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| Uniform Random Baseline | — | — | — | — | `358.00` | `358.00` |
| Mode B v1 | Abs Pos, MAESTRO (3.5k steps) | `10.97M` | `512` | NVIDIA L4 (`bf16`, `497s`) | `8.77` | — |
| Mode B v2 | Abs Pos, ±5 key aug, MAESTRO (5.0k steps) | `25.91M` | `1024` | NVIDIA L4 (`bf16`, `2803s`) | `7.23` | — |
| **Mode B v3 — Stage 1** | **RoPE, 25% BOS, Periodic Ctrl, ±5 aug, MAESTRO (4.0k steps, best @ 3.75k)** | **`25.39M`** | **`1024`** | **NVIDIA A100 (`bf16`, `605s`)** | **`7.13`** | `13.54` *(zero-shot)* |
| **Mode B v3 — Stage 2** | **Stage 1 -> Song-Grouped EMOPIA Fine-Tune (400 steps, best @ 375)** | **`25.39M`** | **`1024`** | **NVIDIA A100 (`bf16`, `41s`)** | — | **`8.55`** |

*Control tokens are masked out of the cross-entropy target (`ignore_index=-100`) so `val_ppl` reflects pure musical prediction rather than trivial tag copying. Moving from NVIDIA L4 (`~117k tokens/s` on v2) to NVIDIA A100 (`~433k tokens/s` on v3) yielded a **~3.7x** training throughput speedup at the same `65,536 tokens/step` effective batch size.*

* **Zero-Seed v3 Directed Generation Highlights (Chained with Mode A + Zero-AI Studio Master):**
  * **`Q3` (Sad/Melancholic, anti-loop):** `143.54s`, `646` notes, `pitch_class_entropy = 2.533`, `pedals_per_100_notes = 9.6`.
  * **`Q4` (Calm/Peaceful):** `178.06s` (~3 min), `594` notes, `pitch_class_entropy = 2.327`, `pedals_per_100_notes = 35.69`.

### Mode C & Pure DSP Mastering Verification

* **Deterministic MIDI Denoiser:** On a 3-minute solo piano transcription (`2,823` raw notes, RTX 2060 inference), pruned `47` sub-45ms ghost notes and `1` low-velocity overtone (`<18`), preserving `2,775` clean notes with `SalC5` soft-knee velocity shaping (`<=106`).
* **Acoustic Studio Engine:** Output verified at `184.87s` (`2.4s` full-convolution concert-hall tail preserved), `final_peak_linear = 0.89125` (`-1.0 dBFS`), zero digital clipping.

---

## Error Analysis & Engineering Trade-offs

1. **Unit-Mismatch Bug in Symbolic Evaluation:** Early `IOI` comparisons between raw MAESTRO files (`384–480 TPQ`) and `TSD`-reconstructed MIDIs (`12 TPQ`) produced a 10x distortion. Switching `src/evaluation/metrics.py` to tempo-mapped real seconds (`score.to("second")`) and length-normalized `pedals_per_100_notes` eliminated the measurement bias.
2. **Marginal Metrics vs. Musical Coherence:** A 2nd-order Markov baseline matched human `pitch_class_entropy` (`3.53` vs `3.526`) and `velocity_std` (`22.18` vs `20.35`) while sounding completely incoherent—proving marginal statistics cannot replace sequence perplexity and listening tests.
3. **Why v3 Needed RoPE, 25% BOS Oversampling & Periodic Controls:** In v1/v2, cold-start `[BOS]` generation suffered from train/inference positional mismatch (`entropy = 1.58` loops) and sliding-window drift past `1024` tokens. Replacing absolute embeddings with **RoPE**, oversampling piece starts (`25%`), and injecting `[MOOD, SECTION, DENSITY]` every ~160 tokens at clean event boundaries enabled coherent 2.5–3 minute zero-seed openings while lowering MAESTRO `val_ppl` to **`7.13`** with fewer parameters and steps.
4. **Decoding Sensitivity & Pitch-Space Anti-Loop Ablation:** Adding soft pitch-space 4-gram anti-loop penalties (`max_repeats=2`) opened up melodic flow in `Q3` (`entropy: 2.379 -> 2.533`) and produced a clean 3-minute `Q4` ambient piece (`178s`), whereas overly loose `min_p`/`temperature` on dramatic `Q2` could still collapse into rhythmic octave ostinatos—highlighting the natural ceiling of 25M-parameter symbolic models on long-form macro structure and motivating **Mode C** for commercial-grade YouTube production.
5. **Information Asymmetry in Mode C (`--rehumanize`):** Because the pretrained AMT model reads velocity and pedal directly from the waveform (`note_F1=0.9677`, `pedal_F1=0.9186`), overriding it with score-only Mode A offered negligible audible gain on expressive solo audio; `--rehumanize` is therefore kept optional for flat/robotic inputs.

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

Place `SalC5Light2.sf2` under `data/soundfonts/`, MAESTRO v3.0.0 under `data/raw/maestro-v3.0.0/`, and EMOPIA 1.0 under `data/raw/emopia/`.

### 2. Unified CLI Workflows

```bash
# Mode A: Humanize a flat MIDI (e.g., Interstellar) and render studio WAV
python3 main.py humanize data/raw/interstellar.mid --strip-input

# Mode B v3: Zero-seed directed emotional piano composition (Q1..Q4) -> Mode A -> Studio WAV
python3 main.py compose-v3 --mood Q3 --num-chunks 16 --seed 42
python3 main.py compose-v3 --mood Q4 --num-chunks 16 --seed 11

# Mode B v2: Prompted piano variation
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

---

## License & Third-Party Assets

This codebase is released under the **MIT License** (see `LICENSE`). External datasets and acoustic assets are **not** bundled in this repository and remain subject to their respective licenses (`MAESTRO v3.0.0`, `EMOPIA 1.0`, and `SalC5Light2.sf2`).