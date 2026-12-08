import argparse
import json
import os
from pathlib import Path

# Compatibility for legacy PyTorch checkpoints in piano_transcription_inference on PyTorch 2.6+
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import librosa
import torch
from piano_transcription_inference import PianoTranscription, sample_rate as AMT_SR

from src.audio_engine.post_fx import apply_studio_mastering
from src.audio_engine.sampler_renderer import AcousticPianoRenderer
from src.data.midi_denoiser import denoise_transcribed_midi
from src.evaluation.metrics import evaluate_midi
from src.models.humanize_midi import humanize_midi


def transcribe_audio_to_midi(
    audio_path: str | Path,
    output_midi: str | Path,
    checkpoint_path: str | Path | None = None,
) -> Path:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading audio ({AMT_SR} Hz mono): {audio_path}")
    audio, _ = librosa.load(str(audio_path), sr=AMT_SR, mono=True)

    print(f"Running high-res piano transcription on {device}...")
    transcriptor = PianoTranscription(
        device=device,
        checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
    )
    out_path = Path(output_midi)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    transcriptor.transcribe(audio, str(out_path))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mode C: Resynthesize an AI piano MP3/WAV through real Yamaha C5 + DSP Hall."
    )
    parser.add_argument("audio", type=Path, help="Input solo piano audio file (.mp3 / .wav)")
    parser.add_argument("--soundfont", type=Path, default=Path("data/soundfonts/SalC5Light2.sf2"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/mode_c_out"))
    parser.add_argument("--rehumanize", action="store_true", help="Override velocity & pedal with Mode A Humanizer")
    parser.add_argument("--humanizer-ckpt", type=Path, default=Path("checkpoints/humanizer_best.pt"))
    parser.add_argument("--min-duration-ms", type=float, default=45.0)
    parser.add_argument("--min-velocity", type=int, default=18)
    parser.add_argument("--wet-mix", type=float, default=0.20)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_midi = args.out_dir / "01_raw_transcribed.mid"
    clean_midi = args.out_dir / "02_denoised.mid"
    dry_wav = args.out_dir / "03_acoustic_dry.wav"
    master_wav = args.out_dir / "04_studio_master.wav"

    # 1. Neural Piano Transcription (Audio -> Symbolic MIDI)
    transcribe_audio_to_midi(args.audio, raw_midi)

    # 2. Deterministic Ghost-Note & Overtone Filtering
    denoise_stats = denoise_transcribed_midi(
        raw_midi,
        clean_midi,
        min_duration_sec=args.min_duration_ms / 1000.0,
        min_velocity=args.min_velocity,
    )
    print("MIDI Denoiser stats:", json.dumps(denoise_stats, indent=2))

    # 3. Optional Mode A Re-Humanization
    midi_to_render = clean_midi
    if args.rehumanize:
        rehumanized_midi = args.out_dir / "02b_rehumanized.mid"
        midi_to_render = humanize_midi(clean_midi, args.humanizer_ckpt, rehumanized_midi)
        print(f"Applied Mode A Re-Humanizer -> {rehumanized_midi}")

    # 4. Zero-AI Acoustic Yamaha C5 + Pure DSP Concert Hall Mastering
    renderer = AcousticPianoRenderer(soundfont_path=args.soundfont)
    renderer.render(midi_to_render, dry_wav)
    master_stats = apply_studio_mastering(dry_wav, master_wav, wet_mix=args.wet_mix)

    print("Symbolic metrics:", json.dumps(evaluate_midi(midi_to_render), indent=2))
    print("Mastering stats:", json.dumps(master_stats, indent=2))
    print(f"YouTube-ready studio master: {master_wav}")


if __name__ == "__main__":
    main()