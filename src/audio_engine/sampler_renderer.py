import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf


class AcousticPianoRenderer:
    """Zero-AI deterministic MIDI-to-WAV renderer using real grand piano samples."""

    def __init__(
        self,
        soundfont_path: str | Path,
        sample_rate: int = 48000,
        gain: float = 0.6,
    ) -> None:
        self.soundfont_path = Path(soundfont_path)
        if not self.soundfont_path.exists():
            raise FileNotFoundError(f"SoundFont not found: {self.soundfont_path}")
        self.sample_rate = sample_rate
        self.gain = gain

    def render(
        self,
        midi_path: str | Path,
        output_wav_path: str | Path,
        target_peak_dbfs: float = -1.0,
    ) -> dict[str, float]:
        midi_path = Path(midi_path)
        output_wav_path = Path(output_wav_path)
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Deterministic sample-based rendering via FluidSynth
        cmd = [
            "fluidsynth",
            "-ni",
            "-R", "0", # Disable reverb
            "-C", "0", # Disable chorus
            "-o", "synth.polyphony=256", # Prevent note dropouts
            "-g", str(self.gain),
            "-F", str(output_wav_path),
            "-r", str(self.sample_rate),
            str(self.soundfont_path),
            str(midi_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

        # 2. Load rendered audio & apply safe peak normalization (prevent clipping)
        audio, sr = sf.read(output_wav_path, dtype="float32")
        raw_peak = float(np.max(np.abs(audio)))
        clipped_before = raw_peak >= 0.999

        if raw_peak > 0.0:
            target_linear = 10.0 ** (target_peak_dbfs / 20.0)
            audio = audio * (target_linear / raw_peak)

        sf.write(output_wav_path, audio, sr, subtype="PCM_24")

        return {
            "duration_sec": len(audio) / sr,
            "raw_peak": raw_peak,
            "normalized_peak": float(np.max(np.abs(audio))),
            "clipped_before_norm": float(clipped_before),
        }