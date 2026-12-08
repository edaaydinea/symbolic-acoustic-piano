from pathlib import Path
import numpy as np
import soundfile as sf
from src.audio_engine.post_fx import apply_studio_mastering


def test_studio_mastering_prevents_clipping_and_preserves_tail(tmp_path: Path):
    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    # Create an intentionally loud stereo chord impulse (peak > 1.0)
    loud_chord = (
        0.7 * np.sin(2 * np.pi * 220.0 * t)
        + 0.7 * np.sin(2 * np.pi * 330.0 * t)
        + 0.7 * np.sin(2 * np.pi * 440.0 * t)
    )
    stereo = np.stack([loud_chord, loud_chord], axis=-1)

    in_wav = tmp_path / "loud_dry.wav"
    out_wav = tmp_path / "mastered.wav"
    sf.write(str(in_wav), stereo, sr, subtype="FLOAT")

    stats = apply_studio_mastering(in_wav, out_wav, target_peak_dbfs=-1.0)
    rendered, out_sr = sf.read(str(out_wav), dtype="float32")

    assert out_sr == sr
    assert rendered.ndim == 2 and rendered.shape[1] == 2
    assert float(np.max(np.abs(rendered))) < 0.99, "Digital clipping detected!"
    assert stats["tail_added_sec"] >= 2.0, "Reverb tail was truncated!"
    assert stats["final_peak_dbfs"] <= -0.95