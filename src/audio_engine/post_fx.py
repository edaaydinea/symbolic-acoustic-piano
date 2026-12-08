from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt


def build_concert_hall_ir(
    sample_rate: int = 48000,
    duration_sec: float = 2.4,
    rt60_mid: float = 1.75,
    rt60_high: float = 0.85,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a deterministic stereo concert-hall Impulse Response (Pure DSP)."""
    rng = np.random.default_rng(seed)
    n_samples = int(sample_rate * duration_sec)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate

    # Stereo uncorrelated noise for natural spatial width
    noise = rng.standard_normal((n_samples, 2))

    # Split into low/mid and high bands so high frequencies decay faster (air absorption)
    sos_low = butter(2, 2400.0, btype="lowpass", fs=sample_rate, output="sos")
    sos_high = butter(2, 2400.0, btype="highpass", fs=sample_rate, output="sos")

    low_band = sosfilt(sos_low, noise, axis=0)
    high_band = sosfilt(sos_high, noise, axis=0)

    # RT60 decay: amplitude drops by 60 dB (factor of 1e-3 -> ln(1000) ≈ 6.9078)
    decay_mid = np.exp(-6.9078 * t / rt60_mid)[:, None]
    decay_high = np.exp(-6.9078 * t / rt60_high)[:, None]

    # Smooth 18ms pre-delay fade-in so late reverb never smears the hammer attack
    pre_delay = int(0.018 * sample_rate)
    env = np.ones(n_samples, dtype=np.float64)
    env[:pre_delay] = np.linspace(0.0, 1.0, pre_delay) ** 2

    ir = (low_band * decay_mid + 0.55 * high_band * decay_high) * env[:, None]

    # Discrete stereo early reflections (side walls & ceiling bounce)
    early_taps = [
        (0.011, 0.35, 0.20),
        (0.019, 0.18, 0.32),
        (0.029, 0.24, 0.15),
        (0.041, 0.14, 0.22),
        (0.058, 0.16, 0.12),
    ]
    for delay_s, gain_l, gain_r in early_taps:
        idx = int(delay_s * sample_rate)
        if idx < n_samples:
            ir[idx, 0] += gain_l * 8.0
            ir[idx, 1] += gain_r * 8.0

    # Normalize IR energy so wet_mix stays predictable
    ir_energy = np.sqrt(np.mean(np.sum(ir**2, axis=0)))
    if ir_energy > 0:
        ir = ir / ir_energy
    return ir.astype(np.float32)


def apply_studio_mastering(
    input_wav: str | Path,
    output_wav: str | Path,
    wet_mix: float = 0.24,
    wet_hpf_hz: float = 180.0,
    warmth_lpf_hz: float = 10500.0,
    target_peak_dbfs: float = -1.0,
    ir_path: str | Path | None = None,
) -> dict[str, float]:
    """Apply zero-AI concert-hall convolution, de-harshing, and safe peak normalization."""
    audio, sr = sf.read(str(input_wav), dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=-1)

    # 1. Gentle de-harshing on dry forte transients (tames brittle upper harmonics)
    sos_warm = butter(1, warmth_lpf_hz, btype="lowpass", fs=sr, output="sos")
    dry = sosfilt(sos_warm, audio, axis=0).astype(np.float32)

    # 2. Load external real-hall IR or synthesize deterministic concert hall IR
    if ir_path is not None:
        ir, ir_sr = sf.read(str(ir_path), dtype="float32")
        if ir_sr != sr:
            raise ValueError(f"IR sample rate ({ir_sr}) must match audio ({sr})")
        if ir.ndim == 1:
            ir = np.stack([ir, ir], axis=-1)
    else:
        ir = build_concert_hall_ir(sample_rate=sr)

    # 3. Full FFT convolution (zero-padded automatically -> preserves final reverb tail)
    wet_l = fftconvolve(dry[:, 0], ir[:, 0], mode="full")
    wet_r = fftconvolve(dry[:, 1], ir[:, 1], mode="full")
    wet = np.stack([wet_l, wet_r], axis=-1)

    # 4. High-pass filter ONLY the wet reverb path to prevent muddy bass buildup
    sos_hpf = butter(2, wet_hpf_hz, btype="highpass", fs=sr, output="sos")
    wet = sosfilt(sos_hpf, wet, axis=0)

    # Pad dry signal to match full convolved tail length
    pad_len = len(wet) - len(dry)
    dry_padded = np.pad(dry, ((0, pad_len), (0, 0)), mode="constant")

    # 5. Blend dry + wet and apply very subtle soft-knee saturation (tames digital spikes)
    mixed = (1.0 - wet_mix) * dry_padded + wet_mix * wet
    mixed = np.tanh(mixed * 1.15) / np.tanh(1.15)

    # 6. Safe peak normalization (-1.0 dBFS headroom for YouTube AAC/Opus encoding)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.0:
        target_linear = 10.0 ** (target_peak_dbfs / 20.0)
        mixed = mixed * (target_linear / peak)

    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), mixed.astype(np.float32), sr, subtype="PCM_24")

    return {
        "input_duration_sec": round(len(audio) / sr, 2),
        "output_duration_sec": round(len(mixed) / sr, 2),
        "tail_added_sec": round(pad_len / sr, 2),
        "final_peak_linear": round(float(np.max(np.abs(mixed))), 5),
        "final_peak_dbfs": round(float(20.0 * np.log10(np.max(np.abs(mixed)) + 1e-12)), 2),
    }