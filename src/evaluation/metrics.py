from pathlib import Path
import numpy as np
from symusic import Score


def evaluate_midi(midi_path: str | Path) -> dict[str, float]:
    # Convert ticks -> real seconds using the MIDI tempo map (eliminates TPQ mismatch)
    score = Score(str(midi_path)).to("second")
    notes = sorted(
        [n for t in score.tracks for n in t.notes],
        key=lambda n: n.start,
    )
    if len(notes) < 2:
        return {"num_notes": float(len(notes)), "valid": 0.0}

    # 1. Pitch-Class Entropy (max = log2(12) ≈ 3.585)
    pitch_classes = np.array([n.pitch % 12 for n in notes])
    counts = np.bincount(pitch_classes, minlength=12).astype(np.float64)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    pitch_class_entropy = float(-np.sum(probs * np.log2(probs)))

    # 2. Expressive Velocity Dynamics
    velocities = np.array([n.velocity for n in notes], dtype=np.float64)
    velocity_std = float(velocities.std())

    # 3. Inter-Onset Interval (IOI) in real seconds
    starts = np.array([n.start for n in notes], dtype=np.float64)
    iois = np.diff(starts)
    iois = iois[iois > 0.005]  # Ignore simultaneous chord hits (<5ms)
    ioi_mean_sec = float(iois.mean()) if len(iois) else 0.0
    ioi_std_sec = float(iois.std()) if len(iois) else 0.0

    # 4. Length-Normalized Pedal Rate
    num_pedals = sum(len(t.pedals) for t in score.tracks)
    pedals_per_100_notes = (num_pedals / len(notes)) * 100.0

    return {
        "num_notes": float(len(notes)),
        "pitch_class_entropy": round(pitch_class_entropy, 3),
        "velocity_std": round(velocity_std, 2),
        "ioi_mean_sec": round(ioi_mean_sec, 4),
        "ioi_std_sec": round(ioi_std_sec, 4),
        "pedals_per_100_notes": round(pedals_per_100_notes, 2),
    }