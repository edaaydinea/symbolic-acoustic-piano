from pathlib import Path
import numpy as np
from symusic import Score


def inspect_midi(midi_path: str | Path) -> dict:
    score = Score(str(midi_path))
    all_notes = [n for track in score.tracks for n in track.notes]
    all_pedals = [p for track in score.tracks for p in track.pedals]
    cc64_events = [
        c for track in score.tracks for c in track.controls if c.number == 64
    ]

    velocities = np.array([n.velocity for n in all_notes], dtype=np.float32)

    return {
        "file": Path(midi_path).name,
        "num_notes": len(all_notes),
        "velocity_mean": round(float(velocities.mean()), 2) if len(velocities) else 0.0,
        "velocity_std": round(float(velocities.std()), 2) if len(velocities) else 0.0,
        "unique_velocities": int(len(np.unique(velocities))),
        "pedal_events": len(all_pedals),
        "cc64_events": len(cc64_events),
    }