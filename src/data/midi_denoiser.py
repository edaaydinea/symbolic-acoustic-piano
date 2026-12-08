from pathlib import Path
import numpy as np
from symusic import Note, Score


def denoise_transcribed_midi(
    input_midi: str | Path,
    output_midi: str | Path,
    min_duration_sec: float = 0.045,
    min_velocity: int = 18,
    min_retrigger_sec: float = 0.040,
    apply_soft_knee: bool = True,
) -> dict[str, int]:
    """Deterministically remove AMT ghost notes, double-triggers, and harsh velocity spikes."""
    orig_score = Score(str(input_midi))
    sec_score = orig_score.to("second")

    stats = {
        "input_notes": 0,
        "kept_notes": 0,
        "dropped_out_of_range": 0,
        "dropped_short": 0,
        "dropped_quiet": 0,
        "dropped_retrigger": 0,
    }

    for orig_t, sec_t in zip(orig_score.tracks, sec_score.tracks):
        if orig_t.is_drum:
            continue

        paired = sorted(
            zip(orig_t.notes, sec_t.notes),
            key=lambda pair: (pair[1].start, pair[0].pitch),
        )
        stats["input_notes"] += len(paired)

        kept_notes: list[Note] = []
        last_onset_by_pitch: dict[int, float] = {}

        for orig_n, sec_n in paired:
            if not (21 <= orig_n.pitch <= 108):
                stats["dropped_out_of_range"] += 1
                continue
            if sec_n.duration < min_duration_sec:
                stats["dropped_short"] += 1
                continue
            if orig_n.velocity < min_velocity:
                stats["dropped_quiet"] += 1
                continue

            prev_onset = last_onset_by_pitch.get(orig_n.pitch)
            if prev_onset is not None and (sec_n.start - prev_onset) < min_retrigger_sec:
                stats["dropped_retrigger"] += 1
                continue

            vel = int(orig_n.velocity)
            if apply_soft_knee:
                # Keep SalC5Light2 out of its brittle top sample layer (>106)
                soft_v = 20.0 + 86.0 * np.tanh(max(0.0, vel - 20.0) / 76.0)
                vel = int(np.clip(round(soft_v), 20, 106))

            # Construct fresh symusic Note objects before clearing C++ track list
            kept_notes.append(
                Note(
                    time=int(orig_n.start),
                    duration=int(orig_n.duration),
                    pitch=int(orig_n.pitch),
                    velocity=vel,
                )
            )
            last_onset_by_pitch[orig_n.pitch] = float(sec_n.start)

        orig_t.notes.clear()
        for n in kept_notes:
            orig_t.notes.append(n)
        stats["kept_notes"] += len(kept_notes)

    out_path = Path(output_midi)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    orig_score.dump_midi(str(out_path))
    return stats