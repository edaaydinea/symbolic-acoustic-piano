import argparse
from pathlib import Path
import numpy as np
import torch
from symusic import ControlChange, Score

from src.audio_engine.sampler_renderer import AcousticPianoRenderer
from src.data.humanizer_dataset import extract_note_arrays
from src.models.expressive_humanizer import ExpressiveHumanizer
from src.audio_engine.post_fx import apply_studio_mastering


@torch.no_grad()
def predict_expression(
    model: ExpressiveHumanizer,
    pitches: np.ndarray,
    cont: np.ndarray,
    device: torch.device,
    seq_len: int = 256,
    stride: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Run overlapping-window inference to avoid boundary artifacts."""
    n = len(pitches)
    vel_sum = np.zeros(n, dtype=np.float64)
    pedal_prob_sum = np.zeros((n, 3), dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)

    if n <= seq_len:
        starts = [0]
    else:
        starts = list(range(0, n - seq_len, stride))
        if starts[-1] + seq_len < n:
            starts.append(n - seq_len)

    model.eval()
    for s in starts:
        e = min(s + seq_len, n)
        p_t = torch.from_numpy(pitches[s:e]).unsqueeze(0).to(device)
        c_t = torch.from_numpy(cont[s:e]).unsqueeze(0).to(device)

        vel_pred, pedal_logits = model(p_t, c_t)
        probs = torch.softmax(pedal_logits, dim=-1).squeeze(0).cpu().numpy()
        vels = vel_pred.squeeze(0).cpu().numpy()

        vel_sum[s:e] += vels
        pedal_prob_sum[s:e] += probs
        counts[s:e] += 1.0

    avg_vel = vel_sum / counts
    avg_pedal_cls = np.argmax(pedal_prob_sum / counts[:, None], axis=-1)
    return avg_vel, avg_pedal_cls


def strip_midi_expression(midi_path: str | Path, output_path: str | Path, flat_vel: int = 75) -> Path:
    """Create a 'dead score' baseline (flat velocity, zero pedal) for A/B listening."""
    score = Score(str(midi_path))
    for track in score.tracks:
        track.pedals.clear()
        track.controls = [c for c in track.controls if c.number != 64]
        for note in track.notes:
            note.velocity = flat_vel
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(str(output_path))
    return output_path


def humanize_midi(
    midi_path: str | Path,
    checkpoint_path: str | Path,
    output_midi_path: str | Path,
    repedal_gap_beats: float = 0.04,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ExpressiveHumanizer().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))

    arrays = extract_note_arrays(midi_path)
    if not arrays:
        raise ValueError(f"No valid 88-key piano notes found in {midi_path}")

    pred_vel, pred_pedal = predict_expression(model, arrays["pitch"], arrays["cont"], device)

    # Load original tick-based score to preserve exact tempo map and note timings
    orig_score = Score(str(midi_path))
    sec_score = orig_score.to("second")

    # Collect aligned (sec_start, pitch, orig_note) across all piano tracks
    aligned_notes = []
    for t_idx, (orig_t, sec_t) in enumerate(zip(orig_score.tracks, sec_score.tracks)):
        if orig_t.is_drum:
            continue
        for orig_n, sec_n in zip(orig_t.notes, sec_t.notes):
            if 21 <= orig_n.pitch <= 108:
                aligned_notes.append((sec_n.start, orig_n.pitch, orig_n))
    aligned_notes.sort(key=lambda item: (item[0], item[1]))

    assert len(aligned_notes) == len(pred_vel), "Note alignment mismatch!"

    # Apply predicted velocities and reconstruct clean CC64 pedal timeline
    gap_ticks = max(1, int(orig_score.ticks_per_quarter * repedal_gap_beats))
    cc64_events: list[tuple[int, int]] = []  # (tick, value)
    pedal_down = False
    last_tick = -1

    rng = np.random.default_rng(42)
    # Approximate ticks per millisecond (assumes ~120 BPM fallback -> ~2 ticks/ms at 480 TPQ)
    ticks_per_ms = max(0.2, (orig_score.ticks_per_quarter * 2.0) / 1000.0)

    # Track simultaneous chord clusters to apply subtle finger asynchrony (3-10ms)
    chord_counter: dict[int, int] = {}

    for (_, _, note), v, p_cls in zip(aligned_notes, pred_vel, pred_pedal):
        # 1. Soft-knee velocity ceiling: keeps SalC5 out of harsh brittle top layer (>106)
        raw_vel = float(v) * 127.0
        soft_vel = 22.0 + 84.0 * np.tanh(max(0.0, raw_vel - 22.0) / 72.0)
        note.velocity = int(np.clip(round(soft_vel), 22, 106))

        # Keep original sorted tick for monotonic CC64 pedal timeline
        orig_tick = int(note.start)
        chord_idx = chord_counter.get(orig_tick, 0)
        chord_counter[orig_tick] = chord_idx + 1

        # 2. Subtle natural micro-timing: tight jitter + gentle chord roll
        jitter_ms = rng.normal(0.0, 2.0) + (chord_idx * 3.0)
        note.start = max(0, int(round(orig_tick + jitter_ms * ticks_per_ms)))

        # 3. Restore AI-predicted 3-class Sustain Pedal (CC64) timeline
        if p_cls == 2:  # RE-PEDAL
            if pedal_down:
                release_tick = max(last_tick + 1, orig_tick - gap_ticks)
                if release_tick < orig_tick:
                    cc64_events.append((release_tick, 0))
            cc64_events.append((orig_tick, 127))
            pedal_down = True
            last_tick = orig_tick
        elif p_cls == 1:  # HOLD
            if not pedal_down:
                cc64_events.append((orig_tick, 127))
                pedal_down = True
                last_tick = orig_tick
        else:  # UP
            if pedal_down:
                cc64_events.append((orig_tick, 0))
                pedal_down = False
                last_tick = orig_tick

    # Release pedal cleanly at the end of the piece
    if pedal_down and aligned_notes:
        end_tick = max(n.start + n.duration for _, _, n in aligned_notes) + orig_score.ticks_per_quarter
        cc64_events.append((int(end_tick), 0))

    # Replace existing pedals/CC64 with predicted CC64 across active piano tracks
    for track in orig_score.tracks:
        if track.is_drum or not track.notes:
            continue
        track.pedals.clear()
        track.controls = [c for c in track.controls if c.number != 64]
        for tick, val in cc64_events:
            track.controls.append(ControlChange(time=tick, number=64, value=val))

    output_midi_path = Path(output_midi_path)
    output_midi_path.parent.mkdir(parents=True, exist_ok=True)
    orig_score.dump_midi(str(output_midi_path))
    return output_midi_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Humanize a flat MIDI and render A/B WAVs.")
    parser.add_argument("midi", type=Path, help="Input MIDI file (e.g. Interstellar or MAESTRO val)")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/humanizer_best.pt"))
    parser.add_argument("--soundfont", type=Path, default=Path("data/soundfonts/SalC5Light2.sf2"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/ab_test"))
    parser.add_argument("--strip-input", action="store_true", help="Strip existing pedal/velocity first for controlled A/B test")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    input_for_model = args.midi
    if args.strip_input:
        input_for_model = strip_midi_expression(args.midi, args.out_dir / "A_dead_flat.mid")

    humanized_midi = humanize_midi(input_for_model, args.checkpoint, args.out_dir / "B_ai_humanized.mid")

    renderer = AcousticPianoRenderer(soundfont_path=args.soundfont)
    renderer.render(input_for_model, args.out_dir / "A_dead_flat.wav")
    renderer.render(humanized_midi, args.out_dir / "B_ai_humanized.wav")
    print(f"A/B WAV files ready in: {args.out_dir}")
    
    master_stats = apply_studio_mastering(
        input_wav=args.out_dir / "B_ai_humanized.wav",
        output_wav=args.out_dir / "C_studio_master.wav",
    )
    print("Studio mastering stats:", master_stats)

if __name__ == "__main__":
    main()