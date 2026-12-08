from pathlib import Path
from symusic import Note, Score, Track
from src.data.midi_denoiser import denoise_transcribed_midi


def test_midi_denoiser_removes_ghost_notes_and_retriggers(tmp_path: Path):
    score = Score(480)  # Default 120 BPM -> 480 ticks = 0.5s
    track = Track(program=0, is_drum=False)
    track.notes.extend([
        Note(time=0, duration=240, pitch=60, velocity=80),     # Valid C4
        Note(time=10, duration=240, pitch=60, velocity=75),    # Micro-retrigger (~10ms) -> DROP
        Note(time=480, duration=15, pitch=72, velocity=70),    # Ghost short note (~15ms) -> DROP
        Note(time=960, duration=240, pitch=79, velocity=10),   # Quiet overtone (vel=10) -> DROP
        Note(time=1440, duration=240, pitch=10, velocity=80),  # Out of 88-key range -> DROP
        Note(time=1920, duration=240, pitch=64, velocity=125), # Valid E4 (vel should soft-knee <=106)
    ])
    score.tracks.append(track)

    in_mid = tmp_path / "noisy.mid"
    out_mid = tmp_path / "clean.mid"
    score.dump_midi(str(in_mid))

    stats = denoise_transcribed_midi(in_mid, out_mid)
    cleaned = Score(str(out_mid))
    surviving = cleaned.tracks[0].notes

    assert stats["input_notes"] == 6
    assert stats["kept_notes"] == 2
    assert stats["dropped_retrigger"] == 1
    assert stats["dropped_short"] == 1
    assert stats["dropped_quiet"] == 1
    assert stats["dropped_out_of_range"] == 1
    assert len(surviving) == 2
    assert all(n.velocity <= 106 for n in surviving)