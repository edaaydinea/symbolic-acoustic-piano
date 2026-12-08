from pathlib import Path
from symusic import Score
from src.data.tokenizer import roundtrip_midi


def test_midi_token_roundtrip(tmp_path: Path):
    # MAESTRO klasöründen herhangi bir .midi dosyasını bul
    sample_midis = list(Path("data/raw").rglob("*.midi"))
    assert len(sample_midis) > 0, "MAESTRO MIDI files not found under data/raw"

    src_midi = sample_midis[0]
    out_midi = tmp_path / "reconstructed.midi"

    stats = roundtrip_midi(src_midi, out_midi)

    orig = Score(str(src_midi))
    recon = Score(str(out_midi))

    orig_notes = sum(len(t.notes) for t in orig.tracks)
    recon_notes = sum(len(t.notes) for t in recon.tracks)

    assert stats["vocab_size"] > 0
    assert stats["num_tokens"] > 0
    # 88-tuş aralığı dışındaki nadir artefaktlar hariç notaların >%98'i korunmalı
    assert recon_notes >= orig_notes * 0.98