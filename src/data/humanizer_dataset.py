import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from symusic import Score


def load_maestro_splits(maestro_dir: str | Path) -> dict[str, list[Path]]:
    """Load MAESTRO splits while strictly enforcing composition-level disjointness."""
    maestro_dir = Path(maestro_dir)
    csv_path = maestro_dir / "maestro-v3.0.0.csv"

    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def comp_key(row: dict[str, str]) -> tuple[str, str]:
        return (
            row["canonical_composer"].strip().lower(),
            row["canonical_title"].strip().lower(),
        )

    # Priority: test > validation > train (keeps evaluation splits leakage-free)
    test_comps = {comp_key(r) for r in rows if r["split"] == "test"}
    val_comps = {
        comp_key(r) for r in rows if r["split"] == "validation"
    } - test_comps

    splits: dict[str, list[Path]] = {"train": [], "validation": [], "test": []}
    for row in rows:
        key = comp_key(row)
        split = row["split"]
        path = maestro_dir / row["midi_filename"]

        if split == "test":
            splits["test"].append(path)
        elif split == "validation" and key not in test_comps:
            splits["validation"].append(path)
        elif split == "train" and key not in test_comps and key not in val_comps:
            splits["train"].append(path)

    return splits


def extract_note_arrays(midi_path: str | Path) -> dict[str, np.ndarray]:
    """Extract score-observable features and expressive ground-truth targets."""
    score = Score(str(midi_path)).to("second")
    notes = sorted(
        [n for t in score.tracks for n in t.notes if 21 <= n.pitch <= 108],
        key=lambda n: (n.start, n.pitch),
    )
    if len(notes) < 2:
        return {}

    pitches = np.array([n.pitch - 21 for n in notes], dtype=np.int64)
    starts = np.array([n.start for n in notes], dtype=np.float32)
    durations = np.array([n.duration for n in notes], dtype=np.float32)
    velocities = np.array([n.velocity / 127.0 for n in notes], dtype=np.float32)

    ioi_prev = np.diff(starts, prepend=starts[0])
    ioi_next = np.diff(starts, append=starts[-1])
    pitch_diff = np.clip(np.diff(pitches, prepend=pitches[0]) / 24.0, -2.0, 2.0)

    cont_features = np.stack(
        [
            np.log1p(np.clip(durations, 0.0, 10.0)),
            np.log1p(np.clip(ioi_prev, 0.0, 10.0)),
            np.log1p(np.clip(ioi_next, 0.0, 10.0)),
            pitch_diff.astype(np.float32),
        ],
        axis=-1,
    )

    # O(N + P) two-pointer scan for 3-class pedal labels: 0=UP, 1=HOLD, 2=PRESS/RE-PEDAL
    pedals = sorted(
        [p for t in score.tracks for p in t.pedals],
        key=lambda p: p.start,
    )
    pedal_labels = np.zeros(len(notes), dtype=np.int64)
    p_idx = 0
    prev_pedal_id = -1

    for i, t in enumerate(starts):
        while p_idx < len(pedals) and pedals[p_idx].end <= t:
            p_idx += 1
        if p_idx < len(pedals) and pedals[p_idx].start <= t < pedals[p_idx].end:
            if p_idx == prev_pedal_id:
                pedal_labels[i] = 1  # HOLD
            else:
                pedal_labels[i] = 2  # PRESS / RE-PEDAL
                prev_pedal_id = p_idx
        else:
            pedal_labels[i] = 0  # UP
            prev_pedal_id = -1

    return {
        "pitch": pitches,
        "cont": cont_features,
        "velocity": velocities,
        "pedal": pedal_labels,
    }


class HumanizerDataset(Dataset):
    """Fixed-window note dataset for self-supervised expressive piano modeling."""

    def __init__(
        self,
        midi_paths: list[Path],
        seq_len: int = 256,
        stride: int = 128,
    ) -> None:
        self.seq_len = seq_len
        self.pieces: list[dict[str, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []

        for path in midi_paths:
            arrays = extract_note_arrays(path)
            if not arrays or len(arrays["pitch"]) < seq_len:
                continue
            piece_id = len(self.pieces)
            self.pieces.append(arrays)
            n = len(arrays["pitch"])
            for start in range(0, n - seq_len + 1, stride):
                self.index.append((piece_id, start))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        piece_id, start = self.index[idx]
        end = start + self.seq_len
        p = self.pieces[piece_id]
        return {
            "pitch": torch.from_numpy(p["pitch"][start:end]),
            "cont": torch.from_numpy(p["cont"][start:end]),
            "velocity": torch.from_numpy(p["velocity"][start:end]),
            "pedal": torch.from_numpy(p["pedal"][start:end]),
        }