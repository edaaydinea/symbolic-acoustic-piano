import csv
from pathlib import Path
from src.data.humanizer_dataset import load_maestro_splits


def test_maestro_splits_are_disjoint():
    maestro_dir = Path("data/raw/maestro-v3.0.0")
    splits = load_maestro_splits(maestro_dir)

    train_set = set(splits["train"])
    val_set = set(splits["validation"])
    test_set = set(splits["test"])

    assert len(train_set) > 0 and len(val_set) > 0 and len(test_set) > 0
    assert train_set.isdisjoint(val_set), "File leakage between train and validation!"
    assert train_set.isdisjoint(test_set), "File leakage between train and test!"
    assert val_set.isdisjoint(test_set), "File leakage between validation and test!"

    # Map every MIDI path to its normalized (composer, title)
    path_to_comp: dict[Path, tuple[str, str]] = {}
    with (maestro_dir / "maestro-v3.0.0.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            path_to_comp[maestro_dir / row["midi_filename"]] = (
                row["canonical_composer"].strip().lower(),
                row["canonical_title"].strip().lower(),
            )

    train_comps = {path_to_comp[p] for p in splits["train"]}
    val_comps = {path_to_comp[p] for p in splits["validation"]}
    test_comps = {path_to_comp[p] for p in splits["test"]}

    assert train_comps.isdisjoint(val_comps), "Composition leakage: train vs val!"
    assert train_comps.isdisjoint(test_comps), "Composition leakage: train vs test!"
    assert val_comps.isdisjoint(test_comps), "Composition leakage: val vs test!"