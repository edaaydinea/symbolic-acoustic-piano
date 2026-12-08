import argparse
import json
from pathlib import Path
import numpy as np
from symusic import Score

from src.data.humanizer_dataset import load_maestro_splits
from src.data.tokenizer import build_piano_tokenizer


def tokenize_split(midi_paths: list[Path], tokenizer) -> np.ndarray:
    bos_id = tokenizer.vocab.get("BOS_None")
    eos_id = tokenizer.vocab.get("EOS_None")
    chunks: list[np.ndarray] = []

    for i, path in enumerate(midi_paths, start=1):
        try:
            tokens = tokenizer(Score(str(path)))
            ids = tokens[0].ids if isinstance(tokens, list) else tokens.ids
            if not ids:
                continue
            seq = []
            if bos_id is not None:
                seq.append(bos_id)
            seq.extend(ids)
            if eos_id is not None:
                seq.append(eos_id)
            chunks.append(np.asarray(seq, dtype=np.uint16))
        except Exception as exc:
            print(f"[WARN] Skipping {path.name}: {exc}")

        if i % 100 == 0 or i == len(midi_paths):
            print(f"  Tokenized {i}/{len(midi_paths)} files")

    return np.concatenate(chunks) if chunks else np.array([], dtype=np.uint16)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-tokenize clean MAESTRO splits for Mode B.")
    parser.add_argument("--maestro-dir", type=Path, default=Path("data/raw/maestro-v3.0.0"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/composer_tokens"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = build_piano_tokenizer()
    splits = load_maestro_splits(args.maestro_dir)

    meta = {
        "vocab_size": len(tokenizer),
        "bos_id": tokenizer.vocab.get("BOS_None"),
        "eos_id": tokenizer.vocab.get("EOS_None"),
        "splits": {},
    }

    for split_name in ("train", "validation", "test"):
        print(f"Processing {split_name} ({len(splits[split_name])} files)...")
        arr = tokenize_split(splits[split_name], tokenizer)
        out_file = args.out_dir / f"{split_name}_tokens.npy"
        np.save(out_file, arr)
        meta["splits"][split_name] = int(len(arr))
        print(f"  Saved {out_file} -> {len(arr):,} tokens ({out_file.stat().st_size / 1e6:.2f} MB)")

    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Done! Metadata:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()