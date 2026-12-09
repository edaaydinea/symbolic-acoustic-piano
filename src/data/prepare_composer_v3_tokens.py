import argparse
import json
from pathlib import Path
import numpy as np
from symusic import Score

from src.data.humanizer_dataset import load_maestro_splits
from src.data.tokenizer import build_piano_tokenizer


CONTROL_TOKENS = [
    "CTRL_MOOD_NONE",
    "CTRL_MOOD_Q1",
    "CTRL_MOOD_Q2",
    "CTRL_MOOD_Q3",
    "CTRL_MOOD_Q4",
    "CTRL_SEC_INTRO",
    "CTRL_SEC_BUILD",
    "CTRL_SEC_CLIMAX",
    "CTRL_SEC_OUTRO",
    "CTRL_DENS_LOW",
    "CTRL_DENS_MED",
    "CTRL_DENS_HIGH",
]


def build_control_vocab(base_vocab_size: int) -> dict[str, int]:
    return {name: base_vocab_size + idx for idx, name in enumerate(CONTROL_TOKENS)}


def parse_timeshift_beats(tok_str: str) -> float:
    """Convert TSD token like 'TimeShift_1.2.4' -> 1.5 beats."""
    try:
        body = tok_str.split("_", 1)[1]
        parts = body.split(".")
        if len(parts) == 3:
            return int(parts[0]) + (int(parts[1]) / max(int(parts[2]), 1))
    except Exception:
        pass
    return 0.25


def inject_periodic_controls(
    raw_ids: list[int],
    mood_tok: int,
    ctrl_vocab: dict[str, int],
    pitch_ids: set[int],
    boundary_ids: set[int],
    timeshift_beats: dict[int, float],
    chunk_target: int = 160,
) -> list[int]:
    """Inject [MOOD, SECTION, DENSITY] every ~chunk_target tokens at clean event boundaries."""
    n = len(raw_ids)
    if n == 0:
        return []

    # Split only at clean TSD event starts (Pitch / TimeShift / Pedal), never mid-note
    split_points = [0]
    last_split = 0
    for i in range(1, n):
        if (i - last_split) >= chunk_target and raw_ids[i] in boundary_ids:
            split_points.append(i)
            last_split = i
    split_points.append(n)

    out: list[int] = []
    for c_idx in range(len(split_points) - 1):
        s, e = split_points[c_idx], split_points[c_idx + 1]
        chunk = raw_ids[s:e]
        ratio = s / max(n, 1)

        if ratio < 0.18:
            sec_tok = ctrl_vocab["CTRL_SEC_INTRO"]
        elif ratio < 0.50:
            sec_tok = ctrl_vocab["CTRL_SEC_BUILD"]
        elif ratio < 0.82:
            sec_tok = ctrl_vocab["CTRL_SEC_CLIMAX"]
        else:
            sec_tok = ctrl_vocab["CTRL_SEC_OUTRO"]

        n_notes = sum(1 for t in chunk if t in pitch_ids)
        beats = sum(timeshift_beats.get(t, 0.0) for t in chunk)
        notes_per_beat = n_notes / max(beats, 1.0)

        if notes_per_beat < 1.8:
            dens_tok = ctrl_vocab["CTRL_DENS_LOW"]
        elif notes_per_beat < 3.6:
            dens_tok = ctrl_vocab["CTRL_DENS_MED"]
        else:
            dens_tok = ctrl_vocab["CTRL_DENS_HIGH"]

        out.extend([mood_tok, sec_tok, dens_tok])
        out.extend(chunk)
    return out


def parse_emopia_filename(path: Path) -> tuple[str, str]:
    """Extract (quadrant, youtube_video_id) from EMOPIA clip name like Q1_-fPxw_v-GsY_0.mid."""
    parts = path.stem.split("_")
    quad = parts[0]
    if len(parts) >= 3 and parts[-1].isdigit():
        video_id = "_".join(parts[1:-1])
    else:
        video_id = "_".join(parts[1:])
    return quad, video_id


def load_emopia_splits(emopia_dir: Path, val_ratio: float = 0.15, seed: int = 42) -> dict[str, list[tuple[Path, str]]]:
    """Group EMOPIA clips by YouTube video ID to guarantee zero song-level leakage."""
    by_video: dict[str, list[tuple[Path, str]]] = {}
    for mid_path in sorted(emopia_dir.rglob("*.mid")):
        quad, vid = parse_emopia_filename(mid_path)
        if quad not in {"Q1", "Q2", "Q3", "Q4"}:
            continue
        by_video.setdefault(vid, []).append((mid_path, quad))

    video_ids = sorted(by_video.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(video_ids)

    n_val = max(1, int(round(len(video_ids) * val_ratio)))
    val_vids = set(video_ids[:n_val])
    train_vids = set(video_ids[n_val:])
    assert train_vids.isdisjoint(val_vids), "EMOPIA video-ID leakage detected!"

    train_items = [item for v in sorted(train_vids) for item in by_video[v]]
    val_items = [item for v in sorted(val_vids) for item in by_video[v]]
    print(f"EMOPIA grouped split -> videos: {len(train_vids)} train / {len(val_vids)} val | clips: {len(train_items)} train / {len(val_items)} val")
    return {"train": train_items, "validation": val_items}


def encode_items(
    items: list[tuple[Path, str]],
    tokenizer,
    ctrl_vocab: dict[str, int],
    pitch_ids: set[int],
    boundary_ids: set[int],
    timeshift_beats: dict[int, float],
    chunk_target: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    bos_id = tokenizer.vocab.get("BOS_None", 1)
    eos_id = tokenizer.vocab.get("EOS_None", 2)

    chunks: list[np.ndarray] = []
    bos_indices: list[int] = []
    cursor = 0

    for idx, (path, mood_key) in enumerate(items, start=1):
        try:
            tokens = tokenizer(Score(str(path)))
            raw_ids = tokens[0].ids if isinstance(tokens, list) else tokens.ids
            if len(raw_ids) < 32:
                continue
            mood_tok = ctrl_vocab[f"CTRL_MOOD_{mood_key}"]
            annotated = inject_periodic_controls(
                raw_ids, mood_tok, ctrl_vocab, pitch_ids, boundary_ids, timeshift_beats, chunk_target
            )
            seq = [bos_id] + annotated + [eos_id]
            arr = np.asarray(seq, dtype=np.uint16)
            bos_indices.append(cursor)
            chunks.append(arr)
            cursor += len(arr)
        except Exception as exc:
            print(f"[WARN] Skipping {path.name}: {exc}")

        if idx % 150 == 0 or idx == len(items):
            print(f"  Encoded {idx}/{len(items)} files ({cursor:,} tokens)")

    full_tokens = np.concatenate(chunks) if chunks else np.array([], dtype=np.uint16)
    return full_tokens, np.asarray(bos_indices, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare v3 control-conditioned token caches for MAESTRO + EMOPIA.")
    parser.add_argument("--maestro-dir", type=Path, default=Path("data/raw/maestro-v3.0.0"))
    parser.add_argument("--emopia-dir", type=Path, default=Path("data/raw/emopia"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/composer_v3_tokens"))
    parser.add_argument("--chunk-target", type=int, default=160)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = build_piano_tokenizer()
    base_vocab_size = len(tokenizer)
    ctrl_vocab = build_control_vocab(base_vocab_size)
    v3_vocab_size = base_vocab_size + len(ctrl_vocab)

    pitch_vocab = {
        int(k.split("_")[1]): v for k, v in tokenizer.vocab.items() if k.startswith("Pitch_")
    }
    pitch_ids = set(pitch_vocab.values())
    timeshift_beats = {
        v: parse_timeshift_beats(k) for k, v in tokenizer.vocab.items() if k.startswith("TimeShift_")
    }
    pedal_ids = {v for k, v in tokenizer.vocab.items() if k.startswith("Pedal")}
    boundary_ids = pitch_ids | set(timeshift_beats.keys()) | pedal_ids

    meta = {
        "base_vocab_size": base_vocab_size,
        "vocab_size": v3_vocab_size,
        "bos_id": tokenizer.vocab.get("BOS_None", 1),
        "eos_id": tokenizer.vocab.get("EOS_None", 2),
        "chunk_target": args.chunk_target,
        "control_vocab": ctrl_vocab,
        "pitch_vocab": pitch_vocab,
        "splits": {},
    }

    # 1. Clean MAESTRO (Pre-training corpus -> MOOD_NONE)
    maestro_splits = load_maestro_splits(args.maestro_dir)
    for split_name in ("train", "validation"):
        items = [(p, "NONE") for p in maestro_splits[split_name]]
        print(f"Processing MAESTRO {split_name} ({len(items)} files)...")
        toks, bos_idx = encode_items(
            items, tokenizer, ctrl_vocab, pitch_ids, boundary_ids, timeshift_beats, args.chunk_target
        )
        np.save(args.out_dir / f"maestro_{split_name}_tokens.npy", toks)
        np.save(args.out_dir / f"maestro_{split_name}_bos.npy", bos_idx)
        meta["splits"][f"maestro_{split_name}"] = {"tokens": int(len(toks)), "pieces": int(len(bos_idx))}

    # 2. Song-Grouped EMOPIA (Emotional Fine-tuning corpus -> MOOD_Q1..Q4)
    emopia_splits = load_emopia_splits(args.emopia_dir)
    for split_name in ("train", "validation"):
        items = emopia_splits[split_name]
        print(f"Processing EMOPIA {split_name} ({len(items)} clips)...")
        toks, bos_idx = encode_items(
            items, tokenizer, ctrl_vocab, pitch_ids, boundary_ids, timeshift_beats, args.chunk_target
        )
        np.save(args.out_dir / f"emopia_{split_name}_tokens.npy", toks)
        np.save(args.out_dir / f"emopia_{split_name}_bos.npy", bos_idx)
        meta["splits"][f"emopia_{split_name}"] = {"tokens": int(len(toks)), "pieces": int(len(bos_idx))}

    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Done! v3 meta summary:", json.dumps(meta["splits"], indent=2))


if __name__ == "__main__":
    main()