import argparse
import json
from pathlib import Path
import torch

from src.audio_engine.post_fx import apply_studio_mastering
from src.audio_engine.sampler_renderer import AcousticPianoRenderer
from src.data.tokenizer import build_piano_tokenizer
from src.evaluation.metrics import evaluate_midi
from src.models.humanize_midi import humanize_midi
from src.models.symbolic_transformer_v3 import ComposerV3Config, SymbolicPianoTransformerV3


# Default cinematic 4-act arc across 16 chunks (~2.5-3.0 min of solo piano)
CINEMATIC_ARC = [
    ("INTRO", "LOW"), ("INTRO", "LOW"), ("INTRO", "MED"),
    ("BUILD", "MED"), ("BUILD", "MED"), ("BUILD", "MED"), ("BUILD", "HIGH"),
    ("CLIMAX", "HIGH"), ("CLIMAX", "HIGH"), ("CLIMAX", "HIGH"), ("CLIMAX", "MED"),
    ("BUILD", "MED"), ("CLIMAX", "HIGH"),
    ("OUTRO", "MED"), ("OUTRO", "LOW"), ("OUTRO", "LOW"),
]


def compose_zero_seed_v3(
    checkpoint_path: str | Path,
    output_midi: str | Path,
    mood: str = "Q3",
    chunk_tokens: int = 160,
    num_chunks: int = 16,
    temperature: float = 0.96,
    top_p: float = 0.92,
    min_p: float = 0.02,
    rep_penalty: float = 1.03,
    rep_window: int = 16,
    pitch_ngram_n: int = 4,
    pitch_ngram_window: int = 48,
    pitch_ngram_max_repeats: int = 2,
    pitch_ngram_penalty: float = 2.5,
    seed: int = 42,
) -> Path:
    """Compose a full structured piano piece from ZERO external MIDI/seed using periodic control arcs."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ComposerV3Config(**ckpt["config"])
    ctrl_vocab: dict[str, int] = ckpt["control_vocab"]

    model = SymbolicPianoTransformerV3(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = build_piano_tokenizer()
    bos_id = tokenizer.vocab.get("BOS_None", 1)
    eos_id = tokenizer.vocab.get("EOS_None", 2)

    pitch_ids = {v for k, v in tokenizer.vocab.items() if k.startswith("Pitch_")}
    # Safe points right after a completed note/shift/pedal event to inject next control block
    post_event_ids = {
        v for k, v in tokenizer.vocab.items()
        if k.startswith("Duration_") or k.startswith("TimeShift_") or k.startswith("Pedal")
    }

    mood_tok = ctrl_vocab[f"CTRL_MOOD_{mood.upper()}"]

    # Build arc schedule matching requested num_chunks
    arc = [
        CINEMATIC_ARC[min(int(i * len(CINEMATIC_ARC) / max(1, num_chunks)), len(CINEMATIC_ARC) - 1)]
        for i in range(num_chunks)
    ]

    init_sec, init_dens = arc[0]
    seq = [
        bos_id,
        mood_tok,
        ctrl_vocab[f"CTRL_SEC_{init_sec}"],
        ctrl_vocab[f"CTRL_DENS_{init_dens}"],
    ]
    print(f"Zero-seed composition started | Mood={mood.upper()} | Chunks={num_chunks} | Arc: INTRO -> BUILD -> CLIMAX -> OUTRO")

    chunk_idx = 0
    tokens_in_chunk = 0
    max_total_music_tokens = num_chunks * chunk_tokens + 240
    music_tokens_generated = 0
    recent_pitches: list[int] = []

    while music_tokens_generated < max_total_music_tokens:
        idx_tensor = torch.tensor([seq[-cfg.block_size :]], dtype=torch.long, device=device)
        in_outro = chunk_idx >= (num_chunks - 1)

        next_tok = model.sample_next_token(
            idx_tensor,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            rep_penalty=rep_penalty,
            rep_window=rep_window,
            penalize_token_ids=pitch_ids,
            suppress_control_tokens=True,
            suppress_eos=not in_outro,
            eos_id=eos_id,
            recent_pitches=recent_pitches,
            pitch_ngram_n=pitch_ngram_n,
            pitch_ngram_window=pitch_ngram_window,
            pitch_ngram_max_repeats=pitch_ngram_max_repeats,
            pitch_ngram_penalty=pitch_ngram_penalty,
        )

        if next_tok == eos_id:
            print(f"Model ended piece naturally with EOS at chunk {chunk_idx + 1}/{num_chunks}.")
            break

        seq.append(next_tok)
        if next_tok in pitch_ids:
            recent_pitches.append(next_tok)

        tokens_in_chunk += 1
        music_tokens_generated += 1

        # Inject next control block at the first clean event boundary once chunk_tokens is reached
        if (
            tokens_in_chunk >= chunk_tokens
            and next_tok in post_event_ids
            and (chunk_idx + 1) < num_chunks
        ):
            chunk_idx += 1
            tokens_in_chunk = 0
            sec_name, dens_name = arc[chunk_idx]
            seq.extend([
                mood_tok,
                ctrl_vocab[f"CTRL_SEC_{sec_name}"],
                ctrl_vocab[f"CTRL_DENS_{dens_name}"],
            ])

    # Strip BOS, EOS, and all control tokens (>= base_vocab_size) before MidiTok decoding
    clean_ids = [
        tok for tok in seq
        if tok < cfg.base_vocab_size and tok not in (bos_id, eos_id)
    ]

    score = tokenizer([clean_ids])
    out_path = Path(output_midi)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(str(out_path))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Mode B v3: Zero-Seed Directed Emotional Piano Composition.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/composer_v3_emopia.pt"))
    parser.add_argument("--humanizer-ckpt", type=Path, default=Path("checkpoints/humanizer_best.pt"))
    parser.add_argument("--no-humanize", action="store_true", help="Keep v3 native velocity/pedal without Mode A")
    parser.add_argument("--soundfont", type=Path, default=Path("data/soundfonts/SalC5Light2.sf2"))
    parser.add_argument("--mood", choices=["Q1", "Q2", "Q3", "Q4", "NONE"], default="Q3",
                        help="Q1=Happy/Energetic, Q2=Dramatic/Epic, Q3=Sad/Melancholic, Q4=Calm/Peaceful")
    parser.add_argument("--num-chunks", type=int, default=16, help="16 chunks (~2.5-3.0 min cinematic piece)")
    parser.add_argument("--chunk-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.96)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--min-p", type=float, default=0.02)
    parser.add_argument("--rep-penalty", type=float, default=1.03)
    parser.add_argument("--pitch-ngram-penalty", type=float, default=2.5)
    parser.add_argument("--pitch-ngram-max-repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wet-mix", type=float, default=0.18)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/composer_v3_out"))
    args = parser.parse_args()

    out_midi = args.out_dir / f"v3_{args.mood}_raw.mid"
    dry_wav = args.out_dir / f"v3_{args.mood}_dry.wav"
    master_wav = args.out_dir / f"v3_{args.mood}_master.wav"

    compose_zero_seed_v3(
        checkpoint_path=args.checkpoint,
        output_midi=out_midi,
        mood=args.mood,
        chunk_tokens=args.chunk_tokens,
        num_chunks=args.num_chunks,
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        rep_penalty=args.rep_penalty,
        seed=args.seed,
    )

    midi_to_render = out_midi
    if not args.no_humanize and args.humanizer_ckpt.exists():
        midi_to_render = humanize_midi(out_midi, args.humanizer_ckpt, args.out_dir / f"v3_{args.mood}_humanized.mid")
        print("Chained Mode B v3 -> Mode A Humanizer!")

    renderer = AcousticPianoRenderer(soundfont_path=args.soundfont)
    renderer.render(midi_to_render, dry_wav)
    master_stats = apply_studio_mastering(dry_wav, master_wav, wet_mix=args.wet_mix)

    print("Symbolic metrics:", json.dumps(evaluate_midi(midi_to_render), indent=2))
    print("Mastering stats:", json.dumps(master_stats, indent=2))
    print(f"Ready to listen: {master_wav}")


if __name__ == "__main__":
    main()