import argparse
import json
from pathlib import Path
import torch
from symusic import Score

from src.audio_engine.post_fx import apply_studio_mastering
from src.audio_engine.sampler_renderer import AcousticPianoRenderer
from src.data.tokenizer import build_piano_tokenizer
from src.evaluation.metrics import evaluate_midi
from src.models.symbolic_transformer import ComposerConfig, SymbolicPianoTransformer
from src.models.humanize_midi import humanize_midi


def compose_piano(
    checkpoint_path: str | Path,
    output_midi: str | Path,
    prompt_midi: str | Path | None = None,
    prompt_tokens: int = 180,
    max_new_tokens: int = 900,
    temperature: float = 0.92,
    top_p: float = 0.90,
    seed: int = 42,
    rep_penalty: float = 1.05,
    rep_window: int = 16,
) -> Path:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ComposerConfig(**ckpt["config"])
    model = SymbolicPianoTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = build_piano_tokenizer()
    bos_id = tokenizer.vocab.get("BOS_None", 1)
    eos_id = tokenizer.vocab.get("EOS_None", 2)

    if prompt_midi is not None:
        tokens = tokenizer(Score(str(prompt_midi)))
        raw_ids = tokens[0].ids if isinstance(tokens, list) else tokens.ids
        seed_ids = [bos_id] + raw_ids[:prompt_tokens]
        print(f"Prompting from {Path(prompt_midi).name} ({len(seed_ids)} tokens)")
    else:
        seed_ids = [bos_id]
        print("Composing from scratch (BOS prompt)")

    prompt_tensor = torch.tensor([seed_ids], dtype=torch.long, device=device)
    pitch_token_ids = {
        tok_id for tok_str, tok_id in tokenizer.vocab.items() if tok_str.startswith("Pitch_")
    }
    generated = model.generate(
        prompt_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        rep_penalty=1.18,
        rep_window=48,
        penalize_token_ids=pitch_token_ids,
    )[0].tolist()

    # Strip BOS and stop cleanly if EOS is generated after the prompt
    clean_ids: list[int] = []
    for idx, tok in enumerate(generated):
        if tok == bos_id:
            continue
        if tok == eos_id and idx >= len(seed_ids):
            break
        clean_ids.append(tok)

    score = tokenizer([clean_ids])
    out_path = Path(output_midi)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(str(out_path))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose or vary a piano piece and render to studio WAV.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/composer_best.pt"))
    parser.add_argument("--humanizer-ckpt", type=Path, default=Path("checkpoints/humanizer_best.pt"))
    parser.add_argument("--soundfont", type=Path, default=Path("data/soundfonts/SalC5Light2.sf2"))
    parser.add_argument("--prompt-midi", type=Path, default=None, help="Optional seed MIDI for variation")
    parser.add_argument("--prompt-tokens", type=int, default=180)
    parser.add_argument("--max-new-tokens", type=int, default=900)
    parser.add_argument("--temperature", type=float, default=0.92)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rep-penalty", type=float, default=1.05)
    parser.add_argument("--rep-window", type=int, default=16)
    parser.add_argument("--wet-mix", type=float, default=0.18)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/composer_out"))
    args = parser.parse_args()

    out_midi = args.out_dir / "composed.mid"
    dry_wav = args.out_dir / "composed_dry.wav"
    master_wav = args.out_dir / "composed_master.wav"

    compose_piano(
        checkpoint_path=args.checkpoint,
        output_midi=out_midi,
        prompt_midi=args.prompt_midi,
        prompt_tokens=args.prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        rep_penalty=args.rep_penalty,
        rep_window=args.rep_window
    )

    midi_to_render = out_midi
    if args.humanizer_ckpt and args.humanizer_ckpt.exists():
        humanized_midi = args.out_dir / "composed_humanized.mid"
        midi_to_render = humanize_midi(out_midi, args.humanizer_ckpt, humanized_midi)
        print("Chained Mode B -> Mode A Humanizer!")

    renderer = AcousticPianoRenderer(soundfont_path=args.soundfont)
    renderer.render(midi_to_render, dry_wav)
    master_stats = apply_studio_mastering(dry_wav, master_wav, wet_mix=args.wet_mix)
    print("Symbolic metrics:", json.dumps(evaluate_midi(midi_to_render), indent=2))
    print("Mastering stats:", json.dumps(master_stats, indent=2))
    print(f"Ready to listen: {master_wav}")


if __name__ == "__main__":
    main()