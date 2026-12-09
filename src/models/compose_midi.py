import argparse
import json
from pathlib import Path
import torch
from symusic import ControlChange, Note, Score, Tempo, Track

from src.audio_engine.post_fx import apply_studio_mastering
from src.audio_engine.sampler_renderer import AcousticPianoRenderer
from src.data.tokenizer import build_piano_tokenizer
from src.evaluation.metrics import evaluate_midi
from src.models.humanize_midi import humanize_midi
from src.models.symbolic_transformer import ComposerConfig, SymbolicPianoTransformer


KEY_TO_PC = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
    "A#": 10, "Bb": 10, "B": 11,
}
MINOR_INTERVALS = {0, 2, 3, 5, 7, 8, 10}
MAJOR_INTERVALS = {0, 2, 4, 5, 7, 9, 11}


def parse_key(key_name: str) -> tuple[int, bool]:
    """Parse key strings like 'Dm', 'Am', 'C', 'Eb' -> (root_pitch_class, is_minor)."""
    key_name = key_name.strip()
    is_minor = key_name.endswith("m")
    root_str = key_name[:-1] if is_minor else key_name
    if root_str not in KEY_TO_PC:
        raise ValueError(f"Unsupported key '{key_name}'. Example keys: Dm, Am, Cm, C, G.")
    return KEY_TO_PC[root_str], is_minor


def get_scale_token_ids(tokenizer, key_name: str) -> set[int]:
    root_pc, is_minor = parse_key(key_name)
    intervals = MINOR_INTERVALS if is_minor else MAJOR_INTERVALS
    allowed_pcs = {(root_pc + iv) % 12 for iv in intervals}
    return {
        tok_id
        for tok_str, tok_id in tokenizer.vocab.items()
        if tok_str.startswith("Pitch_") and (int(tok_str.split("_")[1]) % 12) in allowed_pcs
    }


def build_original_harmonic_seed(
    key_name: str = "Dm",
    bpm: float = 72.0,
    cycles: int = 2,
) -> Score:
    """Create a 100% royalty-free, lyrical cinematic chord opening in the chosen key."""
    root_pc, is_minor = parse_key(key_name)
    tpq = 480
    score = Score(tpq)
    score.tempos.append(Tempo(time=0, qpm=bpm))
    track = Track(program=0, is_drum=False)

    # Classic cinematic progressions: minor (i - VI - III - VII), major (I - V - vi - IV)
    if is_minor:
        prog = [
            (0, [0, 3, 7, 12]),   # i
            (8, [0, 4, 7, 12]),   # VI
            (3, [0, 4, 7, 12]),   # III
            (10, [0, 4, 7, 12]),  # VII
        ]
    else:
        prog = [
            (0, [0, 4, 7, 12]),   # I
            (7, [0, 4, 7, 12]),   # V
            (9, [0, 3, 7, 12]),   # vi
            (5, [0, 4, 7, 12]),   # IV
        ]

    bar_ticks = 4 * tpq
    eighth = tpq // 2
    base_bass = 36 + root_pc  # C2..B2 range
    base_mid = 48 + root_pc   # C3..B3 range

    bar_idx = 0
    for cycle in range(cycles):
        vel_boost = cycle * 8
        for deg, chord_ivs in prog:
            bar_start = bar_idx * bar_ticks
            bass_pitch = base_bass + deg
            if bass_pitch > 49:
                bass_pitch -= 12

            # Clean sustain pedal per bar
            if bar_idx > 0:
                track.controls.append(ControlChange(time=bar_start - 20, number=64, value=0))
            track.controls.append(ControlChange(time=bar_start, number=64, value=127))

            # Left-hand sustained octave bass
            track.notes.append(Note(time=bar_start, duration=bar_ticks - 40, pitch=bass_pitch, velocity=56 + vel_boost))
            track.notes.append(Note(time=bar_start + 15, duration=bar_ticks - 60, pitch=bass_pitch + 12, velocity=50 + vel_boost))

            # Flowing 8th-note broken-chord arpeggio in middle register
            mid_root = base_mid + deg
            if mid_root > 60:
                mid_root -= 12
            arp_pattern = [0, 2, 3, 2, 1, 2, 3, 2]
            for step_i, iv_idx in enumerate(arp_pattern):
                t = bar_start + step_i * eighth
                p = mid_root + chord_ivs[iv_idx]
                vel = 48 + vel_boost + (4 if step_i in (0, 4) else 0)
                track.notes.append(Note(time=t, duration=eighth + 120, pitch=p, velocity=vel))

            # Sparse lyrical top melody on second cycle
            if cycle >= 1:
                mel_p1 = mid_root + 12 + chord_ivs[2]
                mel_p2 = mid_root + 12 + chord_ivs[1]
                track.notes.append(Note(time=bar_start, duration=2 * tpq, pitch=mel_p1, velocity=68))
                track.notes.append(Note(time=bar_start + 2 * tpq, duration=2 * tpq - 40, pitch=mel_p2, velocity=62))

            bar_idx += 1

    track.controls.append(ControlChange(time=bar_idx * bar_ticks, number=64, value=0))
    score.tracks.append(track)
    return score


def compose_piano(
    checkpoint_path: str | Path,
    output_midi: str | Path,
    prompt_midi: str | Path | None = None,
    prompt_tokens: int = 256,
    key_name: str | None = "Dm",
    bpm: float = 72.0,
    scale_bias: float = 1.1,
    max_new_tokens: int = 2600,
    temperature: float = 0.88,
    top_p: float = 0.92,
    min_p: float = 0.06,
    rep_penalty: float = 1.06,
    rep_window: int = 24,
    seed: int = 42,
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
    elif key_name is not None:
        seed_score = build_original_harmonic_seed(key_name=key_name, bpm=bpm, cycles=2)
        tokens = tokenizer(seed_score)
        raw_ids = tokens[0].ids if isinstance(tokens, list) else tokens.ids
        seed_ids = [bos_id] + raw_ids
        print(f"Prompting from original {key_name} harmonic seed at {bpm:.0f} BPM ({len(seed_ids)} tokens)")
    else:
        seed_ids = [bos_id]
        print("Composing from pure BOS cold start")

    pitch_token_ids = {
        tok_id for tok_str, tok_id in tokenizer.vocab.items() if tok_str.startswith("Pitch_")
    }
    scale_token_ids = get_scale_token_ids(tokenizer, key_name) if (key_name and scale_bias != 0.0) else None

    prompt_tensor = torch.tensor([seed_ids], dtype=torch.long, device=device)
    generated = model.generate(
        prompt_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        rep_penalty=rep_penalty,
        rep_window=rep_window,
        penalize_token_ids=pitch_token_ids,
        scale_token_ids=scale_token_ids,
        scale_bias=scale_bias,
    )[0].tolist()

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
    parser = argparse.ArgumentParser(description="Mode B Kademe 1: Scale-anchored composition & studio mastering.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/composer_v2_best.pt"))
    parser.add_argument("--humanizer-ckpt", type=Path, default=Path("checkpoints/humanizer_best.pt"))
    parser.add_argument("--no-humanize", action="store_true", help="Keep Mode B's native velocity & sustain pedal")
    parser.add_argument("--soundfont", type=Path, default=Path("data/soundfonts/SalC5Light2.sf2"))
    parser.add_argument("--prompt-midi", type=Path, default=None)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--key", type=str, default="Dm", help="Tonal anchor & original seed key (e.g. Dm, Am, Cm, C)")
    parser.add_argument("--bpm", type=float, default=72.0)
    parser.add_argument("--scale-bias", type=float, default=1.1, help="Soft logit boost for in-scale pitches (0 disables)")
    parser.add_argument("--max-new-tokens", type=int, default=2600)
    parser.add_argument("--temperature", type=float, default=0.88)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--min-p", type=float, default=0.06)
    parser.add_argument("--rep-penalty", type=float, default=1.06)
    parser.add_argument("--rep-window", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wet-mix", type=float, default=0.18)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/composer_kademe1"))
    args = parser.parse_args()

    out_midi = args.out_dir / "composed.mid"
    dry_wav = args.out_dir / "composed_dry.wav"
    master_wav = args.out_dir / "composed_master.wav"

    compose_piano(
        checkpoint_path=args.checkpoint,
        output_midi=out_midi,
        prompt_midi=args.prompt_midi,
        prompt_tokens=args.prompt_tokens,
        key_name=args.key,
        bpm=args.bpm,
        scale_bias=args.scale_bias,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        rep_penalty=args.rep_penalty,
        rep_window=args.rep_window,
        seed=args.seed,
    )

    midi_to_render = out_midi
    if not args.no_humanize and args.humanizer_ckpt.exists():
        midi_to_render = humanize_midi(out_midi, args.humanizer_ckpt, args.out_dir / "composed_humanized.mid")
        print("Chained Mode B -> Mode A Humanizer!")

    renderer = AcousticPianoRenderer(soundfont_path=args.soundfont)
    renderer.render(midi_to_render, dry_wav)
    master_stats = apply_studio_mastering(dry_wav, master_wav, wet_mix=args.wet_mix)

    print("Symbolic metrics:", json.dumps(evaluate_midi(midi_to_render), indent=2))
    print("Mastering stats:", json.dumps(master_stats, indent=2))
    print(f"Ready to listen: {master_wav}")


if __name__ == "__main__":
    main()