import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MAESTRO_DIR = ROOT_DIR / "data" / "raw" / "maestro-v3.0.0"
DEFAULT_SOUNDFONT = ROOT_DIR / "data" / "soundfonts" / "SalC5Light2.sf2"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "processed"
DEFAULT_HUMANIZER_CKPT = ROOT_DIR / "checkpoints" / "humanizer_best.pt"
DEFAULT_COMPOSER_CKPT = ROOT_DIR / "checkpoints" / "composer_v2_best.pt"
DEFAULT_COMPOSER_V3_CKPT = ROOT_DIR / "checkpoints" / "composer_v3_emopia.pt"


def _print_result(result: dict[str, Any]) -> None:
    print(json.dumps(result, indent=2))


def _inspect_midi(args: argparse.Namespace) -> None:
    from src.data.midi_validator import inspect_midi

    _print_result(inspect_midi(args.midi))


def _roundtrip_midi(args: argparse.Namespace) -> None:
    from src.data.tokenizer import roundtrip_midi

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = roundtrip_midi(args.midi, args.output)
    _print_result({**result, "output_midi": str(args.output)})


def _evaluate_midi(args: argparse.Namespace) -> None:
    from src.evaluation.metrics import evaluate_midi

    _print_result(evaluate_midi(args.midi))


def _render_midi(args: argparse.Namespace) -> None:
    from src.audio_engine.sampler_renderer import AcousticPianoRenderer

    renderer = AcousticPianoRenderer(
        soundfont_path=args.soundfont,
        sample_rate=args.sample_rate,
        gain=args.gain,
    )
    result = renderer.render(
        midi_path=args.midi,
        output_wav_path=args.output,
        target_peak_dbfs=args.target_peak_dbfs,
    )
    _print_result({**result, "output_wav": str(args.output)})


def _master_wav(args: argparse.Namespace) -> None:
    from src.audio_engine.post_fx import apply_studio_mastering

    result = apply_studio_mastering(
        input_wav=args.wav,
        output_wav=args.output,
        wet_mix=args.wet_mix,
        target_peak_dbfs=args.target_peak_dbfs,
        ir_path=args.ir_path,
    )
    _print_result({**result, "output_wav": str(args.output)})


def _generate_baseline(args: argparse.Namespace) -> None:
    from src.models.baseline_markov import MarkovPianoBaseline

    model = MarkovPianoBaseline(seed=args.seed)
    model.fit_from_maestro(args.maestro_dir, max_files=args.max_files)
    output = model.generate(
        num_tokens=args.num_tokens,
        output_midi=args.output,
    )
    _print_result({"output_midi": str(output)})


def _first_validation_midi(maestro_dir: Path) -> Path:
    csv_path = maestro_dir / "maestro-v3.0.0.csv"
    with csv_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["split"] == "validation":
                midi_path = maestro_dir / row["midi_filename"]
                if midi_path.is_file():
                    return midi_path
                raise FileNotFoundError(f"Validation MIDI not found: {midi_path}")
    raise ValueError(f"No validation MIDI is listed in {csv_path}")


def _print_metric_comparison(
    validation_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
    validation_name: str,
) -> None:
    metric_names = list(
        dict.fromkeys((*validation_metrics.keys(), *baseline_metrics.keys()))
    )
    metric_width = max(len("Metric"), *(len(name) for name in metric_names))
    validation_width = max(len(validation_name), len("MAESTRO validation"))
    baseline_width = len("baseline_out.mid")
    header = (
        f"{'Metric':<{metric_width}}  "
        f"{'MAESTRO validation':<{validation_width}}  "
        f"{'baseline_out.mid':<{baseline_width}}"
    )
    print(header)
    print("-" * len(header))
    for metric in metric_names:
        validation_value = validation_metrics.get(metric)
        baseline_value = baseline_metrics.get(metric)
        print(
            f"{metric:<{metric_width}}  "
            f"{str(validation_value) if validation_value is not None else '-':<{validation_width}}  "
            f"{str(baseline_value) if baseline_value is not None else '-':<{baseline_width}}"
        )


def _run_baseline_demo(args: argparse.Namespace) -> None:
    from src.audio_engine.sampler_renderer import AcousticPianoRenderer
    from src.evaluation.metrics import evaluate_midi
    from src.models.baseline_markov import MarkovPianoBaseline

    validation_midi = args.validation_midi or _first_validation_midi(args.maestro_dir)
    model = MarkovPianoBaseline(seed=args.seed)
    model.fit_from_maestro(args.maestro_dir, max_files=args.max_files)
    baseline_midi = model.generate(
        num_tokens=args.num_tokens,
        output_midi=args.output,
    )

    renderer = AcousticPianoRenderer(
        soundfont_path=args.soundfont,
        sample_rate=args.sample_rate,
        gain=args.gain,
    )
    rendered_wav = args.wav_output
    renderer.render(
        midi_path=baseline_midi,
        output_wav_path=rendered_wav,
        target_peak_dbfs=args.target_peak_dbfs,
    )

    print(f"Generated MIDI: {baseline_midi}")
    print(f"Rendered WAV: {rendered_wav}")
    print(f"Validation track: {validation_midi}")
    _print_metric_comparison(
        evaluate_midi(validation_midi),
        evaluate_midi(baseline_midi),
        validation_midi.name,
    )


def _run_humanize(args: argparse.Namespace) -> None:
    """Mode A: Flat MIDI -> Expressive Humanizer -> Yamaha C5 + Pure DSP Master."""
    from src.audio_engine.post_fx import apply_studio_mastering
    from src.audio_engine.sampler_renderer import AcousticPianoRenderer
    from src.evaluation.metrics import evaluate_midi
    from src.models.humanize_midi import humanize_midi, strip_midi_expression

    args.out_dir.mkdir(parents=True, exist_ok=True)
    input_midi = args.midi
    if args.strip_input:
        input_midi = strip_midi_expression(args.midi, args.out_dir / "A_dead_flat.mid")

    humanized_midi = humanize_midi(
        input_midi, args.checkpoint, args.out_dir / "B_ai_humanized.mid"
    )

    renderer = AcousticPianoRenderer(
        soundfont_path=args.soundfont,
        sample_rate=args.sample_rate,
        gain=args.gain,
    )
    if args.strip_input:
        renderer.render(input_midi, args.out_dir / "A_dead_flat.wav", args.target_peak_dbfs)

    dry_wav = args.out_dir / "B_ai_humanized.wav"
    master_wav = args.out_dir / "C_studio_master.wav"
    renderer.render(humanized_midi, dry_wav, args.target_peak_dbfs)
    master_stats = apply_studio_mastering(
        dry_wav, master_wav, wet_mix=args.wet_mix, target_peak_dbfs=args.target_peak_dbfs
    )

    _print_result(
        {
            "mode": "A_expressive_humanizer",
            "humanized_midi": str(humanized_midi),
            "studio_master_wav": str(master_wav),
            "symbolic_metrics": evaluate_midi(humanized_midi),
            "mastering_stats": master_stats,
        }
    )


def _run_compose(args: argparse.Namespace) -> None:
    """Mode B: Symbolic Transformer (+ optional Mode A) -> Yamaha C5 + Pure DSP Master."""
    from src.audio_engine.post_fx import apply_studio_mastering
    from src.audio_engine.sampler_renderer import AcousticPianoRenderer
    from src.evaluation.metrics import evaluate_midi
    from src.models.compose_midi import compose_piano
    from src.models.humanize_midi import humanize_midi

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_midi = args.out_dir / "composed.mid"
    dry_wav = args.out_dir / "composed_dry.wav"
    master_wav = args.out_dir / "composed_master.wav"

    compose_piano(
        checkpoint_path=args.checkpoint,
        output_midi=raw_midi,
        prompt_midi=args.prompt_midi,
        prompt_tokens=args.prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
    )

    midi_to_render = raw_midi
    chained_humanizer = False
    if not args.no_humanize and args.humanizer_ckpt.exists():
        midi_to_render = humanize_midi(
            raw_midi, args.humanizer_ckpt, args.out_dir / "composed_humanized.mid"
        )
        chained_humanizer = True

    renderer = AcousticPianoRenderer(
        soundfont_path=args.soundfont,
        sample_rate=args.sample_rate,
        gain=args.gain,
    )
    renderer.render(midi_to_render, dry_wav, args.target_peak_dbfs)
    master_stats = apply_studio_mastering(
        dry_wav, master_wav, wet_mix=args.wet_mix, target_peak_dbfs=args.target_peak_dbfs
    )

    _print_result(
        {
            "mode": "B_symbolic_composer",
            "chained_humanizer": chained_humanizer,
            "rendered_midi": str(midi_to_render),
            "studio_master_wav": str(master_wav),
            "symbolic_metrics": evaluate_midi(midi_to_render),
            "mastering_stats": master_stats,
        }
    )

def _run_compose_v3(args: argparse.Namespace) -> None:
    """Mode B v3: Zero-Seed RoPE + EMOPIA Directed Composition -> Mode A -> Yamaha C5 + DSP."""
    from src.audio_engine.post_fx import apply_studio_mastering
    from src.audio_engine.sampler_renderer import AcousticPianoRenderer
    from src.evaluation.metrics import evaluate_midi
    from src.models.compose_v3 import compose_zero_seed_v3
    from src.models.humanize_midi import humanize_midi

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_midi = args.out_dir / f"v3_{args.mood}_raw.mid"
    dry_wav = args.out_dir / f"v3_{args.mood}_dry.wav"
    master_wav = args.out_dir / f"v3_{args.mood}_master.wav"

    compose_zero_seed_v3(
        checkpoint_path=args.checkpoint,
        output_midi=raw_midi,
        mood=args.mood,
        chunk_tokens=args.chunk_tokens,
        num_chunks=args.num_chunks,
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        rep_penalty=args.rep_penalty,
        pitch_ngram_max_repeats=args.pitch_ngram_max_repeats,
        pitch_ngram_penalty=args.pitch_ngram_penalty,
        seed=args.seed,
    )

    midi_to_render = raw_midi
    chained_humanizer = False
    if not args.no_humanize and args.humanizer_ckpt.exists():
        midi_to_render = humanize_midi(
            raw_midi, args.humanizer_ckpt, args.out_dir / f"v3_{args.mood}_humanized.mid"
        )
        chained_humanizer = True

    renderer = AcousticPianoRenderer(
        soundfont_path=args.soundfont,
        sample_rate=args.sample_rate,
        gain=args.gain,
    )
    renderer.render(midi_to_render, dry_wav, args.target_peak_dbfs)
    master_stats = apply_studio_mastering(
        dry_wav, master_wav, wet_mix=args.wet_mix, target_peak_dbfs=args.target_peak_dbfs
    )

    _print_result(
        {
            "mode": "B_v3_zero_seed_emotional_composer",
            "mood": args.mood,
            "chained_humanizer": chained_humanizer,
            "rendered_midi": str(midi_to_render),
            "studio_master_wav": str(master_wav),
            "symbolic_metrics": evaluate_midi(midi_to_render),
            "mastering_stats": master_stats,
        }
    )

def _run_resynthesize(args: argparse.Namespace) -> None:
    """Mode C: Solo Piano Audio -> AMT -> Denoiser -> Yamaha C5 + Pure DSP Master."""
    from src.audio_engine.post_fx import apply_studio_mastering
    from src.audio_engine.sampler_renderer import AcousticPianoRenderer
    from src.data.midi_denoiser import denoise_transcribed_midi
    from src.evaluation.metrics import evaluate_midi
    from src.models.humanize_midi import humanize_midi
    from src.models.resynthesize_audio import transcribe_audio_to_midi

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_midi = args.out_dir / "01_raw_transcribed.mid"
    clean_midi = args.out_dir / "02_denoised.mid"
    dry_wav = args.out_dir / "03_acoustic_dry.wav"
    master_wav = args.out_dir / "04_studio_master.wav"

    transcribe_audio_to_midi(args.audio, raw_midi)
    denoise_stats = denoise_transcribed_midi(
        raw_midi,
        clean_midi,
        min_duration_sec=args.min_duration_ms / 1000.0,
        min_velocity=args.min_velocity,
    )

    midi_to_render = clean_midi
    if args.rehumanize:
        midi_to_render = humanize_midi(
            clean_midi, args.humanizer_ckpt, args.out_dir / "02b_rehumanized.mid"
        )

    renderer = AcousticPianoRenderer(
        soundfont_path=args.soundfont,
        sample_rate=args.sample_rate,
        gain=args.gain,
    )
    renderer.render(midi_to_render, dry_wav, args.target_peak_dbfs)
    master_stats = apply_studio_mastering(
        dry_wav, master_wav, wet_mix=args.wet_mix, target_peak_dbfs=args.target_peak_dbfs
    )

    _print_result(
        {
            "mode": "C_audio_resynthesis",
            "rehumanized": args.rehumanize,
            "denoiser_stats": denoise_stats,
            "rendered_midi": str(midi_to_render),
            "studio_master_wav": str(master_wav),
            "symbolic_metrics": evaluate_midi(midi_to_render),
            "mastering_stats": master_stats,
        }
    )


def _run_pipeline(args: argparse.Namespace) -> None:
    from src.audio_engine.sampler_renderer import AcousticPianoRenderer
    from src.data.midi_validator import inspect_midi
    from src.data.tokenizer import roundtrip_midi
    from src.evaluation.metrics import evaluate_midi

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reconstructed_midi = args.output_dir / "roundtrip.mid"
    output_wav = args.output_dir / "rendered.wav"

    roundtrip_stats = roundtrip_midi(args.midi, reconstructed_midi)
    renderer = AcousticPianoRenderer(
        soundfont_path=args.soundfont,
        sample_rate=args.sample_rate,
        gain=args.gain,
    )
    render_stats = renderer.render(
        midi_path=reconstructed_midi,
        output_wav_path=output_wav,
        target_peak_dbfs=args.target_peak_dbfs,
    )
    _print_result(
        {
            "inspection": inspect_midi(args.midi),
            "roundtrip": {
                **roundtrip_stats,
                "output_midi": str(reconstructed_midi),
            },
            "evaluation": evaluate_midi(reconstructed_midi),
            "render": {**render_stats, "output_wav": str(output_wav)},
        }
    )


def _add_render_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--soundfont", type=Path, default=DEFAULT_SOUNDFONT)
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--gain", type=float, default=0.6)
    parser.add_argument("--target-peak-dbfs", type=float, default=-1.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Symbolic-to-Acoustic Piano Studio (Zero-AI Acoustic Rendering + Modes A/B/C)."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser("inspect", help="Inspect a MIDI file.")
    inspect_parser.add_argument("midi", type=Path)
    inspect_parser.set_defaults(run=_inspect_midi)

    roundtrip_parser = commands.add_parser(
        "roundtrip", help="Tokenize and reconstruct a MIDI file."
    )
    roundtrip_parser.add_argument("midi", type=Path)
    roundtrip_parser.add_argument("output", type=Path)
    roundtrip_parser.set_defaults(run=_roundtrip_midi)

    evaluate_parser = commands.add_parser("evaluate", help="Evaluate a MIDI file.")
    evaluate_parser.add_argument("midi", type=Path)
    evaluate_parser.set_defaults(run=_evaluate_midi)

    render_parser = commands.add_parser(
        "render", help="Render a MIDI file to dry WAV with FluidSynth."
    )
    render_parser.add_argument("midi", type=Path)
    render_parser.add_argument("output", type=Path)
    _add_render_options(render_parser)
    render_parser.set_defaults(run=_render_midi)

    master_parser = commands.add_parser(
        "master", help="Apply Pure DSP concert-hall convolution & mastering to a WAV file."
    )
    master_parser.add_argument("wav", type=Path)
    master_parser.add_argument("output", type=Path)
    master_parser.add_argument("--wet-mix", type=float, default=0.20)
    master_parser.add_argument("--target-peak-dbfs", type=float, default=-1.0)
    master_parser.add_argument("--ir-path", type=Path, default=None)
    master_parser.set_defaults(run=_master_wav)

    humanize_parser = commands.add_parser(
        "humanize", help="Mode A: Predict velocity & sustain pedal for a flat MIDI and master to WAV."
    )
    humanize_parser.add_argument("midi", type=Path)
    humanize_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HUMANIZER_CKPT)
    humanize_parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "mode_a_out")
    humanize_parser.add_argument("--strip-input", action="store_true")
    humanize_parser.add_argument("--wet-mix", type=float, default=0.18)
    _add_render_options(humanize_parser)
    humanize_parser.set_defaults(run=_run_humanize)

    compose_parser = commands.add_parser(
        "compose", help="Mode B: Compose/vary piano MIDI with Symbolic Transformer and master to WAV."
    )
    compose_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_COMPOSER_CKPT)
    compose_parser.add_argument("--humanizer-ckpt", type=Path, default=DEFAULT_HUMANIZER_CKPT)
    compose_parser.add_argument("--no-humanize", action="store_true")
    compose_parser.add_argument("--prompt-midi", type=Path, default=None)
    compose_parser.add_argument("--prompt-tokens", type=int, default=256)
    compose_parser.add_argument("--max-new-tokens", type=int, default=1800)
    compose_parser.add_argument("--temperature", type=float, default=0.88)
    compose_parser.add_argument("--top-p", type=float, default=0.90)
    compose_parser.add_argument("--seed", type=int, default=42)
    compose_parser.add_argument("--wet-mix", type=float, default=0.18)
    compose_parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "mode_b_out")
    _add_render_options(compose_parser)
    compose_parser.set_defaults(run=_run_compose)
    
    compose_v3_parser = commands.add_parser(
        "compose-v3",
        help="Mode B v3: Zero-seed directed emotional composition (RoPE + EMOPIA) and studio mastering.",
    )
    compose_v3_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_COMPOSER_V3_CKPT)
    compose_v3_parser.add_argument("--humanizer-ckpt", type=Path, default=DEFAULT_HUMANIZER_CKPT)
    compose_v3_parser.add_argument("--no-humanize", action="store_true")
    compose_v3_parser.add_argument("--mood", choices=["Q1", "Q2", "Q3", "Q4", "NONE"], default="Q3")
    compose_v3_parser.add_argument("--num-chunks", type=int, default=16)
    compose_v3_parser.add_argument("--chunk-tokens", type=int, default=160)
    compose_v3_parser.add_argument("--temperature", type=float, default=0.92)
    compose_v3_parser.add_argument("--top-p", type=float, default=0.92)
    compose_v3_parser.add_argument("--min-p", type=float, default=0.05)
    compose_v3_parser.add_argument("--rep-penalty", type=float, default=1.05)
    compose_v3_parser.add_argument("--pitch-ngram-max-repeats", type=int, default=2)
    compose_v3_parser.add_argument("--pitch-ngram-penalty", type=float, default=2.0)
    compose_v3_parser.add_argument("--seed", type=int, default=42)
    compose_v3_parser.add_argument("--wet-mix", type=float, default=0.18)
    compose_v3_parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "mode_b_v3_out")
    _add_render_options(compose_v3_parser)
    compose_v3_parser.set_defaults(run=_run_compose_v3)

    resynth_parser = commands.add_parser(
        "resynthesize", help="Mode C: Transcribe solo piano audio (.mp3/.wav), denoise, and master to acoustic WAV."
    )
    resynth_parser.add_argument("audio", type=Path)
    resynth_parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "mode_c_out")
    resynth_parser.add_argument("--rehumanize", action="store_true")
    resynth_parser.add_argument("--humanizer-ckpt", type=Path, default=DEFAULT_HUMANIZER_CKPT)
    resynth_parser.add_argument("--min-duration-ms", type=float, default=45.0)
    resynth_parser.add_argument("--min-velocity", type=int, default=18)
    resynth_parser.add_argument("--wet-mix", type=float, default=0.20)
    _add_render_options(resynth_parser)
    resynth_parser.set_defaults(run=_run_resynthesize)

    baseline_parser = commands.add_parser(
        "baseline", help="Train the Markov baseline and generate a MIDI file."
    )
    baseline_parser.add_argument("--maestro-dir", type=Path, default=DEFAULT_MAESTRO_DIR)
    baseline_parser.add_argument("--max-files", type=int, default=30)
    baseline_parser.add_argument("--num-tokens", type=int, default=1000)
    baseline_parser.add_argument("--seed", type=int, default=42)
    baseline_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "baseline_out.mid")
    baseline_parser.set_defaults(run=_generate_baseline)

    demo_parser = commands.add_parser(
        "baseline-demo",
        help="Train, generate, render, and compare against a MAESTRO validation track.",
    )
    demo_parser.add_argument("--maestro-dir", type=Path, default=DEFAULT_MAESTRO_DIR)
    demo_parser.add_argument("--validation-midi", type=Path)
    demo_parser.add_argument("--max-files", type=int, default=30)
    demo_parser.add_argument("--num-tokens", type=int, default=1000)
    demo_parser.add_argument("--seed", type=int, default=42)
    demo_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "baseline_out.mid")
    demo_parser.add_argument("--wav-output", type=Path, default=DEFAULT_OUTPUT_DIR / "baseline_out.wav")
    _add_render_options(demo_parser)
    demo_parser.set_defaults(run=_run_baseline_demo)

    pipeline_parser = commands.add_parser(
        "pipeline",
        help="Inspect, round-trip, evaluate, and render a MIDI file.",
    )
    pipeline_parser.add_argument("midi", type=Path)
    pipeline_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    _add_render_options(pipeline_parser)
    pipeline_parser.set_defaults(run=_run_pipeline)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run: Callable[[argparse.Namespace], None] = args.run
    run(args)


if __name__ == "__main__":
    main()