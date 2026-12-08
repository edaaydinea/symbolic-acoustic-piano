from pathlib import Path
from miditok import TSD, TokenizerConfig
from symusic import Score


def build_piano_tokenizer() -> TSD:
    """Expressive piano tokenizer preserving velocity, micro-timing, and sustain pedal."""
    config = TokenizerConfig(
        pitch_range=(21, 109),        # Standard 88-key piano (A0 to C8)
        beat_res={(0, 4): 12, (4, 12): 4},
        num_velocities=32,            # Quantize 128 raw velocities -> 32 expressive bins
        use_sustain_pedals=True,      # Capture discrete Pedal On/Off (CC64)
        sustain_pedal_duration=False, # Explicit Pedal On / Pedal Off tokens
        use_programs=False,           # Solo piano only
    )
    return TSD(config)


def roundtrip_midi(midi_path: str | Path, output_path: str | Path) -> dict:
    tokenizer = build_piano_tokenizer()
    score = Score(str(midi_path))
    tokens = tokenizer(score)
    reconstructed = tokenizer(tokens)
    reconstructed.dump_midi(str(output_path))

    if hasattr(tokens, "ids"):
        num_tokens = len(tokens.ids)
    elif isinstance(tokens, list) and len(tokens) > 0:
        first_item = tokens[0]
        if hasattr(first_item, "ids"):
            num_tokens = sum(len(t.ids) for t in tokens)
        elif isinstance(first_item, list):
            num_tokens = sum(len(t) for t in tokens)
        else:
            num_tokens = len(tokens)
    else:
        num_tokens = 0

    return {
        "vocab_size": len(tokenizer),
        "num_tokens": num_tokens,
    }