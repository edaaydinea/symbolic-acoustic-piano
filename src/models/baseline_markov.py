import csv
import random
from collections import defaultdict
from pathlib import Path
from symusic import Score
from src.data.tokenizer import build_piano_tokenizer
from src.evaluation.metrics import evaluate_midi
from src.audio_engine.sampler_renderer import AcousticPianoRenderer


class MarkovPianoBaseline:
    """2nd-order Markov chain baseline over TSD piano tokens."""

    def __init__(self, order: int = 2, seed: int = 42) -> None:
        self.order = order
        self.rng = random.Random(seed)
        self.tokenizer = build_piano_tokenizer()
        self.transitions: dict[tuple[int, ...], list[int]] = defaultdict(list)

    def fit_from_maestro(self, maestro_dir: str | Path, max_files: int = 30) -> None:
        maestro_dir = Path(maestro_dir)
        csv_path = maestro_dir / "maestro-v3.0.0.csv"

        train_files = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == "train":
                    train_files.append(maestro_dir / row["midi_filename"])

        for midi_path in train_files[:max_files]:
            tokens = self.tokenizer(Score(str(midi_path)))
            ids = tokens[0].ids if isinstance(tokens, list) else tokens.ids
            for i in range(len(ids) - self.order):
                state = tuple(ids[i : i + self.order])
                self.transitions[state].append(ids[i + self.order])

    def generate(self, num_tokens: int = 1000, output_midi: str | Path = "baseline_out.mid") -> Path:
        state = self.rng.choice(list(self.transitions.keys()))
        generated = list(state)

        for _ in range(num_tokens - self.order):
            candidates = self.transitions.get(state)
            if not candidates:
                state = self.rng.choice(list(self.transitions.keys()))
                candidates = self.transitions[state]
            next_tok = self.rng.choice(candidates)
            generated.append(next_tok)
            state = tuple(generated[-self.order :])

        score = self.tokenizer([generated])
        out_path = Path(output_midi)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        score.dump_midi(str(out_path))
        return out_path
    

    
    
    