import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

from src.models.symbolic_transformer import ComposerConfig, SymbolicPianoTransformer


def build_pitch_shift_tables(
    vocab_size: int,
    pitch_vocab: dict[str, int],
    max_shift: int = 5,
) -> list[np.ndarray]:
    """Precompute O(1) token lookup tables for [-max_shift, +max_shift] semitone transposition."""
    p2id = {int(k): int(v) for k, v in pitch_vocab.items()}
    min_p, max_p = min(p2id), max(p2id)
    tables: list[np.ndarray] = []

    for shift in range(-max_shift, max_shift + 1):
        tbl = np.arange(vocab_size, dtype=np.int64)
        for p, tok_id in p2id.items():
            new_p = p + shift
            # Fold out-of-range notes by an octave to preserve harmonic pitch-class
            if new_p < min_p:
                new_p += 12
            elif new_p > max_p:
                new_p -= 12
            if new_p in p2id:
                tbl[tok_id] = p2id[new_p]
        tables.append(tbl)
    return tables


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: torch.device,
    shift_tables: list[np.ndarray] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample contiguous token windows with optional on-the-fly pitch transposition."""
    ix = np.random.randint(0, len(data) - block_size - 1, size=(batch_size,))
    x = np.stack([data[i : i + block_size] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + block_size] for i in ix]).astype(np.int64)

    if shift_tables:
        shifts = np.random.randint(0, len(shift_tables), size=(batch_size,))
        for b_idx, s_idx in enumerate(shifts):
            tbl = shift_tables[s_idx]
            x[b_idx] = tbl[x[b_idx]]
            y[b_idx] = tbl[y[b_idx]]

    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(y).to(device, non_blocking=True),
    )


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_val_loss(
    model: SymbolicPianoTransformer,
    val_data: np.ndarray,
    batch_size: int,
    block_size: int,
    eval_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    losses = []
    for _ in range(eval_batches):
        # Never augment validation data!
        xb, yb = get_batch(val_data, batch_size, block_size, device, shift_tables=None)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _, loss = model(xb, yb)
        losses.append(float(loss.item()))
    model.train()
    mean_loss = float(np.mean(losses))
    return mean_loss, math.exp(min(mean_loss, 20.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Mode B v2 Symbolic Piano Composer.")
    parser.add_argument("--tokens-dir", type=Path, default=Path("data/processed/composer_tokens"))
    parser.add_argument("--save-path", type=Path, default=Path("checkpoints/composer_v2_best.pt"))
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-pitch-shift", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)

    meta = json.loads((args.tokens_dir / "meta.json").read_text(encoding="utf-8"))
    train_data = np.load(args.tokens_dir / "train_tokens.npy", mmap_mode="r")
    val_file = args.tokens_dir / "val_tokens.npy"
    if not val_file.exists():
        val_file = args.tokens_dir / "validation_tokens.npy"
    val_data = np.load(val_file, mmap_mode="r")

    shift_tables = None
    if args.max_pitch_shift > 0 and "pitch_vocab" in meta:
        shift_tables = build_pitch_shift_tables(
            int(meta["vocab_size"]), meta["pitch_vocab"], max_shift=args.max_pitch_shift
        )
        print(f"Pitch transposition augmentation active: +/-{args.max_pitch_shift} semitones ({len(shift_tables)} keys)")

    cfg = ComposerConfig(
        vocab_size=int(meta["vocab_size"]),
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    )
    model = SymbolicPianoTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    eff_tokens_per_step = args.batch_size * args.grad_accum_steps * args.block_size
    print(
        f"Device: {device} | dtype: {amp_dtype} | Params: {n_params:.2f}M | "
        f"Block: {args.block_size} | Tokens/step: {eff_tokens_per_step:,}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_loss = float("inf")
    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    model.train()
    for step in range(1, args.max_steps + 1):
        lr = get_lr(step, args.max_steps, args.warmup_steps, args.lr, args.lr * 0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum_steps):
            xb, yb = get_batch(train_data, args.batch_size, args.block_size, device, shift_tables=shift_tables)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb)
                scaled_loss = loss / args.grad_accum_steps
            scaler.scale(scaled_loss).backward()
            step_loss += float(loss.item()) / args.grad_accum_steps

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % args.eval_interval == 0 or step == 1 or step == args.max_steps:
            val_loss, val_ppl = estimate_val_loss(
                model, val_data, args.batch_size, args.block_size,
                args.eval_batches, device, amp_dtype, use_amp,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"Step {step:04d}/{args.max_steps} | lr={lr:.2e} | "
                f"train_loss={step_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_ppl={val_ppl:.2f} | {elapsed:.1f}s"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": asdict(cfg),
                        "val_loss": val_loss,
                        "val_ppl": val_ppl,
                        "step": step,
                    },
                    args.save_path,
                )
                print(f"  -> Saved best v2 checkpoint (val_ppl={val_ppl:.2f}) to {args.save_path}")


if __name__ == "__main__":
    main()