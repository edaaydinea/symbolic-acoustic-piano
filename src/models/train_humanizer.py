import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.humanizer_dataset import HumanizerDataset, load_maestro_splits
from src.models.expressive_humanizer import ExpressiveHumanizer


def compute_pedal_metrics(preds: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    f1s = []
    for cls in range(3):
        tp = np.sum((preds == cls) & (targets == cls))
        fp = np.sum((preds == cls) & (targets != cls))
        fn = np.sum((preds != cls) & (targets == cls))
        denom = 2 * tp + fp + fn
        f1s.append(float(2 * tp / denom) if denom > 0 else 0.0)
    return {
        "macro_f1": round(float(np.mean(f1s)), 4),
        "f1_up": round(f1s[0], 4),
        "f1_hold": round(f1s[1], 4),
        "f1_repedal": round(f1s[2], 4),
    }


def compute_class_weights(dataset: HumanizerDataset) -> torch.Tensor:
    counts = np.zeros(3, dtype=np.float64)
    for piece in dataset.pieces:
        counts += np.bincount(piece["pedal"], minlength=3)
    # Inverse sqrt frequency: balances classes without exploding rare-class false positives
    weights = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    vel_loss_fn: nn.Module,
    pedal_loss_fn: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    vel_abs_err = 0.0
    total_notes = 0
    all_preds, all_targets = [], []

    for batch in loader:
        pitch = batch["pitch"].to(device, non_blocking=True)
        cont = batch["cont"].to(device, non_blocking=True)
        vel_true = batch["velocity"].to(device, non_blocking=True)
        pedal_true = batch["pedal"].to(device, non_blocking=True)

        vel_pred, pedal_logits = model(pitch, cont)
        loss_v = vel_loss_fn(vel_pred, vel_true)
        loss_p = pedal_loss_fn(pedal_logits.reshape(-1, 3), pedal_true.reshape(-1))
        total_loss += float((10.0 * loss_v + loss_p).item()) * pitch.size(0)

        vel_abs_err += float(torch.abs(vel_pred - vel_true).sum().item()) * 127.0
        total_notes += pitch.numel()

        all_preds.append(pedal_logits.argmax(dim=-1).cpu().numpy().ravel())
        all_targets.append(pedal_true.cpu().numpy().ravel())

    pedal_metrics = compute_pedal_metrics(
        np.concatenate(all_preds), np.concatenate(all_targets)
    )
    return {
        "val_loss": round(total_loss / len(loader.dataset), 4),
        "vel_mae_midi": round(vel_abs_err / total_notes, 2),
        **pedal_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maestro-dir", type=Path, default=Path("data/raw/maestro-v3.0.0"))
    parser.add_argument("--max-train-files", type=int, default=150)
    parser.add_argument("--max-val-files", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-path", type=Path, default=Path("checkpoints/humanizer_best.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Using device: {device} | AMP fp16: {use_amp}")

    splits = load_maestro_splits(args.maestro_dir)
    train_ds = HumanizerDataset(splits["train"][: args.max_train_files], seq_len=256, stride=128)
    val_ds = HumanizerDataset(splits["validation"][: args.max_val_files], seq_len=256, stride=256)
    print(f"Windows -> train: {len(train_ds)}, val: {len(val_ds)}")

    # Dumb Baseline check on validation set (mean train velocity + always HOLD pedal)
    train_mean_vel = float(np.mean([p["velocity"].mean() for p in train_ds.pieces]))
    val_vels = np.concatenate([p["velocity"] for p in val_ds.pieces])
    val_pedals = np.concatenate([p["pedal"] for p in val_ds.pieces])
    base_vel_mae = float(np.mean(np.abs(val_vels - train_mean_vel)) * 127.0)
    base_pedal = compute_pedal_metrics(np.ones_like(val_pedals), val_pedals)
    print(f"[Dumb Baseline] vel_mae_midi={base_vel_mae:.2f} | {base_pedal}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=use_amp)

    class_weights = compute_class_weights(train_ds).to(device)
    print("Pedal class weights (UP, HOLD, RE-PEDAL):", [round(w, 3) for w in class_weights.tolist()])

    model = ExpressiveHumanizer().to(device)
    vel_loss_fn = nn.SmoothL1Loss(beta=0.05)
    pedal_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    args.save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            pitch = batch["pitch"].to(device, non_blocking=True)
            cont = batch["cont"].to(device, non_blocking=True)
            vel_true = batch["velocity"].to(device, non_blocking=True)
            pedal_true = batch["pedal"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                vel_pred, pedal_logits = model(pitch, cont)
                loss_v = vel_loss_fn(vel_pred, vel_true)
                loss_p = pedal_loss_fn(pedal_logits.reshape(-1, 3), pedal_true.reshape(-1))
                loss = 10.0 * loss_v + loss_p

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * pitch.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        val_metrics = evaluate(model, val_loader, vel_loss_fn, pedal_loss_fn, device)
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | {val_metrics}")

        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            torch.save(model.state_dict(), args.save_path)
            print(f"  -> Saved new best checkpoint to {args.save_path}")


if __name__ == "__main__":
    main()