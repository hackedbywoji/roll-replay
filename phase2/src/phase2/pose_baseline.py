"""Experiment 0 — pose-MLP baseline (phase2-plan.md §3).

A small MLP on the 102 pose numbers (2 athletes x 17 keypoints x [x, y, c]).
Mirrors the paper's approach (poses as input, not pixels): it trains in
minutes on CPU and tells us what the poses alone are worth. The image model
must beat it to justify its existence.

Run from phase2/:
    PYTHONPATH=src python -m phase2.pose_baseline \
        --annotations /path/to/annotations.json \
        --split-config configs/split.yaml --out-dir runs/pose_baseline
"""

import argparse
import json
import os
import time

import torch
from sklearn.metrics import accuracy_score
from torch import nn
from torch.utils.data import DataLoader

from .data import (
    CLASSES,
    POSE_DIM,
    PoseDataset,
    class_weights,
    fit_pose_scaler,
    load_annotations,
    load_split,
    split_entries,
)
from .evaluate import legacy_macro_f1, macro_f1_metrics
from .utils import get_device, seed_all


class PoseMLP(nn.Module):
    """102 -> 256 -> 128 -> 18, ReLU, dropout 0.3."""

    def __init__(self, input_dim: int = POSE_DIM, num_classes: int = len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def _predict(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for feats, target, _ in loader:
            logits = model(feats.to(device))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(target.tolist())
    return labels, preds


def train_pose_baseline(args) -> dict:
    seed_all(args.seed)
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    entries = load_annotations(args.annotations)
    stream_to_split = load_split(args.split_config)
    splits = split_entries(entries, stream_to_split)
    train_entries = splits["train"]
    val_entries = splits["validation"]
    print(
        f"train={len(train_entries)} val={len(val_entries)} "
        f"test={len(splits['test'])} (test untouched)"
    )

    mean, std = fit_pose_scaler(train_entries)
    train_ds = PoseDataset(train_entries, mean, std)
    val_ds = PoseDataset(val_entries, mean, std)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = PoseMLP().to(device)
    weights = class_weights(train_entries).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=args.label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    mlflow = None
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment("bjj-position-pose-mlp")
        mlflow.start_run()
        mlflow.log_params(
            {
                "model": "pose_mlp",
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "label_smoothing": args.label_smoothing,
                "seed": args.seed,
                "train_size": len(train_entries),
                "val_size": len(val_entries),
            }
        )

    best_f1 = -1.0
    best_epoch = -1
    patience_left = args.patience
    history = []
    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            total_loss, n_batches = 0.0, 0
            for feats, target, _ in train_loader:
                feats, target = feats.to(device), target.to(device)
                optimizer.zero_grad()
                loss = criterion(model(feats), target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1
            scheduler.step()

            labels, preds = _predict(model, val_loader, device)
            acc = accuracy_score(labels, preds)
            m = macro_f1_metrics(labels, preds)
            # Early stopping / selection on macro_f1_present (v4 step 0).
            f1 = m["macro_f1_present"]
            row = {
                "epoch": epoch, "train_loss": total_loss / max(n_batches, 1),
                "val_accuracy": acc,
                "val_macro_f1_present": f1,
                "val_macro_f1_all18": m["macro_f1_all18"],
                "val_sink_rate": m["sink_rate"],
                # legacy union-of-labels macro-F1 (v1-v3 comparable)
                "val_macro_f1": legacy_macro_f1(labels, preds),
            }
            history.append(row)
            print(
                f"epoch {epoch:2d} loss {row['train_loss']:.4f} "
                f"val acc {acc:.4f} macro-F1 present {f1:.4f} "
                f"all18 {m['macro_f1_all18']:.4f} sink {m['sink_rate']:.3f} "
                f"({time.time() - t0:.0f}s)"
            )
            if mlflow is not None:
                mlflow.log_metrics(
                    {k: v for k, v in row.items() if k != "epoch"}, step=epoch
                )
            if f1 > best_f1:
                best_f1, best_epoch = f1, epoch
                patience_left = args.patience
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": {"model": {"name": "pose_mlp"}},
                        "scaler": {"mean": mean.tolist(), "std": std.tolist()},
                        "best_macro_f1": best_f1,
                        "best_epoch": best_epoch,
                        "selection_metric": "macro_f1_present",
                    },
                    os.path.join(args.out_dir, "best.pt"),
                )
            else:
                patience_left -= 1
                if patience_left <= 0:
                    print(f"early stopping at epoch {epoch}")
                    break
    finally:
        if mlflow is not None:
            mlflow.end_run()

    report = {
        "model": "pose_mlp",
        "best_epoch": best_epoch,
        "selection_metric": "macro_f1_present",
        "val_macro_f1_present": best_f1,
        "val_metrics_best": {
            k: history[best_epoch - 1][k]
            for k in ("val_macro_f1_all18", "val_sink_rate", "val_macro_f1")
        } if best_epoch > 0 else None,
        "val_accuracy": history[best_epoch - 1]["val_accuracy"]
        if best_epoch > 0
        else None,
        "history": history,
        "train_size": len(train_entries),
        "val_size": len(val_entries),
    }
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(
        f"BEST val macro-F1 present {best_f1:.4f} "
        f"(acc {report['val_accuracy']:.4f}) at epoch {best_epoch}"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Pose-MLP baseline (Exp. 0)")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--split-config", default="configs/split.yaml")
    parser.add_argument("--out-dir", default="runs/pose_baseline")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--mlflow-uri", default="sqlite:///./mlruns/mlflow.db")
    args = parser.parse_args()
    train_pose_baseline(args)


if __name__ == "__main__":
    main()
