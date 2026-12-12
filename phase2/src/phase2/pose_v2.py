"""Pose-MLP v2 training (v4 plan, step 1). Pose-only, CPU-friendly.

View-normalised pose features (``data.normalized_pose_features``) with
pose-space augmentation on train (``data.augment_pose``: athlete swap,
flip, view affine, jitter, keypoint/athlete dropout), a ``PoseMLPv2``
classifier, class-weighted CE with label smoothing (no focal), AdamW and
a cosine schedule. Early stopping and checkpoint selection on validation
``macro_f1_present``; ``macro_f1_all18`` and ``sink_rate`` are logged
every epoch (stdout, history and MLflow). Test is never touched.

Run from phase2/:
    PYTHONPATH=src python -m phase2.pose_v2 \\
        --config configs/train_pose_mlp_v2.yaml \\
        --annotations /path/to/annotations.json --out-dir runs/pose_mlp_v2
"""

import argparse
import json
import os
import time

import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from .data import (
    CLASSES,
    PoseV2Dataset,
    class_weights,
    load_annotations,
    load_split,
    pose_v2_worker_init_fn,
    split_entries,
    symmetric_class_weights,
)
from .evaluate import (
    classification_report_text,
    confusion_matrix_png,
    legacy_macro_f1,
    macro_f1_metrics,
    rounded_metrics,
)
from .model import build_pose_mlp_v2
from .utils import get_device, seed_all

SELECTION_METRIC = "macro_f1_present"


def _predict(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for feats, target, _ in loader:
            logits = model(feats.to(device))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(target.tolist())
    return labels, preds


def _loss_weights(train_entries, cfg):
    """Inverse-frequency weights; swap-symmetrised when the athlete swap
    augmentation is on (each of X1/X2 then sees (n1 + n2) / 2 examples)."""
    if not cfg["training"].get("class_weighted_loss", True):
        return None
    swap_p = (cfg["data"].get("augment") or {}).get("swap_p", 0.0)
    if swap_p > 0:
        return symmetric_class_weights(train_entries)
    return class_weights(train_entries)


def _flat_params(cfg) -> dict:
    flat = {}
    for section, values in cfg.items():
        if isinstance(values, dict):
            for k, v in values.items():
                flat[f"{section}.{k}"] = (
                    json.dumps(v, sort_keys=True)
                    if isinstance(v, (dict, list)) else v
                )
        else:
            flat[section] = values
    return flat


def train_pose_v2(args) -> dict:
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if (cfg["training"].get("focal_loss") or {}).get("enabled", False):
        raise ValueError("pose v2 uses weighted CE only; disable focal_loss")
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    tr = cfg["training"]
    seed_all(tr.get("seed", 42))
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    entries = load_annotations(args.annotations)
    splits = split_entries(entries, load_split(args.split_config))
    train_entries, val_entries = splits["train"], splits["validation"]
    print(
        f"train={len(train_entries)} val={len(val_entries)} "
        f"test={len(splits.get('test', []))} (test untouched)"
    )

    angles = cfg["data"].get("angles", True)
    augment = cfg["data"].get("augment")
    train_ds = PoseV2Dataset(
        train_entries, augment=bool(augment), angles=angles,
        augment_params=augment, seed=tr.get("seed", 42),
    )
    val_ds = PoseV2Dataset(val_entries, augment=False, angles=angles)
    batch_size = cfg["data"].get("batch_size", 512)
    num_workers = cfg["data"].get("num_workers", 0)
    gen = torch.Generator().manual_seed(tr.get("seed", 42))
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=gen,
        num_workers=num_workers, worker_init_fn=pose_v2_worker_init_fn,
    )
    val_loader = DataLoader(val_ds, batch_size=2048, shuffle=False)

    model = build_pose_mlp_v2(cfg).to(device)
    weights = _loss_weights(train_entries, cfg)
    criterion = nn.CrossEntropyLoss(
        weight=None if weights is None else weights.to(device),
        label_smoothing=tr.get("label_smoothing", 0.1),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"]
    )
    epochs = tr["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    patience = tr.get("patience", epochs)

    mlflow = None
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment(
            cfg["logging"].get("mlflow_experiment", "bjj-position-pose-mlp-v2")
        )
        mlflow.start_run(run_name="pose_mlp_v2")
        mlflow.log_params(
            {**_flat_params(cfg), "train_size": len(train_entries),
             "val_size": len(val_entries)}
        )

    best_f1, best_epoch, patience_left = -1.0, -1, patience
    best_path = os.path.join(args.out_dir, "best.pt")
    history = []
    try:
        for epoch in range(1, epochs + 1):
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
            m = macro_f1_metrics(labels, preds)
            row = {
                "epoch": epoch,
                "train_loss": total_loss / max(n_batches, 1),
                "val_accuracy": accuracy_score(labels, preds),
                "val_macro_f1_present": m["macro_f1_present"],
                "val_macro_f1_all18": m["macro_f1_all18"],
                "val_sink_rate": m["sink_rate"],
                "val_macro_f1": legacy_macro_f1(labels, preds),
            }
            history.append(row)
            print(
                f"epoch {epoch:2d} loss {row['train_loss']:.4f} "
                f"val acc {row['val_accuracy']:.4f} "
                f"macro-F1 present {m['macro_f1_present']:.4f} "
                f"all18 {m['macro_f1_all18']:.4f} sink {m['sink_rate']:.3f} "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
            if mlflow is not None:
                mlflow.log_metrics(
                    {k: v for k, v in row.items() if k != "epoch"}, step=epoch
                )
            ckpt = {
                "model_state": model.state_dict(),
                "config": cfg,
                "epoch": epoch,
                "selection_metric": SELECTION_METRIC,
            }
            if m[SELECTION_METRIC] > best_f1:
                best_f1, best_epoch = m[SELECTION_METRIC], epoch
                patience_left = patience
                torch.save(
                    {**ckpt, "best_macro_f1": best_f1, "best_epoch": epoch},
                    best_path,
                )
            else:
                patience_left -= 1
            torch.save(
                {**ckpt, "best_macro_f1": best_f1, "best_epoch": best_epoch},
                os.path.join(args.out_dir, "last.pt"),
            )
            if patience_left <= 0:
                print(f"early stopping at epoch {epoch}")
                break
    finally:
        if mlflow is not None:
            mlflow.end_run()

    model.load_state_dict(
        torch.load(best_path, map_location=device, weights_only=False)[
            "model_state"
        ]
    )
    labels, preds = _predict(model, val_loader, device)
    best_metrics = rounded_metrics(labels, preds)
    per_class = f1_score(
        labels, preds, labels=list(range(len(CLASSES))), average=None,
        zero_division=0,
    )
    present = sorted(set(labels))
    report_path = os.path.join(args.out_dir, "val_classification_report.txt")
    with open(report_path, "w") as f:
        f.write(classification_report_text(labels, preds))
    confusion_matrix_png(
        labels, preds, os.path.join(args.out_dir, "val_confusion_matrix.png")
    )
    summary = {
        "model": "pose_mlp_v2",
        "config": args.config,
        "selection_metric": SELECTION_METRIC,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_metrics_best": best_metrics,
        "val_accuracy": round(accuracy_score(labels, preds), 4),
        "val_macro_f1_legacy": round(legacy_macro_f1(labels, preds), 4),
        "val_f1_per_class_present": {
            CLASSES[i]: round(float(per_class[i]), 4) for i in present
        },
        "history": history,
        "train_size": len(train_entries),
        "val_size": len(val_entries),
        "best_checkpoint": best_path,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"BEST val macro-F1 present {best_metrics['macro_f1_present']:.4f} "
        f"(all18 {best_metrics['macro_f1_all18']:.4f}, "
        f"sink {best_metrics['sink_rate']:.3f}, "
        f"acc {summary['val_accuracy']:.4f}) at epoch {best_epoch}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Pose-MLP v2 (v4 step 1)")
    parser.add_argument("--config", default="configs/train_pose_mlp_v2.yaml")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--split-config", default="configs/split.yaml")
    parser.add_argument("--out-dir", default="runs/pose_mlp_v2")
    parser.add_argument("--epochs", type=int, default=None,
                        help="override training.epochs (smoke tests)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--mlflow-uri", default="sqlite:///./mlruns/mlflow.db")
    args = parser.parse_args()
    train_pose_v2(args)


if __name__ == "__main__":
    main()
