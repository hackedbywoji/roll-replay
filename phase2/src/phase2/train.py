"""Image-model training (Experiments 1-2, phase2-plan.md §3).

Fine-tunes ResNet18 / EfficientNet-B0 / MobileNetV3-Large (and the
hybrid_efficientnet_b0 image+pose model) on the BJJ Positions Dataset:
AMP, class-weighted cross-entropy + label smoothing, AdamW with a cosine
schedule, two-phase training (head only, then full unfreeze), early
stopping on validation macro-F1, checkpointing every epoch (best + last)
and --resume support for Colab sessions that die mid-run.

Run from phase2/:
    PYTHONPATH=src python -m phase2.train --config configs/train_resnet18.yaml \\
        --annotations /path/to/annotations.json --images-root /path/to/images \\
        --checkpoint-dir /content/drive/MyDrive/roll-replay-phase2/resnet18
"""

import argparse
import json
import os
import time

import torch
import yaml
from sklearn.metrics import accuracy_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import (
    CROP_MARGIN,
    BJJDataset,
    CropDataset,
    HybridDataset,
    build_crop_transforms,
    build_transforms,
    class_weights,
    fit_pose_scaler,
    load_annotations,
    load_split,
    pose_dim,
    split_entries,
)
from .evaluate import (
    classification_report_text,
    confusion_matrix_png,
    legacy_macro_f1,
    macro_f1_metrics,
    rounded_metrics,
)
from .model import build_model
from .utils import get_device, seed_all


def _head_params(model, name):
    """Split model parameters into (backbone, head) groups.

    For the hybrid, the head is the pose MLP + classifier; the backbone is
    the EfficientNet features, so the frozen phase still trains the pose
    branch and the classifier.
    """
    if name == "resnet18":
        head = [model.fc]
    elif name == "efficientnet_b0" or name == "mobilenet_v3_large":
        head = [model.classifier]
    elif name.startswith("hybrid_"):
        head = [model.pose_branch, model.classifier]
    else:
        raise ValueError(f"unknown model {name!r}")
    head_ids = {id(p) for m in head for p in m.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    head_params = [p for m in head for p in m.parameters()]
    return backbone, head_params


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017) for the hard classes.

    Cross-entropy with per-class alpha weights and a ``(1 - p_t)^gamma``
    down-weighting of well-classified examples, so the loss is dominated
    by the examples the model gets wrong — the half guards, side controls
    and 50-50s that image models almost never predict (F1 ~0.02-0.10 in
    the ResNet18/EfficientNet runs). With ``gamma=0`` it reduces to
    weighted cross-entropy (up to the mean). ``alpha`` reuses the same
    inverse-frequency weights as the weighted CE path.

    Label smoothing is NOT applied on the focal path: smoothing and the
    focal term pull in opposite directions on easy examples. A config
    that enables focal loss must set ``label_smoothing: 0.0`` (the v3
    config does).
    """

    def __init__(self, alpha=None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha  # tensor (num_classes,) or None
        self.gamma = gamma

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        target_logp = logp.gather(1, target.unsqueeze(1)).squeeze(1)
        p_t = target_logp.exp()
        loss = -((1.0 - p_t) ** self.gamma) * target_logp
        if self.alpha is not None:
            loss = loss * self.alpha.to(loss.device)[target]
        return loss.mean()


def _set_batchnorm_eval(model) -> None:
    """Put every BatchNorm layer in eval mode (running statistics frozen).

    B11: with ``model.train()`` the BN statistics keep adapting to the six
    train cameras even while the backbone is frozen. Called after
    ``model.train()`` when ``training.freeze_bn`` is on; the affine BN
    parameters still train with the backbone.
    """
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def _freeze(model, name, freeze: bool):
    """Freeze/unfreeze the backbone; the head always trains."""
    backbone, _ = _head_params(model, name)
    for p in backbone:
        p.requires_grad = not freeze


def _build_optimizer(model, name, cfg, unfrozen: bool):
    """AdamW. Frozen phase: head only at lr_head. Unfrozen: backbone at
    lr_backbone, head at lr_head."""
    backbone, head = _head_params(model, name)
    if unfrozen:
        return torch.optim.AdamW(
            [
                {"params": backbone, "lr": cfg["training"]["lr_backbone"]},
                {"params": head, "lr": cfg["training"]["lr_head"]},
            ],
            weight_decay=cfg["training"]["weight_decay"],
        )
    return torch.optim.AdamW(
        head,
        lr=cfg["training"]["lr_head"],
        weight_decay=cfg["training"]["weight_decay"],
    )


def _forward(model, batch, device):
    """Route a batch through the model: 4-tuples (image, pose, label, name)
    go through model(images, poses); 3-tuples (image, label, name) through
    model(images)."""
    if len(batch) == 4:
        imgs, poses, _target, _names = batch
        return model(imgs.to(device), poses.to(device))
    imgs, _target, _names = batch
    return model(imgs.to(device))


def _predict_all(model, loader, device):
    model.eval()
    preds, labels, images = [], [], []
    with torch.no_grad():
        for batch in loader:
            logits = _forward(model, batch, device)
            if len(batch) == 4:
                _imgs, _poses, target, names = batch
            else:
                _imgs, target, names = batch
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(target.tolist())
            images.extend(names)
    return labels, preds, images


# The metric early stopping selects on (recorded in every checkpoint so a
# resume can tell whether ``best_macro_f1`` is comparable).
SELECTION_METRIC = "macro_f1_present"


def _save_checkpoint(path, model, optimizer, scheduler, epoch, best_f1,
                     unfrozen, config, scaler=None, best_epoch=None,
                     patience_left=None):
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "epoch": epoch,
        "best_macro_f1": best_f1,
        "best_epoch": best_epoch,
        "patience_left": patience_left,
        "selection_metric": SELECTION_METRIC,
        "unfrozen": unfrozen,
        "config": config,
    }
    if scaler is not None:
        mean, std = scaler
        ckpt["scaler"] = {"mean": mean.tolist(), "std": std.tolist()}
    torch.save(ckpt, path)


def _resume_best(checkpoint_dir, resume_ckpt) -> tuple:
    """(best_f1, best_epoch) for a resumed run.

    Read from ``best.pt`` when it exists: ``last.pt`` is the usual resume
    point and its own ``epoch`` is the last epoch, not the best one.
    Falls back to the values recorded in the resume checkpoint.
    """
    best_path = os.path.join(checkpoint_dir, "best.pt")
    if os.path.exists(best_path):
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        src = best
        best_epoch = best.get("epoch", -1)
    else:
        src = resume_ckpt
        best_epoch = resume_ckpt.get("best_epoch")
        if best_epoch is None:
            best_epoch = -1
    if src.get("selection_metric") != SELECTION_METRIC:
        print(
            "warning: resumed best_macro_f1 was selected on the legacy "
            f"union macro-F1, not {SELECTION_METRIC}; it is a lower bound"
        )
    return src.get("best_macro_f1", -1.0), best_epoch


def train(args) -> dict:
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model_name = cfg["model"]["name"]
    seed_all(cfg["training"].get("seed", 42))
    device = get_device(args.device)
    use_amp = cfg["training"].get("amp", True) and device.type == "cuda"
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    entries = load_annotations(args.annotations)
    stream_to_split = load_split(args.split_config)
    splits = split_entries(entries, stream_to_split)
    train_entries, val_entries = splits["train"], splits["validation"]
    print(
        f"train={len(train_entries)} val={len(val_entries)} "
        f"test={len(splits.get('test', []))} (test untouched)"
    )

    image_size = cfg["data"].get("image_size", 224)
    is_hybrid = model_name.startswith("hybrid_")
    relative_pose = bool(cfg["data"].get("relative_pose_features", False))
    use_crop = bool(cfg["data"].get("crop", False))
    if use_crop and is_hybrid:
        raise ValueError("data.crop is for image-only models (v4 step 3)")
    pose_scaler = None
    if use_crop:
        margin = cfg["data"].get("crop_margin", CROP_MARGIN)
        train_ds = CropDataset(
            train_entries,
            args.images_root,
            transform=build_crop_transforms(image_size, train=True),
            image_ext=args.image_ext,
            margin=margin,
        )
        val_ds = CropDataset(
            val_entries,
            args.images_root,
            transform=build_crop_transforms(image_size, train=False),
            image_ext=args.image_ext,
            margin=margin,
        )
    elif is_hybrid:
        # Fit the pose scaler once on the train split; both splits use it.
        # Deterministic, so evaluation can recompute it the same way.
        # With relative_pose the scaler is fit on the 153-dim features.
        pose_scaler = fit_pose_scaler(train_entries, relative_pose=relative_pose)
        train_ds = HybridDataset(
            train_entries,
            args.images_root,
            transform=build_transforms(image_size, train=True),
            image_ext=args.image_ext,
            mean=pose_scaler[0],
            std=pose_scaler[1],
            relative_pose=relative_pose,
        )
        val_ds = HybridDataset(
            val_entries,
            args.images_root,
            transform=build_transforms(image_size, train=False),
            image_ext=args.image_ext,
            mean=pose_scaler[0],
            std=pose_scaler[1],
            relative_pose=relative_pose,
        )
    else:
        train_ds = BJJDataset(
            train_entries,
            args.images_root,
            transform=build_transforms(image_size, train=True),
            image_ext=args.image_ext,
        )
        val_ds = BJJDataset(
            val_entries,
            args.images_root,
            transform=build_transforms(image_size, train=False),
            image_ext=args.image_ext,
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"].get("batch_size", 64),
        shuffle=True,
        num_workers=cfg["data"].get("num_workers", 2),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"].get("batch_size", 64),
        shuffle=False,
        num_workers=cfg["data"].get("num_workers", 2),
    )

    model = build_model(
        model_name,
        num_classes=cfg["model"].get("num_classes", 18),
        pretrained=cfg["model"].get("pretrained", True),
        pose_hidden=cfg["model"].get("pose_hidden", 128),
        pose_dim=pose_dim(relative_pose) if is_hybrid else 102,
        pose_dropout=cfg["model"].get("pose_dropout", 0.3),
        head_dropout=cfg["model"].get("head_dropout", 0.0),
    ).to(device)
    weights = class_weights(train_entries).to(device)
    focal_cfg = cfg["training"].get("focal_loss", {}) or {}
    if focal_cfg.get("enabled", False):
        criterion = FocalLoss(
            alpha=weights
            if cfg["training"].get("class_weighted_loss", True)
            else None,
            gamma=focal_cfg.get("gamma", 2.0),
        )
        print(
            f"loss: focal (gamma={focal_cfg.get('gamma', 2.0)}, "
            "class-weighted alpha, no label smoothing)"
        )
    else:
        criterion = nn.CrossEntropyLoss(
            weight=weights
            if cfg["training"].get("class_weighted_loss", True)
            else None,
            label_smoothing=cfg["training"].get("label_smoothing", 0.1),
        )

    epochs = cfg["training"]["epochs"]
    freeze_epochs = cfg["training"].get("freeze_epochs", 0)
    patience = cfg["training"].get("patience", 3)
    freeze_bn = bool(cfg["training"].get("freeze_bn", False))

    start_epoch, best_f1, best_epoch = 1, -1.0, -1
    patience_left = patience
    unfrozen = freeze_epochs == 0
    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(
            args.resume, map_location=device, weights_only=False
        )
        # The optimizer must have the same parameter groups as the saved
        # one: 2 groups (backbone + head) once unfrozen, 1 (head) before.
        unfrozen = resume_ckpt.get("unfrozen", unfrozen)
    _freeze(model, model_name, freeze=not unfrozen)
    optimizer = _build_optimizer(model, model_name, cfg, unfrozen)
    # T_max is overwritten by the scheduler state on resume.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        if resume_ckpt.get("scheduler_state"):
            scheduler.load_state_dict(resume_ckpt["scheduler_state"])
        start_epoch = resume_ckpt["epoch"] + 1
        best_f1, best_epoch = _resume_best(args.checkpoint_dir, resume_ckpt)
        saved_patience = resume_ckpt.get("patience_left")
        patience_left = patience if saved_patience is None else saved_patience
        print(
            f"resumed from {args.resume} at epoch {start_epoch} "
            f"(best {best_f1:.4f} at epoch {best_epoch}, "
            f"patience left {patience_left})"
        )

    mlflow = None
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment(cfg["logging"].get("mlflow_experiment", "bjj-position"))
        mlflow.start_run()
        flat = {}
        for section, values in cfg.items():
            if isinstance(values, dict):
                for k, v in values.items():
                    # nested dicts (e.g. training.focal_loss) are not valid
                    # MLflow params; store them JSON-encoded instead.
                    flat[f"{section}.{k}"] = (
                        json.dumps(v, sort_keys=True)
                        if isinstance(v, dict)
                        else v
                    )
            else:
                flat[section] = values
        mlflow.log_params(flat)

    history = []
    try:
        for epoch in range(start_epoch, epochs + 1):
            if not unfrozen and epoch > freeze_epochs:
                unfrozen = True
                _freeze(model, model_name, freeze=False)
                optimizer = _build_optimizer(model, model_name, cfg, True)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(epochs - epoch + 1, 1)
                )
                print(f"epoch {epoch}: backbone unfrozen")
            t0 = time.time()
            model.train()
            if freeze_bn:
                _set_batchnorm_eval(model)
            total_loss, n_batches = 0.0, 0
            for batch in train_loader:
                target = batch[2] if len(batch) == 4 else batch[1]
                target = target.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast(
                    device_type=device.type, enabled=use_amp
                ):
                    loss = criterion(_forward(model, batch, device), target)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                total_loss += loss.item()
                n_batches += 1
            scheduler.step()

            labels, preds, _ = _predict_all(model, val_loader, device)
            acc = accuracy_score(labels, preds)
            m = macro_f1_metrics(labels, preds)
            # Early stopping / checkpoint selection on macro_f1_present.
            f1 = m["macro_f1_present"]
            legacy_f1 = legacy_macro_f1(labels, preds)
            train_loss = total_loss / max(n_batches, 1)
            history.append(
                {"epoch": epoch, "train_loss": train_loss,
                 "val_accuracy": acc,
                 "val_macro_f1_present": f1,
                 "val_macro_f1_all18": m["macro_f1_all18"],
                 "val_sink_rate": m["sink_rate"],
                 "val_macro_f1": legacy_f1}
            )
            print(
                f"epoch {epoch:2d} loss {train_loss:.4f} val acc {acc:.4f} "
                f"macro-F1 present {f1:.4f} all18 {m['macro_f1_all18']:.4f} "
                f"sink {m['sink_rate']:.3f} ({time.time() - t0:.0f}s)"
            )
            if mlflow is not None:
                mlflow.log_metrics(
                    {"train_loss": train_loss,
                     "val_accuracy": acc,
                     "val_macro_f1_present": f1,
                     "val_macro_f1_all18": m["macro_f1_all18"],
                     "val_sink_rate": m["sink_rate"],
                     "val_macro_f1": legacy_f1},
                    step=epoch,
                )
            improved = f1 > best_f1
            if improved:
                best_f1, best_epoch = f1, epoch
                patience_left = patience
            else:
                patience_left -= 1
            _save_checkpoint(
                os.path.join(args.checkpoint_dir, "last.pt"),
                model, optimizer, scheduler, epoch, best_f1, unfrozen, cfg,
                scaler=pose_scaler, best_epoch=best_epoch,
                patience_left=patience_left,
            )
            if improved:
                _save_checkpoint(
                    os.path.join(args.checkpoint_dir, "best.pt"),
                    model, optimizer, scheduler, epoch, best_f1, unfrozen, cfg,
                    scaler=pose_scaler, best_epoch=best_epoch,
                    patience_left=patience_left,
                )
            elif patience_left <= 0:
                print(f"early stopping at epoch {epoch}")
                break
    finally:
        if mlflow is not None:
            mlflow.end_run()

    # Final validation artifacts from the best checkpoint.
    best_path = os.path.join(args.checkpoint_dir, "best.pt")
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    labels, preds, _ = _predict_all(model, val_loader, device)
    best_val_metrics = rounded_metrics(labels, preds)
    report_path = os.path.join(args.out_dir, "val_classification_report.txt")
    with open(report_path, "w") as f:
        f.write(classification_report_text(labels, preds))
    cm_path = os.path.join(args.out_dir, "val_confusion_matrix.png")
    confusion_matrix_png(labels, preds, cm_path)
    if mlflow is not None:
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment(
            cfg["logging"].get("mlflow_experiment", "bjj-position")
        )
        with mlflow.start_run(run_name=f"{model_name}-final"):
            mlflow.log_artifact(report_path)
            mlflow.log_artifact(cm_path)
            mlflow.log_artifact(best_path)

    summary = {
        "model": model_name,
        "best_epoch": best_epoch,
        "selection_metric": SELECTION_METRIC,
        "val_macro_f1_present": best_f1,
        "val_metrics_best": best_val_metrics,
        "val_accuracy": history[best_epoch - start_epoch]["val_accuracy"]
        if best_epoch >= start_epoch
        else None,
        "history": history,
        "best_checkpoint": best_path,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    acc_txt = (
        f"{summary['val_accuracy']:.4f}"
        if summary["val_accuracy"] is not None else "n/a"
    )
    print(
        f"BEST val macro-F1 present {best_f1:.4f} "
        f"(all18 {best_val_metrics['macro_f1_all18']:.4f}, "
        f"sink {best_val_metrics['sink_rate']:.3f}, acc {acc_txt}) "
        f"at epoch {best_epoch}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train a BJJ image classifier")
    parser.add_argument("--config", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--image-ext", default=".jpg")
    parser.add_argument("--split-config", default="configs/split.yaml")
    parser.add_argument("--out-dir", default="runs/image_model")
    parser.add_argument("--checkpoint-dir", default="runs/image_model/checkpoints")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--mlflow-uri", default="sqlite:///./mlruns/mlflow.db")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
