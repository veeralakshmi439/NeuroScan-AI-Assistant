from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.preprocessing.transforms import (
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_eval_transforms,
    pil_to_rgb,
)
from ai.training.model import build_model


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


class ImageListDataset(Dataset):
    def __init__(self, items: list[tuple[str, int]], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        with Image.open(path) as img:
            x = self.transform(pil_to_rgb(img))
        return x, label


def collect_and_dedup(data_dir: Path) -> tuple[list[tuple[str, int]], list[str], dict[str, Any]]:
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    raw: list[tuple[str, str, str]] = []
    corrupt = 0
    for cls in classes:
        for p in sorted((data_dir / cls).iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
                raw.append((str(p), cls, file_md5(p)))
            except Exception:
                corrupt += 1

    # Drop hashes that appear under multiple conflicting classes
    hash_to_classes: dict[str, set[str]] = {}
    for _, cls, h in raw:
        hash_to_classes.setdefault(h, set()).add(cls)
    conflict_hashes = {h for h, s in hash_to_classes.items() if len(s) > 1}

    seen: set[str] = set()
    class_to_idx = {c: i for i, c in enumerate(classes)}
    samples: list[tuple[str, int]] = []
    dropped_dups = 0
    dropped_conflicts = 0
    for path, cls, h in raw:
        if h in conflict_hashes:
            dropped_conflicts += 1
            continue
        if h in seen:
            dropped_dups += 1
            continue
        seen.add(h)
        samples.append((path, class_to_idx[cls]))

    report = {
        "raw_images": len(raw),
        "corrupt_images": corrupt,
        "dropped_cross_class_conflicts": dropped_conflicts,
        "dropped_exact_duplicates": dropped_dups,
        "total_valid_unique": len(samples),
    }
    return samples, classes, report


def extract_features(backbone: nn.Module, items: list[tuple[str, int]], tf, batch_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(ImageListDataset(items, tf), batch_size=batch_size, shuffle=False, num_workers=0)
    feats, labels = [], []
    backbone.eval()
    total = len(items)
    done = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            f = backbone(x)
            feats.append(f.cpu())
            labels.append(y.cpu())
            done += len(y)
            if done % 640 == 0 or done == total:
                elapsed = time.perf_counter() - t0
                print(f"  Extracted {done}/{total} ({elapsed:.1f}s)", flush=True)
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def main():
    t_start = time.perf_counter()
    set_seed(42)
    n_threads = max(1, os.cpu_count() or 4)
    torch.set_num_threads(n_threads)

    data_dir = PROJECT_ROOT / "dataset" / "Mars-Shot-X-Dataset-" / "Training"
    results_dir = PROJECT_ROOT / "results"
    weights_dir = PROJECT_ROOT / "model_weights"
    results_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    print("1/4 Scanning, verifying, and MD5-deduplicating dataset...", flush=True)
    samples, classes, data_report = collect_and_dedup(data_dir)
    print("  Report:", json.dumps(data_report), flush=True)
    print("  Classes:", classes, flush=True)

    paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]
    tv_x, te_x, tv_y, te_y = train_test_split(paths, labels, test_size=0.15, stratify=labels, random_state=42)
    tr_x, va_x, tr_y, va_y = train_test_split(tv_x, tv_y, test_size=0.15 / 0.85, stratify=tv_y, random_state=42)
    train_items = list(zip(tr_x, tr_y))
    val_items = list(zip(va_x, va_y))
    test_items = list(zip(te_x, te_y))
    print(f"  Split: train={len(train_items)}, val={len(val_items)}, test={len(test_items)}", flush=True)

    manifest = {
        "classes": classes,
        "seed": 42,
        "report": data_report,
        "train": [[p, int(y)] for p, y in train_items],
        "val": [[p, int(y)] for p, y in val_items],
        "test": [[p, int(y)] for p, y in test_items],
    }
    (results_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("2/4 Extracting frozen ResNet18 ImageNet features on CPU...", flush=True)
    base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = base.fc.in_features
    backbone_state = {k: v.clone() for k, v in base.state_dict().items() if not k.startswith("fc.")}
    base.fc = nn.Identity()
    tf = get_eval_transforms(DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD)

    x_tr, y_tr = extract_features(base, train_items, tf, batch_size=64)
    x_va, y_va = extract_features(base, val_items, tf, batch_size=64)
    x_te, y_te = extract_features(base, test_items, tf, batch_size=64)

    print("3/4 Training classification head (Dropout(0.2) + Linear(512, 4))...", flush=True)
    head = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, len(classes)))
    counts = np.bincount(y_tr.numpy(), minlength=len(classes)).astype(np.float32)
    class_weights = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1.0)))
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    epochs = 120
    optimizer = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = -1.0
    best_epoch = 0
    best_va_acc = 0.0
    best_head_state = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(x_tr.size(0))
        t_loss, t_corr = 0.0, 0
        for i in range(0, x_tr.size(0), 256):
            idx = perm[i : i + 256]
            xb, yb = x_tr[idx], y_tr[idx]
            optimizer.zero_grad()
            logits = head(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            t_loss += loss.item() * len(yb)
            t_corr += (logits.argmax(1) == yb).sum().item()
        scheduler.step()

        head.eval()
        with torch.no_grad():
            v_logits = head(x_va)
            v_loss = criterion(v_logits, y_va).item()
            v_pred = v_logits.argmax(1).numpy()
            v_true = y_va.numpy()
            v_acc = float(np.mean(v_pred == v_true))
            v_f1 = float(f1_score(v_true, v_pred, average="macro"))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(t_loss / len(y_tr), 5),
                "train_acc": round(t_corr / len(y_tr), 5),
                "val_loss": round(v_loss, 5),
                "val_acc": round(v_acc, 5),
                "val_f1_macro": round(v_f1, 5),
            }
        )
        if v_f1 > best_f1:
            best_f1 = v_f1
            best_epoch = epoch
            best_va_acc = v_acc
            best_head_state = {k: v.clone() for k, v in head.state_dict().items()}
        if epoch in (1, 20, 40, 60, 80, 100, 120):
            print(f"  Epoch {epoch:03d}/{epochs} | train_acc={t_corr/len(y_tr):.4f} | val_acc={v_acc:.4f} val_f1={v_f1:.4f}", flush=True)

    # Assemble full ResNet18 checkpoint matching ai/inference/predictor.py contract
    full_model = build_model("resnet18", num_classes=len(classes), pretrained=False)
    full_state = full_model.state_dict()
    for k, v in backbone_state.items():
        full_state[k] = v
    assert best_head_state is not None
    for k, v in best_head_state.items():
        full_state[f"fc.{k}"] = v
    full_model.load_state_dict(full_state)
    full_model.eval()

    ckpt_path = weights_dir / "best_model.pt"
    torch.save(
        {
            "model_state_dict": full_model.state_dict(),
            "architecture": "resnet18",
            "classes": classes,
            "image_size": DEFAULT_IMAGE_SIZE,
            "normalize_mean": IMAGENET_MEAN,
            "normalize_std": IMAGENET_STD,
            "epoch": best_epoch,
            "val_accuracy": round(best_va_acc, 4),
            "val_f1_macro": round(best_f1, 4),
            "training_mode": "frozen_backbone_feature_head_cpu",
        },
        ckpt_path,
    )
    (results_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print("4/4 Evaluating held-out test set...", flush=True)
    head.load_state_dict(best_head_state)
    head.eval()
    with torch.no_grad():
        te_logits = head(x_te)
        y_pred = te_logits.argmax(1).tolist()
    y_true = y_te.tolist()

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per_class = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
    print(classification_report(y_true, y_pred, target_names=classes, zero_division=0), flush=True)

    error_obs: dict[str, dict[str, int]] = {}
    for i, cls in enumerate(classes):
        tp = int(cm[i, i])
        error_obs[cls] = {
            "true_positives": tp,
            "false_positives": int(cm[:, i].sum() - tp),
            "false_negatives": int(cm[i, :].sum() - tp),
        }

    binary_summary = None
    if "notumor" in classes:
        ni = classes.index("notumor")
        yt_b = [0 if y == ni else 1 for y in y_true]
        yp_b = [0 if y == ni else 1 for y in y_pred]
        bcm = confusion_matrix(yt_b, yp_b, labels=[0, 1])
        tn, fp_b, fn_b, tp_b = int(bcm[0, 0]), int(bcm[0, 1]), int(bcm[1, 0]), int(bcm[1, 1])
        binary_summary = {
            "definition": "abnormal = any predicted class other than 'notumor'",
            "true_positives": tp_b,
            "true_negatives": tn,
            "false_positives": fp_b,
            "false_negatives": fn_b,
            "sensitivity_recall": round(tp_b / max(tp_b + fn_b, 1), 4),
            "specificity": round(tn / max(tn + fp_b, 1), 4),
        }

    metrics = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "architecture": "resnet18",
        "training_mode": "Frozen ImageNet ResNet18 backbone + trained 4-class linear head (local CPU)",
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": best_epoch,
        "classes": classes,
        "deduplication_report": data_report,
        "test_samples": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(prec), 4),
        "recall_macro": round(float(rec), 4),
        "f1_macro": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "per_class_report": per_class,
        "error_observations": error_obs,
        "binary_screening": binary_summary,
        "split_note": (
            "Stratified MD5-deduplicated image-level split (no patient IDs exist in the source dataset). "
            "For higher accuracy via full end-to-end fine-tuning, run ai/notebooks/03_model_training.ipynb on a Colab GPU."
        ),
    }
    eval_path = results_dir / "model_evaluation.json"
    eval_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Sanity-check a couple of test image paths for user demo
    demo_samples = {}
    for p, y in test_items:
        cls = classes[y]
        if cls not in demo_samples:
            demo_samples[cls] = p

    print(f"DONE in {time.perf_counter() - t_start:.1f}s!", flush=True)
    print(f"Saved checkpoint: {ckpt_path}", flush=True)
    print(f"Saved metrics:    {eval_path}", flush=True)
    print(f"Test Accuracy: {metrics['accuracy']*100:.2f}% | Macro F1: {metrics['f1_macro']*100:.2f}%", flush=True)
    print("Demo test images:", json.dumps(demo_samples, indent=2), flush=True)


if __name__ == "__main__":
    main()
