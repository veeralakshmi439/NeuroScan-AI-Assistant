from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from ai.preprocessing.transforms import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, get_eval_transforms
from ai.training.model import build_model
from ai.training.train import BrainMRIDataset


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    manifest_path: str | Path = "results/split_manifest.json",
    output_json: str | Path = "results/model_evaluation.json",
    batch_size: int = 32,
) -> dict[str, Any]:
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    test_samples = [(p, int(lbl)) for p, lbl in manifest["test"]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)

    arch = ckpt.get("architecture", "resnet18")
    classes = ckpt.get("classes", manifest["classes"])
    image_size = int(ckpt.get("image_size", DEFAULT_IMAGE_SIZE))
    mean = ckpt.get("normalize_mean", IMAGENET_MEAN)
    std = ckpt.get("normalize_std", IMAGENET_STD)

    model = build_model(architecture=arch, num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loader = DataLoader(
        BrainMRIDataset(test_samples, get_eval_transforms(image_size, mean, std)),
        batch_size=batch_size,
        shuffle=False,
    )

    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            logits = model(imgs.to(device))
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            y_true.extend(labels.tolist())

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per_class = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)

    error_observations: dict[str, dict[str, int]] = {}
    cm_np = np.asarray(cm)
    for idx, cls in enumerate(classes):
        tp = int(cm_np[idx, idx])
        fp = int(cm_np[:, idx].sum() - tp)
        fn = int(cm_np[idx, :].sum() - tp)
        error_observations[cls] = {"true_positives": tp, "false_positives": fp, "false_negatives": fn}

    # Binary abnormal-vs-notumor screening summary derived from multiclass test predictions
    binary_summary = None
    if "notumor" in classes:
        normal_idx = classes.index("notumor")
        yt_bin = [0 if y == normal_idx else 1 for y in y_true]
        yp_bin = [0 if y == normal_idx else 1 for y in y_pred]
        bcm = confusion_matrix(yt_bin, yp_bin, labels=[0, 1])
        tn, fp_b, fn_b, tp_b = (int(bcm[0, 0]), int(bcm[0, 1]), int(bcm[1, 0]), int(bcm[1, 1]))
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
        "architecture": arch,
        "checkpoint": str(ckpt_file),
        "checkpoint_epoch": ckpt.get("epoch"),
        "classes": classes,
        "test_samples": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(prec), 4),
        "recall_macro": round(float(rec), 4),
        "f1_macro": round(float(f1), 4),
        "confusion_matrix": cm_np.tolist(),
        "per_class_report": per_class,
        "error_observations": error_observations,
        "binary_screening": binary_summary,
        "split_note": "Stratified image-level split (no patient IDs exist in the source dataset).",
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Brain MRI classifier checkpoint.")
    parser.add_argument("--checkpoint", default="model_weights/best_model.pt")
    parser.add_argument("--manifest", default="results/split_manifest.json")
    parser.add_argument("--output", default="results/model_evaluation.json")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, args.manifest, args.output, args.batch_size)
    print(json.dumps({k: result[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "test_samples")}, indent=2))


if __name__ == "__main__":
    main()
