from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from ai.preprocessing.transforms import (
    CLASSES,
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_eval_transforms,
    get_train_transforms,
    pil_to_rgb,
)
from ai.training.model import build_model


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class BrainMRIDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = pil_to_rgb(img)
        if self.transform:
            rgb = self.transform(rgb)
        return rgb, label


def collect_samples(data_dir: Path, deduplicate: bool = True) -> tuple[list[tuple[str, int]], list[str], dict[str, Any]]:
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    if not classes:
        raise ValueError(f"No class subdirectories found in {data_dir}")

    seen_hashes: set[str] = set()
    samples: list[tuple[str, int]] = []
    skipped_corrupt = 0
    skipped_duplicates = 0

    for label_idx, cls in enumerate(classes):
        for path in sorted((data_dir / cls).iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                continue
            try:
                with Image.open(path) as img:
                    img.verify()
            except Exception:
                skipped_corrupt += 1
                continue

            if deduplicate:
                digest = file_md5(path)
                if digest in seen_hashes:
                    skipped_duplicates += 1
                    continue
                seen_hashes.add(digest)

            samples.append((str(path), label_idx))

    report = {
        "classes": classes,
        "total_valid_unique": len(samples),
        "skipped_corrupt": skipped_corrupt,
        "skipped_duplicates": skipped_duplicates,
    }
    return samples, classes, report


def stratified_split(
    samples: list[tuple[str, int]],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
):
    paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]

    train_val_x, test_x, train_val_y, test_y = train_test_split(
        paths, labels, test_size=test_size, stratify=labels, random_state=seed
    )
    rel_val = val_size / (1.0 - test_size)
    train_x, val_x, train_y, val_y = train_test_split(
        train_val_x, train_val_y, test_size=rel_val, stratify=train_val_y, random_state=seed
    )
    return list(zip(train_x, train_y)), list(zip(val_x, val_y)), list(zip(test_x, test_y))


def train_model(
    data_dir: str | Path,
    output_path: str | Path = "model_weights/best_model.pt",
    results_dir: str | Path = "results",
    architecture: str = "resnet18",
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 3e-4,
    image_size: int = DEFAULT_IMAGE_SIZE,
    seed: int = 42,
    pretrained: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_path = Path(data_dir)
    samples, classes, data_report = collect_samples(data_path, deduplicate=True)
    train_s, val_s, test_s = stratified_split(samples, seed=seed)

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    split_manifest = {
        "classes": classes,
        "report": data_report,
        "train": train_s,
        "val": val_s,
        "test": test_s,
    }
    (results_path / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    train_loader = DataLoader(
        BrainMRIDataset(train_s, get_train_transforms(image_size)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        BrainMRIDataset(val_s, get_eval_transforms(image_size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(architecture=architecture, num_classes=len(classes), pretrained=pretrained).to(device)
    counts = np.bincount([lbl for _, lbl in train_s], minlength=len(classes)).astype(np.float32)
    weights = counts.sum() / (len(classes) * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    out_ckpt = Path(output_path)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, float]] = []
    best_f1 = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_total += imgs.size(0)

        scheduler.step()

        model.eval()
        val_loss, all_preds, all_labels = 0.0, [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                val_loss += criterion(logits, labels).item() * imgs.size(0)
                all_preds.extend(logits.argmax(dim=1).cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        val_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
        val_f1 = float(f1_score(all_labels, all_preds, average="macro"))
        row = {
            "epoch": epoch,
            "train_loss": train_loss / max(train_total, 1),
            "train_acc": train_correct / max(train_total, 1),
            "val_loss": val_loss / max(len(val_s), 1),
            "val_acc": val_acc,
            "val_f1_macro": val_f1,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={row['train_loss']:.4f} "
            f"train_acc={row['train_acc']:.4f} | val_loss={row['val_loss']:.4f} "
            f"val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": architecture,
                    "classes": classes,
                    "image_size": image_size,
                    "normalize_mean": IMAGENET_MEAN,
                    "normalize_std": IMAGENET_STD,
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "val_f1_macro": val_f1,
                },
                out_ckpt,
            )

    (results_path / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"best_val_f1_macro": best_f1, "checkpoint": str(out_ckpt), "history": history}


def main():
    parser = argparse.ArgumentParser(description="Train Brain MRI 4-class classifier.")
    parser.add_argument("--data-dir", required=True, help="Path to Training/ folder with class subdirectories.")
    parser.add_argument("--output", default="model_weights/best_model.pt")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    train_model(
        data_dir=args.data_dir,
        output_path=args.output,
        results_dir=args.results_dir,
        architecture=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        seed=args.seed,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
