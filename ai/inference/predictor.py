from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image

from ai.inference.gradcam import generate_gradcam_for_image
from ai.preprocessing.transforms import (
    CLASSES,
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_eval_transforms,
    pil_to_rgb,
)
from ai.training.model import build_model


class BrainMRIPredictor:
    """Loads a real PyTorch checkpoint and runs deterministic CPU/GPU inference."""

    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ready: bool = False
        self.error: str | None = None
        self.architecture: str = "resnet18"
        self.classes: list[str] = list(CLASSES)
        self.image_size: int = DEFAULT_IMAGE_SIZE
        self.mean: list[float] = list(IMAGENET_MEAN)
        self.std: list[float] = list(IMAGENET_STD)
        self.metadata: dict[str, Any] = {}
        self.model: torch.nn.Module | None = None
        self.transform = None
        self.load()

    def load(self) -> bool:
        if not self.checkpoint_path.exists():
            self.ready = False
            self.model = None
            self.error = (
                f"Trained model checkpoint not found at '{self.checkpoint_path}'. "
                "Train the model in Google Colab using ai/notebooks/03_model_training.ipynb "
                "and place best_model.pt in model_weights/."
            )
            return False

        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                state_dict = ckpt["model_state_dict"]
                self.architecture = str(ckpt.get("architecture", "resnet18"))
                self.classes = list(ckpt.get("classes", CLASSES))
                self.image_size = int(ckpt.get("image_size", DEFAULT_IMAGE_SIZE))
                self.mean = list(ckpt.get("normalize_mean", IMAGENET_MEAN))
                self.std = list(ckpt.get("normalize_std", IMAGENET_STD))
                self.metadata = {
                    k: ckpt[k]
                    for k in ("epoch", "val_accuracy", "val_f1_macro", "training_mode")
                    if k in ckpt
                }
            elif isinstance(ckpt, dict):
                state_dict = ckpt
            else:
                raise ValueError("Checkpoint format is unrecognized; expected dict or state_dict.")

            model = build_model(
                architecture=self.architecture,
                num_classes=len(self.classes),
                pretrained=False,
            )
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()

            self.model = model
            self.transform = get_eval_transforms(self.image_size, self.mean, self.std)
            self.ready = True
            self.error = None
            return True
        except Exception as exc:
            self.ready = False
            self.model = None
            self.error = f"Failed to load model checkpoint '{self.checkpoint_path}': {exc}"
            return False

    def predict_images(
        self,
        images: list[Image.Image],
        abnormal_threshold: float = 0.5,
    ) -> list[dict[str, Any]]:
        if not self.ready or self.model is None or self.transform is None:
            raise RuntimeError(self.error or "Model is not ready.")

        tensors = torch.stack([self.transform(pil_to_rgb(img)) for img in images]).to(self.device)
        with torch.no_grad():
            logits = self.model(tensors)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        results: list[dict[str, Any]] = []
        normal_idx = self.classes.index("notumor") if "notumor" in self.classes else None

        for idx, row in enumerate(probs):
            pred_idx = int(row.argmax())
            pred_class = self.classes[pred_idx]
            confidence = float(row[pred_idx])
            prob_map = {cls: round(float(row[i]), 6) for i, cls in enumerate(self.classes)}
            abnormal_prob = round(1.0 - float(row[normal_idx]), 6) if normal_idx is not None else None
            flagged = (
                (pred_class != "notumor" and abnormal_prob is not None and abnormal_prob >= abnormal_threshold)
                if normal_idx is not None
                else False
            )
            results.append(
                {
                    "slice_index": idx,
                    "predicted_class": pred_class,
                    "confidence": round(confidence, 6),
                    "probabilities": prob_map,
                    "abnormal_probability": abnormal_prob,
                    "flagged": bool(flagged),
                }
            )
        return results

    def predict_images_with_gradcam(
        self,
        images: list[Image.Image],
        abnormal_threshold: float = 0.5,
        max_side: int = 512,
    ) -> list[dict[str, Any]]:
        """Run classification inference and generate genuine Grad-CAM visualizations per slice."""
        if not self.ready or self.model is None or self.transform is None:
            raise RuntimeError(self.error or "Model is not ready.")

        preds = self.predict_images(images, abnormal_threshold=abnormal_threshold)
        for idx, pred in enumerate(preds):
            tensor = self.transform(pil_to_rgb(images[idx])).unsqueeze(0).to(self.device)
            target_idx = self.classes.index(pred["predicted_class"])
            vis = generate_gradcam_for_image(
                model=self.model,
                architecture=self.architecture,
                input_tensor=tensor,
                original_image=images[idx],
                target_class_idx=target_idx,
                predicted_class=pred["predicted_class"],
                confidence=pred["confidence"],
                max_side=max_side,
            )
            pred.update(vis)
        return preds
