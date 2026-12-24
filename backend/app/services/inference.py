from __future__ import annotations

from typing import Any

from PIL import Image

from ai.inference.gradcam import generate_gradcam_for_image
from ai.inference.hog_svm_predictor import HogPcaSvmPredictor
from ai.inference.predictor import BrainMRIPredictor
from ai.preprocessing.transforms import pil_to_rgb
from app.config import settings


class InferenceService:
    """Hybrid inference wrapper:
    - Primary classifier: trained HOG (8,100) + PCA (300) + RBF-SVM (when present)
    - Auxiliary Grad-CAM explainer (and fallback classifier): PyTorch ResNet18
    """

    def __init__(self) -> None:
        self._hog_svm = HogPcaSvmPredictor(settings.resolved_hog_svm_path)
        self._predictor = BrainMRIPredictor(settings.resolved_model_path)

    @property
    def hog_svm(self) -> HogPcaSvmPredictor:
        if not self._hog_svm.ready and settings.resolved_hog_svm_path.exists():
            self._hog_svm.artifact_path = settings.resolved_hog_svm_path
            self._hog_svm.load()
        return self._hog_svm

    @property
    def predictor(self) -> BrainMRIPredictor:
        if not self._predictor.ready and settings.resolved_model_path.exists():
            self._predictor.checkpoint_path = settings.resolved_model_path
            self._predictor.load()
        return self._predictor

    @property
    def active_ready(self) -> bool:
        return self.hog_svm.ready or self.predictor.ready

    @property
    def active_architecture(self) -> str:
        if self.hog_svm.ready:
            return self.hog_svm.architecture
        return self.predictor.architecture

    @property
    def active_classes(self) -> list[str]:
        if self.hog_svm.ready:
            return self.hog_svm.classes
        return self.predictor.classes

    @property
    def active_metadata(self) -> dict[str, Any]:
        if self.hog_svm.ready:
            return self.hog_svm.metadata
        return self.predictor.metadata

    @property
    def active_error(self) -> str | None:
        if self.active_ready:
            return None
        return self.predictor.error or self.hog_svm.error

    def reload(self) -> bool:
        self._hog_svm.artifact_path = settings.resolved_hog_svm_path
        svm_ok = self._hog_svm.load()
        self._predictor.checkpoint_path = settings.resolved_model_path
        cnn_ok = self._predictor.load()
        return svm_ok or cnn_ok

    def predict(
        self,
        images: list[Image.Image],
        abnormal_threshold: float,
    ) -> list[dict[str, Any]]:
        if self.hog_svm.ready:
            return self.hog_svm.predict_images(images, abnormal_threshold=abnormal_threshold)
        return self.predictor.predict_images(images, abnormal_threshold=abnormal_threshold)

    def predict_with_gradcam(
        self,
        images: list[Image.Image],
        abnormal_threshold: float,
        max_side: int = 512,
    ) -> list[dict[str, Any]]:
        # Use HOG+PCA+SVM as primary classifier when loaded, paired with auxiliary ResNet18 Grad-CAM
        if self.hog_svm.ready:
            preds = self.hog_svm.predict_images(images, abnormal_threshold=abnormal_threshold)
            cnn = self.predictor
            for idx, pred in enumerate(preds):
                if cnn.ready and cnn.model is not None and cnn.transform is not None:
                    target_cls = pred["predicted_class"]
                    target_idx = (
                        cnn.classes.index(target_cls) if target_cls in cnn.classes else 0
                    )
                    tensor = cnn.transform(pil_to_rgb(images[idx])).unsqueeze(0).to(cnn.device)
                    vis = generate_gradcam_for_image(
                        model=cnn.model,
                        architecture=cnn.architecture,
                        input_tensor=tensor,
                        original_image=images[idx],
                        target_class_idx=target_idx,
                        predicted_class=target_cls,
                        confidence=pred["confidence"],
                        max_side=max_side,
                    )
                    if vis.get("visualization_available") and vis.get("attention_summary"):
                        vis["attention_summary"] = (
                            f"Primary classification by HOG+PCA+SVM ({target_cls}, {pred['confidence']*100:.1f}%, "
                            f"{pred['confidence_tier']}). Auxiliary attention map: {vis['attention_summary']}"
                        )
                    pred.update(vis)
                else:
                    pred["visualization_available"] = False
                    pred["visualization_type"] = None
                    pred["attention_summary"] = (
                        "Abnormal region localization is currently unavailable (auxiliary Grad-CAM model not loaded)."
                    )
            return preds

        # Fallback: ResNet18 classifier + Grad-CAM
        return self.predictor.predict_images_with_gradcam(
            images, abnormal_threshold=abnormal_threshold, max_side=max_side
        )


inference_service = InferenceService()
