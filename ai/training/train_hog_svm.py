from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import numpy as np
import sklearn
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.inference.hog_svm_predictor import (
    enhance_mri,
    extract_hog_features,
    preprocess_mri_stages,
)

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}
SEED = 42


def _rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _brightness(gray: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(gray.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def load_split(split_dir: Path, augment: bool = False) -> tuple[np.ndarray, np.ndarray, int]:
    feats: list[np.ndarray] = []
    labels: list[int] = []
    raw_count = 0
    t0 = time.perf_counter()

    for label_idx, cls in enumerate(CLASSES):
        for p in sorted((split_dir / cls).iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                continue
            with Image.open(p) as im:
                stages = preprocess_mri_stages(im, img_size=128)
            enh = stages["enhanced"]
            feats.append(extract_hog_features(enh))
            labels.append(label_idx)
            raw_count += 1

            if augment:
                feats.append(extract_hog_features(np.ascontiguousarray(enh[:, ::-1])))
                labels.append(label_idx)
                resized = stages["resized"]
                for angle in (-12.0, 12.0):
                    feats.append(extract_hog_features(enhance_mri(_rotate(resized, angle))))
                    labels.append(label_idx)
                for bf in (0.85, 1.15):
                    feats.append(extract_hog_features(enhance_mri(_brightness(resized, bf))))
                    labels.append(label_idx)

            if raw_count % 1000 == 0:
                print(f"  [{split_dir.name}] {raw_count} raw images processed ({time.perf_counter() - t0:.1f}s)", flush=True)

    print(f"  [{split_dir.name}] DONE: {raw_count} raw -> {len(labels)} samples ({time.perf_counter() - t0:.1f}s)", flush=True)
    return np.vstack(feats), np.asarray(labels, dtype=np.int64), raw_count


def main():
    ml_split_root = Path(r"c:\Users\satya\Downloads\ml_evaluation (2)\ml_evaluation\dataset_split")
    out_model = PROJECT_ROOT / "model_weights" / "hog_pca_svm_model.joblib"
    out_eval = PROJECT_ROOT / "results" / "model_evaluation.json"
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_eval.parent.mkdir(parents=True, exist_ok=True)

    print("1/3 Extracting HOG features using exact ml_evaluation similarity-grouped splits...", flush=True)
    X_tr, y_tr, n_tr_raw = load_split(ml_split_root / "train", augment=True)
    X_va, y_va, n_va_raw = load_split(ml_split_root / "val", augment=False)
    X_te, y_te, n_te_raw = load_split(ml_split_root / "test", augment=False)

    print("2/3 Fitting StandardScaler -> PCA(300) -> SVC(rbf, C=5.0, balanced, probability=True)...", flush=True)
    t0 = time.perf_counter()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=300, random_state=SEED)),
            (
                "svm",
                SVC(
                    kernel="rbf",
                    C=5.0,
                    gamma="scale",
                    class_weight="balanced",
                    probability=True,
                    random_state=SEED,
                ),
            ),
        ]
    )
    pipe.fit(X_tr, y_tr)
    print(f"  Fitted in {time.perf_counter() - t0:.1f}s", flush=True)

    # Validation check & uncertainty operating point
    va_probs = pipe.predict_proba(X_va)
    va_pred = va_probs.argmax(axis=1)
    va_acc = float(accuracy_score(y_va, va_pred))
    va_f1 = float(precision_recall_fscore_support(y_va, va_pred, average="macro", zero_division=0)[2])
    va_ll = float(log_loss(y_va, va_probs))

    sorted_vp = np.sort(va_probs, axis=1)
    conf_t, marg_t = 0.70, 0.20
    conf_mask = (sorted_vp[:, -1] >= conf_t) & ((sorted_vp[:, -1] - sorted_vp[:, -2]) >= marg_t)
    unc_info = {
        "conf_threshold": conf_t,
        "margin_threshold": marg_t,
        "confident_count": int(conf_mask.sum()),
        "uncertain_count": int((~conf_mask).sum()),
        "confident_accuracy": round(float(accuracy_score(y_va[conf_mask], va_pred[conf_mask])), 4),
    }
    print(f"  VAL: acc={va_acc*100:.2f}% | f1={va_f1*100:.2f}% | log_loss={va_ll:.4f} | confident_acc={unc_info['confident_accuracy']*100:.2f}%", flush=True)

    pca_var = float(pipe.named_steps["pca"].explained_variance_ratio_.sum())
    artifact = {
        "pipeline": pipe,
        "selected_model_name": "hog8100_pca300_rbf_c5_robustaug",
        "fit_scope": "train_split_only",
        "train_sample_count_raw": n_tr_raw,
        "train_sample_count_fitted": int(len(y_tr)),
        "class_order": CLASSES,
        "class_display_names": DISPLAY_NAMES,
        "img_size": 128,
        "feature_dim": 8100,
        "pca_explained_variance_sum": pca_var,
        "uncertainty_thresholds": unc_info,
        "sklearn_version": sklearn.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(artifact, out_model, compress=3)
    print(f"  Saved matched model: {out_model} ({out_model.stat().st_size/1e6:.2f} MB)", flush=True)

    print("3/3 Evaluating untouched held-out test split...", flush=True)
    te_probs = pipe.predict_proba(X_te)
    te_pred = te_probs.argmax(axis=1)
    te_acc = float(accuracy_score(y_te, te_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_te, te_pred, average="macro", zero_division=0)
    auc_ovr = float(roc_auc_score(y_te, te_probs, multi_class="ovr", average="macro"))
    te_ll = float(log_loss(y_te, te_probs))
    cm = confusion_matrix(y_te, te_pred, labels=[0, 1, 2, 3])
    per_class = classification_report(y_te, te_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    print(classification_report(y_te, te_pred, target_names=CLASSES, zero_division=0), flush=True)

    error_obs = {}
    for i, cls in enumerate(CLASSES):
        tp = int(cm[i, i])
        error_obs[cls] = {
            "true_positives": tp,
            "false_positives": int(cm[:, i].sum() - tp),
            "false_negatives": int(cm[i, :].sum() - tp),
        }

    ni = CLASSES.index("notumor")
    yt_b = [0 if y == ni else 1 for y in y_te]
    yp_b = [0 if y == ni else 1 for y in te_pred]
    bcm = confusion_matrix(yt_b, yp_b, labels=[0, 1])
    tn, fp_b, fn_b, tp_b = int(bcm[0, 0]), int(bcm[0, 1]), int(bcm[1, 0]), int(bcm[1, 1])

    metrics = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "architecture": "hog_pca_svm",
        "model_name": "hog8100_pca300_rbf_c5_robustaug",
        "training_mode": "Dalal-Triggs HOG (8,100) + StandardScaler + PCA(300) + RBF-SVM (C=5.0, balanced, robust aug) with sklearn " + sklearn.__version__,
        "checkpoint": str(out_model),
        "classes": CLASSES,
        "test_samples": n_te_raw,
        "val_accuracy": round(va_acc, 4),
        "val_f1_macro": round(va_f1, 4),
        "accuracy": round(te_acc, 4),
        "precision_macro": round(float(prec), 4),
        "recall_macro": round(float(rec), 4),
        "f1_macro": round(float(f1), 4),
        "roc_auc_ovr_macro": round(auc_ovr, 4),
        "log_loss": round(te_ll, 4),
        "confusion_matrix": cm.tolist(),
        "per_class_report": per_class,
        "error_observations": error_obs,
        "binary_screening": {
            "definition": "abnormal = any predicted class other than 'notumor'",
            "true_positives": tp_b,
            "true_negatives": tn,
            "false_positives": fp_b,
            "false_negatives": fn_b,
            "sensitivity_recall": round(tp_b / max(tp_b + fn_b, 1), 4),
            "specificity": round(tn / max(tn + fp_b, 1), 4),
        },
        "uncertainty_thresholds": unc_info,
        "split_note": "Similarity-grouped dHash (Hamming <= 1) stratified split from ml_evaluation (0 group overlap across train/val/test).",
    }
    out_eval.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"TEST DONE | Accuracy={te_acc*100:.2f}% | Macro F1={f1*100:.2f}% | ROC-AUC={auc_ovr:.4f}", flush=True)


if __name__ == "__main__":
    main()
