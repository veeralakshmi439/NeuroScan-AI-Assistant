# 3-Minute Hackathon Demo Script — Neuro Scan AI

**Prerequisites before presenting:**
1. Trained weights placed at `model_weights/best_model.pt` and evaluation JSON at `results/model_evaluation.json` (exported from Google Colab notebooks `03` and `04`).
2. FastAPI backend running on `http://127.0.0.1:8000`.
3. React frontend running on `http://localhost:5173`.
4. Two real held-out test images ready (e.g., one `notumor` and one tumor-class image from your test split — never patient-identifiable data).

---

## 0:00 – 0:30 | Problem & Responsible AI Framing
- Introduce **Neuro Scan AI** for the Mars Shot X Hackathon.
- Highlight the goal: help radiologists triage brain MRI scans faster with transparent, evidence-grounded screening signals — *never* replacing clinical judgement or claiming confirmed diagnoses.

## 0:30 – 1:00 | Dataset & AI Pipeline
- Open **About / Model Info**.
- Show the real inspected dataset breakdown (`5,712` 2D JPEG brain MRI images across `glioma`, `meningioma`, `notumor`, `pituitary`).
- Point out honesty & rigor: no segmentation masks or patient IDs exist in the source dataset, so we trained a **4-class 2D ResNet18 classifier** in Google Colab with MD5 deduplication and documented leakage limitations.
- Show the real test-set metrics loaded from `results/model_evaluation.json`.

## 1:00 – 2:10 | Live End-to-End Scan Review
1. Open **Dashboard** — show the live **Model Ready** indicator and real history count.
2. Go to **MRI Upload** — drag & drop a real test MRI scan.
3. Briefly mention server-side validation (file size, extension, pixel decoding, safe UUID storage).
4. Click **Analyze MRI Scan**.
5. On **MRI Analysis**, show:
   - The actual uploaded MRI slice (no synthetic heatmaps).
   - Real softmax probability distribution across all 4 classes.
   - Derived non-normal screening probability and flagged slice status.
6. Click **Open Summary** — show the deterministic **AI-Assisted Review Summary** (scan ID, slices analyzed, flagged count, confidence, medical disclaimer). Click **Copy Report**.

## 2:10 – 2:40 | History & Error-State Transparency
- Open **Analysis History** and reopen the report directly from persistent storage.
- Mention what happens when a corrupted file is uploaded (clean HTTP `400` validation error) or if model weights are missing (honest `503 MODEL_NOT_READY` state — zero fake predictions).

## 2:40 – 3:00 | Limitations & Next Steps
- Reiterate key limitations: 2D classification only, no patient-level splits in source data, research prototype only.
- Future roadmap: acquire licensed 3D DICOM/NIfTI datasets with verified patient IDs and radiologist-annotated segmentation masks to enable true 3D volumetric triage and lesion localization.
