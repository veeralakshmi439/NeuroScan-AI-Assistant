# Neuro Scan AI

**Mars Shot X Hackathon — AI-Assisted Medical Imaging Review Prototype**

> **Important Disclaimer:** This application is a research/hackathon prototype, **not** an autonomous diagnostic system. All predictions, confidence scores, and flagged slices are preliminary decision-support outputs and must be reviewed by a qualified radiologist.

---

## 1. Problem Statement & Overview

Reviewing brain MRI scans manually requires significant clinician focus. **Neuro Scan AI** provides a clean, end-to-end AI-assisted triage dashboard:

```text
MRI Upload -> File Validation -> Preprocessing -> Trained PyTorch Model
    -> Prediction & Confidence -> Slice Flagging -> Structured Review Summary
    -> Radiologist Review Dashboard & History
```

Training (Google Colab GPU) and inference (FastAPI backend) are strictly decoupled. No live Colab session is required to run the web application.

---

## 2. Dataset Summary (Inspected)

Source: https://github.com/Sanvitha174/Mars-Shot-X-Dataset- (see [`docs/dataset_analysis.md`](docs/dataset_analysis.md))

- **Modality:** 2D `.jpg` brain MRI slices (**5,712 images**, ~132.45 MB uncompressed)
- **Classes:** `glioma` (1,321), `meningioma` (1,339), `notumor` (1,595), `pituitary` (1,457)
- **Segmentation masks:** None — supported task is **4-class image classification** + derived binary screening flag (`1 - P(notumor) >= threshold`).
- **Patient IDs:** None — image-level stratified splitting with MD5 deduplication is used (leakage limitation documented prominently).
- **License:** Not specified in the source repository.

---

## 3. Project Structure

```text
mars-shot-x/
├── frontend/                  # React + Vite dashboard
│   ├── src/
│   │   ├── components/        # Layout, StatusBadge, SliceViewer, ProbabilityChart, EmptyState
│   │   ├── pages/             # Dashboard, Upload, Analysis, Summary, History, About
│   │   ├── services/api.js    # Centralized FastAPI client
│   │   ├── hooks/useHealth.js
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css
│   ├── vite.config.js
│   ├── package.json
│   └── .env.example
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app, CORS, /api/health, /api/model-info
│   │   ├── config.py          # Environment-backed settings
│   │   ├── routes/            # upload.py, analysis.py, history.py
│   │   ├── services/          # preprocessing.py, inference.py, summary.py, storage.py
│   │   ├── schemas/           # prediction.py
│   │   └── utils/             # validation.py
│   ├── tests/test_api.py      # End-to-end pytest suite
│   ├── requirements.txt
│   └── .env.example
├── ai/
│   ├── notebooks/             # 01_exploration -> 02_preprocessing -> 03_training -> 04_evaluation
│   ├── preprocessing/         # transforms.py
│   ├── training/              # model.py, train.py
│   ├── inference/             # predictor.py
│   └── evaluation/            # evaluate.py
├── model_weights/             # Place trained best_model.pt here (no fake weights committed)
├── dataset/                   # Dataset not committed to Git
├── results/                   # Place model_evaluation.json here (no fake metrics committed)
├── docs/
│   ├── dataset_analysis.md
│   └── demo_script.md
├── README.md
└── .gitignore
```

---

## 4. Training in Google Colab (Step-by-Step)

1. Upload the 4 notebooks from `ai/notebooks/` to Google Colab (or open from GitHub).
2. In Colab, select **Runtime → Change runtime type → T4 GPU** (for notebook 03).
3. Run the notebooks in order:
   - **`01_dataset_exploration.ipynb`** — Connects Google Drive, clones `Mars-Shot-X-Dataset-` once, checks file readability/corruption, resolutions, color modes, MD5 exact duplicates, and saves `dataset_inventory.csv`.
   - **`02_data_preprocessing.ipynb`** — Deduplicates exact/conflicting hashes, creates reproducible stratified 70/15/15 split (`results/split_manifest.json`), and previews augmentations.
   - **`03_model_training.ipynb`** — Trains `resnet18` (default) or `efficientnet_b0`, uses class-weighted cross-entropy + cosine LR, and saves the best checkpoint by macro F1 to `MyDrive/mars_shot_x/model_weights/best_model.pt`. Set `RESUME_IF_EXISTS = True` to reuse an existing checkpoint.
   - **`04_model_evaluation.ipynb`** — Computes test accuracy, precision, recall, F1, confusion matrix, FP/FN error observations, and binary screening sensitivity/specificity; writes `results/model_evaluation.json` and `results/confusion_matrix.png`.
4. Download from Google Drive into this repo:
   - `best_model.pt` → `mars-shot-x/model_weights/best_model.pt`
   - `model_evaluation.json` → `mars-shot-x/results/model_evaluation.json`
5. Refresh the dashboard — `/api/health` will automatically detect and load the checkpoint.

---

## 5. Local Setup & Running the Application

### Backend (FastAPI)

```powershell
cd mars-shot-x/backend
python -m pip install -r requirements.txt
# Optional: enable .nii/.nii.gz and .dcm uploads
# python -m pip install nibabel pydicom
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: http://127.0.0.1:8000/docs

### Frontend (React + Vite)

```powershell
cd mars-shot-x/frontend
npm install
npm run dev
```

Open: http://localhost:5173

### Run Backend Tests

```powershell
python -m pytest mars-shot-x/backend/tests/test_api.py -v
```

---

## 6. API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend health, `model_ready`, architecture, device, supported formats |
| `GET` | `/api/model-info` | Architecture, inspected dataset info, and real `model_evaluation.json` when available |
| `POST` | `/api/upload` | Validates uploaded MRI file format, size, and decodability; returns `upload_id` & slice count |
| `POST` | `/api/analyze` | Runs real PyTorch inference on uploaded slices; returns `503 MODEL_NOT_READY` if checkpoint missing |
| `GET` | `/api/results/{id}` | Retrieves a saved analysis result with slice previews & deterministic review summary |
| `GET` | `/api/history` | Lists all previous scan analyses (newest first) |
| `DELETE` | `/api/history/{id}` | Deletes a saved analysis record |

---

## 7. Model Truthfulness & Safety Guardrails

- **No fake weights, fake metrics, or mock predictions.** Without `model_weights/best_model.pt`, `/api/health` reports `model_ready: false` and `/api/analyze` returns HTTP `503`.
- **No fake heatmaps or fabricated lesion regions.** Because the dataset lacks segmentation masks, the slice viewer renders the actual uploaded MRI image alongside real softmax probabilities.
- **Deterministic summaries.** Review reports are generated from a strict Python template backed only by actual inference outputs—zero paid LLM calls or hallucinated findings.
- **Upload security.** Files are size-checked, extension-checked, pixel-decoded via Pillow, stored with UUID filenames (no path traversal), and automatically cleaned up after inference (`CLEANUP_UPLOADS=true`).
- **Known limitations:** 2D classification only; no patient IDs for patient-level split verification; unspecified upstream dataset license; unvalidated on external scanners/sequences.

## 8. Team & Contributions

| Role | Member | GitHub | Key Areas |
| --- | --- | --- | --- |
| **Frontend** | Venkata Sai | https://github.com/Venkatasai83744  | React + Vite dashboard, pages, components, API client (`frontend/`) |
| **Backend** | Bhanu Priya | https://github.com/Pasupuletibhanupriya | FastAPI API, upload validation, inference service, storage & tests (`backend/`) |
| **AI / ML** | Veeralakshmi |https://github.com/veeralakshmi439 | Dataset exploration, preprocessing, model training & evaluation (`ai/`, `results/`) |
