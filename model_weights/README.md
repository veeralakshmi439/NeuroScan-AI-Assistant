# Model Weights Directory

Place your trained PyTorch checkpoint here:

```text
model_weights/best_model.pt
```

No pre-trained or fabricated weights are committed to this repository.
Train the model in Google Colab using `ai/notebooks/03_model_training.ipynb`,
then download `best_model.pt` from Google Drive into this directory.

The FastAPI backend automatically loads `best_model.pt` (configurable via `MODEL_PATH` in `backend/.env`).
Until valid weights are placed here, `/api/health` reports `model_ready: false` and `/api/analyze` returns HTTP `503`.
