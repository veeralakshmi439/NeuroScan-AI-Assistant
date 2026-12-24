# Evaluation Results Directory

No fabricated metrics are stored here.

Run `ai/notebooks/04_model_evaluation.ipynb` (or `python -m ai.evaluation.evaluate`) after training to generate:

- `results/model_evaluation.json` — actual test set accuracy, precision, recall, F1, confusion matrix, and FP/FN counts.
- `results/confusion_matrix.png` — plotted confusion matrix.
- `results/training_history.json` — per-epoch loss/accuracy/F1 history from training.

The FastAPI backend (`/api/model-info`) and the React **About / Model Information** page automatically read `results/model_evaluation.json` when it exists.
