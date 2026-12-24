from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes import analysis, assistant, auth, historical, history, notifications, patients, reports, support, upload
from app.schemas.prediction import HealthResponse, ModelInfoResponse
from app.services.inference import inference_service
from app.services.summary import STANDARD_LIMITATIONS
from app.utils.validation import get_optional_readers, get_supported_formats

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Research/hackathon API for AI-assisted 2D Brain MRI classification and review. "
        "Outputs are NOT confirmed medical diagnoses."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(upload.router)
app.include_router(analysis.router)
app.include_router(history.router)
app.include_router(reports.router)
app.include_router(reports.role_pdf_router)
app.include_router(patients.router)
app.include_router(notifications.router)
app.include_router(support.router)
app.include_router(assistant.router)
app.include_router(historical.router)

DATASET_INFO = {
    "source_repository": "https://github.com/Sanvitha174/Mars-Shot-X-Dataset-",
    "modality": "2D Brain MRI JPEG images",
    "total_images": 5712,
    "classes": {
        "glioma": 1321,
        "meningioma": 1339,
        "notumor": 1595,
        "pituitary": 1457,
    },
    "has_patient_ids": False,
    "has_segmentation_masks": False,
    "license": "Not specified in repository",
    "supported_task": "4-class 2D image classification + derived non-normal screening flag",
}


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    ready = inference_service.active_ready
    arch = inference_service.active_architecture if ready else None
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        model_ready=ready,
        model_status="ready" if ready else "not_loaded",
        model_path=str(
            settings.resolved_hog_svm_path
            if inference_service.hog_svm.ready
            else settings.resolved_model_path
        ),
        model_error=inference_service.active_error,
        architecture=arch,
        classes=inference_service.active_classes,
        device=str(inference_service.predictor.device),
        supported_formats=get_supported_formats(),
        optional_readers=get_optional_readers(),
    )


@app.get("/api/model-info", response_model=ModelInfoResponse, tags=["System"])
def model_info() -> ModelInfoResponse:
    ready = inference_service.active_ready
    eval_path = settings.resolved_evaluation_path
    evaluation = None
    if eval_path.exists():
        try:
            evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
        except Exception:
            evaluation = None

    return ModelInfoResponse(
        project_name="Neuro Scan AI",
        model_ready=ready,
        architecture=inference_service.active_architecture if ready else None,
        classes=inference_service.active_classes,
        checkpoint_metadata=inference_service.active_metadata if ready else {},
        dataset_info=DATASET_INFO,
        evaluation_available=evaluation is not None,
        evaluation=evaluation,
        limitations=STANDARD_LIMITATIONS,
    )
