from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    model_ready: bool
    model_status: str
    model_path: str
    model_error: Optional[str] = None
    architecture: Optional[str] = None
    classes: list[str] = Field(default_factory=list)
    device: str
    supported_formats: list[str]
    optional_readers: dict[str, bool]


class UploadResponse(BaseModel):
    upload_id: str
    filename: str
    file_format: str
    file_size_bytes: int
    slices_detected: int
    dimensions: dict[str, int]
    uploaded_at: str
    validation: Optional[dict[str, Any]] = None


class AnalyzeRequest(BaseModel):
    upload_id: str = Field(..., min_length=1, max_length=100)
    abnormal_threshold: float = Field(default=0.5, ge=0.05, le=0.99)
    patient_id: Optional[str] = Field(default=None, max_length=40)
    modality: str = Field(default="MRI", max_length=30)
    scan_type: str = Field(default="Brain MRI", max_length=60)


class SlicePrediction(BaseModel):
    slice_index: int
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    abnormal_probability: Optional[float] = None
    flagged: bool
    preview_data_url: Optional[str] = None
    visualization_available: bool = False
    visualization_type: Optional[str] = None
    original_image: Optional[str] = None
    heatmap_image: Optional[str] = None
    overlay_image: Optional[str] = None
    attention_summary: Optional[str] = None
    prediction_margin: Optional[float] = None
    is_uncertain: bool = False
    confidence_tier: Optional[str] = None
    validation: Optional[dict[str, Any]] = None
    prediction_available: bool = True


class AnalysisResult(BaseModel):
    id: str
    upload_id: str
    filename: str
    analyzed_at: str
    uploaded_at: Optional[str] = None
    image_dimensions: Optional[dict[str, int]] = None
    model_architecture: str
    classes: list[str]
    abnormal_threshold: float
    slices_analyzed: int
    flagged_slices_count: int
    flagged_slice_indices: list[int]
    overall_prediction: str
    overall_confidence: float
    overall_probabilities: dict[str, float]
    status: str
    slice_predictions: list[SlicePrediction]
    patient_summary: str = ""
    doctor_summary: str = ""
    review_summary: str
    limitations: list[str]
    disclaimer: str = ""
    owner_user_id: Optional[str] = None
    owner_name: Optional[str] = None
    owner_role: Optional[str] = None
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    uploaded_by_doctor_id: Optional[str] = None
    modality: str = "MRI"
    scan_type: str = "Brain MRI"
    # Extended visualization & alias fields (backward-compatible)
    scan_id: Optional[str] = None
    prediction: Optional[str] = None
    confidence: Optional[float] = None
    flagged_slices: list[int] = Field(default_factory=list)
    visualization_available: bool = False
    visualization_type: Optional[str] = None
    original_image: Optional[str] = None
    heatmap_image: Optional[str] = None
    overlay_image: Optional[str] = None
    model_explanation: Optional[str] = None
    model_version: Optional[str] = None
    prediction_margin: Optional[float] = None
    is_uncertain: bool = False
    confidence_tier: Optional[str] = None
    validation: Optional[dict[str, Any]] = None
    prediction_available: bool = True
    # Clinical review metadata (updated only by authorized doctors)
    clinical_review_status: str = "Pending radiologist review"
    reviewed_by_id: Optional[str] = None
    reviewed_by_name: Optional[str] = None
    reviewed_at: Optional[str] = None
    review_comments: Optional[str] = None
    checkup_date: Optional[str] = None


class HistoryItem(BaseModel):
    id: str
    filename: str
    analyzed_at: str
    overall_prediction: str
    overall_confidence: float
    slices_analyzed: int
    flagged_slices_count: int
    status: str
    model_architecture: str
    owner_user_id: Optional[str] = None
    owner_name: Optional[str] = None
    owner_role: Optional[str] = None
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    uploaded_by_doctor_id: Optional[str] = None
    modality: str = "MRI"
    scan_type: str = "Brain MRI"


class ModelInfoResponse(BaseModel):
    project_name: str
    model_ready: bool
    architecture: Optional[str] = None
    classes: list[str]
    checkpoint_metadata: dict[str, Any] = Field(default_factory=dict)
    dataset_info: dict[str, Any]
    evaluation_available: bool
    evaluation: Optional[dict[str, Any]] = None
    limitations: list[str]
