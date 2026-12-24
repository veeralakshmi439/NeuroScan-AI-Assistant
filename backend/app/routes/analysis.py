from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from pathlib import Path

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse

from ai.image_validation import validate_mri_image

from app.config import settings
from app.routes.auth import get_required_current_user
from app.schemas.prediction import AnalysisResult, AnalyzeRequest, SlicePrediction
from app.services.db import (
    create_notification,
    get_patient_by_linked_user,
    get_patient_by_pid,
    log_audit,
    next_scan_id,
    record_scan_link,
)
from app.services.inference import inference_service
from app.services.preprocessing import extract_mri_slices, image_to_data_url
from app.services.storage import get_upload, remove_upload_record, save_analysis
from app.services.summary import (
    DISCLAIMER,
    STANDARD_LIMITATIONS,
    aggregate_slice_predictions,
    build_doctor_summary,
    build_patient_summary,
    build_review_summary,
)

router = APIRouter(prefix="/api", tags=["Analysis"])


@router.post("/analyze", response_model=AnalysisResult)
def analyze_mri(
    request: AnalyzeRequest,
    current_user: dict = Depends(get_required_current_user),
) -> AnalysisResult:
    if not inference_service.active_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "MODEL_NOT_READY",
                "message": inference_service.active_error
                or "Trained model weights are not loaded. Place model weights in model_weights/ and retry.",
            },
        )

    # Optional patient association (verified strictly against backend DB & doctor ownership)
    linked_patient = None
    if request.patient_id:
        linked_patient = get_patient_by_pid(request.patient_id)
        if not linked_patient:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient '{request.patient_id}' not found.",
            )
        if current_user and current_user.get("role") == "doctor":
            if linked_patient["created_by_doctor_id"] != current_user["id"]:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="You are not authorized to upload scans for this patient.",
                )
        elif current_user and current_user.get("role") == "patient":
            if linked_patient.get("linked_user_id") != current_user["id"]:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="You are not authorized to upload scans for this patient.",
                )
    elif current_user and current_user.get("role") == "patient":
        linked_patient = get_patient_by_linked_user(current_user["id"])

    upload_record = get_upload(request.upload_id)
    if not upload_record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Upload not found. Please upload an MRI scan first.",
        )

    # Strict uploader ownership: prevent user B from analyzing user A's uploaded file
    if upload_record.get("uploaded_by_user_id") != current_user["id"]:
        log_audit(current_user["id"], current_user["role"], "access_denied", "upload", request.upload_id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied.",
        )

    stored_path = Path(upload_record["stored_path"])
    if not stored_path.exists():
        remove_upload_record(request.upload_id)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded file is no longer available on disk. Please upload the scan again.",
        )

    slices = extract_mri_slices(
        stored_path,
        upload_record["file_format"],
        max_slices=settings.max_slices_per_scan,
    )

    # Mandatory pre-inference validation gate: invalid images NEVER reach the ML model or Grad-CAM
    validation_dicts = []
    for sl in slices:
        vr = validate_mri_image(sl)
        if not vr.is_valid:
            if settings.cleanup_uploads and stored_path.exists():
                try:
                    stored_path.unlink()
                except OSError:
                    pass
            remove_upload_record(request.upload_id)
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={
                    "success": False,
                    "status": "VALIDATION_FAILED",
                    "prediction_available": False,
                    "prediction": None,
                    "confidence": None,
                    "gradcam_available": False,
                    "validation": vr.to_dict(),
                    "message": "Please upload a valid brain MRI scan.",
                    "detail": vr.message,
                },
            )
        validation_dicts.append(vr.to_dict())

    primary_validation = validation_dicts[0] if validation_dicts else None

    try:
        raw_preds = inference_service.predict_with_gradcam(
            slices, abnormal_threshold=request.abnormal_threshold
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "MODEL_UNAVAILABLE", "message": str(exc)},
        ) from exc
    except Exception as exc:
        create_notification(
            recipient_user_id=current_user["id"],
            title="AI Analysis Failed",
            message="The uploaded MRI scan could not be analyzed due to an unexpected error. Please retry or contact support.",
            notification_type="analysis_failed",
            related_patient_id=linked_patient["patient_id"] if linked_patient else None,
            dedupe_key=f"analysis_failed:{request.upload_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "status": "INFERENCE_ERROR",
                "prediction_available": False,
                "prediction": None,
                "confidence": None,
                "gradcam_available": False,
                "message": "AI inference failed unexpectedly. No prediction was generated.",
                "detail": str(exc),
            },
        )

    # Guard against empty or NaN / infinite model outputs
    if not raw_preds:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "status": "INFERENCE_ERROR",
                "prediction_available": False,
                "prediction": None,
                "confidence": None,
                "gradcam_available": False,
                "message": "Model returned no predictions.",
            },
        )
    for sp in raw_preds:
        probs = sp.get("probabilities") or {}
        if (
            not math.isfinite(float(sp.get("confidence", float("nan"))))
            or not probs
            or any(not math.isfinite(float(v)) for v in probs.values())
        ):
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "success": False,
                    "status": "INFERENCE_ERROR",
                    "prediction_available": False,
                    "prediction": None,
                    "confidence": None,
                    "gradcam_available": False,
                    "message": "Model produced invalid numeric output (NaN/Inf). No prediction was saved.",
                },
            )

    slice_predictions = [
        SlicePrediction(
            slice_index=sp["slice_index"],
            predicted_class=sp["predicted_class"],
            confidence=sp["confidence"],
            probabilities=sp["probabilities"],
            abnormal_probability=sp["abnormal_probability"],
            flagged=sp["flagged"],
            preview_data_url=sp.get("original_image") or image_to_data_url(slices[sp["slice_index"]]),
            visualization_available=bool(sp.get("visualization_available", False)),
            visualization_type=sp.get("visualization_type"),
            original_image=sp.get("original_image") or image_to_data_url(slices[sp["slice_index"]]),
            heatmap_image=sp.get("heatmap_image"),
            overlay_image=sp.get("overlay_image"),
            attention_summary=sp.get("attention_summary"),
            prediction_margin=sp.get("prediction_margin"),
            is_uncertain=bool(sp.get("is_uncertain", False)),
            confidence_tier=sp.get("confidence_tier"),
        )
        for sp in raw_preds
    ]

    overall_pred, overall_conf, mean_probs, flagged_indices = aggregate_slice_predictions(raw_preds)

    # Low-confidence / inconclusive safeguard: never force a disease label on low-confidence input
    if overall_conf < settings.low_confidence_threshold:
        if settings.cleanup_uploads and stored_path.exists():
            try:
                stored_path.unlink()
            except OSError:
                pass
        remove_upload_record(request.upload_id)
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "success": False,
                "status": "LOW_CONFIDENCE",
                "prediction_available": False,
                "prediction": None,
                "confidence": round(float(overall_conf), 6),
                "gradcam_available": False,
                "validation": primary_validation,
                "message": (
                    "AI analysis is inconclusive. The model could not make a sufficiently "
                    "confident classification. Please request a radiologist review."
                ),
            },
        )

    scan_id = next_scan_id() if linked_patient else f"MRI-{uuid.uuid4().hex[:8].upper()}"
    analyzed_at = datetime.now(timezone.utc).isoformat()
    review_status = "flagged_for_review" if flagged_indices else "no_flag_detected"

    primary_slice = (
        slice_predictions[flagged_indices[0]]
        if flagged_indices
        else slice_predictions[0]
    )
    active_arch = inference_service.active_architecture
    active_meta = inference_service.active_metadata
    active_classes = inference_service.active_classes
    epoch = active_meta.get("epoch")
    if active_arch == "hog_pca_svm":
        model_version = active_meta.get("selected_model_name", "hog8100_pca300_rbf_c5_robustaug")
    else:
        model_version = f"{active_arch}-ep{epoch}" if epoch is not None else active_arch
    vis_available = any(sp.visualization_available for sp in slice_predictions)
    model_explanation = (
        primary_slice.attention_summary
        if primary_slice.visualization_available
        else "Abnormal region localization is currently unavailable for this model."
    )

    patient_text = build_patient_summary(
        slices_analyzed=len(slices),
        flagged_indices=flagged_indices,
        overall_prediction=overall_pred,
        overall_confidence=overall_conf,
        attention_summary=primary_slice.attention_summary if primary_slice.visualization_available else None,
    )

    doctor_text = build_doctor_summary(
        scan_id=scan_id,
        slices_analyzed=len(slices),
        flagged_indices=flagged_indices,
        overall_prediction=overall_pred,
        overall_confidence=overall_conf,
        overall_probabilities=mean_probs,
        model_architecture=active_arch,
        abnormal_threshold=request.abnormal_threshold,
        attention_summary=primary_slice.attention_summary if primary_slice.visualization_available else None,
        model_version=model_version,
    )

    summary_text = build_review_summary(
        scan_id=scan_id,
        slices_analyzed=len(slices),
        flagged_indices=flagged_indices,
        overall_prediction=overall_pred,
        overall_confidence=overall_conf,
        overall_probabilities=mean_probs,
        model_architecture=active_arch,
        abnormal_threshold=request.abnormal_threshold,
    )

    result = AnalysisResult(
        id=scan_id,
        upload_id=request.upload_id,
        filename=upload_record["filename"],
        analyzed_at=analyzed_at,
        uploaded_at=upload_record.get("uploaded_at"),
        image_dimensions=upload_record.get("dimensions"),
        model_architecture=active_arch,
        classes=active_classes,
        abnormal_threshold=request.abnormal_threshold,
        slices_analyzed=len(slices),
        flagged_slices_count=len(flagged_indices),
        flagged_slice_indices=flagged_indices,
        overall_prediction=overall_pred,
        overall_confidence=overall_conf,
        overall_probabilities=mean_probs,
        status=review_status,
        slice_predictions=slice_predictions,
        patient_summary=patient_text,
        doctor_summary=doctor_text,
        review_summary=summary_text,
        limitations=STANDARD_LIMITATIONS,
        disclaimer=DISCLAIMER,
        owner_user_id=(
            linked_patient["linked_user_id"]
            if linked_patient and linked_patient.get("linked_user_id")
            else (current_user["id"] if current_user else None)
        ),
        owner_name=(
            linked_patient["full_name"]
            if linked_patient
            else (current_user["name"] if current_user else None)
        ),
        owner_role="patient" if linked_patient else (current_user["role"] if current_user else None),
        patient_id=linked_patient["patient_id"] if linked_patient else None,
        patient_name=linked_patient["full_name"] if linked_patient else None,
        uploaded_by_doctor_id=(
            current_user["id"] if current_user and current_user.get("role") == "doctor" else None
        ),
        modality=request.modality or "MRI",
        scan_type=request.scan_type or "Brain MRI",
        scan_id=scan_id,
        prediction=overall_pred,
        confidence=overall_conf,
        flagged_slices=flagged_indices,
        visualization_available=vis_available,
        visualization_type="gradcam" if vis_available else None,
        original_image=primary_slice.original_image,
        heatmap_image=primary_slice.heatmap_image,
        overlay_image=primary_slice.overlay_image,
        model_explanation=model_explanation,
        model_version=model_version,
        prediction_margin=primary_slice.prediction_margin,
        is_uncertain=primary_slice.is_uncertain,
        confidence_tier=primary_slice.confidence_tier,
        validation=primary_validation,
        prediction_available=True,
    )

    save_analysis(result.model_dump())

    if linked_patient:
        record_scan_link(
            scan_id=scan_id,
            patient_id=linked_patient["patient_id"],
            uploaded_by=current_user["id"] if current_user else "system",
            modality=request.modality or "MRI",
            scan_type=request.scan_type or "Brain MRI",
            upload_date=analyzed_at,
            status_value=review_status,
            predicted_class=overall_pred,
            confidence=overall_conf,
            flagged_slices_count=len(flagged_indices),
            slices_analyzed=len(slices),
        )
        log_audit(
            current_user["id"] if current_user else "system",
            current_user["role"] if current_user else "system",
            "scan_analyzed",
            "scan",
            scan_id,
            f"patient_id={linked_patient['patient_id']}",
        )

    # Real event-driven notifications (strictly isolated, privacy-safe, deduped)
    doctor_recipient_id = (
        linked_patient["created_by_doctor_id"]
        if linked_patient
        else (current_user["id"] if current_user["role"] == "doctor" else None)
    )
    if doctor_recipient_id:
        pid_label = f" for patient {linked_patient['patient_id']}" if linked_patient else ""
        create_notification(
            recipient_user_id=doctor_recipient_id,
            title="New MRI Scan Analyzed & Report Ready",
            message=f"Scan {scan_id}{pid_label} completed AI analysis. Pending clinical review.",
            notification_type="report_ready",
            related_patient_id=linked_patient["patient_id"] if linked_patient else None,
            related_scan_id=scan_id,
            dedupe_key=f"doc_scan_ready:{doctor_recipient_id}:{scan_id}",
        )
        create_notification(
            recipient_user_id=doctor_recipient_id,
            title="Pending Clinical Review",
            message=f"Scan {scan_id}{pid_label} requires your clinical review.",
            notification_type="review_pending",
            related_patient_id=linked_patient["patient_id"] if linked_patient else None,
            related_scan_id=scan_id,
            dedupe_key=f"doc_review_pending:{doctor_recipient_id}:{scan_id}",
        )

    patient_recipient_id = (
        linked_patient.get("linked_user_id")
        if linked_patient
        else (current_user["id"] if current_user["role"] == "patient" else None)
    )
    if patient_recipient_id:
        create_notification(
            recipient_user_id=patient_recipient_id,
            title="Your MRI Report Is Ready",
            message=f"Your MRI scan ({scan_id}) has finished processing and your easy-to-understand summary is ready to view.",
            notification_type="report_ready",
            related_patient_id=linked_patient["patient_id"] if linked_patient else None,
            related_scan_id=scan_id,
            dedupe_key=f"pat_scan_ready:{patient_recipient_id}:{scan_id}",
        )

    if settings.cleanup_uploads and stored_path.exists():
        try:
            stored_path.unlink()
        except OSError:
            pass
        remove_upload_record(request.upload_id)

    return result
