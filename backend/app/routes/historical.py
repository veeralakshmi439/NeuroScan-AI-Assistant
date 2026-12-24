from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse

from ai.image_validation import validate_mri_image
from app.config import settings
from app.routes.auth import get_required_current_user
from app.schemas.prediction import AnalysisResult, SlicePrediction
from app.services.db import (
    create_historical_scan,
    create_notification,
    delete_historical_scan_record,
    get_historical_scan_by_hid,
    get_patient_by_linked_user,
    get_patient_by_pid,
    link_historical_analysis,
    list_historical_scans_for_doctor,
    list_historical_scans_for_patient_user,
    log_audit,
)
from app.services.inference import inference_service
from app.services.preprocessing import extract_mri_slices, image_to_data_url
from app.services.storage import save_analysis
from app.services.summary import (
    DISCLAIMER,
    STANDARD_LIMITATIONS,
    aggregate_slice_predictions,
    build_doctor_summary,
    build_patient_summary,
    build_review_summary,
)
from app.utils.validation import sanitize_filename, validate_file_size, validate_upload_extension

router = APIRouter(prefix="/api/historical-scans", tags=["Historical MRI Scans"])

REPORT_ALLOWED_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".txt"}
MAX_REPORT_BYTES = 15 * 1024 * 1024


def _historical_dir() -> Path:
    p = Path(settings.data_dir) / "historical_scans"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _authorize_historical_access(historical_id: str, current_user: dict, include_paths: bool = False) -> dict:
    rec = get_historical_scan_by_hid(historical_id, include_paths=include_paths)
    if not rec:
        raise HTTPException(status_code=404, detail="Historical scan not found.")
    role = current_user.get("role")
    uid = current_user.get("id")

    if role == "patient":
        linked = get_patient_by_linked_user(uid)
        owns_via_pid = bool(linked and rec.get("patient_id") == linked["patient_id"])
        if rec.get("owner_user_id") != uid and not owns_via_pid:
            log_audit(uid, role, "access_denied", "historical_scan", historical_id)
            raise HTTPException(status_code=403, detail="Access denied.")
        return rec

    if role == "doctor":
        if not rec.get("patient_id"):
            log_audit(uid, role, "access_denied", "historical_scan", historical_id)
            raise HTTPException(status_code=403, detail="Access denied.")
        pat = get_patient_by_pid(rec["patient_id"])
        if not pat or pat["created_by_doctor_id"] != uid:
            log_audit(uid, role, "access_denied", "historical_scan", historical_id)
            raise HTTPException(status_code=403, detail="Access denied.")
        return rec

    raise HTTPException(status_code=403, detail="Access denied.")


@router.post("", status_code=status.HTTP_201_CREATED)
async def upload_historical_scan(
    file: UploadFile = File(...),
    original_scan_date: Optional[str] = Form(default=None),
    previous_hospital_name: Optional[str] = Form(default=None),
    scan_modality: Optional[str] = Form(default=None),
    scan_sequence: Optional[str] = Form(default=None),
    body_region: Optional[str] = Form(default="Brain"),
    patient_notes: Optional[str] = Form(default=None),
    previous_report: Optional[UploadFile] = File(default=None),
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    if current_user.get("role") != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only patients can upload previous hospital MRI scans to their own record.",
        )

    safe_name = sanitize_filename(file.filename or "historical_mri")
    ext = validate_upload_extension(safe_name)
    content = await file.read()
    validate_file_size(len(content), settings.max_upload_mb)

    hdir = _historical_dir()
    scan_path = hdir / f"{uuid.uuid4().hex[:14]}{ext}"
    scan_path.write_bytes(content)

    # Validate file integrity/decodability ONLY — do NOT run AI disease classification automatically!
    try:
        slices = extract_mri_slices(scan_path, ext, max_slices=1)
        if not slices:
            if scan_path.exists():
                scan_path.unlink()
            raise HTTPException(status_code=400, detail="Could not read a valid image from the uploaded file.")
    except HTTPException:
        if scan_path.exists():
            scan_path.unlink()
        raise
    except Exception as exc:
        if scan_path.exists():
            scan_path.unlink()
        raise HTTPException(
            status_code=400,
            detail="Unable to read the uploaded scan file. It may be corrupted or unsupported.",
        ) from exc

    rep_name: str | None = None
    rep_path_str: str | None = None
    if previous_report and previous_report.filename:
        safe_rep = sanitize_filename(previous_report.filename)
        rep_ext = Path(safe_rep).suffix.lower()
        if rep_ext not in REPORT_ALLOWED_EXTS:
            if scan_path.exists():
                scan_path.unlink()
            raise HTTPException(
                status_code=415,
                detail="Unsupported previous report format. Allowed: PDF, PNG, JPG, TXT.",
            )
        rep_bytes = await previous_report.read()
        if len(rep_bytes) > MAX_REPORT_BYTES:
            if scan_path.exists():
                scan_path.unlink()
            raise HTTPException(status_code=413, detail="Previous report exceeds maximum size of 15 MB.")
        if len(rep_bytes) > 0:
            rep_path = hdir / f"rep_{uuid.uuid4().hex[:14]}{rep_ext}"
            rep_path.write_bytes(rep_bytes)
            rep_name = safe_rep
            rep_path_str = str(rep_path)

    # Derive ownership strictly from authenticated backend user
    linked = get_patient_by_linked_user(current_user["id"])
    rec = create_historical_scan(
        {
            "patient_id": linked["patient_id"] if linked else None,
            "owner_user_id": current_user["id"],
            "uploaded_by": current_user["id"],
            "original_filename": safe_name,
            "scan_file_path": str(scan_path),
            "previous_hospital_name": previous_hospital_name,
            "original_scan_date": original_scan_date,
            "scan_modality": scan_modality or "MRI",
            "scan_sequence": scan_sequence,
            "body_region": body_region or "Brain",
            "previous_report_filename": rep_name,
            "previous_report_path": rep_path_str,
            "patient_notes": patient_notes,
        }
    )

    log_audit(current_user["id"], "patient", "historical_scan_uploaded", "historical_scan", rec["historical_id"])
    create_notification(
        recipient_user_id=current_user["id"],
        title="Previous MRI Scan Saved",
        message=f"Your historical MRI scan ({rec['historical_id']}) was saved separately from current AI results.",
        notification_type="historical_uploaded",
        related_patient_id=rec.get("patient_id"),
        dedupe_key=f"hist_pat:{rec['historical_id']}",
    )
    if linked and linked.get("created_by_doctor_id"):
        create_notification(
            recipient_user_id=linked["created_by_doctor_id"],
            title="Previous Hospital MRI Uploaded",
            message=f"Patient {linked['patient_id']} added a historical MRI scan ({rec['historical_id']}).",
            notification_type="historical_uploaded",
            related_patient_id=linked["patient_id"],
            dedupe_key=f"hist_doc:{rec['historical_id']}",
        )
    return rec


@router.get("")
def list_historical_scans(
    patient_id: Optional[str] = Query(default=None),
    current_user: dict = Depends(get_required_current_user),
) -> list[dict]:
    role = current_user.get("role")
    uid = current_user.get("id")
    if role == "patient":
        linked = get_patient_by_linked_user(uid)
        return list_historical_scans_for_patient_user(uid, linked["patient_id"] if linked else None)
    if role == "doctor":
        if patient_id:
            pat = get_patient_by_pid(patient_id)
            if not pat or pat["created_by_doctor_id"] != uid:
                log_audit(uid, role, "access_denied", "patient_historical_scans", patient_id)
                raise HTTPException(status_code=403, detail="Access denied.")
            return list_historical_scans_for_doctor(uid, patient_id=patient_id)
        return list_historical_scans_for_doctor(uid)
    raise HTTPException(status_code=403, detail="Access denied.")


@router.get("/{historical_id}/image")
def get_historical_scan_image(
    historical_id: str,
    current_user: dict = Depends(get_required_current_user),
):
    rec = _authorize_historical_access(historical_id, current_user, include_paths=True)
    fp = Path(rec["scan_file_path"])
    if not fp.exists():
        raise HTTPException(status_code=404, detail="Scan image file not found.")
    return FileResponse(path=str(fp), filename=rec["original_filename"])


@router.get("/{historical_id}/report")
def get_historical_previous_report(
    historical_id: str,
    current_user: dict = Depends(get_required_current_user),
):
    rec = _authorize_historical_access(historical_id, current_user, include_paths=True)
    rp = rec.get("previous_report_path")
    if not rp:
        raise HTTPException(status_code=404, detail="No previous hospital report attached.")
    fp = Path(rp)
    if not fp.exists():
        raise HTTPException(status_code=404, detail="Previous hospital report file not found.")
    return FileResponse(path=str(fp), filename=rec.get("previous_report_filename") or fp.name)


@router.delete("/{historical_id}")
def delete_historical_scan(
    historical_id: str,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    if current_user.get("role") != "patient":
        raise HTTPException(status_code=403, detail="Only the owning patient can delete their historical scan.")
    removed = delete_historical_scan_record(historical_id, current_user["id"])
    if not removed:
        raise HTTPException(status_code=404, detail="Historical scan not found.")
    for key in ("scan_file_path", "previous_report_path"):
        p = removed.get(key)
        if p and Path(p).exists():
            try:
                Path(p).unlink()
            except OSError:
                pass
    log_audit(current_user["id"], "patient", "historical_scan_deleted", "historical_scan", historical_id)
    return {"deleted": True, "historical_id": historical_id}


@router.post("/{historical_id}/analyze")
def analyze_historical_scan(
    historical_id: str,
    current_user: dict = Depends(get_required_current_user),
):
    """Explicit opt-in AI analysis of a stored historical scan using the exact existing
    validation -> inference -> Grad-CAM pipeline. Never overwrites current scans.
    """
    rec = _authorize_historical_access(historical_id, current_user, include_paths=True)
    if not inference_service.active_ready:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "MODEL_NOT_READY",
                "message": inference_service.active_error or "Model weights are not loaded.",
            },
        )

    fp = Path(rec["scan_file_path"])
    if not fp.exists():
        raise HTTPException(status_code=404, detail="Stored historical scan image not found.")
    ext = fp.suffix.lower()
    slices = extract_mri_slices(fp, ext, max_slices=settings.max_slices_per_scan)
    if not slices:
        raise HTTPException(status_code=400, detail="Could not decode slices from historical scan.")

    # Mandatory pre-inference validation gate
    for sl in slices:
        vr = validate_mri_image(sl)
        if not vr.is_valid:
            return JSONResponse(
                status_code=422,
                content={
                    "success": False,
                    "status": "VALIDATION_FAILED",
                    "prediction_available": False,
                    "prediction": None,
                    "confidence": None,
                    "gradcam_available": False,
                    "validation": vr.to_dict(),
                    "message": "Please upload a valid brain MRI scan for analysis.",
                },
            )

    raw_preds = inference_service.predict_with_gradcam(slices, abnormal_threshold=settings.abnormal_threshold)
    if not raw_preds:
        return JSONResponse(status_code=500, content={"success": False, "status": "INFERENCE_ERROR", "message": "Model returned no predictions."})
    for sp in raw_preds:
        probs = sp.get("probabilities") or {}
        if not math.isfinite(float(sp.get("confidence", float("nan")))) or not probs or any(not math.isfinite(float(v)) for v in probs.values()):
            return JSONResponse(status_code=500, content={"success": False, "status": "INFERENCE_ERROR", "message": "Model produced invalid numeric output."})

    overall_pred, overall_conf, mean_probs, flagged_indices = aggregate_slice_predictions(raw_preds)
    if overall_conf < settings.low_confidence_threshold:
        return JSONResponse(
            status_code=200,
            content={
                "success": False,
                "status": "LOW_CONFIDENCE",
                "prediction_available": False,
                "prediction": None,
                "confidence": round(float(overall_conf), 6),
                "gradcam_available": False,
                "message": "AI analysis is inconclusive. Please request a radiologist review.",
            },
        )

    scan_id = f"HIS-AI-{uuid.uuid4().hex[:8].upper()}"
    analyzed_at = datetime.now(timezone.utc).isoformat()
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
    primary = slice_predictions[flagged_indices[0]] if flagged_indices else slice_predictions[0]
    active_arch = inference_service.active_architecture
    active_classes = inference_service.active_classes
    review_status = "flagged_for_review" if flagged_indices else "no_flag_detected"
    vis_available = any(sp.visualization_available for sp in slice_predictions)

    pat = get_patient_by_pid(rec["patient_id"]) if rec.get("patient_id") else None
    result = AnalysisResult(
        id=scan_id,
        upload_id=historical_id,
        filename=rec["original_filename"],
        analyzed_at=analyzed_at,
        uploaded_at=rec["uploaded_at"],
        image_dimensions={"width": slices[0].size[0], "height": slices[0].size[1]},
        model_architecture=active_arch,
        classes=active_classes,
        abnormal_threshold=settings.abnormal_threshold,
        slices_analyzed=len(slices),
        flagged_slices_count=len(flagged_indices),
        flagged_slice_indices=flagged_indices,
        overall_prediction=overall_pred,
        overall_confidence=overall_conf,
        overall_probabilities=mean_probs,
        status=review_status,
        slice_predictions=slice_predictions,
        patient_summary=build_patient_summary(len(slices), flagged_indices, overall_pred, overall_conf),
        doctor_summary=build_doctor_summary(scan_id, len(slices), flagged_indices, overall_pred, overall_conf, mean_probs, active_arch, settings.abnormal_threshold),
        review_summary=build_review_summary(scan_id, len(slices), flagged_indices, overall_pred, overall_conf, mean_probs, active_arch, settings.abnormal_threshold),
        limitations=STANDARD_LIMITATIONS,
        disclaimer=DISCLAIMER,
        owner_user_id=rec["owner_user_id"],
        owner_name=pat["full_name"] if pat else current_user.get("name"),
        owner_role="patient",
        patient_id=rec.get("patient_id"),
        patient_name=pat["full_name"] if pat else None,
        uploaded_by_doctor_id=pat["created_by_doctor_id"] if pat else None,
        modality=rec.get("scan_modality") or "MRI",
        scan_type="Historical / Previous Hospital Scan (AI-Assisted Review)",
        scan_id=scan_id,
        prediction=overall_pred,
        confidence=overall_conf,
        flagged_slices=flagged_indices,
        visualization_available=vis_available,
        visualization_type="gradcam" if vis_available else None,
        original_image=primary.original_image,
        heatmap_image=primary.heatmap_image,
        overlay_image=primary.overlay_image,
        model_explanation=primary.attention_summary if primary.visualization_available else "Abnormal region localization is currently unavailable for this model.",
        model_version=active_arch,
        prediction_available=True,
    )
    save_analysis(result.model_dump())
    link_historical_analysis(historical_id, scan_id)
    log_audit(current_user["id"], current_user["role"], "historical_scan_analyzed", "historical_scan", historical_id, scan_id)
    return result
