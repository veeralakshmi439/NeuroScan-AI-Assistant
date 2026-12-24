from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

from app.routes.auth import get_required_current_user
from app.schemas.prediction import AnalysisResult
from app.services.db import (
    create_notification,
    get_patient_by_linked_user,
    get_patient_by_pid,
    log_audit,
    sync_scan_review_status,
)
from app.services.reports import build_role_report, generate_report_pdf
from app.services.storage import get_analysis, update_clinical_review

router = APIRouter(prefix="/api/scans", tags=["Role-Based Reports"])
role_pdf_router = APIRouter(prefix="/api", tags=["Role-Based Reports"])


def _get_authorized_patient_record(scan: dict, current_user: dict) -> dict | None:
    if scan.get("patient_id"):
        return get_patient_by_pid(scan["patient_id"])
    if current_user.get("role") == "patient":
        return get_patient_by_linked_user(current_user["id"])
    return None


def _render_pdf_response(scan: dict, current_user: dict, lang: str = "en") -> Response:
    norm_lang = lang if lang in ("en", "te", "hi") else "en"
    patient_record = _get_authorized_patient_record(scan, current_user)
    report = build_role_report(scan, current_user, patient_record=patient_record)
    pdf_bytes = generate_report_pdf(report, lang=norm_lang)
    log_audit(current_user["id"], current_user["role"], "pdf_downloaded", "scan", report["scan_id"], f"lang={norm_lang}")
    prefix = "professional_mri_report" if current_user["role"] == "doctor" else "patient_mri_summary"
    filename = f"{prefix}_{report['scan_id']}_{norm_lang}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


class ClinicalReviewUpdate(BaseModel):
    status: str = Field(..., pattern="^(Pending radiologist review|Reviewed)$")
    comments: Optional[str] = Field(default=None, max_length=2000)
    checkup_date: Optional[str] = Field(default=None, max_length=10)


def _authorize_scan_access(scan_id: str, current_user: dict) -> dict:
    scan = get_analysis(scan_id)
    if scan is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Requested scan was not found.",
        )
    role = current_user["role"]
    uid = current_user["id"]

    if role == "patient":
        linked = get_patient_by_linked_user(uid)
        owns_via_patient = bool(linked and scan.get("patient_id") == linked["patient_id"])
        owns_directly = scan.get("owner_user_id") == uid
        if not (owns_directly or owns_via_patient):
            log_audit(uid, role, "access_denied", "scan", scan_id)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied.",
            )
        return scan

    if role == "doctor":
        # Strict doctor ownership: doctor can ONLY view scans of their own registered patients
        # or scans they personally uploaded without a patient link.
        if scan.get("patient_id"):
            pat = get_patient_by_pid(scan["patient_id"])
            if not pat or pat["created_by_doctor_id"] != uid:
                log_audit(uid, role, "access_denied", "scan", scan_id)
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Access denied.",
                )
            return scan
        if scan.get("uploaded_by_doctor_id") == uid:
            return scan
        log_audit(uid, role, "access_denied", "scan", scan_id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied.",
        )

    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")


@router.get("/{scan_id}/results", response_model=AnalysisResult)
def get_scan_results(
    scan_id: str,
    current_user: dict = Depends(get_required_current_user),
) -> AnalysisResult:
    scan = _authorize_scan_access(scan_id, current_user)
    log_audit(current_user["id"], current_user["role"], "scan_viewed", "scan", scan_id)
    return AnalysisResult(**scan)


@router.get("/{scan_id}/report")
def get_scan_report(
    scan_id: str,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    scan = _authorize_scan_access(scan_id, current_user)
    log_audit(current_user["id"], current_user["role"], "report_viewed", "scan", scan_id)
    patient_record = _get_authorized_patient_record(scan, current_user)
    return build_role_report(scan, current_user, patient_record=patient_record)


@router.get("/{scan_id}/report/pdf")
def download_scan_report_pdf(
    scan_id: str,
    lang: str = Query(default="en", pattern="^(en|te|hi)$"),
    current_user: dict = Depends(get_required_current_user),
) -> Response:
    scan = _authorize_scan_access(scan_id, current_user)
    return _render_pdf_response(scan, current_user, lang=lang)


@role_pdf_router.get("/doctor/scans/{scan_id}/report/pdf")
def download_doctor_scan_report_pdf(
    scan_id: str,
    lang: str = Query(default="en", pattern="^(en|te|hi)$"),
    current_user: dict = Depends(get_required_current_user),
) -> Response:
    if current_user["role"] != "doctor":
        log_audit(current_user["id"], current_user["role"], "access_denied", "doctor_pdf", scan_id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Doctor access required.",
        )
    scan = _authorize_scan_access(scan_id, current_user)
    return _render_pdf_response(scan, current_user, lang=lang)


@role_pdf_router.get("/patient/scans/{scan_id}/report/pdf")
def download_patient_scan_report_pdf(
    scan_id: str,
    lang: str = Query(default="en", pattern="^(en|te|hi)$"),
    current_user: dict = Depends(get_required_current_user),
) -> Response:
    if current_user["role"] != "patient":
        log_audit(current_user["id"], current_user["role"], "access_denied", "patient_pdf", scan_id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Patient access required.",
        )
    scan = _authorize_scan_access(scan_id, current_user)
    return _render_pdf_response(scan, current_user, lang=lang)


@router.post("/{scan_id}/review")
def submit_clinical_review(
    scan_id: str,
    payload: ClinicalReviewUpdate,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    if current_user["role"] != "doctor":
        log_audit(current_user["id"], current_user["role"], "access_denied", "scan_review", scan_id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only authorized doctors can update clinical review status.",
        )
    # CRITICAL: enforce doctor ownership before allowing clinical review edits
    _authorize_scan_access(scan_id, current_user)
    updated = update_clinical_review(
        analysis_id=scan_id,
        status_label=payload.status,
        comments=payload.comments,
        reviewer=current_user,
        reviewed_at=datetime.now(timezone.utc).isoformat(),
        checkup_date=payload.checkup_date,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Requested scan was not found.",
        )
    sync_scan_review_status(scan_id, payload.status)
    log_audit(current_user["id"], "doctor", "clinical_review_updated", "scan", scan_id, payload.status)
    patient_record = _get_authorized_patient_record(updated, current_user)
    if patient_record and patient_record.get("linked_user_id"):
        create_notification(
            recipient_user_id=patient_record["linked_user_id"],
            title="Doctor Updated Your MRI Report",
            message=f"Your doctor updated the review status for scan {scan_id} to '{payload.status}'.",
            notification_type="report_reviewed",
            related_patient_id=patient_record["patient_id"],
            related_scan_id=scan_id,
            dedupe_key=f"pat_reviewed:{scan_id}:{updated.get('reviewed_at', '')}",
        )
    return build_role_report(updated, current_user, patient_record=patient_record)
