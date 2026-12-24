from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.routes.auth import get_required_current_user
from app.schemas.patients import LinkAccountRequest, PatientCreateRequest
from app.services.db import (
    create_patient,
    generate_link_code,
    get_doctor_dashboard_stats,
    get_patient_by_linked_user,
    get_patient_by_pid,
    link_patient_account,
    list_patients_for_doctor,
    list_scans_for_patient,
    log_audit,
    update_patient,
)

router = APIRouter(prefix="/api", tags=["Patients & Dashboard"])


def _require_doctor(user: dict) -> dict:
    if user.get("role") != "doctor":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Doctor access required.",
        )
    return user


from app.services.reports import build_role_report
from app.services.storage import get_analysis, list_history


def _strip_private(patient: dict) -> dict:
    clean = dict(patient)
    clean.pop("link_code", None)
    return clean


@router.get("/doctor/dashboard")
def doctor_dashboard(current_user: dict = Depends(get_required_current_user)) -> dict:
    doctor = _require_doctor(current_user)
    stats = get_doctor_dashboard_stats(doctor["id"])
    stats["recent_patients"] = [_strip_private(p) for p in stats["recent_patients"]]
    return stats


@router.get("/patient/me")
def my_patient_profile(current_user: dict = Depends(get_required_current_user)) -> dict:
    if current_user.get("role") != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Patient access required.",
        )
    patient = get_patient_by_linked_user(current_user["id"])
    if not patient:
        return {"linked": False, "patient": None, "scans": []}
    scans = list_scans_for_patient(patient["patient_id"])
    return {"linked": True, "patient": _strip_private(patient), "scans": scans}


@router.post("/patients/link-account")
def link_account(
    payload: LinkAccountRequest,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    if current_user.get("role") != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only patient accounts can link to a patient record.",
        )
    patient, err = link_patient_account(payload.link_code, current_user["id"])
    if err or not patient:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=err or "Could not link account.",
        )
    return {"linked": True, "patient": _strip_private(patient)}


@router.get("/patients")
def list_patients(
    q: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    current_user: dict = Depends(get_required_current_user),
) -> list[dict]:
    doctor = _require_doctor(current_user)
    rows = list_patients_for_doctor(doctor["id"], query=q, status_filter=status_filter)
    return [_strip_private(r) for r in rows]


@router.post("/patients", status_code=status.HTTP_201_CREATED)
def register_patient(
    payload: PatientCreateRequest,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    doctor = _require_doctor(current_user)
    patient = create_patient(payload.model_dump(), doctor["id"])
    return _strip_private(patient)


@router.get("/patients/{patient_id}")
def get_patient_profile(
    patient_id: str,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    patient = get_patient_by_pid(patient_id)
    if not patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' not found.",
        )
    role = current_user.get("role")
    if role == "doctor" and patient["created_by_doctor_id"] != current_user["id"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to access this patient record.",
        )
    if role == "patient" and patient.get("linked_user_id") != current_user["id"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to access this patient record.",
        )

    scans = list_scans_for_patient(patient_id)
    log_audit(current_user["id"], role, "patient_viewed", "patient", patient_id)
    return {"patient": _strip_private(patient), "scans": scans}


@router.put("/patients/{patient_id}")
def edit_patient(
    patient_id: str,
    payload: PatientCreateRequest,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    doctor = _require_doctor(current_user)
    existing = get_patient_by_pid(patient_id)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' not found.",
        )
    if existing["created_by_doctor_id"] != doctor["id"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to edit this patient record.",
        )
    updated = update_patient(patient_id, payload.model_dump(), doctor["id"])
    return _strip_private(updated)


@router.post("/patients/{patient_id}/invite")
def create_patient_invite(
    patient_id: str,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    doctor = _require_doctor(current_user)
    existing = get_patient_by_pid(patient_id)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' not found.",
        )
    if existing["created_by_doctor_id"] != doctor["id"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to generate an invite for this patient.",
        )
    if existing.get("linked_user_id"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This patient record is already linked to a login account.",
        )
    code = generate_link_code(patient_id, doctor["id"])
    if not code:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not generate linking code.",
        )
    return {"patient_id": patient_id, "link_code": code}


# ---- Explicit Role-Scoped Aliases matching /api/doctor/* and /api/patient/* ----

@router.get("/doctor/patients")
def doctor_list_patients(
    q: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    current_user: dict = Depends(get_required_current_user),
) -> list[dict]:
    return list_patients(q=q, status_filter=status_filter, current_user=current_user)


@router.post("/doctor/patients", status_code=status.HTTP_201_CREATED)
def doctor_create_patient(
    payload: PatientCreateRequest,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    return register_patient(payload=payload, current_user=current_user)


@router.get("/doctor/patients/{patient_id}")
def doctor_get_patient(
    patient_id: str,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    _require_doctor(current_user)
    return get_patient_profile(patient_id=patient_id, current_user=current_user)


@router.put("/doctor/patients/{patient_id}")
def doctor_update_patient(
    patient_id: str,
    payload: PatientCreateRequest,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    return edit_patient(patient_id=patient_id, payload=payload, current_user=current_user)


@router.get("/doctor/patients/{patient_id}/scans")
def doctor_get_patient_scans(
    patient_id: str,
    current_user: dict = Depends(get_required_current_user),
) -> list[dict]:
    profile = doctor_get_patient(patient_id=patient_id, current_user=current_user)
    return profile["scans"]


@router.get("/patient/scans")
def patient_list_scans(current_user: dict = Depends(get_required_current_user)) -> list[dict]:
    if current_user.get("role") != "patient":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Patient access required.")
    uid = current_user["id"]
    linked = get_patient_by_linked_user(uid)
    by_id: dict[str, dict] = {}
    if linked:
        for s in list_scans_for_patient(linked["patient_id"]):
            by_id[s["scan_id"]] = s
    for h in list_history():
        if h.get("owner_user_id") == uid and h["id"] not in by_id:
            by_id[h["id"]] = {
                "scan_id": h["id"],
                "patient_id": linked["patient_id"] if linked else None,
                "upload_date": h["analyzed_at"],
                "modality": h.get("modality", "MRI"),
                "scan_type": h.get("scan_type", "Brain MRI"),
                "status": h["status"],
                "predicted_class": h["overall_prediction"],
                "confidence": h["overall_confidence"],
                "flagged_slices_count": h["flagged_slices_count"],
                "slices_analyzed": h["slices_analyzed"],
            }
    return sorted(by_id.values(), key=lambda x: x.get("upload_date", ""), reverse=True)


@router.get("/patient/reports")
def patient_list_reports(current_user: dict = Depends(get_required_current_user)) -> list[dict]:
    scans = patient_list_scans(current_user=current_user)
    reports = []
    for s in scans:
        full = get_analysis(s["scan_id"])
        if full:
            reports.append(build_role_report(full, current_user))
    return reports
