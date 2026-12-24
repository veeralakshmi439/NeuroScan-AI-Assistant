from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.routes.auth import get_required_current_user
from app.routes.reports import _authorize_scan_access
from app.schemas.prediction import AnalysisResult, HistoryItem
from app.services.db import get_patient_by_linked_user, get_patient_by_pid, log_audit
from app.services.storage import delete_analysis, get_analysis, list_history

router = APIRouter(prefix="/api", tags=["History"])


def _doctor_can_access_item(item: dict, doctor_id: str) -> bool:
    pid = item.get("patient_id")
    if pid:
        pat = get_patient_by_pid(pid)
        return bool(pat and pat["created_by_doctor_id"] == doctor_id)
    return item.get("uploaded_by_doctor_id") == doctor_id


@router.get("/history", response_model=list[HistoryItem])
def get_history(current_user: dict = Depends(get_required_current_user)) -> list[HistoryItem]:
    items = list_history()
    role = current_user["role"]
    uid = current_user["id"]

    if role == "patient":
        linked = get_patient_by_linked_user(uid)
        items = [
            it for it in items
            if it.get("owner_user_id") == uid
            or (linked and it.get("patient_id") == linked["patient_id"])
        ]
    elif role == "doctor":
        items = [it for it in items if _doctor_can_access_item(it, uid)]
    else:
        items = []

    return [HistoryItem(**item) for item in items]


@router.get("/results/{analysis_id}", response_model=AnalysisResult)
def get_result(
    analysis_id: str,
    current_user: dict = Depends(get_required_current_user),
) -> AnalysisResult:
    data = _authorize_scan_access(analysis_id, current_user)
    return AnalysisResult(**data)


@router.delete("/history/{analysis_id}", status_code=status.HTTP_200_OK)
def remove_result(
    analysis_id: str,
    current_user: dict = Depends(get_required_current_user),
) -> dict[str, str]:
    data = _authorize_scan_access(analysis_id, current_user)
    # Patients may only delete scans they uploaded directly (not doctor-created clinical records)
    if current_user["role"] == "patient" and data.get("uploaded_by_doctor_id"):
        log_audit(current_user["id"], "patient", "access_denied", "scan_delete", analysis_id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied.",
        )
    deleted = delete_analysis(analysis_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Requested scan was not found.",
        )
    log_audit(current_user["id"], current_user["role"], "scan_deleted", "scan", analysis_id)
    return {"deleted": analysis_id}
