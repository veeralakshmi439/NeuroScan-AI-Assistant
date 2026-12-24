from __future__ import annotations

from typing import Any, Optional

from app.services.db import (
    count_unread_notifications,
    get_doctor_dashboard_stats,
    get_patient_by_linked_user,
    get_patient_by_pid,
    list_historical_scans_for_doctor,
    list_historical_scans_for_patient_user,
    list_notifications_for_user,
    list_patients_for_doctor,
    list_scans_for_patient,
    list_support_requests_for_user,
)
from app.services.storage import get_analysis, list_history


def get_current_user_profile(user: dict[str, Any]) -> dict[str, Any]:
    """Return safe profile summary for the authenticated user."""
    profile: dict[str, Any] = {
        "id": user["id"],
        "name": user.get("name") or "User",
        "role": user.get("role"),
    }
    if user.get("role") == "patient":
        linked = get_patient_by_linked_user(user["id"])
        profile["linked_patient_id"] = linked["patient_id"] if linked else None
        profile["linked_patient_name"] = linked["full_name"] if linked else None
    return profile


def search_authorized_patients(user: dict[str, Any], name_query: str) -> list[dict[str, Any]]:
    """Search ONLY patients the authenticated user is authorized to access."""
    q = (name_query or "").strip().lower()
    if not q:
        return []
    role = user.get("role")
    if role == "doctor":
        patients = list_patients_for_doctor(user["id"])
        exact = [p for p in patients if q == (p.get("full_name") or "").lower() or q == (p.get("patient_id") or "").lower()]
        if exact:
            return exact
        return [
            p
            for p in patients
            if q in (p.get("full_name") or "").lower()
            or q in (p.get("patient_id") or "").lower()
        ]
    if role == "patient":
        linked = get_patient_by_linked_user(user["id"])
        if linked and (q in (linked.get("full_name") or "").lower() or q == (linked.get("patient_id") or "").lower()):
            return [linked]
        return []
    return []


def get_patient_details(user: dict[str, Any], patient_id: str) -> Optional[dict[str, Any]]:
    pat = get_patient_by_pid(patient_id)
    if not pat:
        return None
    if user.get("role") == "doctor" and pat.get("created_by_doctor_id") != user["id"]:
        return None
    if user.get("role") == "patient" and pat.get("linked_user_id") != user["id"]:
        return None
    return pat


def get_patient_scan_history(user: dict[str, Any], patient_id: Optional[str] = None) -> list[dict[str, Any]]:
    role = user.get("role")
    uid = user["id"]
    if role == "doctor":
        if not patient_id:
            return []
        pat = get_patient_details(user, patient_id)
        if not pat:
            return []
        return list_scans_for_patient(patient_id)

    if role == "patient":
        linked = get_patient_by_linked_user(uid)
        by_id: dict[str, dict[str, Any]] = {}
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
                    "clinical_review_status": "Pending radiologist review",
                }
        return sorted(by_id.values(), key=lambda x: x.get("upload_date") or "", reverse=True)
    return []


def get_latest_scan(user: dict[str, Any], patient_id: Optional[str] = None) -> Optional[dict[str, Any]]:
    scans = get_patient_scan_history(user, patient_id=patient_id)
    return scans[0] if scans else None


def get_ai_analysis(user: dict[str, Any], scan_id: str) -> Optional[dict[str, Any]]:
    scan = get_analysis(scan_id)
    if not scan:
        return None
    role = user.get("role")
    uid = user["id"]
    if role == "doctor":
        if scan.get("patient_id"):
            pat = get_patient_by_pid(scan["patient_id"])
            if not pat or pat.get("created_by_doctor_id") != uid:
                return None
            return scan
        return scan if scan.get("uploaded_by_doctor_id") == uid else None
    if role == "patient":
        linked = get_patient_by_linked_user(uid)
        owns_via_pid = bool(linked and scan.get("patient_id") == linked["patient_id"])
        return scan if (scan.get("owner_user_id") == uid or owns_via_pid) else None
    return None


def get_scan_probabilities(user: dict[str, Any], scan_id: str) -> Optional[dict[str, float]]:
    scan = get_ai_analysis(user, scan_id)
    if not scan:
        return None
    return scan.get("overall_probabilities") or {}


def get_gradcam_information(user: dict[str, Any], scan_id: str) -> Optional[dict[str, Any]]:
    scan = get_ai_analysis(user, scan_id)
    if not scan:
        return None
    return {
        "visualization_available": bool(scan.get("visualization_available")),
        "visualization_type": scan.get("visualization_type"),
        "model_explanation": scan.get("model_explanation"),
    }


def get_historical_scans(user: dict[str, Any], patient_id: Optional[str] = None) -> list[dict[str, Any]]:
    role = user.get("role")
    uid = user["id"]
    if role == "doctor":
        if patient_id:
            pat = get_patient_details(user, patient_id)
            if not pat:
                return []
            return list_historical_scans_for_doctor(uid, patient_id=patient_id)
        return list_historical_scans_for_doctor(uid)
    if role == "patient":
        linked = get_patient_by_linked_user(uid)
        return list_historical_scans_for_patient_user(uid, linked["patient_id"] if linked else None)
    return []


def get_report_status(user: dict[str, Any], scan_id: str) -> Optional[dict[str, Any]]:
    scan = get_ai_analysis(user, scan_id)
    if not scan:
        return None
    return {
        "scan_id": scan.get("scan_id") or scan.get("id"),
        "clinical_review_status": scan.get("clinical_review_status") or "Pending radiologist review",
        "reviewed_by_name": scan.get("reviewed_by_name"),
        "review_comments": scan.get("review_comments"),
        "analyzed_at": scan.get("analyzed_at"),
    }


def get_registered_patient_count(user: dict[str, Any]) -> int:
    if user.get("role") != "doctor":
        return 0
    return int(get_doctor_dashboard_stats(user["id"]).get("total_patients", 0))


def get_pending_analysis_info(user: dict[str, Any]) -> dict[str, Any]:
    if user.get("role") != "doctor":
        return {"pending_reviews": 0, "patients_without_scans": []}
    stats = get_doctor_dashboard_stats(user["id"])
    all_pats = list_patients_for_doctor(user["id"])
    without_scans = [p for p in all_pats if int(p.get("scan_count", 0)) == 0]
    pending_rev = [p for p in all_pats if p.get("latest_review_status") == "Pending radiologist review"]
    return {
        "total_patients": stats["total_patients"],
        "total_scans": stats["total_scans"],
        "completed_analyses": stats["completed_analyses"],
        "pending_reviews": stats["pending_reviews"],
        "pending_review_patients": pending_rev[:10],
        "patients_without_scans": without_scans[:10],
    }


def get_user_notifications_summary(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "unread_count": count_unread_notifications(user["id"]),
        "recent": list_notifications_for_user(user["id"], limit=5),
    }


def get_user_support_summary(user: dict[str, Any]) -> list[dict[str, Any]]:
    return list_support_requests_for_user(user["id"])
