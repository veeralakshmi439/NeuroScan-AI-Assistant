from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Optional

from app.config import settings

_lock = threading.Lock()


def _uploads_index_path() -> Path:
    return Path(settings.data_dir) / "uploads_index.json"


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def register_upload(upload_id: str, record: dict[str, Any]) -> None:
    with _lock:
        index = _read_json(_uploads_index_path(), {})
        index[upload_id] = record
        _write_json(_uploads_index_path(), index)


def get_upload(upload_id: str) -> Optional[dict[str, Any]]:
    with _lock:
        index = _read_json(_uploads_index_path(), {})
        return index.get(upload_id)


def remove_upload_record(upload_id: str) -> None:
    with _lock:
        index = _read_json(_uploads_index_path(), {})
        if upload_id in index:
            del index[upload_id]
            _write_json(_uploads_index_path(), index)


def save_analysis(result: dict[str, Any]) -> None:
    with _lock:
        result_path = settings.results_dir / f"{result['id']}.json"
        _write_json(result_path, result)

        history: list[dict[str, Any]] = _read_json(settings.history_file, [])
        history = [h for h in history if h.get("id") != result["id"]]
        history.insert(
            0,
            {
                "id": result["id"],
                "filename": result["filename"],
                "analyzed_at": result["analyzed_at"],
                "overall_prediction": result["overall_prediction"],
                "overall_confidence": result["overall_confidence"],
                "slices_analyzed": result["slices_analyzed"],
                "flagged_slices_count": result["flagged_slices_count"],
                "status": result["status"],
                "model_architecture": result["model_architecture"],
                "owner_user_id": result.get("owner_user_id"),
                "owner_name": result.get("owner_name"),
                "owner_role": result.get("owner_role"),
                "patient_id": result.get("patient_id"),
                "patient_name": result.get("patient_name"),
                "uploaded_by_doctor_id": result.get("uploaded_by_doctor_id"),
                "modality": result.get("modality", "MRI"),
                "scan_type": result.get("scan_type", "Brain MRI"),
            },
        )
        _write_json(settings.history_file, history)


def get_analysis(analysis_id: str) -> Optional[dict[str, Any]]:
    # Guard against path traversal
    safe_id = Path(analysis_id).name
    result_path = settings.results_dir / f"{safe_id}.json"
    if not result_path.exists():
        return None
    return _read_json(result_path, None)


def list_history() -> list[dict[str, Any]]:
    with _lock:
        return _read_json(settings.history_file, [])


def delete_analysis(analysis_id: str) -> bool:
    safe_id = Path(analysis_id).name
    with _lock:
        result_path = settings.results_dir / f"{safe_id}.json"
        existed = result_path.exists()
        if existed:
            result_path.unlink()
        history: list[dict[str, Any]] = _read_json(settings.history_file, [])
        new_history = [h for h in history if h.get("id") != safe_id]
        if len(new_history) != len(history):
            _write_json(settings.history_file, new_history)
            existed = True
        return existed


def update_clinical_review(
    analysis_id: str,
    status_label: str,
    comments: str | None,
    reviewer: dict[str, Any],
    reviewed_at: str,
    checkup_date: str | None = None,
) -> Optional[dict[str, Any]]:
    safe_id = Path(analysis_id).name
    with _lock:
        result_path = settings.results_dir / f"{safe_id}.json"
        if not result_path.exists():
            return None
        record = _read_json(result_path, None)
        if not record:
            return None
        record["clinical_review_status"] = status_label
        record["reviewed_by_id"] = reviewer["id"]
        record["reviewed_by_name"] = reviewer["name"]
        record["reviewed_at"] = reviewed_at
        record["review_comments"] = (comments or "").strip() or None
        if checkup_date is not None:
            record["checkup_date"] = checkup_date.strip() or None
        _write_json(result_path, record)
        return record
