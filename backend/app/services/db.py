from __future__ import annotations

import secrets
import sqlite3
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import settings

_lock = threading.Lock()


def _db_path() -> Path:
    p = Path(settings.data_dir) / "neuro_scan.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    with _lock:
        conn = _connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS patients (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    date_of_birth TEXT NOT NULL,
                    gender TEXT,
                    contact_number TEXT,
                    email TEXT,
                    address TEXT,
                    clinical_history TEXT,
                    symptoms TEXT,
                    referring_doctor TEXT,
                    previous_mri_details TEXT,
                    visit_date TEXT,
                    created_by_doctor_id TEXT NOT NULL,
                    linked_user_id TEXT UNIQUE,
                    link_code TEXT UNIQUE,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_id TEXT UNIQUE NOT NULL,
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
                    uploaded_by TEXT NOT NULL,
                    modality TEXT NOT NULL DEFAULT 'MRI',
                    scan_type TEXT NOT NULL DEFAULT 'Brain MRI',
                    upload_date TEXT NOT NULL,
                    status TEXT NOT NULL,
                    predicted_class TEXT,
                    confidence REAL,
                    flagged_slices_count INTEGER NOT NULL DEFAULT 0,
                    slices_analyzed INTEGER NOT NULL DEFAULT 1,
                    clinical_review_status TEXT NOT NULL DEFAULT 'Pending radiologist review'
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_id TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    details TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recipient_user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    notification_type TEXT NOT NULL,
                    related_patient_id TEXT,
                    related_scan_id TEXT,
                    dedupe_key TEXT UNIQUE,
                    is_read INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS support_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    user_role TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    attachment_filename TEXT,
                    attachment_path TEXT,
                    status TEXT NOT NULL DEFAULT 'Submitted',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS historical_scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    historical_id TEXT UNIQUE NOT NULL,
                    patient_id TEXT,
                    owner_user_id TEXT NOT NULL,
                    uploaded_by TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    scan_file_path TEXT NOT NULL,
                    previous_hospital_name TEXT,
                    original_scan_date TEXT,
                    uploaded_at TEXT NOT NULL,
                    scan_modality TEXT,
                    scan_sequence TEXT,
                    body_region TEXT,
                    previous_report_filename TEXT,
                    previous_report_path TEXT,
                    patient_notes TEXT,
                    record_type TEXT NOT NULL DEFAULT 'Historical / Previous Hospital Scan',
                    verification_status TEXT NOT NULL DEFAULT 'Patient-uploaded historical record',
                    linked_analysis_scan_id TEXT
                );
                CREATE TABLE IF NOT EXISTS assistant_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    message TEXT NOT NULL,
                    language TEXT NOT NULL,
                    intent TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_patients_doctor ON patients(created_by_doctor_id);
                CREATE INDEX IF NOT EXISTS idx_patients_linked_user ON patients(linked_user_id);
                CREATE INDEX IF NOT EXISTS idx_scans_patient ON scans(patient_id);
                CREATE INDEX IF NOT EXISTS idx_scans_uploaded_by ON scans(uploaded_by);
                CREATE INDEX IF NOT EXISTS idx_audit_target ON audit_logs(target_id);
                CREATE INDEX IF NOT EXISTS idx_notifications_recipient ON notifications(recipient_user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_notifications_unread ON notifications(recipient_user_id, is_read);
                CREATE INDEX IF NOT EXISTS idx_support_user ON support_requests(user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_historical_owner ON historical_scans(owner_user_id, original_scan_date DESC);
                CREATE INDEX IF NOT EXISTS idx_historical_patient ON historical_scans(patient_id);
                CREATE INDEX IF NOT EXISTS idx_assistant_user ON assistant_messages(user_id, id DESC);
                """
            )
            # Safe migration for existing databases created before visit_date was added
            try:
                conn.execute("ALTER TABLE patients ADD COLUMN visit_date TEXT;")
            except sqlite3.OperationalError:
                pass
            conn.commit()
        finally:
            conn.close()


def compute_age(dob_iso: str) -> Optional[int]:
    try:
        dob = date.fromisoformat(dob_iso)
    except Exception:
        return None
    today = date.today()
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))


def _row_to_patient(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["age"] = compute_age(d["date_of_birth"])
    d["account_linked"] = bool(d.get("linked_user_id"))
    # Never leak invite link code in list endpoints unless explicitly requested
    d["has_pending_link"] = bool(d.get("link_code"))
    return d


def log_audit(
    actor_id: str,
    actor_role: str,
    action: str,
    target_type: str,
    target_id: str,
    details: str | None = None,
) -> None:
    init_db()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO audit_logs (actor_id, actor_role, action, target_type, target_id, details, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    actor_id,
                    actor_role,
                    action,
                    target_type,
                    target_id,
                    details,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
        finally:
            conn.close()


def _next_patient_id(conn: sqlite3.Connection) -> str:
    year = datetime.now(timezone.utc).year
    prefix = f"PAT-{year}-"
    row = conn.execute(
        "SELECT patient_id FROM patients WHERE patient_id LIKE ? ORDER BY patient_id DESC LIMIT 1",
        (f"{prefix}%",),
    ).fetchone()
    if row:
        try:
            seq = int(row["patient_id"].split("-")[-1]) + 1
        except Exception:
            seq = 1
    else:
        seq = 1
    return f"{prefix}{seq:04d}"


def next_scan_id() -> str:
    init_db()
    year = datetime.now(timezone.utc).year
    prefix = f"MRI-{year}-"
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT scan_id FROM scans WHERE scan_id LIKE ? ORDER BY scan_id DESC LIMIT 1",
                (f"{prefix}%",),
            ).fetchone()
            if row:
                try:
                    seq = int(row["scan_id"].split("-")[-1]) + 1
                except Exception:
                    seq = 1
            else:
                seq = 1
            return f"{prefix}{seq:04d}"
        finally:
            conn.close()


def create_patient(data: dict[str, Any], doctor_id: str) -> dict[str, Any]:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _lock:
        conn = _connect()
        try:
            pid = _next_patient_id(conn)
            conn.execute(
                """
                INSERT INTO patients (
                    patient_id, full_name, date_of_birth, gender, contact_number, email,
                    address, clinical_history, symptoms, referring_doctor, previous_mri_details,
                    visit_date, created_by_doctor_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    data["full_name"].strip(),
                    data["date_of_birth"],
                    (data.get("gender") or "").strip() or None,
                    (data.get("contact_number") or "").strip() or None,
                    (data.get("email") or "").strip().lower() or None,
                    (data.get("address") or "").strip() or None,
                    (data.get("clinical_history") or "").strip() or None,
                    (data.get("symptoms") or "").strip() or None,
                    (data.get("referring_doctor") or "").strip() or None,
                    (data.get("previous_mri_details") or "").strip() or None,
                    (data.get("visit_date") or "").strip() or date.today().isoformat(),
                    doctor_id,
                    now,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (pid,)).fetchone()
            result = _row_to_patient(row)
        finally:
            conn.close()
    log_audit(doctor_id, "doctor", "patient_created", "patient", result["patient_id"])
    create_notification(
        recipient_user_id=doctor_id,
        title="New Patient Registered",
        message=f"Patient record {result['patient_id']} ({result['full_name']}) was created.",
        notification_type="patient_registered",
        related_patient_id=result["patient_id"],
        dedupe_key=f"patient_created:{doctor_id}:{result['patient_id']}",
    )
    return result


def get_patient_by_pid(patient_id: str) -> Optional[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            row = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
            return _row_to_patient(row) if row else None
        finally:
            conn.close()


def get_patient_by_linked_user(user_id: str) -> Optional[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            row = conn.execute("SELECT * FROM patients WHERE linked_user_id = ?", (user_id,)).fetchone()
            return _row_to_patient(row) if row else None
        finally:
            conn.close()


def update_patient(patient_id: str, data: dict[str, Any], doctor_id: str) -> Optional[dict[str, Any]]:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                """
                UPDATE patients SET
                    full_name = ?,
                    date_of_birth = ?,
                    gender = ?,
                    contact_number = ?,
                    email = ?,
                    address = ?,
                    clinical_history = ?,
                    symptoms = ?,
                    referring_doctor = ?,
                    previous_mri_details = ?,
                    visit_date = ?,
                    updated_at = ?
                WHERE patient_id = ? AND created_by_doctor_id = ?
                """,
                (
                    data["full_name"].strip(),
                    data["date_of_birth"],
                    (data.get("gender") or "").strip() or None,
                    (data.get("contact_number") or "").strip() or None,
                    (data.get("email") or "").strip().lower() or None,
                    (data.get("address") or "").strip() or None,
                    (data.get("clinical_history") or "").strip() or None,
                    (data.get("symptoms") or "").strip() or None,
                    (data.get("referring_doctor") or "").strip() or None,
                    (data.get("previous_mri_details") or "").strip() or None,
                    (data.get("visit_date") or "").strip() or None,
                    now,
                    patient_id,
                    doctor_id,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
            result = _row_to_patient(row) if row else None
        finally:
            conn.close()
    if result:
        log_audit(doctor_id, "doctor", "patient_updated", "patient", patient_id)
    return result


def list_patients_for_doctor(
    doctor_id: str,
    query: str | None = None,
    status_filter: str | None = None,
) -> list[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            sql = """
                SELECT p.*,
                    (SELECT COUNT(*) FROM scans s WHERE s.patient_id = p.patient_id) AS scan_count,
                    (SELECT s.status FROM scans s WHERE s.patient_id = p.patient_id ORDER BY s.upload_date DESC LIMIT 1) AS latest_status,
                    (SELECT s.clinical_review_status FROM scans s WHERE s.patient_id = p.patient_id ORDER BY s.upload_date DESC LIMIT 1) AS latest_review_status
                FROM patients p
                WHERE p.created_by_doctor_id = ?
                ORDER BY p.created_at DESC
            """
            rows = conn.execute(sql, (doctor_id,)).fetchall()
        finally:
            conn.close()

    items = []
    q = (query or "").strip().lower()
    sf = (status_filter or "").strip().lower()
    for r in rows:
        item = _row_to_patient(r)
        item["scan_count"] = int(r["scan_count"] or 0)
        item["latest_status"] = r["latest_status"] or "No scans yet"
        item["latest_review_status"] = r["latest_review_status"] or "No scans yet"
        if q:
            hay = " ".join(
                [
                    item["patient_id"] or "",
                    item["full_name"] or "",
                    item["contact_number"] or "",
                    item["email"] or "",
                ]
            ).lower()
            if q not in hay:
                continue
        if sf == "flagged" and item["latest_status"] != "flagged_for_review":
            continue
        if sf == "no_flag" and item["latest_status"] != "no_flag_detected":
            continue
        if sf == "pending_review" and item["latest_review_status"] != "Pending radiologist review":
            continue
        if sf == "no_scans" and item["scan_count"] > 0:
            continue
        items.append(item)
    return items


def generate_link_code(patient_id: str, doctor_id: str) -> Optional[str]:
    init_db()
    code = f"LINK-{secrets.token_hex(4).upper()}"
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                """
                UPDATE patients SET link_code = ?, updated_at = ?
                WHERE patient_id = ? AND created_by_doctor_id = ? AND linked_user_id IS NULL
                """,
                (code, datetime.now(timezone.utc).isoformat(), patient_id, doctor_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
        finally:
            conn.close()
    log_audit(doctor_id, "doctor", "invite_generated", "patient", patient_id)
    return code


def link_patient_account(link_code: str, user_id: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    init_db()
    cleaned = link_code.strip().upper()
    with _lock:
        conn = _connect()
        try:
            existing_link = conn.execute(
                "SELECT patient_id FROM patients WHERE linked_user_id = ?", (user_id,)
            ).fetchone()
            if existing_link:
                return None, f"Your login is already linked to patient record {existing_link['patient_id']}."

            row = conn.execute("SELECT * FROM patients WHERE link_code = ?", (cleaned,)).fetchone()
            if not row:
                return None, "Invalid or expired linking code. Please request a new code from your doctor."

            pid = row["patient_id"]
            conn.execute(
                "UPDATE patients SET linked_user_id = ?, link_code = NULL, updated_at = ? WHERE patient_id = ?",
                (user_id, datetime.now(timezone.utc).isoformat(), pid),
            )
            # Also associate any previously uploaded historical scans by this patient with their newly linked Patient ID
            conn.execute(
                "UPDATE historical_scans SET patient_id = ? WHERE owner_user_id = ? AND patient_id IS NULL",
                (pid, user_id),
            )
            conn.commit()
            updated = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (pid,)).fetchone()
            result = _row_to_patient(updated)
        finally:
            conn.close()
    log_audit(user_id, "patient", "patient_linked", "patient", result["patient_id"])
    create_notification(
        recipient_user_id=result["created_by_doctor_id"],
        title="Patient Account Linked",
        message=f"Patient {result['patient_id']} linked their portal login account.",
        notification_type="account_linked",
        related_patient_id=result["patient_id"],
        dedupe_key=f"account_linked_doc:{result['patient_id']}:{user_id}",
    )
    create_notification(
        recipient_user_id=user_id,
        title="Patient Record Linked",
        message=f"Your login account is now connected to patient record {result['patient_id']}.",
        notification_type="account_linked",
        related_patient_id=result["patient_id"],
        dedupe_key=f"account_linked_pat:{result['patient_id']}:{user_id}",
    )
    return result, None


def record_scan_link(
    scan_id: str,
    patient_id: str,
    uploaded_by: str,
    modality: str,
    scan_type: str,
    upload_date: str,
    status_value: str,
    predicted_class: str,
    confidence: float,
    flagged_slices_count: int,
    slices_analyzed: int,
    clinical_review_status: str = "Pending radiologist review",
) -> None:
    init_db()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO scans (
                    scan_id, patient_id, uploaded_by, modality, scan_type, upload_date,
                    status, predicted_class, confidence, flagged_slices_count,
                    slices_analyzed, clinical_review_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scan_id,
                    patient_id,
                    uploaded_by,
                    modality,
                    scan_type,
                    upload_date,
                    status_value,
                    predicted_class,
                    confidence,
                    flagged_slices_count,
                    slices_analyzed,
                    clinical_review_status,
                ),
            )
            conn.commit()
        finally:
            conn.close()


def sync_scan_review_status(scan_id: str, status_label: str) -> None:
    init_db()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "UPDATE scans SET clinical_review_status = ? WHERE scan_id = ?",
                (status_label, scan_id),
            )
            conn.commit()
        finally:
            conn.close()


def list_scans_for_patient(patient_id: str) -> list[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            rows = conn.execute(
                "SELECT * FROM scans WHERE patient_id = ? ORDER BY upload_date DESC",
                (patient_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def get_doctor_dashboard_stats(doctor_id: str) -> dict[str, Any]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            total_patients = conn.execute(
                "SELECT COUNT(*) AS c FROM patients WHERE created_by_doctor_id = ?",
                (doctor_id,),
            ).fetchone()["c"]
            total_scans = conn.execute(
                """
                SELECT COUNT(*) AS c FROM scans s
                JOIN patients p ON p.patient_id = s.patient_id
                WHERE p.created_by_doctor_id = ?
                """,
                (doctor_id,),
            ).fetchone()["c"]
            pending_reviews = conn.execute(
                """
                SELECT COUNT(*) AS c FROM scans s
                JOIN patients p ON p.patient_id = s.patient_id
                WHERE p.created_by_doctor_id = ? AND s.clinical_review_status = 'Pending radiologist review'
                """,
                (doctor_id,),
            ).fetchone()["c"]
            recent_patients = [
                _row_to_patient(r)
                for r in conn.execute(
                    "SELECT * FROM patients WHERE created_by_doctor_id = ? ORDER BY created_at DESC LIMIT 5",
                    (doctor_id,),
                ).fetchall()
            ]
            recent_scans = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT s.*, p.full_name AS patient_name
                    FROM scans s
                    JOIN patients p ON p.patient_id = s.patient_id
                    WHERE p.created_by_doctor_id = ?
                    ORDER BY s.upload_date DESC LIMIT 5
                    """,
                    (doctor_id,),
                ).fetchall()
            ]
        finally:
            conn.close()
    return {
        "total_patients": int(total_patients),
        "total_scans": int(total_scans),
        "completed_analyses": int(total_scans),
        "pending_reviews": int(pending_reviews),
        "recent_patients": recent_patients,
        "recent_scans": recent_scans,
    }


def _row_to_notification(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "title": row["title"],
        "message": row["message"],
        "notification_type": row["notification_type"],
        "related_patient_id": row["related_patient_id"],
        "related_scan_id": row["related_scan_id"],
        "is_read": bool(row["is_read"]),
        "created_at": row["created_at"],
    }


def create_notification(
    recipient_user_id: str,
    title: str,
    message: str,
    notification_type: str,
    related_patient_id: str | None = None,
    related_scan_id: str | None = None,
    dedupe_key: str | None = None,
) -> Optional[dict[str, Any]]:
    if not recipient_user_id:
        return None
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO notifications (
                    recipient_user_id, title, message, notification_type,
                    related_patient_id, related_scan_id, dedupe_key, is_read, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    recipient_user_id,
                    title.strip(),
                    message.strip(),
                    notification_type.strip(),
                    related_patient_id,
                    related_scan_id,
                    dedupe_key,
                    now,
                ),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM notifications WHERE id = ?", (cur.lastrowid,)).fetchone()
            return _row_to_notification(row) if row else None
        finally:
            conn.close()


def list_notifications_for_user(user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    init_db()
    safe_limit = max(1, min(int(limit), 100))
    with _lock:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM notifications
                WHERE recipient_user_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (user_id, safe_limit),
            ).fetchall()
            return [_row_to_notification(r) for r in rows]
        finally:
            conn.close()


def count_unread_notifications(user_id: str) -> int:
    init_db()
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM notifications WHERE recipient_user_id = ? AND is_read = 0",
                (user_id,),
            ).fetchone()
            return int(row["c"]) if row else 0
        finally:
            conn.close()


def mark_notification_read(notification_id: int, user_id: str) -> Optional[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                "UPDATE notifications SET is_read = 1 WHERE id = ? AND recipient_user_id = ?",
                (notification_id, user_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM notifications WHERE id = ? AND recipient_user_id = ?",
                (notification_id, user_id),
            ).fetchone()
            return _row_to_notification(row) if row else None
        finally:
            conn.close()


def mark_all_notifications_read(user_id: str) -> int:
    init_db()
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                "UPDATE notifications SET is_read = 1 WHERE recipient_user_id = ? AND is_read = 0",
                (user_id,),
            )
            conn.commit()
            return int(cur.rowcount)
        finally:
            conn.close()


def delete_notification(notification_id: int, user_id: str) -> bool:
    init_db()
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                "DELETE FROM notifications WHERE id = ? AND recipient_user_id = ?",
                (notification_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


# ==================== Support Requests ====================
def _row_to_support(row: sqlite3.Row, include_path: bool = False) -> dict[str, Any]:
    d = {
        "id": int(row["id"]),
        "user_id": row["user_id"],
        "user_role": row["user_role"],
        "subject": row["subject"],
        "category": row["category"],
        "description": row["description"],
        "attachment_filename": row["attachment_filename"],
        "has_attachment": bool(row["attachment_path"]),
        "status": row["status"],
        "created_at": row["created_at"],
    }
    if include_path:
        d["attachment_path"] = row["attachment_path"]
    return d


def create_support_request(
    user_id: str,
    user_role: str,
    subject: str,
    category: str,
    description: str,
    attachment_filename: str | None = None,
    attachment_path: str | None = None,
) -> dict[str, Any]:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO support_requests (
                    user_id, user_role, subject, category, description,
                    attachment_filename, attachment_path, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Submitted', ?)
                """,
                (user_id, user_role, subject.strip(), category.strip(), description.strip(), attachment_filename, attachment_path, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM support_requests WHERE id = ?", (cur.lastrowid,)).fetchone()
            return _row_to_support(row)
        finally:
            conn.close()


def list_support_requests_for_user(user_id: str) -> list[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            rows = conn.execute(
                "SELECT * FROM support_requests WHERE user_id = ? ORDER BY created_at DESC, id DESC",
                (user_id,),
            ).fetchall()
            return [_row_to_support(r) for r in rows]
        finally:
            conn.close()


def get_support_request_for_user(req_id: int, user_id: str, include_path: bool = False) -> Optional[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM support_requests WHERE id = ? AND user_id = ?",
                (req_id, user_id),
            ).fetchone()
            return _row_to_support(row, include_path=include_path) if row else None
        finally:
            conn.close()


# ==================== Historical / Previous Hospital MRI Scans ====================
def _next_historical_id(conn: sqlite3.Connection) -> str:
    year = datetime.now(timezone.utc).year
    prefix = f"HIS-{year}-"
    row = conn.execute(
        "SELECT historical_id FROM historical_scans WHERE historical_id LIKE ? ORDER BY historical_id DESC LIMIT 1",
        (f"{prefix}%",),
    ).fetchone()
    if row:
        try:
            seq = int(row["historical_id"].split("-")[-1]) + 1
        except Exception:
            seq = 1
    else:
        seq = 1
    return f"{prefix}{seq:04d}"


def _row_to_historical(row: sqlite3.Row, include_paths: bool = False) -> dict[str, Any]:
    d = {
        "id": int(row["id"]),
        "historical_id": row["historical_id"],
        "patient_id": row["patient_id"],
        "owner_user_id": row["owner_user_id"],
        "uploaded_by": row["uploaded_by"],
        "original_filename": row["original_filename"],
        "previous_hospital_name": row["previous_hospital_name"],
        "original_scan_date": row["original_scan_date"],
        "uploaded_at": row["uploaded_at"],
        "scan_modality": row["scan_modality"],
        "scan_sequence": row["scan_sequence"],
        "body_region": row["body_region"],
        "previous_report_filename": row["previous_report_filename"],
        "has_previous_report": bool(row["previous_report_path"]),
        "patient_notes": row["patient_notes"],
        "record_type": row["record_type"],
        "verification_status": row["verification_status"],
        "linked_analysis_scan_id": row["linked_analysis_scan_id"],
    }
    if include_paths:
        d["scan_file_path"] = row["scan_file_path"]
        d["previous_report_path"] = row["previous_report_path"]
    return d


def create_historical_scan(data: dict[str, Any]) -> dict[str, Any]:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _lock:
        conn = _connect()
        try:
            hid = _next_historical_id(conn)
            conn.execute(
                """
                INSERT INTO historical_scans (
                    historical_id, patient_id, owner_user_id, uploaded_by,
                    original_filename, scan_file_path, previous_hospital_name,
                    original_scan_date, uploaded_at, scan_modality, scan_sequence,
                    body_region, previous_report_filename, previous_report_path,
                    patient_notes, record_type, verification_status, linked_analysis_scan_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    hid,
                    data.get("patient_id"),
                    data["owner_user_id"],
                    data["uploaded_by"],
                    data["original_filename"],
                    data["scan_file_path"],
                    (data.get("previous_hospital_name") or "").strip() or None,
                    (data.get("original_scan_date") or "").strip() or None,
                    now,
                    (data.get("scan_modality") or "").strip() or None,
                    (data.get("scan_sequence") or "").strip() or None,
                    (data.get("body_region") or "").strip() or "Brain",
                    data.get("previous_report_filename"),
                    data.get("previous_report_path"),
                    (data.get("patient_notes") or "").strip() or None,
                    "Historical / Previous Hospital Scan",
                    "Patient-uploaded historical record",
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM historical_scans WHERE historical_id = ?", (hid,)).fetchone()
            return _row_to_historical(row)
        finally:
            conn.close()


def get_historical_scan_by_hid(historical_id: str, include_paths: bool = False) -> Optional[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM historical_scans WHERE historical_id = ?",
                (historical_id,),
            ).fetchone()
            return _row_to_historical(row, include_paths=include_paths) if row else None
        finally:
            conn.close()


def list_historical_scans_for_patient_user(user_id: str, patient_id: str | None = None) -> list[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            if patient_id:
                rows = conn.execute(
                    """
                    SELECT * FROM historical_scans
                    WHERE owner_user_id = ? OR patient_id = ?
                    ORDER BY COALESCE(original_scan_date, '') DESC, uploaded_at DESC
                    """,
                    (user_id, patient_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM historical_scans
                    WHERE owner_user_id = ?
                    ORDER BY COALESCE(original_scan_date, '') DESC, uploaded_at DESC
                    """,
                    (user_id,),
                ).fetchall()
            return [_row_to_historical(r) for r in rows]
        finally:
            conn.close()


def list_historical_scans_for_doctor(doctor_id: str, patient_id: str | None = None) -> list[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            if patient_id:
                rows = conn.execute(
                    """
                    SELECT h.* FROM historical_scans h
                    JOIN patients p ON p.patient_id = h.patient_id
                    WHERE p.created_by_doctor_id = ? AND h.patient_id = ?
                    ORDER BY COALESCE(h.original_scan_date, '') DESC, h.uploaded_at DESC
                    """,
                    (doctor_id, patient_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT h.* FROM historical_scans h
                    JOIN patients p ON p.patient_id = h.patient_id
                    WHERE p.created_by_doctor_id = ?
                    ORDER BY COALESCE(h.original_scan_date, '') DESC, h.uploaded_at DESC
                    """,
                    (doctor_id,),
                ).fetchall()
            return [_row_to_historical(r) for r in rows]
        finally:
            conn.close()


def link_historical_analysis(historical_id: str, scan_id: str) -> None:
    init_db()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "UPDATE historical_scans SET linked_analysis_scan_id = ? WHERE historical_id = ?",
                (scan_id, historical_id),
            )
            conn.commit()
        finally:
            conn.close()


def delete_historical_scan_record(historical_id: str, owner_user_id: str) -> Optional[dict[str, Any]]:
    init_db()
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM historical_scans WHERE historical_id = ? AND owner_user_id = ?",
                (historical_id, owner_user_id),
            ).fetchone()
            if not row:
                return None
            rec = _row_to_historical(row, include_paths=True)
            conn.execute(
                "DELETE FROM historical_scans WHERE historical_id = ? AND owner_user_id = ?",
                (historical_id, owner_user_id),
            )
            conn.commit()
            return rec
        finally:
            conn.close()


# ==================== Assistant Conversation Storage ====================
def save_assistant_message(
    user_id: str,
    conversation_id: str,
    sender: str,
    message: str,
    language: str,
    intent: str | None = None,
) -> dict[str, Any]:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO assistant_messages (user_id, conversation_id, sender, message, language, intent, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, conversation_id, sender, message, language, intent, now),
            )
            conn.commit()
            return {
                "id": int(cur.lastrowid),
                "conversation_id": conversation_id,
                "sender": sender,
                "message": message,
                "language": language,
                "intent": intent,
                "created_at": now,
            }
        finally:
            conn.close()


def list_assistant_messages(user_id: str, limit: int = 40) -> list[dict[str, Any]]:
    init_db()
    safe_limit = max(1, min(int(limit), 100))
    with _lock:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT id, conversation_id, sender, message, language, intent, created_at
                FROM assistant_messages
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, safe_limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]
        finally:
            conn.close()


def clear_assistant_messages(user_id: str) -> int:
    init_db()
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute("DELETE FROM assistant_messages WHERE user_id = ?", (user_id,))
            conn.commit()
            return int(cur.rowcount)
        finally:
            conn.close()
