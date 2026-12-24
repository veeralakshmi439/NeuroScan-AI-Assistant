from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from app.config import settings
from app.routes.auth import get_required_current_user
from app.services.db import (
    create_notification,
    create_support_request,
    get_support_request_for_user,
    list_support_requests_for_user,
    log_audit,
)
from app.utils.validation import sanitize_filename

router = APIRouter(prefix="/api/support", tags=["Help & Support"])

ALLOWED_CATEGORIES = {
    "Login problem",
    "MRI upload problem",
    "AI analysis problem",
    "Report download problem",
    "Technical issue",
    "Other",
}
ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".pdf", ".txt"}
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024


def _attachments_dir() -> Path:
    p = Path(settings.data_dir) / "support_attachments"
    p.mkdir(parents=True, exist_ok=True)
    return p


@router.post("", status_code=status.HTTP_201_CREATED)
async def submit_support_request(
    subject: str = Form(...),
    category: str = Form(...),
    description: str = Form(...),
    attachment: Optional[UploadFile] = File(default=None),
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    clean_subject = subject.strip()
    clean_desc = description.strip()
    clean_cat = category.strip()

    if len(clean_subject) < 3 or len(clean_subject) > 160:
        raise HTTPException(status_code=400, detail="Subject must be between 3 and 160 characters.")
    if clean_cat not in ALLOWED_CATEGORIES:
        raise HTTPException(status_code=400, detail="Invalid issue category.")
    if len(clean_desc) < 10 or len(clean_desc) > 4000:
        raise HTTPException(status_code=400, detail="Description must be between 10 and 4000 characters.")

    att_filename: str | None = None
    att_path_str: str | None = None
    if attachment and attachment.filename:
        safe_name = sanitize_filename(attachment.filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise HTTPException(status_code=415, detail="Unsupported attachment format. Allowed: PNG, JPG, PDF, TXT.")
        raw = await attachment.read()
        if len(raw) > MAX_ATTACHMENT_BYTES:
            raise HTTPException(status_code=413, detail="Attachment exceeds maximum size of 10 MB.")
        if len(raw) == 0:
            raise HTTPException(status_code=400, detail="Uploaded attachment is empty.")
        stored = _attachments_dir() / f"{uuid.uuid4().hex[:14]}{ext}"
        stored.write_bytes(raw)
        att_filename = safe_name
        att_path_str = str(stored)

    rec = create_support_request(
        user_id=current_user["id"],
        user_role=current_user["role"],
        subject=clean_subject,
        category=clean_cat,
        description=clean_desc,
        attachment_filename=att_filename,
        attachment_path=att_path_str,
    )
    log_audit(current_user["id"], current_user["role"], "support_request_created", "support", str(rec["id"]))
    create_notification(
        recipient_user_id=current_user["id"],
        title="Support Request Submitted",
        message=f"Your support request #{rec['id']} ('{clean_subject}') has been saved with status 'Submitted'.",
        notification_type="support_submitted",
        dedupe_key=f"support_submitted:{rec['id']}",
    )
    return rec


@router.get("")
def list_my_support_requests(
    current_user: dict = Depends(get_required_current_user),
) -> list[dict]:
    return list_support_requests_for_user(current_user["id"])


@router.get("/{req_id}/attachment")
def download_support_attachment(
    req_id: int,
    current_user: dict = Depends(get_required_current_user),
):
    rec = get_support_request_for_user(req_id, current_user["id"], include_path=True)
    if not rec or not rec.get("attachment_path"):
        raise HTTPException(status_code=404, detail="Attachment not found.")
    fp = Path(rec["attachment_path"])
    if not fp.exists():
        raise HTTPException(status_code=404, detail="Attachment file not found.")
    return FileResponse(path=str(fp), filename=rec.get("attachment_filename") or fp.name)
