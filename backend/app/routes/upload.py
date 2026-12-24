from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from ai.image_validation import validate_mri_image
from app.config import settings
from app.routes.auth import get_required_current_user
from app.schemas.prediction import UploadResponse
from app.services.preprocessing import extract_mri_slices
from app.services.storage import register_upload
from app.utils.validation import sanitize_filename, validate_file_size, validate_upload_extension

router = APIRouter(prefix="/api", tags=["Upload"])


def _validation_error_response(reason_code: str, message: str, validation_dict: dict | None = None, http_status: int = 422) -> JSONResponse:
    return JSONResponse(
        status_code=http_status,
        content={
            "success": False,
            "status": "VALIDATION_FAILED",
            "prediction_available": False,
            "prediction": None,
            "confidence": None,
            "gradcam_available": False,
            "validation": validation_dict
            or {
                "is_valid": False,
                "status": "VALIDATION_FAILED",
                "reason_code": reason_code,
                "message": message,
            },
            "message": "Please upload a valid brain MRI scan for analysis.",
            "detail": message,
        },
    )


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_mri(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_required_current_user),
):
    safe_name = sanitize_filename(file.filename or "scan")
    ext = validate_upload_extension(safe_name)

    content = await file.read()
    validate_file_size(len(content), settings.max_upload_mb)

    upload_id = uuid.uuid4().hex[:12]
    stored_path = settings.uploads_dir / f"{upload_id}{ext}"
    stored_path.write_bytes(content)

    try:
        slices = extract_mri_slices(stored_path, ext, max_slices=settings.max_slices_per_scan)
        if not slices:
            if stored_path.exists():
                stored_path.unlink()
            return _validation_error_response(
                "EMPTY_OR_UNIFORM_IMAGE",
                "No valid MRI slices could be extracted from the uploaded file.",
                http_status=400,
            )
    except HTTPException:
        if stored_path.exists():
            stored_path.unlink()
        raise
    except Exception:
        if stored_path.exists():
            stored_path.unlink()
        return _validation_error_response(
            "CORRUPTED_OR_UNREADABLE_IMAGE",
            "Unable to read the uploaded image. The file may be corrupted or unsupported. Please upload a valid MRI image.",
            http_status=400,
        )

    # Validate pixel content, resolution, contrast, noise, and MRI domain BEFORE allowing analysis
    val_result = validate_mri_image(slices[0])
    if not val_result.is_valid:
        if stored_path.exists():
            stored_path.unlink()
        return _validation_error_response(
            val_result.reason_code,
            val_result.message,
            validation_dict=val_result.to_dict(),
            http_status=422,
        )

    width, height = slices[0].size
    uploaded_at = datetime.now(timezone.utc).isoformat()
    register_upload(
        upload_id,
        {
            "upload_id": upload_id,
            "filename": safe_name,
            "file_format": ext,
            "stored_path": str(stored_path),
            "file_size_bytes": len(content),
            "slices_detected": len(slices),
            "dimensions": {"width": width, "height": height},
            "uploaded_at": uploaded_at,
            "uploaded_by_user_id": current_user["id"],
            "uploaded_by_role": current_user["role"],
            "validation": val_result.to_dict(),
        },
    )

    return UploadResponse(
        upload_id=upload_id,
        filename=safe_name,
        file_format=ext,
        file_size_bytes=len(content),
        slices_detected=len(slices),
        dimensions={"width": width, "height": height},
        uploaded_at=uploaded_at,
        validation=val_result.to_dict(),
    )
