from __future__ import annotations

import importlib.util
import re
from pathlib import Path

from fastapi import HTTPException, status

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NIFTI_EXTENSIONS = {".nii"}
DICOM_EXTENSIONS = {".dcm", ".dicom"}


def has_optional_package(pkg: str) -> bool:
    return importlib.util.find_spec(pkg) is not None


def get_optional_readers() -> dict[str, bool]:
    return {
        "nibabel": has_optional_package("nibabel"),
        "pydicom": has_optional_package("pydicom"),
    }


def get_supported_formats() -> list[str]:
    formats = sorted(IMAGE_EXTENSIONS)
    if has_optional_package("nibabel"):
        formats.extend([".nii", ".nii.gz"])
    if has_optional_package("pydicom"):
        formats.extend([".dcm", ".dicom"])
    return formats


def sanitize_filename(raw_name: str) -> str:
    name = Path(raw_name or "scan").name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name[:120] or "scan"


def detect_extension(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".nii.gz"):
        return ".nii.gz"
    return Path(lower).suffix


def validate_upload_extension(filename: str) -> str:
    ext = detect_extension(filename)
    if ext in IMAGE_EXTENSIONS:
        return ext
    if ext in (".nii", ".nii.gz"):
        if not has_optional_package("nibabel"):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="NIfTI support requires optional dependency 'nibabel'. Install it or upload 2D MRI images (.jpg, .png, .tif, .bmp).",
            )
        return ext
    if ext in DICOM_EXTENSIONS:
        if not has_optional_package("pydicom"):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="DICOM support requires optional dependency 'pydicom'. Install it or upload 2D MRI images (.jpg, .png, .tif, .bmp).",
            )
        return ext
    raise HTTPException(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        detail=f"Unsupported file format '{ext or 'unknown'}'. Supported formats: {', '.join(get_supported_formats())}.",
    )


def validate_file_size(size_bytes: int, max_mb: int) -> None:
    if size_bytes <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    max_bytes = max_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {max_mb} MB.",
        )
