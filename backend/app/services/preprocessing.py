from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from fastapi import HTTPException, status
from PIL import Image, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 25_000_000

from ai.preprocessing.transforms import normalize_slice_to_uint8, pil_to_rgb
from app.utils.validation import DICOM_EXTENSIONS, IMAGE_EXTENSIONS


def extract_mri_slices(
    file_path: Path,
    file_ext: str,
    max_slices: int = 32,
) -> list[Image.Image]:
    """Load and validate real MRI slice(s) from a 2D image, NIfTI, or DICOM file."""
    if file_ext in IMAGE_EXTENSIONS:
        try:
            with Image.open(file_path) as img:
                img.load()
                # Support multi-frame TIFF if present
                frames: list[Image.Image] = []
                n_frames = min(getattr(img, "n_frames", 1), max_slices)
                for idx in range(n_frames):
                    if n_frames > 1:
                        img.seek(idx)
                    frames.append(pil_to_rgb(img.copy()))
                return frames
        except Image.DecompressionBombError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to read the uploaded image. The file dimensions are excessively large or unsafe.",
            ) from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to read the uploaded image. The file may be corrupted or unsupported. Please upload a valid MRI image.",
            ) from exc

    if file_ext in (".nii", ".nii.gz"):
        try:
            import nibabel as nib  # type: ignore

            vol = np.asarray(nib.load(str(file_path)).get_fdata())
            if vol.ndim == 4:
                vol = vol[..., 0]
            if vol.ndim == 2:
                return [pil_to_rgb(Image.fromarray(normalize_slice_to_uint8(vol), mode="L"))]
            if vol.ndim != 3:
                raise ValueError(f"Unsupported NIfTI dimensions: {vol.shape}")
            depth = vol.shape[2]
            indices = _select_evenly_spaced_indices(depth, max_slices)
            return [
                pil_to_rgb(Image.fromarray(normalize_slice_to_uint8(np.rot90(vol[:, :, i])), mode="L"))
                for i in indices
            ]
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to read NIfTI volume: {exc}",
            ) from exc

    if file_ext in DICOM_EXTENSIONS:
        try:
            import pydicom  # type: ignore

            ds = pydicom.dcmread(str(file_path))
            arr = ds.pixel_array
            if arr.ndim == 2:
                return [pil_to_rgb(Image.fromarray(normalize_slice_to_uint8(arr), mode="L"))]
            if arr.ndim == 3:
                indices = _select_evenly_spaced_indices(arr.shape[0], max_slices)
                return [
                    pil_to_rgb(Image.fromarray(normalize_slice_to_uint8(arr[i]), mode="L"))
                    for i in indices
                ]
            raise ValueError(f"Unsupported DICOM pixel array shape: {arr.shape}")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to read DICOM file: {exc}",
            ) from exc

    raise HTTPException(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        detail=f"Unsupported MRI format: {file_ext}",
    )


def _select_evenly_spaced_indices(depth: int, max_slices: int) -> list[int]:
    if depth <= 0:
        return []
    if depth <= max_slices:
        return list(range(depth))
    return sorted({int(round(i)) for i in np.linspace(0, depth - 1, max_slices)})


def image_to_data_url(image: Image.Image, max_side: int = 512) -> str:
    """Encode an actual MRI slice as a compact PNG data URL for frontend viewing."""
    copy = image.copy()
    copy.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    copy.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"
