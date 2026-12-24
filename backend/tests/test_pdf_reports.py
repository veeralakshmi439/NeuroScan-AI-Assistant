from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.training.model import build_model
from app.config import settings
from app.main import app
from app.services.inference import inference_service
from app.services.reports import _UNICODE_FONT_READY, build_role_report, generate_report_pdf


def _make_mri_jpeg() -> bytes:
    rng = np.random.default_rng(11)
    arr = np.zeros((180, 180), dtype=np.float32)
    yy, xx = np.ogrid[:180, :180]
    mask = ((yy - 90.0) / 68.0) ** 2 + ((xx - 90.0) / 54.0) ** 2 <= 1.0
    arr[mask] = np.clip(
        118.0 + 36.0 * np.sin(xx / 5.5) * np.cos(yy / 6.0) + rng.normal(0.0, 14.0, arr.shape),
        20,
        235,
    )[mask]
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()


def _pdf_page_count(pdf_bytes: bytes) -> int:
    # Count individual /Type /Page dictionary entries (excluding /Type /Pages)
    return len(re.findall(rb"/Type\s*/Page(?![sA-Za-z])", pdf_bytes))


@pytest.fixture()
def pdf_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "hog_svm_model_path", str(tmp_path / "missing.joblib"))
    monkeypatch.setattr(settings, "low_confidence_threshold", 0.0)
    ckpt_path = tmp_path / "temp_resnet18.pt"
    model = build_model("resnet18", num_classes=4, pretrained=False)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": "resnet18",
            "classes": ["glioma", "meningioma", "notumor", "pituitary"],
            "image_size": 224,
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "epoch": 2,
        },
        ckpt_path,
    )
    monkeypatch.setattr(settings, "model_path", str(ckpt_path))
    inference_service.reload()
    with TestClient(app) as client:
        yield client


def test_role_scoped_pdf_endpoints_layout_and_security(pdf_client: TestClient):
    doc1 = pdf_client.post(
        "/api/auth/register",
        json={"name": "Dr. Rao", "email": "rao@hospital.org", "password": "secret123", "role": "doctor"},
    ).json()
    doc2 = pdf_client.post(
        "/api/auth/register",
        json={"name": "Dr. Other", "email": "other@hospital.org", "password": "secret123", "role": "doctor"},
    ).json()
    p1 = pdf_client.post(
        "/api/auth/register",
        json={"name": "Ravi Kumar", "email": "ravi@example.com", "password": "secret123", "role": "patient"},
    ).json()
    p2 = pdf_client.post(
        "/api/auth/register",
        json={"name": "Stranger", "email": "stranger@example.com", "password": "secret123", "role": "patient"},
    ).json()

    d1_h = {"Authorization": f"Bearer {doc1['token']}"}
    d2_h = {"Authorization": f"Bearer {doc2['token']}"}
    p1_h = {"Authorization": f"Bearer {p1['token']}"}
    p2_h = {"Authorization": f"Bearer {p2['token']}"}

    pat = pdf_client.post(
        "/api/doctor/patients",
        json={
            "full_name": "Ravi Kumar",
            "date_of_birth": "1990-05-10",
            "gender": "Male",
            "contact_number": "9876543210",
            "referring_doctor": "Dr. Sharma",
            "visit_date": "2026-12-23",
        },
        headers=d1_h,
    ).json()
    code = pdf_client.post(f"/api/patients/{pat['patient_id']}/invite", headers=d1_h).json()["link_code"]
    assert pdf_client.post("/api/patients/link-account", json={"link_code": code}, headers=p1_h).status_code == 200

    up = pdf_client.post("/api/upload", files={"file": ("brain_scan.jpg", _make_mri_jpeg(), "image/jpeg")}, headers=d1_h)
    assert up.status_code == 201
    an = pdf_client.post(
        "/api/analyze",
        json={"upload_id": up.json()["upload_id"], "patient_id": pat["patient_id"], "modality": "MRI", "scan_type": "Brain MRI T1"},
        headers=d1_h,
    )
    assert an.status_code == 200
    scan_id = an.json()["scan_id"]

    # Check report metadata contains real patient details + dimensions
    doc_rep = pdf_client.get(f"/api/scans/{scan_id}/report", headers=d1_h).json()
    assert doc_rep["patient_details"]["full_name"] == "Ravi Kumar"
    assert doc_rep["patient_details"]["gender"] == "Male"
    assert doc_rep["patient_details"]["contact"] == "9876543210"
    assert doc_rep["patient_details"]["referring_doctor"] == "Dr. Sharma"
    assert "180 x 180 px" in doc_rep["examination"]["dimensions"]
    assert doc_rep["report_id"].startswith("RPT-DR-")

    pat_rep = pdf_client.get(f"/api/scans/{scan_id}/report", headers=p1_h).json()
    assert pat_rep["patient_details"]["full_name"] == "Ravi Kumar"
    assert pat_rep["report_id"].startswith("RPT-PT-")
    assert pat_rep["prediction"] == doc_rep["prediction"]
    assert pat_rep["confidence"] == doc_rep["confidence"]

    # 1 & 2. Role-scoped PDF download routes succeed and produce multi-page PDFs with embedded images
    d_pdf = pdf_client.get(f"/api/doctor/scans/{scan_id}/report/pdf", headers=d1_h)
    assert d_pdf.status_code == 200
    assert d_pdf.content.startswith(b"%PDF-")
    assert _pdf_page_count(d_pdf.content) >= 2
    assert len(d_pdf.content) > 15_000  # includes real embedded images + vector chart

    p_pdf = pdf_client.get(f"/api/patient/scans/{scan_id}/report/pdf", headers=p1_h)
    assert p_pdf.status_code == 200
    assert p_pdf.content.startswith(b"%PDF-")
    assert _pdf_page_count(p_pdf.content) >= 2
    assert len(p_pdf.content) > 15_000

    # 11. Unauthorized PDF access attempts strictly blocked
    assert pdf_client.get(f"/api/doctor/scans/{scan_id}/report/pdf").status_code == 401
    assert pdf_client.get(f"/api/patient/scans/{scan_id}/report/pdf").status_code == 401
    assert pdf_client.get(f"/api/doctor/scans/{scan_id}/report/pdf", headers=d2_h).status_code == 403
    assert pdf_client.get(f"/api/doctor/scans/{scan_id}/report/pdf", headers=p1_h).status_code == 403
    assert pdf_client.get(f"/api/patient/scans/{scan_id}/report/pdf", headers=d1_h).status_code == 403
    assert pdf_client.get(f"/api/patient/scans/{scan_id}/report/pdf", headers=p2_h).status_code == 403


def test_pdf_missing_details_missing_gradcam_failed_and_telugu():
    # 8 & 9. Missing patient details + missing Grad-CAM image
    minimal_scan = {
        "scan_id": "MRI-TEST-001",
        "analyzed_at": "2026-12-23T12:00:00+00:00",
        "model_architecture": "resnet18",
        "overall_prediction": "meningioma",
        "overall_confidence": 0.733,
        "overall_probabilities": {"glioma": 0.1, "meningioma": 0.733, "notumor": 0.1, "pituitary": 0.067},
        "slices_analyzed": 1,
        "flagged_slices_count": 1,
        "flagged_slices": [0],
        "slice_predictions": [{"slice_index": 0, "predicted_class": "meningioma", "confidence": 0.733, "flagged": True}],
        "visualization_available": False,
        "prediction_available": True,
    }
    doc_rep = build_role_report(minimal_scan, {"role": "doctor", "name": "Dr. Test"})
    assert doc_rep["patient_details"]["gender"] == "Not available"
    assert doc_rep["patient_details"]["referring_doctor"] == "Not available"
    doc_pdf = generate_report_pdf(doc_rep)
    assert doc_pdf.startswith(b"%PDF-")
    assert _pdf_page_count(doc_pdf) == 2

    # 10. Failed / incomplete validation PDF (never produces disease prediction)
    failed_scan = {
        "scan_id": "MRI-FAIL-001",
        "status": "VALIDATION_FAILED",
        "prediction_available": False,
        "validation": {"reason_code": "NON_MRI_GRAPHIC", "message": "Uploaded image is a geometric graphic."},
    }
    fail_rep = build_role_report(failed_scan, {"role": "doctor", "name": "Dr. Test"})
    fail_pdf = generate_report_pdf(fail_rep)
    assert fail_pdf.startswith(b"%PDF-")
    assert fail_rep["prediction"] == "Not available"

    # 12. Telugu + English Unicode font rendering
    assert _UNICODE_FONT_READY is True
    telugu_scan = dict(minimal_scan)
    telugu_scan["review_comments"] = "బ్రెయిన్ MRI నివేదిక — డాక్టర్ సమీక్ష అవసరం."
    telugu_scan["clinical_review_status"] = "Reviewed"
    telugu_scan["reviewed_by_name"] = "డా. రావు"
    te_rep = build_role_report(telugu_scan, {"role": "doctor", "name": "డా. రావు"})
    te_pdf = generate_report_pdf(te_rep)
    assert te_pdf.startswith(b"%PDF-")
    assert _pdf_page_count(te_pdf) == 2
