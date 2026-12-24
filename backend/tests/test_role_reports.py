from __future__ import annotations

import io
import sys
from pathlib import Path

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


def make_jpeg() -> bytes:
    import numpy as np
    rng = np.random.default_rng(7)
    arr = np.zeros((160, 160), dtype=np.float32)
    yy, xx = np.ogrid[:160, :160]
    mask = ((yy - 80.0) / 60.0) ** 2 + ((xx - 80.0) / 48.0) ** 2 <= 1.0
    arr[mask] = np.clip(115.0 + 35.0 * np.sin(xx / 5.5) * np.cos(yy / 6.0) + rng.normal(0.0, 14.0, arr.shape), 20, 235)[mask]
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def role_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
            "epoch": 3,
        },
        ckpt_path,
    )
    monkeypatch.setattr(settings, "model_path", str(ckpt_path))
    inference_service.reload()
    with TestClient(app) as client:
        yield client


def test_role_based_reports_security_consistency_and_pdfs(role_client: TestClient):
    # Register 1 doctor + 2 patients
    doc = role_client.post(
        "/api/auth/register",
        json={"name": "Dr. A. Patel", "email": "patel@clinic.org", "password": "secret123", "role": "doctor"},
    ).json()
    p1 = role_client.post(
        "/api/auth/register",
        json={"name": "Sam Patient", "email": "sam@example.com", "password": "secret123", "role": "patient"},
    ).json()
    p2 = role_client.post(
        "/api/auth/register",
        json={"name": "Other Patient", "email": "other@example.com", "password": "secret123", "role": "patient"},
    ).json()

    doc_h = {"Authorization": f"Bearer {doc['token']}"}
    p1_h = {"Authorization": f"Bearer {p1['token']}"}
    p2_h = {"Authorization": f"Bearer {p2['token']}"}

    # Doctor registers Patient 1 and links Patient 1's login account securely
    pat_rec = role_client.post(
        "/api/doctor/patients",
        json={"full_name": "Sam Patient", "date_of_birth": "1994-06-15"},
        headers=doc_h,
    ).json()
    code = role_client.post(f"/api/patients/{pat_rec['patient_id']}/invite", headers=doc_h).json()["link_code"]
    assert role_client.post("/api/patients/link-account", json={"link_code": code}, headers=p1_h).status_code == 200

    # Patient 1 uploads & analyzes
    up = role_client.post("/api/upload", files={"file": ("scan.jpg", make_jpeg(), "image/jpeg")}, headers=p1_h)
    assert up.status_code == 201
    an = role_client.post("/api/analyze", json={"upload_id": up.json()["upload_id"]}, headers=p1_h)
    assert an.status_code == 200
    scan_id = an.json()["scan_id"]

    # Security: unauthenticated requests rejected
    assert role_client.get(f"/api/scans/{scan_id}/results").status_code == 401
    assert role_client.get(f"/api/scans/{scan_id}/report").status_code == 401
    assert role_client.get(f"/api/scans/{scan_id}/report/pdf").status_code == 401

    # Security: patient 2 cannot access patient 1's scan
    assert role_client.get(f"/api/scans/{scan_id}/results", headers=p2_h).status_code == 403
    assert role_client.get(f"/api/scans/{scan_id}/report", headers=p2_h).status_code == 403
    assert role_client.get(f"/api/scans/{scan_id}/report/pdf", headers=p2_h).status_code == 403

    # Security: patient cannot spoof doctor role via query param
    p1_spoof = role_client.get(f"/api/scans/{scan_id}/report?role=doctor", headers=p1_h)
    assert p1_spoof.status_code == 200
    p1_report = p1_spoof.json()
    assert p1_report["role"] == "patient"
    assert p1_report["heading"] == "Your MRI Scan – Easy-to-Understand Results"
    assert "classification" not in p1_report  # no doctor-only technical section
    assert "model_limitations" not in p1_report

    # Security: patient cannot update clinical review status
    bad_rev = role_client.post(
        f"/api/scans/{scan_id}/review",
        json={"status": "Reviewed", "comments": "Trying to bypass"},
        headers=p1_h,
    )
    assert bad_rev.status_code == 403

    # Doctor view returns professional report
    doc_rep_res = role_client.get(f"/api/scans/{scan_id}/report", headers=doc_h)
    assert doc_rep_res.status_code == 200
    doc_report = doc_rep_res.json()
    assert doc_report["role"] == "doctor"
    assert doc_report["heading"] == "AI-Assisted MRI Clinical Review"
    assert doc_report["examination"]["patient_id"] == pat_rec["patient_id"]
    assert doc_report["examination"]["patient_name"] == "Sam Patient"
    assert doc_report["clinical_review"]["status"] == "Pending radiologist review"
    assert "Grad-CAM visualizations represent model attention" in doc_report["model_limitations"]

    # Data consistency: exact same underlying AI results for both roles
    assert doc_report["prediction"] == p1_report["prediction"]
    assert doc_report["confidence"] == p1_report["confidence"]
    assert doc_report["flagged_slices"] == p1_report["flagged_slices"]
    assert doc_report["slices_analyzed"] == p1_report["slices_analyzed"]

    # Doctor updates clinical review status & comment
    rev = role_client.post(
        f"/api/scans/{scan_id}/review",
        json={"status": "Reviewed", "comments": "Reviewed on workstation; correlate clinically."},
        headers=doc_h,
    )
    assert rev.status_code == 200
    assert rev.json()["clinical_review"]["status"] == "Reviewed"
    assert rev.json()["clinical_review"]["reviewed_by_name"] == "Dr. A. Patel"

    # Patient now sees "Reviewed by doctor" and comment
    p1_after = role_client.get(f"/api/scans/{scan_id}/report", headers=p1_h).json()
    assert p1_after["scan_info"]["analysis_status"] == "Reviewed by doctor"
    assert "correlate clinically" in p1_after["doctor_comments"]

    # Role-specific PDF downloads
    doc_pdf = role_client.get(f"/api/scans/{scan_id}/report/pdf", headers=doc_h)
    assert doc_pdf.status_code == 200
    assert doc_pdf.headers["content-type"] == "application/pdf"
    assert doc_pdf.content.startswith(b"%PDF-")
    assert "professional_mri_report_" in doc_pdf.headers["content-disposition"]

    pat_pdf = role_client.get(f"/api/scans/{scan_id}/report/pdf", headers=p1_h)
    assert pat_pdf.status_code == 200
    assert pat_pdf.headers["content-type"] == "application/pdf"
    assert pat_pdf.content.startswith(b"%PDF-")
    assert "patient_mri_summary_" in pat_pdf.headers["content-disposition"]
