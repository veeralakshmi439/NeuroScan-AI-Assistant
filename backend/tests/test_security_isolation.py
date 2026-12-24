from __future__ import annotations

import io
import sqlite3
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
def sec_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
            "epoch": 1,
        },
        ckpt_path,
    )
    monkeypatch.setattr(settings, "model_path", str(ckpt_path))
    inference_service.reload()
    with TestClient(app) as client:
        yield client, tmp_path


def _reg(client: TestClient, name: str, email: str, role: str) -> tuple[dict, dict]:
    r = client.post("/api/auth/register", json={"name": name, "email": email, "password": "strongpassword", "role": role})
    assert r.status_code == 201
    data = r.json()
    return data["user"], {"Authorization": f"Bearer {data['token']}"}


def test_strict_doctor_patient_data_and_file_isolation(sec_client):
    client, tmp_path = sec_client
    _, doc_a = _reg(client, "Dr. Alpha", "alpha@hosp.org", "doctor")
    _, doc_b = _reg(client, "Dr. Beta", "beta@hosp.org", "doctor")
    _, pat_a_h = _reg(client, "Patient Alpha", "pata@example.com", "patient")
    _, pat_b_h = _reg(client, "Patient Beta", "patb@example.com", "patient")

    # Unauthenticated blocked everywhere
    for path in (
        "/api/doctor/dashboard",
        "/api/doctor/patients",
        "/api/patients",
        "/api/patient/me",
        "/api/patient/scans",
        "/api/patient/reports",
        "/api/history",
    ):
        assert client.get(path).status_code == 401, f"Unauth GET {path} should be 401"

    # Doctor A registers Patient A; Doctor B registers Patient B
    pa = client.post(
        "/api/doctor/patients",
        json={"full_name": "Alpha Person", "date_of_birth": "1990-02-02"},
        headers=doc_a,
    ).json()
    pb = client.post(
        "/api/doctor/patients",
        json={"full_name": "Beta Person", "date_of_birth": "1992-03-03"},
        headers=doc_b,
    ).json()

    # Doctor A & B list/search see ONLY their own patients
    assert [p["patient_id"] for p in client.get("/api/doctor/patients", headers=doc_a).json()] == [pa["patient_id"]]
    assert [p["patient_id"] for p in client.get("/api/doctor/patients", headers=doc_b).json()] == [pb["patient_id"]]
    assert client.get("/api/doctor/patients?q=Beta", headers=doc_a).json() == []

    # Cross-doctor patient read/edit/scans blocked (403, no sensitive leak)
    r_cross = client.get(f"/api/doctor/patients/{pb['patient_id']}", headers=doc_a)
    assert r_cross.status_code == 403 and "Beta Person" not in r_cross.text
    assert client.put(f"/api/doctor/patients/{pb['patient_id']}", json={"full_name": "Hacked", "date_of_birth": "1992-03-03"}, headers=doc_a).status_code == 403
    assert client.get(f"/api/doctor/patients/{pb['patient_id']}/scans", headers=doc_a).status_code == 403

    # Doctor A uploads & analyzes for Patient A
    up_a = client.post("/api/upload", files={"file": ("a.jpg", make_jpeg(), "image/jpeg")}, headers=doc_a)
    assert up_a.status_code == 201
    # Upload IDOR: Doctor B CANNOT analyze Doctor A's upload
    assert client.post("/api/analyze", json={"upload_id": up_a.json()["upload_id"], "patient_id": pb["patient_id"]}, headers=doc_b).status_code == 403
    # Patient ownership IDOR: Doctor A CANNOT analyze scan against Doctor B's patient
    assert client.post("/api/analyze", json={"upload_id": up_a.json()["upload_id"], "patient_id": pb["patient_id"]}, headers=doc_a).status_code == 403

    scan_a = client.post("/api/analyze", json={"upload_id": up_a.json()["upload_id"], "patient_id": pa["patient_id"]}, headers=doc_a).json()["scan_id"]

    # Doctor B uploads & analyzes for Patient B
    up_b = client.post("/api/upload", files={"file": ("b.jpg", make_jpeg(), "image/jpeg")}, headers=doc_b)
    scan_b = client.post("/api/analyze", json={"upload_id": up_b.json()["upload_id"], "patient_id": pb["patient_id"]}, headers=doc_b).json()["scan_id"]

    # Doctor isolation on history, results, reports, PDF, review, delete
    assert [h["id"] for h in client.get("/api/history", headers=doc_a).json()] == [scan_a]
    assert [h["id"] for h in client.get("/api/history", headers=doc_b).json()] == [scan_b]
    assert client.get(f"/api/results/{scan_b}", headers=doc_a).status_code == 403
    assert client.get(f"/api/scans/{scan_b}/results", headers=doc_a).status_code == 403
    assert client.get(f"/api/scans/{scan_b}/report", headers=doc_a).status_code == 403
    assert client.get(f"/api/scans/{scan_b}/report/pdf", headers=doc_a).status_code == 403
    assert client.post(f"/api/scans/{scan_b}/review", json={"status": "Reviewed", "comments": "IDOR"}, headers=doc_a).status_code == 403
    assert client.delete(f"/api/history/{scan_b}", headers=doc_a).status_code == 403

    # Link Patient A & Patient B to their own records via one-time codes
    code_a = client.post(f"/api/patients/{pa['patient_id']}/invite", headers=doc_a).json()["link_code"]
    code_b = client.post(f"/api/patients/{pb['patient_id']}/invite", headers=doc_b).json()["link_code"]
    assert client.post("/api/patients/link-account", json={"link_code": code_a}, headers=pat_a_h).status_code == 200
    assert client.post("/api/patients/link-account", json={"link_code": code_b}, headers=pat_b_h).status_code == 200

    # Patient A sees only Patient A's scans & reports; blocked from Patient B and doctor APIs
    assert [s["scan_id"] for s in client.get("/api/patient/scans", headers=pat_a_h).json()] == [scan_a]
    assert [r["scan_id"] for r in client.get("/api/patient/reports", headers=pat_a_h).json()] == [scan_a]
    assert client.get(f"/api/scans/{scan_b}/results", headers=pat_a_h).status_code == 403
    assert client.get(f"/api/scans/{scan_b}/report", headers=pat_a_h).status_code == 403
    assert client.get(f"/api/scans/{scan_b}/report/pdf", headers=pat_a_h).status_code == 403
    assert client.get(f"/api/patients/{pb['patient_id']}", headers=pat_a_h).status_code == 403
    assert client.get("/api/doctor/dashboard", headers=pat_a_h).status_code == 403
    assert client.get("/api/doctor/patients", headers=pat_a_h).status_code == 403
    # Patient cannot delete doctor-created clinical scan
    assert client.delete(f"/api/history/{scan_a}", headers=pat_a_h).status_code == 403

    # Verify unauthorized error bodies never leak server paths
    deny_pdf = client.get(f"/api/scans/{scan_b}/report/pdf", headers=pat_a_h)
    assert "C:\\" not in deny_pdf.text and "neuro_scan.db" not in deny_pdf.text

    # Verify SQLite indexes exist and audit logs recorded access_denied
    db_file = tmp_path / "data" / "neuro_scan.db"
    conn = sqlite3.connect(str(db_file))
    idxs = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
    assert "idx_patients_doctor" in idxs
    assert "idx_scans_patient" in idxs
    denies = conn.execute("SELECT COUNT(*) FROM audit_logs WHERE action='access_denied'").fetchone()[0]
    conn.close()
    assert denies >= 5
