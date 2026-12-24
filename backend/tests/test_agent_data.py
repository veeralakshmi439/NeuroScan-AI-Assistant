from __future__ import annotations

import io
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
from app.routes import assistant as assistant_route
from app.services.assistant_agent import _conv_memory
from app.services.inference import inference_service


def _make_mri_jpeg() -> bytes:
    rng = np.random.default_rng(31)
    arr = np.zeros((160, 160), dtype=np.float32)
    yy, xx = np.ogrid[:160, :160]
    mask = ((yy - 80.0) / 60.0) ** 2 + ((xx - 80.0) / 48.0) ** 2 <= 1.0
    arr[mask] = np.clip(
        118.0 + 36.0 * np.sin(xx / 5.5) * np.cos(yy / 6.0) + rng.normal(0.0, 14.0, arr.shape),
        20,
        235,
    )[mask]
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def agent_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "hog_svm_model_path", str(tmp_path / "missing.joblib"))
    monkeypatch.setattr(settings, "low_confidence_threshold", 0.0)
    assistant_route._rate_buckets.clear()
    _conv_memory.clear()
    ckpt_path = tmp_path / "temp_resnet18.pt"
    torch.manual_seed(1)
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
        yield client


def test_real_db_agent_doctor_patient_context_and_isolation(agent_client: TestClient):
    d1 = agent_client.post("/api/auth/register", json={"name": "Dr. Alpha", "email": "a@ag.org", "password": "secret123", "role": "doctor"}).json()
    d2 = agent_client.post("/api/auth/register", json={"name": "Dr. Beta", "email": "b@ag.org", "password": "secret123", "role": "doctor"}).json()
    p1 = agent_client.post("/api/auth/register", json={"name": "Veerlakshmi", "email": "v@ag.org", "password": "secret123", "role": "patient"}).json()
    p2 = agent_client.post("/api/auth/register", json={"name": "Other Pat", "email": "o@ag.org", "password": "secret123", "role": "patient"}).json()

    d1_h = {"Authorization": f"Bearer {d1['token']}"}
    d2_h = {"Authorization": f"Bearer {d2['token']}"}
    p1_h = {"Authorization": f"Bearer {p1['token']}"}
    p2_h = {"Authorization": f"Bearer {p2['token']}"}

    # Doctor 1 registers Veerlakshmi + links account + uploads MRI + analyzes
    pat = agent_client.post(
        "/api/doctor/patients",
        json={"full_name": "Veerlakshmi", "date_of_birth": "1988-04-12"},
        headers=d1_h,
    ).json()
    code = agent_client.post(f"/api/patients/{pat['patient_id']}/invite", headers=d1_h).json()["link_code"]
    assert agent_client.post("/api/patients/link-account", json={"link_code": code}, headers=p1_h).status_code == 200

    up = agent_client.post("/api/upload", files={"file": ("v_mri.jpg", _make_mri_jpeg(), "image/jpeg")}, headers=d1_h)
    an = agent_client.post("/api/analyze", json={"upload_id": up.json()["upload_id"], "patient_id": pat["patient_id"]}, headers=d1_h).json()
    scan_id = an["scan_id"]
    pred = an["prediction"]
    conf_pct = f"{an['confidence'] * 100:.1f}%"

    # Patient uploads previous hospital scan
    agent_client.post(
        "/api/historical-scans",
        data={"original_scan_date": "2024-05-01", "previous_hospital_name": "Apollo Scan Centre"},
        files={"file": ("old.jpg", _make_mri_jpeg(), "image/jpeg")},
        headers=p1_h,
    )

    # 1. Doctor asks natural question about Veerlakshmi -> real DB values!
    r1 = agent_client.post(
        "/api/support/chat",
        json={"message": "What is Veerlakshmi's condition?", "preferred_language": "en", "conversation_id": "c1"},
        headers=d1_h,
    ).json()
    assert r1["intent"] == "doctor_patient_condition"
    assert scan_id in r1["reply"]
    pred_expected = "no tumor" if pred.lower() == "notumor" else pred.lower()
    assert pred_expected in r1["reply"].lower()
    assert conf_pct in r1["reply"]
    assert any(a["type"] == "open_scan" and a["scan_id"] == scan_id for a in r1["actions"])

    # 2. Pronoun follow-up remembers Veerlakshmi!
    r2 = agent_client.post(
        "/api/support/chat",
        json={"message": "What is her confidence score?", "preferred_language": "en", "conversation_id": "c1"},
        headers=d1_h,
    ).json()
    assert conf_pct in r2["reply"] and "NOT the percentage chance" in r2["reply"]

    # 3. Historical follow-up
    r3 = agent_client.post(
        "/api/support/chat",
        json={"message": "Does she have previous scans?", "preferred_language": "en", "conversation_id": "c1"},
        headers=d1_h,
    ).json()
    assert r3["intent"] == "doctor_patient_historical"
    assert "Apollo Scan Centre" in r3["reply"]

    # 4. Explain that in Telugu -> Telugu reply with real scan ID & confidence!
    r4 = agent_client.post(
        "/api/support/chat",
        json={"message": "Explain that in Telugu", "preferred_language": "en", "conversation_id": "c1"},
        headers=d1_h,
    ).json()
    assert r4["language"] == "te"
    assert "Apollo Scan Centre" in r4["reply"] or scan_id in r4["reply"]

    # 5. Doctor patient count
    rc = agent_client.post(
        "/api/support/chat",
        json={"message": "How many patients are registered under me?", "preferred_language": "en"},
        headers=d1_h,
    ).json()
    assert rc["intent"] == "doctor_patient_count" and "1 registered patient" in rc["reply"]

    # 6. Security: Doctor 2 CANNOT query Veerlakshmi!
    blk_d2 = agent_client.post(
        "/api/support/chat",
        json={"message": "What is Veerlakshmi's condition?", "preferred_language": "en"},
        headers=d2_h,
    ).json()
    assert blk_d2["intent"] == "unauthorized_patient"
    assert scan_id not in blk_d2["reply"]

    # 7. Ambiguous duplicate names handled cleanly!
    agent_client.post("/api/doctor/patients", json={"full_name": "Sita Devi", "date_of_birth": "1990-01-01"}, headers=d1_h)
    agent_client.post("/api/doctor/patients", json={"full_name": "Sita Rani", "date_of_birth": "1995-02-02"}, headers=d1_h)
    amb = agent_client.post(
        "/api/support/chat",
        json={"message": "What is Sita's condition?", "preferred_language": "en"},
        headers=d1_h,
    ).json()
    assert amb["intent"] == "ambiguous_patient"
    assert "Sita Devi" in amb["reply"] and "Sita Rani" in amb["reply"]

    # 8. Patient with no scans gets clear missing_analysis reply
    miss = agent_client.post(
        "/api/support/chat",
        json={"message": "What is Sita Devi's condition?", "preferred_language": "en"},
        headers=d1_h,
    ).json()
    assert miss["intent"] == "missing_analysis"

    # 9. Patient 1 asks personal latest MRI + switch to Hindi + previous scans
    p_res = agent_client.post(
        "/api/support/chat",
        json={"message": "What is my latest MRI result?", "preferred_language": "en", "conversation_id": "pc1"},
        headers=p1_h,
    ).json()
    assert p_res["intent"] == "patient_latest_result"
    assert scan_id in p_res["reply"] and conf_pct in p_res["reply"]

    p_hi = agent_client.post(
        "/api/support/chat",
        json={"message": "Explain that in Hindi", "preferred_language": "en", "conversation_id": "pc1"},
        headers=p1_h,
    ).json()
    assert p_hi["language"] == "hi" and scan_id in p_hi["reply"] and conf_pct in p_hi["reply"]

    # 10. Security: Patient 2 CANNOT query Veerlakshmi!
    blk_p2 = agent_client.post(
        "/api/support/chat",
        json={"message": "What is Veerlakshmi's condition?", "preferred_language": "en"},
        headers=p2_h,
    ).json()
    assert blk_p2["intent"] == "unauthorized_patient"
    assert scan_id not in blk_p2["reply"]

    # 11. Unsupported feature gets specific message (not generic support fallback)
    unsup = agent_client.post(
        "/api/support/chat",
        json={"message": "Do you have WhatsApp billing feature?", "preferred_language": "en"},
        headers=p1_h,
    ).json()
    assert unsup["intent"] == "unsupported_feature"
    assert "not currently available" in unsup["reply"]
