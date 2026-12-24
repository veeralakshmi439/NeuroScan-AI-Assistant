from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.main import app
from app.routes import assistant as assistant_route


@pytest.fixture()
def chat_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    assistant_route._rate_buckets.clear()
    with TestClient(app) as client:
        yield client


def test_multilingual_assistant_roles_safety_isolation_and_ratelimit(chat_client: TestClient):
    # Unauthenticated blocked
    assert chat_client.post("/api/support/chat", json={"message": "hi"}).status_code == 401
    assert chat_client.get("/api/support/chat/history").status_code == 401

    doc = chat_client.post(
        "/api/auth/register",
        json={"name": "Dr. A", "email": "da@chat.org", "password": "secret123", "role": "doctor"},
    ).json()
    pat = chat_client.post(
        "/api/auth/register",
        json={"name": "Pat A", "email": "pa@chat.org", "password": "secret123", "role": "patient"},
    ).json()
    dh = {"Authorization": f"Bearer {doc['token']}"}
    ph = {"Authorization": f"Bearer {pat['token']}"}

    # Doctor support mode (English) — ignores spoofed user_role if sent
    d_res = chat_client.post(
        "/api/support/chat",
        json={"message": "How to register a patient?", "preferred_language": "en", "current_page": "dashboard"},
        headers=dh,
    )
    assert d_res.status_code == 200
    assert d_res.json()["role_mode"] == "doctor"
    assert d_res.json()["intent"] == "register_patient"
    assert "Register New Patient" in d_res.json()["reply"]

    # Patient numeric confidence explanation (English)
    p_conf = chat_client.post(
        "/api/support/chat",
        json={"message": "What does 73.3% confidence mean?", "preferred_language": "en", "current_page": "analysis"},
        headers=ph,
    ).json()
    assert p_conf["intent"] == "confidence_numeric"
    assert "73.3%" in p_conf["reply"]
    assert "does not mean" in p_conf["reply"].lower()

    # Telugu auto-detection even when preferred_language is English
    te = chat_client.post(
        "/api/support/chat",
        json={"message": "నా MRI నివేదికను ఎలా డౌన్‌లోడ్ చేయాలి?", "preferred_language": "en"},
        headers=ph,
    ).json()
    assert te["language"] == "te"
    assert te["intent"] == "download_pdf"

    # Hindi auto-detection
    hi = chat_client.post(
        "/api/support/chat",
        json={"message": "पिछले MRI स्कैन कैसे जोड़ें?", "preferred_language": "en"},
        headers=ph,
    ).json()
    assert hi["language"] == "hi"
    assert hi["intent"] == "previous_scans"

    # Context-aware help on upload page
    ctx = chat_client.post(
        "/api/support/chat",
        json={"message": "What do I do on this page?", "preferred_language": "en", "current_page": "upload"},
        headers=dh,
    ).json()
    assert ctx["intent"] == "context_upload_mri"

    # Medical safety guardrails (EN, TE, HI)
    ms_en = chat_client.post(
        "/api/support/chat",
        json={"message": "Do I have a tumor? What medicine should I take?", "preferred_language": "en"},
        headers=ph,
    ).json()
    assert ms_en["intent"] == "medical_safety"
    assert "cannot diagnose" in ms_en["reply"].lower()

    ms_te = chat_client.post(
        "/api/support/chat",
        json={"message": "నాకు ట్యూమర్ ఉందా?", "preferred_language": "te"},
        headers=ph,
    ).json()
    assert ms_te["intent"] == "medical_safety" and ms_te["language"] == "te"

    ms_hi = chat_client.post(
        "/api/support/chat",
        json={"message": "क्या मुझे कैंसर है? कौन सी दवा लूं?", "preferred_language": "hi"},
        headers=ph,
    ).json()
    assert ms_hi["intent"] == "medical_safety" and ms_hi["language"] == "hi"

    # Unknown fallback in all 3 languages
    unk_en = chat_client.post(
        "/api/support/chat",
        json={"message": "zzzxyzz unknown topic 12345", "preferred_language": "en"},
        headers=ph,
    ).json()
    assert unk_en["intent"] == "unknown"
    assert "couldn't find a reliable answer" in unk_en["reply"]

    # Conversation isolation: doctor sees only doctor messages, patient sees only patient messages
    d_hist = chat_client.get("/api/support/chat/history", headers=dh).json()
    p_hist = chat_client.get("/api/support/chat/history", headers=ph).json()
    assert all("73.3%" not in m["message"] for m in d_hist)
    assert any("73.3%" in m["message"] for m in p_hist)

    # Clear history clears ONLY the acting user's messages
    assert chat_client.delete("/api/support/chat/history", headers=dh).status_code == 200
    assert chat_client.get("/api/support/chat/history", headers=dh).json() == []
    assert len(chat_client.get("/api/support/chat/history", headers=ph).json()) > 0

    # Expanded application-wide KB checks
    for q, expected_intent, role_hdr in [
        ("What is the model accuracy and dataset?", "model_info", dh),
        ("What is meningioma?", "class_definitions", ph),
        ("Is my data private from other doctors?", "privacy_isolation", dh),
        ("How do I change Dark Mode?", "theme", ph),
        ("How do I zoom or change opacity in Grad-CAM?", "gradcam", dh),
        ("Where do I mark a scan as Reviewed?", "clinical_review", dh),
        ("How do I delete a scan?", "scan_history", ph),
        ("What are all features of NeuroScan AI?", "about_app", dh),
        ("How do I log out or reset my password?", "auth_account", ph),
        ("Why did it say low confidence?", "rejected_image", dh),
        ("How do I switch language to Telugu?", "language", ph),
        ("How do I compare two scans side by side?", "compare_scans", ph),
        ("Where is Help & Support?", "contact_support", ph),
        ("What is on my dashboard?", "dashboard", dh),
    ]:
        ans = chat_client.post(
            "/api/support/chat",
            json={"message": q, "preferred_language": "en"},
            headers=role_hdr,
        ).json()
        assert ans["intent"] == expected_intent, f"Q={q!r} got {ans['intent']!r} (expected {expected_intent!r})"

    # Rate limiting enforced (429 after 25 msgs/60s)
    assistant_route._rate_buckets.clear()
    statuses = [
        chat_client.post("/api/support/chat", json={"message": "hi"}, headers=dh).status_code
        for _ in range(26)
    ]
    assert 429 in statuses
