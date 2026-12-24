from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from app.config import settings

_lock = threading.Lock()


def _users_path():
    return settings.history_file.parent / "users.json"


def _sessions_path():
    return settings.history_file.parent / "sessions.json"


def _read_json(path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )
    return digest.hex(), salt.hex()


def verify_password(password: str, expected_hash: str, salt_hex: str) -> bool:
    computed, _ = hash_password(password, salt_hex)
    return hmac.compare_digest(computed, expected_hash)


def public_user(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": record["id"],
        "name": record["name"],
        "email": record["email"],
        "role": record["role"],
        "specialty": record.get("specialty") or None,
        "license_id": record.get("license_id") or None,
        "phone": record.get("phone") or None,
        "created_at": record["created_at"],
    }


def create_user(
    name: str,
    email: str,
    password: str,
    role: str,
    specialty: str | None = None,
    license_id: str | None = None,
    phone: str | None = None,
) -> dict[str, Any]:
    normalized_email = email.strip().lower()
    with _lock:
        users: list[dict[str, Any]] = _read_json(_users_path(), [])
        if any(u["email"] == normalized_email for u in users):
            raise ValueError("An account with this email already exists.")

        pw_hash, salt_hex = hash_password(password)
        prefix = "DOC" if role == "doctor" else "PAT"
        record = {
            "id": f"{prefix}-{uuid.uuid4().hex[:8].upper()}",
            "name": name.strip(),
            "email": normalized_email,
            "role": role,
            "specialty": (specialty or "").strip() if role == "doctor" else "",
            "license_id": (license_id or "").strip() if role == "doctor" else "",
            "phone": (phone or "").strip() if role == "patient" else "",
            "password_hash": pw_hash,
            "password_salt": salt_hex,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        users.append(record)
        _write_json(_users_path(), users)
        return public_user(record)


def authenticate_user(email: str, password: str, role: str | None = None) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    normalized_email = email.strip().lower()
    with _lock:
        users: list[dict[str, Any]] = _read_json(_users_path(), [])
        match = next((u for u in users if u["email"] == normalized_email), None)
        if not match or not verify_password(password, match["password_hash"], match["password_salt"]):
            return None, "Invalid email or password."
        if role and match["role"] != role:
            return None, f"This email is registered as a {match['role']}. Please switch to the {match['role'].title()} login tab."
        return public_user(match), None


def create_session(user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    with _lock:
        sessions: dict[str, Any] = _read_json(_sessions_path(), {})
        sessions[token] = {
            "user_id": user_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _write_json(_sessions_path(), sessions)
    return token


def get_user_by_token(token: str) -> Optional[dict[str, Any]]:
    if not token:
        return None
    with _lock:
        sessions: dict[str, Any] = _read_json(_sessions_path(), {})
        session = sessions.get(token)
        if not session:
            return None
        users: list[dict[str, Any]] = _read_json(_users_path(), [])
        match = next((u for u in users if u["id"] == session["user_id"]), None)
        return public_user(match) if match else None


def delete_session(token: str) -> None:
    if not token:
        return
    with _lock:
        sessions: dict[str, Any] = _read_json(_sessions_path(), {})
        if token in sessions:
            del sessions[token]
            _write_json(_sessions_path(), sessions)
