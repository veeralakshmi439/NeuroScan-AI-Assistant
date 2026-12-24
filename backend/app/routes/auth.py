from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Header, HTTPException, status

from app.schemas.auth import AuthResponse, LoginRequest, RegisterRequest, UserResponse
from app.services.auth import (
    authenticate_user,
    create_session,
    create_user,
    delete_session,
    get_user_by_token,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


def extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def get_optional_current_user(authorization: Optional[str] = Header(default=None)) -> Optional[dict]:
    token = extract_bearer_token(authorization)
    if not token:
        return None
    return get_user_by_token(token)


def get_required_current_user(authorization: Optional[str] = Header(default=None)) -> dict:
    token = extract_bearer_token(authorization)
    user = get_user_by_token(token) if token else None
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required or session expired.",
        )
    return user


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest) -> AuthResponse:
    try:
        user = create_user(
            name=payload.name,
            email=payload.email,
            password=payload.password,
            role=payload.role,
            specialty=payload.specialty,
            license_id=payload.license_id,
            phone=payload.phone,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    token = create_session(user["id"])
    return AuthResponse(token=token, user=UserResponse(**user))


@router.post("/login", response_model=AuthResponse)
def login(payload: LoginRequest) -> AuthResponse:
    user, error = authenticate_user(payload.email, payload.password, role=payload.role)
    if error or not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=error or "Invalid email or password.",
        )
    token = create_session(user["id"])
    return AuthResponse(token=token, user=UserResponse(**user))


@router.get("/me", response_model=UserResponse)
def me(authorization: Optional[str] = Header(default=None)) -> UserResponse:
    token = extract_bearer_token(authorization)
    user = get_user_by_token(token) if token else None
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required or session expired.",
        )
    return UserResponse(**user)


@router.post("/logout", status_code=status.HTTP_200_OK)
def logout(authorization: Optional[str] = Header(default=None)) -> dict[str, str]:
    token = extract_bearer_token(authorization)
    if token:
        delete_session(token)
    return {"status": "logged_out"}
