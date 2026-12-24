from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


RoleType = Literal["doctor", "patient"]


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)
    role: RoleType
    specialty: Optional[str] = Field(default=None, max_length=100)
    license_id: Optional[str] = Field(default=None, max_length=60)
    phone: Optional[str] = Field(default=None, max_length=30)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
            raise ValueError("Please enter a valid email address.")
        return cleaned


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=1, max_length=128)
    role: Optional[RoleType] = None


class UserResponse(BaseModel):
    id: str
    name: str
    email: str
    role: RoleType
    specialty: Optional[str] = None
    license_id: Optional[str] = None
    phone: Optional[str] = None
    created_at: str


class AuthResponse(BaseModel):
    token: str
    user: UserResponse
