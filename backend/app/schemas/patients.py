from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class PatientCreateRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    date_of_birth: str = Field(..., min_length=10, max_length=10)
    gender: Optional[str] = Field(default=None, max_length=40)
    contact_number: Optional[str] = Field(default=None, max_length=30)
    email: Optional[str] = Field(default=None, max_length=120)
    address: Optional[str] = Field(default=None, max_length=300)
    clinical_history: Optional[str] = Field(default=None, max_length=2000)
    symptoms: Optional[str] = Field(default=None, max_length=1000)
    referring_doctor: Optional[str] = Field(default=None, max_length=120)
    previous_mri_details: Optional[str] = Field(default=None, max_length=1000)
    visit_date: Optional[str] = Field(default=None, max_length=10)

    @field_validator("visit_date")
    @classmethod
    def validate_visit_date(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        date.fromisoformat(v.strip())
        return v.strip()

    @field_validator("date_of_birth")
    @classmethod
    def validate_dob(cls, v: str) -> str:
        parsed = date.fromisoformat(v)
        if parsed > date.today():
            raise ValueError("Date of birth cannot be in the future.")
        return v

    @field_validator("email")
    @classmethod
    def validate_optional_email(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        cleaned = v.strip().lower()
        if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
            raise ValueError("Please enter a valid email address.")
        return cleaned


class LinkAccountRequest(BaseModel):
    link_code: str = Field(..., min_length=6, max_length=40)
