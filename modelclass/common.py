from typing import Optional
from pydantic import BaseModel,Field,EmailStr
from datetime import datetime, timezone
import numpy as np
from dataclasses import dataclass, field
class MfaIn(BaseModel):
    mfa_token: str
    code: str = Field(pattern=r"^\d{6}$")

class CodeIn(BaseModel):
    code: str = Field(pattern=r"^\d{6}$")

class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(max_length=256)
    name: str = Field(min_length=1, max_length=200)
    terms: bool
    captcha_token: str


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(max_length=256)

class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class ChatMessageIn(BaseModel):
    session_id: Optional[str] = None
    message: str = Field(min_length=1, max_length=4000)


class ErrorOut(BaseModel):
    code: str
    message: str
    request_id: Optional[str] = None

def utcnow() -> datetime:
    return datetime.now(timezone.utc)
class Vec:
    """numpy vector that prints short, so LangSmith traces don't fill up with 384 floats per step."""
    def __init__(self, arr: np.ndarray): self.arr = arr
    def __repr__(self): return f"<vec dim={len(self.arr)}>"

@dataclass
class InputResult:
    blocked: bool
    text: str
    reason: str | None = None
    pii_found: list[str] = field(default_factory=list)