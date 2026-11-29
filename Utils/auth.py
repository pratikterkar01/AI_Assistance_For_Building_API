import asyncio
import hashlib
import unicodedata
import uuid
from datetime import timedelta

import httpx
import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from cryptography.fernet import Fernet
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool

from Utils import Config,logger
from Model_Class.LoginModel import utcnow

settings = Config.get_settings()
log = logger.get_logger(__name__)
# Argon2id (argon2-cffi default type). 64 MiB, t=3, p=4.
_ph = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4)
DUMMY_HASH = _ph.hash("timing-equalisation-dummy-password")
_hash_sem = asyncio.Semaphore(settings.HASH_CONCURRENCY) ## done hash_concurrency number of process at a time
_fernet = Fernet(settings.MFA_ENCRYPTION_KEY.encode()) ## use for the encryption content


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()

## used to remove unwanted white spaces
def normalize_email(email: str) -> str:
    #NFKC stands for Normalization Form Compatibility Composition. converts certain Unicode characters into their standardized compatibility forms.
    return unicodedata.normalize("NFKC", email).strip().lower()


## convert password in hash format
async def hash_password(password: str) -> str:
    async with _hash_sem:
        return await run_in_threadpool(_ph.hash, password)

## use of the hash password for the verification
async def verify_password(stored_hash: str, password: str) -> bool:
    async with _hash_sem:
        try:
            return await run_in_threadpool(_ph.verify, stored_hash, password)
        except (VerificationError, InvalidHashError):
            return False


def encrypt_secret(s: str) -> str:
    return _fernet.encrypt(s.encode()).decode()


def decrypt_secret(s: str) -> str:
    return _fernet.decrypt(s.encode()).decode()


# ---------- password policy + breach check ----------
async def _is_breached(password: str) -> bool:
    """HIBP k-anonymity range API. Fails open (never blocks sign-up if HIBP is down)."""
    digest = hashlib.sha1(password.encode()).hexdigest().upper()
    prefix, suffix = digest[:5], digest[5:]
    try:
        async with httpx.AsyncClient(timeout=2.0) as c:
            r = await c.get(f"https://api.pwnedpasswords.com/range/{prefix}", headers={"Add-Padding": "true"})
            r.raise_for_status()
        for line in r.text.splitlines():
            h, _, count = line.partition(":")
            if h == suffix and int(count) > 0:
                return True
    except Exception:
        return False
    return False


async def enforce_password_policy(password: str, email: str, name: str) -> None:
    errs = []
    if len(password) < 12:
        errs.append("Password must be at least 12 characters.")
    if len(password) > 128:
        errs.append("Password must be at most 128 characters.")
    if len(set(password)) < 5:
        errs.append("Password is too repetitive.")
    local = email.split("@")[0]
    if len(local) >= 4 and local in password.lower():
        errs.append("Password must not contain your email.")
    if not errs and await _is_breached(password):
        errs.append("This password appeared in a data breach. Choose another.")
    if errs:
        raise HTTPException(422, detail=errs)


async def verify_captcha(token: str, ip: str) -> bool:
    log.info("Inside verify_captcha")
    if not settings.CAPTCHA_SECRETE:
        return settings.ENV != "prod"
    try:
        async with httpx.AsyncClient(timeout=4.0) as c:
            r = await c.post(settings.CAPTCHA_VERIFY_URL,
                             data={"secret": settings.CAPTCHA_SECRETE, "response": token, "remoteip": ip})
        return bool(r.json().get("success"))
    except Exception:
        return False


# ---------- JWT ----------
def create_access_token(user_id: uuid.UUID, tenant_id: uuid.UUID, role: str) -> str:
    now = utcnow()
    return jwt.encode(
        {
            "sub": str(user_id), "tenant_id": str(tenant_id), "role": role, "jti": str(uuid.uuid4()),
            "iss": settings.JWT_ISSUER, "aud": settings.JWT_AUDIENCE,
            "iat": now, "exp": now + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES),
        },
        settings.GATEWAY_SHARED_SECRET, algorithm=settings.JWT_ALGORITHM,
    )


def decode_access_token(token: str) -> dict:
    return jwt.decode(
        token, settings.GATEWAY_SHARED_SECRET, algorithms=[settings.JWT_ALGORITHM],
        audience=settings.JWT_AUDIENCE, issuer=settings.JWT_ISSUER,
        options={"require": ["exp", "iat", "sub", "aud", "iss"]},
    )


# ---------- Redis rate limiting ----------
## limits how many requests a user can make within a specific time window
async def hit(redis, key: str, limit: int, window: int) -> None:
    """Fixed-window counter. Raises 429 + Retry-After when exceeded."""
    log.info("Inside hit. (redis rate limiting)")
    await redis.set(key, 0, ex=window, nx=True)
    n = await redis.incr(key)
    if n > limit:
        ttl = await redis.ttl(key)
        raise HTTPException(429, "Too many requests.", headers={"Retry-After": str(max(ttl, 1))})
