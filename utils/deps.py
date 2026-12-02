import jwt
import uuid
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import Request
from modelclass import Membership, User,Principal
from utils.db_client import get_db
from utils.auth import decode_access_token
from utils.config import get_settings
from modelclass import Principal as RagPrincipal
_bearer = HTTPBearer(auto_error=False)
settings = get_settings()
# Deny by default: a role only gets what is listed here.
ROLE_PERMISSIONS: dict[str, set[str]] = {
    "owner":  {"*"},
    "admin":  {"chat:use", "docs:read", "docs:write", "members:manage"},
    "member": {"chat:use", "docs:read", "docs:write"},
    "viewer": {"docs:read"},
}


def _unauth(code: str) -> HTTPException:
    return HTTPException(401, {"code": code}, headers={"WWW-Authenticate": "Bearer"})


async def get_principal(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: AsyncSession = Depends(get_db),
) -> RagPrincipal:
    request_id = (getattr(request.state, "request_id", None)
                  or request.headers.get("x-request-id")
                  or str(uuid.uuid4()))

    # ---------------- DEV ONLY: no token, identity comes from headers ----------------
    if settings.ENV == "dev":
        h = request.headers
        return RagPrincipal(
            user_id=h.get("x-user-id", "1"),
            tenant_id=h.get("x-tenant-id", "1"),
            role=h.get("x-role", "member"),
            groups=[g for g in h.get("x-groups", "").split(",") if g],
            request_id=request_id,
        )

    # ---------------- PROD: your existing logic, unchanged ----------------
    if not creds:
        raise _unauth("missing_token")
    try:
        claims = decode_access_token(creds.credentials)                 # signature, exp, aud, iss
        uid, tid = int(claims["sub"]), int(claims["tenant_id"])
    except jwt.ExpiredSignatureError:
        raise _unauth("token_expired")                                  # client -> POST /auth/refresh
    except (jwt.InvalidTokenError, ValueError, KeyError):
        raise _unauth("invalid_token")

    row = (await db.execute(
        select(User.status, User.email_verified_at, Membership.role)
        .join(Membership, Membership.user_id == User.id)
        .where(User.id == uid, Membership.tenant_id == tid))).first()
    if not row or row.status != "active" or row.email_verified_at is None:
        raise _unauth("invalid_token")

    return RagPrincipal(
        user_id=str(uid),
        tenant_id=str(tid),
        role=row.role,
        groups=[],                                                      # see note 2
        request_id=request_id,
    )                              # role from db, not from the token


def require_permission(perm: str):
    async def dep(p: Principal = Depends(get_principal)) -> Principal:
        allowed = ROLE_PERMISSIONS.get(p.role, set())
        if "*" not in allowed and perm not in allowed:
            raise HTTPException(403, "Forbidden.")
        return p
    return dep


def ensure_same_tenant(p: Principal, object_tenant_id: int | None) -> None:
    """Call after loading any object. 404 hides existence of other tenants' data."""
    if object_tenant_id is None or object_tenant_id != p.tenant_id:
        raise HTTPException(404, "Not found.")
