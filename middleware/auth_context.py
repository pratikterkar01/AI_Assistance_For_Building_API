"""AuthContext dependency built on top of utils.auth (decode_access_token)."""
from dataclasses import dataclass
from typing import Optional

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from redis.exceptions import RedisError

from utils.auth import decode_access_token   # adjust import path to where your auth.py lives
from utils.logger import get_logger

log = get_logger(__name__)
bearer = HTTPBearer(auto_error=False)

ROLE_PERMISSIONS = {
    "admin": {"*"},
    "user": {"chat:write", "doc:read", "doc:write", "retrieve:read", "rag:query"},
    "viewer": {"chat:write", "doc:read", "retrieve:read", "rag:query"},
}


@dataclass(frozen=True)
class AuthContext:
    user_id: str
    tenant_id: str
    role: str
    jti: Optional[str] = None

    def can(self, permission: str) -> bool:
        perms = ROLE_PERMISSIONS.get(self.role, set())
        return "*" in perms or permission in perms


def _unauthorized(msg: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, msg, headers={"WWW-Authenticate": "Bearer"})


async def get_auth_context(
    request: Request,
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
) -> AuthContext:
    if creds is None:
        raise _unauthorized("Missing bearer token")
    try:
        p = decode_access_token(creds.credentials)
    except jwt.ExpiredSignatureError:
        raise _unauthorized("Token expired")
    except jwt.InvalidTokenError:
        raise _unauthorized("Invalid token")

    # Logout / revoked-token check (jti denylist). Fails open: access tokens are short-lived.
    jti = p.get("jti")
    if jti:
        try:
            if await request.app.state.redis.exists(f"jwt:revoked:{jti}"):
                raise _unauthorized("Token revoked")
        except RedisError:
            log.warning("revocation check unavailable", exc_info=True)

    ctx = AuthContext(user_id=p["sub"], tenant_id=p.get("tenant_id", ""), role=p.get("role", "user"), jti=jti)
    request.state.auth = ctx
    return ctx


async def revoke_token(redis, ctx_or_payload_exp: int, jti: str) -> None:
    """Call on logout: deny this jti until its natural expiry. Pass payload['exp'] (epoch seconds)."""
    import time
    ttl = max(int(ctx_or_payload_exp - time.time()), 1)
    await redis.set(f"jwt:revoked:{jti}", "1", ex=ttl)


def require_role(*roles: str):
    async def _dep(ctx: AuthContext = Depends(get_auth_context)) -> AuthContext:
        if ctx.role not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Insufficient role")
        return ctx
    return _dep


def require_permission(permission: str):
    async def _dep(ctx: AuthContext = Depends(get_auth_context)) -> AuthContext:
        if not ctx.can(permission):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Missing permission: {permission}")
        return ctx
    return _dep
