"""Per-route rate-limit dependency. Thin wrapper over utils.auth.hit (your Redis counter)."""
from fastapi import Request

from utils.auth import hit   # adjust import path to where your auth.py lives


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")   # only trust if your proxy/gateway sets it
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(name: str, limit: int, window: int, by: str = "user", fail_open: bool = True):
    """by='user' keys on tenant:user (falls back to IP if unauthenticated); by='ip' keys on IP."""
    async def _dep(request: Request):
        auth = getattr(request.state, "auth", None)
        ident = f"{auth.tenant_id}:{auth.user_id}" if (by == "user" and auth) else _client_ip(request)
        await hit(request.app.state.redis, f"ratelimit:{name}:{ident}", limit, window, fail_open=fail_open)
    return _dep
