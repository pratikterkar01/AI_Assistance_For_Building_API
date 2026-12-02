from fastapi import APIRouter,Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from utils.db_client import get_db
from fastapi import Depends
from slowapi import Limiter
from slowapi.util import get_remote_address
router = APIRouter()


limiter = Limiter(key_func=get_remote_address)
@router.get("/health")
@limiter.limit("3/minute")
async def health(request: Request):
    return {"status": "ok", "service": "AiBuildingAssistanceApi"}


@router.get("/db")
async def db_health(db: AsyncSession = Depends(get_db)):
    await db.execute(text("SELECT 1"))
    return {"database": "connected"}

''''@router.get("/token")
def token(tenant: str = "tenant-a", role: str = "member", sub: str = "user-1"):
    now = int(time.time())
    claims = {"iss": "http://localhost:9000/", "aud": "rag-api", "sub": sub,
              "tenant_id": tenant, "role": role, "iat": now, "exp": now + 900}
    return {"token": jwt.encode(claims, priv, algorithm="RS256", headers={"kid": "dev-1"})}'''