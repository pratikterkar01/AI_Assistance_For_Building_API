from fastapi import APIRouter,Depends
from utils.logger import get_logger
from utils import config
from utils.db_client import get_db
from modelclass.common import  MfaIn,CodeIn,RegisterIn,LoginIn
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import Request,BackgroundTasks,Response,Cookie
from services.LoginService import LoginService
from utils.deps import get_principal,Principal
from services.VerificationService import VerificationService
router = APIRouter()
logger = get_logger(__name__)

service = LoginService()
verificationService = VerificationService()
COOKIE = "refresh_token"
settings = config.get_settings()
async def get_redis(request: Request):
    return request.app.state.redis
def _ip(request: Request) -> str:
    # Run uvicorn with --proxy-headers --forwarded-allow-ips=<your LB> so this is the real client IP.
    return request.client.host if request.client else "unknown"

def _tokens(resp: Response, t: dict) -> dict:
    _set_cookie(resp, t["refresh"])
    return {"access_token": t["access"], "token_type": "bearer", "expires_in": settings.ACCESS_TOKEN_EXPIRE_MINUTES*60}

def _set_cookie(resp: Response, raw: str) -> None:
    resp.set_cookie(COOKIE, raw, max_age=settings.refresh_ttl_days * 86400, httponly=True,
                    secure=settings.COOKIE_SECURE, samesite="strict", path="/auth")

@router.post("/register", status_code=201)
async def register(body: RegisterIn, request: Request, bg: BackgroundTasks,
                   db: AsyncSession = Depends(get_db), redis=Depends(get_redis)):
    msg = await service.register(db, redis, bg, email=body.email, password=body.password,
                                 name=body.name, captcha=body.captcha_token, ip=_ip(request))
    return {"message": msg}

@router.post("/verify-email")
async def verify_email(body: str, request: Request, db: AsyncSession = Depends(get_db)):
    await service.verify_email(db, body.token, _ip(request))
    return {"message": "Email verified."}

@router.post("/resend-verification", status_code=202)
async def resend(body: str, request: Request, bg: BackgroundTasks,
                 db: AsyncSession = Depends(get_db), redis=Depends(get_redis)):
    await service.resend_verification(db, redis, bg, body.email, _ip(request))
    return {"message": "If the account exists, a new email was sent."}

@router.post("/login")
async def login(body: LoginIn, request: Request, response: Response, bg: BackgroundTasks,
                db: AsyncSession = Depends(get_db), redis=Depends(get_redis)):
    logger.info("Inside login controller")
    logger.info("Initialize the login for useremail : {} and password : {}  ".format(body.email, body.password))
    res = await service.login(db, redis, bg, email=body.email, password=body.password,
                              ip=_ip(request), ua=request.headers.get("user-agent", ""))
    return res if res.get("mfa_required") else _tokens(response, res)


## verify the (Multi-Factor Authentication)
@router.post("/mfa/verify")
async def mfa_verify(body: MfaIn, request: Request, response: Response, bg: BackgroundTasks,
                     db: AsyncSession = Depends(get_db), redis=Depends(get_redis)):
    res = await service.mfa_verify(db, redis, bg, challenge=body.mfa_token, code=body.code,
                                   ip=_ip(request), ua=request.headers.get("user-agent", ""))
    return _tokens(response, res)

@router.post("/refresh")
async def refresh(request: Request, response: Response, db: AsyncSession = Depends(get_db),
                  refresh_token: str | None = Cookie(default=None, alias=COOKIE)):
    try:
        res = await service.refresh(db, refresh_token, _ip(request), request.headers.get("user-agent", ""))
    except Exception:
        response.delete_cookie(COOKIE, path="/auth")
        raise
    return _tokens(response, res)

@router.post("/logout", status_code=204)
async def logout(response: Response, db: AsyncSession = Depends(get_db),
                 refresh_token: str | None = Cookie(default=None, alias=COOKIE)):
    await service.logout(db, refresh_token)
    response.delete_cookie(COOKIE, path="/auth")

@router.post("/mfa/setup")
async def mfa_setup(p: Principal = Depends(get_principal), db: AsyncSession = Depends(get_db)):
    return {"otpauth_uri": await service.mfa_setup(db, p.user_id)}

@router.post("/mfa/enable")
async def mfa_enable(body: CodeIn, p: Principal = Depends(get_principal),
                     db: AsyncSession = Depends(get_db), redis=Depends(get_redis)):
    await service.mfa_enable(db, redis, p.user_id, body.code)
    return {"message": "MFA enabled."}

@router.post("/get_verify_token",status_code=200)
async def get_token(user_id:int, db: AsyncSession = Depends(get_db)):
    token = await verificationService.new_verification_token(db, user_id)
    return token



