import secrets
from datetime import timedelta
from utils.auth import sha256
from modelclass import AuditLog,EmailVerificationToken,utcnow
from utils.config import get_settings
from sqlalchemy.ext.asyncio import AsyncSession
from utils import get_logger


log = get_logger(__name__)
settings = get_settings()

class VerificationService:
    ## --------------------------varification---------------------
    async def new_verification_token(self, db: AsyncSession, user_id: int) -> str:
        log.info("Inside new_verification_token")
        raw = secrets.token_urlsafe(32)
        db.add(EmailVerificationToken(
            user_id=user_id, token_hash=sha256(raw),
            expires_at=utcnow() + timedelta(hours=settings.verify_ttl_hours)))
        return raw

    ## keep the record of all changes
    def audit(self, db: AsyncSession, event: str, user_id=None, ip: str = "", **meta) -> None:
        log.info("Inside audit")
        db.add(AuditLog(user_id=user_id, event=event, ip=ip, meta=meta))

    async def send_verification(self, email: str, raw_token: str) -> None:
        log.info("Inside send_verification")
        link = f"{settings.app_base_url}/verify-email?token={raw_token}"
        if settings.ENV != "prod":
            # print() so it always shows in the console, whatever your logging config does
            log.info(f"\n===== DEV ONLY verification link for {email}: {link} =====\n", flush=True)
        await self.send_email(email, "Verify your email", f"Click to verify (valid {settings.verify_ttl_hours}h): {link}")

    async def send_email(to: str, subject: str) -> None:
        log.info("email to=%s subject=%s", to, subject)  # never log tokens/links in prod


