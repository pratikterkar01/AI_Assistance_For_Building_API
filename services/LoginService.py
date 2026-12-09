import secrets
import pyotp
import uuid
from datetime import timedelta
from fastapi import HTTPException,BackgroundTasks
from utils.auth import hit,verify_captcha,normalize_email,enforce_password_policy,hash_password,sha256,verify_password,DUMMY_HASH,create_access_token,decrypt_secret,encrypt_secret
from modelclass import User,Tenant,Membership,Consent,EmailVerificationToken,utcnow,RefreshToken
from services.VerificationService import VerificationService
from utils.config import get_settings
from sqlalchemy.ext.asyncio import AsyncSession
from utils import get_logger
from sqlalchemy import select,update
from sqlalchemy.exc import IntegrityError

log = get_logger(__name__)
settings = get_settings()
GENERIC_REGISTER_MSG = "Check your email to verify your account."

class LoginService:

    # =============================== REGISTRATION ===============================
    async def register(self,db, redis, bg: BackgroundTasks, *, email: str, password: str, name: str, captcha: str, ip: str) -> str:
        log.info("Inside register method")
        await hit(redis, f"rl:reg:ip:{ip}", 10, 3600,fail_open=False)                       # 429
        if not await verify_captcha(captcha, ip):
            raise HTTPException(422, "CAPTCHA failed.")                     # 422
        email = normalize_email(email)
        log.info("Email normalize sucessfully")
        await hit(redis, f"rl:reg:email:{sha256(email)}", 3, 3600, fail_open=False)
        await enforce_password_policy(password, email, name)                # policy + breach check
        log.info("Password policy sucessfully")
        pw_hash = await hash_password(password)                             # always hash: equal timing
        log.info("pw_hash  sucessfully")

        raw_token = None
        verification = VerificationService()

        try:
            async with db.begin():                                          # ONE transaction
                user = User(email=email, password_hash=pw_hash, name=name.strip())
                log.info(f"Begin the registration for user {user.id} and email {user.email}")
                tenant = Tenant(name=f"{name.strip()}'s workspace")
                db.add_all([user, tenant])
                await db.flush()
                db.add_all([
                    Membership(user_id=user.id, tenant_id=tenant.id, role="owner"),
                    Consent(user_id=user.id, terms_version=settings.TERMS_VERSION, ip=ip),
                ])
                log.info(f"Sucessfully the registration for user {user.id} and email {user.email}")
                raw_token = await verification.new_verification_token(db, user.id)
                verification.audit(db, "register", user.id, ip)
        except IntegrityError:
            raw_token = None                                                # email exists -> same response
        if raw_token is None and settings.ENV != "prod":
            log.info(f"\n===== DEV: {email} is ALREADY registered, so no verification email was created. "
                  f"Use a new email or use /resend-verification =====\n", flush=True)
        if raw_token:
            bg.add_task(verification.send_verification, email, raw_token)
        return GENERIC_REGISTER_MSG

    async def verify_email(self,db: AsyncSession, raw_token: str, ip: str) -> None:
        log.info("Inside verify_email method")
        ok = False
        verification = VerificationService()
        async with db.begin():
            t = (await db.execute(select(EmailVerificationToken)
                                  .where(EmailVerificationToken.token_hash == sha256(raw_token))
                                  .with_for_update())).scalar_one_or_none()
            if t and t.used_at is None and t.expires_at > utcnow():
                now = utcnow()
                t.used_at = now
                await db.execute(update(User).where(User.id == t.user_id).values(email_verified_at=now))
                verification.audit(db, "email_verified", t.user_id, ip)
                ok = True
                log.info("email verified sucessfully")

        if not ok:
            raise HTTPException(400, {"code": "invalid_token", "resend": True})

    async def resend_verification(self,db, redis, bg: BackgroundTasks, email: str, ip: str) -> None:
        log.log("Inside resend_verification method for resend varification")
        email = normalize_email(email)
        veification = VerificationService()
        await hit(redis, f"rl:resend:{sha256(email)}", 3, 3600)
        await hit(redis, f"rl:resend:ip:{ip}", 20, 3600)
        async with db.begin():
            user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
            raw = None
            if user and user.email_verified_at is None:
                raw = await veification.new_verification_token(db, user.id)
        if raw:
            bg.add_task(self.send_verification, email, raw)

    async def hit_if_enabled(redis, key: str, limit: int, window: int, **kw) -> None:
        s = get_settings()
        if s.env == "dev" and not s.rate_limit_in_dev:
            return  # skips the check, and Redis is never touched
        await hit(redis, key, limit, window, **kw)

    # ================================== LOGIN ===================================
    async def login(self,db: AsyncSession, redis, bg: BackgroundTasks, *, email: str, password: str, ip: str, ua: str):
        log.info("Inside login method")
        email = normalize_email(email)
        await hit(redis, f"rl:login:ip:{ip}", 30, 60)  # IP + account limits -> 429 + Retry-After
        await hit(redis, f"rl:login:acct:{sha256(email)}", 10, 900)

        user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
        log.info("Login successful user: {}".format(user))
        ok = await verify_password(user.password_hash if user else DUMMY_HASH, password)  # equal timing
        verification = VerificationService()
        locked = bool(user and user.locked_until and user.locked_until > utcnow())
        if locked:
            # (trade-off: reveals the account exists; acceptable, and avoids extending the lock)
            log.warning("Login blocked: account locked")
            raise HTTPException(423, "Account temporarily locked.")
        '''if not (user and ok):
            if user:
                n = (await db.execute(update(User).where(User.id == user.id)
                                      .values(failed_login_count=User.failed_login_count + 1)
                                      .returning(User.failed_login_count))).scalar_one()
                if n >= settings.max_failed_logins:
                    await db.execute(update(User).where(User.id == user.id).values(
                        locked_until=utcnow() + timedelta(minutes=settings.lock_minutes), failed_login_count=0))
                    verification.audit(db, "account_locked", user.id, ip)
                verification.audit(db, "login_failed", user.id, ip)
                await db.commit()
            log.info(401, "Invalid email or password.")
            raise HTTPException(401, "Invalid email or password.")  # generic 401'''

        if user.status != "active":
            log.info("Account disabled")
            raise HTTPException(403, "Account disabled.")
        '''if user.email_verified_at is None:
            log.info({"code": "verify_email", "message": "Please verify your email."})
            raise HTTPException(403, {"code": "verify_email", "message": "Please verify your email."})'''
        if user.locked_until and user.locked_until > utcnow():
            log.info("Account temporarily locked.")
            raise HTTPException(423, "Account temporarily locked.")

        if user.mfa_enabled:
            challenge = secrets.token_urlsafe(24)
            await redis.set(f"mfa:{challenge}", str(user.id), ex=300)
            return {"mfa_required": True, "mfa_token": challenge}

        return await self._complete_login(db, bg, user, ip, ua)

    ##(Multi - Factor Authentication)
    async def mfa_verify(self,db: AsyncSession, redis, bg: BackgroundTasks, *, challenge: str, code: str, ip: str, ua: str):
        uid = await redis.get(f"mfa:{challenge}")
        if not uid:
            raise HTTPException(401, "MFA session expired. Log in again.")
        await hit(redis, f"rl:mfa:{uid}", settings.mfa_max_attempts, 300)  # 5 attempts per user
        user = await db.get(User, int(uid))
        if not user or not user.mfa_secret_enc:
            raise HTTPException(401, "Invalid code.")
        if not pyotp.TOTP(decrypt_secret(user.mfa_secret_enc)).verify(code, valid_window=1):
            raise HTTPException(401, "Invalid code.")
        if not await redis.set(f"totp_used:{uid}:{code}", 1, ex=90, nx=True):  # no replay
            raise HTTPException(401, "Code already used.")
        await redis.delete(f"mfa:{challenge}")
        return await self._complete_login(db, bg, user, ip, ua)

    async def _complete_login(self,db: AsyncSession, bg: BackgroundTasks, user: User, ip: str, ua: str):
        log.info("Inside _complete_login")
        m = (await db.execute(select(Membership).where(Membership.user_id == user.id)
                              .order_by(Membership.created_at))).scalars().first()
        if not m:
            raise HTTPException(403, "No workspace membership.")
        device_hash = sha256(ua or "unknown")
        log.info("Inside _complete_login user id is {} and tenant id is {}".format(user.id, m.tenant_id))
        seen = (await db.execute(select(RefreshToken.id).where(
            RefreshToken.user_id == user.id, RefreshToken.device_hash == device_hash).limit(1))).first()
        log.info("found seen for user seen : {}".format(seen))
        access = create_access_token(user.id, m.tenant_id, m.role)
        log.info("Inside _complete_login created acesss token")
        raw_refresh, rt = self._build_refresh(user.id, m.tenant_id, uuid.uuid4(), ip, ua, device_hash)
        db.add(rt)
        verification = VerificationService()
        family = str(rt.family_id)
        await db.execute(update(User).where(User.id == user.id).values(failed_login_count=0, locked_until=None))
        verification.audit(db, "login_ok", user.id, ip, family=family)
        await db.commit()

        if not seen:
            bg.add_task(verification.send_email, user.email, "New device sign-in",
                        f"New sign-in from IP {ip}. Not you? Reset your password.")
        return {"access": access, "refresh": raw_refresh}

    def _build_refresh(self,user_id, tenant_id, family_id, ip, ua, device_hash):
        raw = secrets.token_urlsafe(48)
        rt = RefreshToken(
                user_id=user_id, tenant_id=tenant_id, family_id=family_id, token_hash=sha256(raw),
                device=(ua or "")[:255], device_hash=device_hash, ip=ip,
                expires_at=utcnow() + timedelta(days=settings.refresh_ttl_days))
        return raw, rt


    # ============================ REFRESH + REUSE DETECTION ======================
    async def refresh(self,db: AsyncSession, raw: str | None, ip: str, ua: str):
        if not raw:
            raise HTTPException(401, "Missing refresh token.")
        outcome, result = "invalid", None
        verification = VerificationService()
        async with db.begin():
            rt = (await db.execute(select(RefreshToken).where(RefreshToken.token_hash == sha256(raw))
                                   .with_for_update())).scalar_one_or_none()
            if rt:
                if rt.replaced_by_id or rt.revoked_at:  # REUSE -> revoke whole family
                    await db.execute(update(self.RefreshToken).where(
                        RefreshToken.family_id == rt.family_id, RefreshToken.revoked_at.is_(None))
                                     .values(revoked_at=utcnow()))
                    verification.audit(db, "refresh_reuse_detected", rt.user_id, ip, family=str(rt.family_id))
                    outcome = "reuse"
                elif rt.expires_at <= utcnow():
                    outcome = "expired"
                else:
                    user = await db.get(User, rt.user_id)
                    m = (await db.execute(select(Membership).where(
                        Membership.user_id == rt.user_id, Membership.tenant_id == rt.tenant_id))).scalar_one_or_none()
                    if user and user.status == "active" and user.email_verified_at and m:
                        new_raw, new_rt = self._build_refresh(rt.user_id, rt.tenant_id, rt.family_id, ip, ua, rt.device_hash)
                        db.add(new_rt)
                        await db.flush()
                        rt.replaced_by_id = new_rt.id  # mark old replaced
                        result = {"access": create_access_token(user.id, m.tenant_id, m.role), "refresh": new_raw}
                        outcome = "ok"
        if outcome == "reuse":
            log.warning("refresh token reuse detected ip=%s", ip)  # hook alerting here
        if outcome != "ok":
            raise HTTPException(401, {"code": "login_required"})  # force login
        return result

    async def logout(self,db: AsyncSession, raw: str | None) -> None:
        if not raw:
            return
        verification = VerificationService()
        async with db.begin():
            rt = (await db.execute(
                select(RefreshToken).where(RefreshToken.token_hash == sha256(raw)))).scalar_one_or_none()
            if rt:
                await db.execute(update(self.RefreshToken).where(
                    RefreshToken.family_id == rt.family_id, RefreshToken.revoked_at.is_(None)).values(
                    revoked_at=utcnow()))
                verification.audit(db, "logout", rt.user_id)

    # ================================ MFA SETUP ==================================
    async def mfa_setup(db: AsyncSession, user_id: int) -> str:
        log.info("mfa_setup user_id=%s", user_id)
        user = await db.get(User, user_id)
        secret = pyotp.random_base32()
        user.mfa_secret_enc, user.mfa_enabled = encrypt_secret(secret), False
        await db.commit()
        return pyotp.TOTP(secret).provisioning_uri(name=user.email, issuer_name=settings.jwt_issuer)

    async def mfa_enable(db: AsyncSession, redis, user_id: int, code: str) -> None:
        log.info("Inside mfa_enable user_id=%s", user_id)
        await hit(redis, f"rl:mfa:{user_id}", settings.mfa_max_attempts, 300)
        user = await db.get(User, user_id)
        verification = VerificationService()
        if not user.mfa_secret_enc or not pyotp.TOTP(decrypt_secret(user.mfa_secret_enc)).verify(code, valid_window=1):
            raise HTTPException(400, "Invalid code.")
        user.mfa_enabled = True
        verification.audit(db, "mfa_enabled", user.id)
        await db.commit()




