from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Dict, Optional
import bcrypt
import jwt
from jwt import PyJWKClient
from app.config import settings


def hash_password(plain_password: str) -> str:
    """
    Hash a plaintext password using bcrypt with a random per-user salt.
    Returns a UTF-8 string safe for storing in PostgreSQL.
    """
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > 72:
        raise ValueError("Password cannot exceed 72 bytes.")
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(password_bytes, salt)
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Compare a plaintext password against a stored bcrypt hash in constant time.
    Returns False if inputs are invalid or do not match.
    """
    try:
        password_bytes = plain_password.encode("utf-8")
        if len(password_bytes) > 72:
            return False
        return bcrypt.checkpw(password_bytes, hashed_password.encode("utf-8"))
    except Exception:
        return False


def create_access_token(
    user_id: int,
    role: str,
    email: str,
    expires_minutes: Optional[int] = None,
) -> str:
    """
    Create a signed JWT access token identifying the user and their role.
    Uses HS256 and settings.get_jwt_secret().
    """
    now = datetime.now(timezone.utc)
    expire_delta = timedelta(
        minutes=expires_minutes if expires_minutes is not None else settings.JWT_EXPIRE_MINUTES
    )
    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "role": role,
        "email": email,
        "iat": now,
        "exp": now + expire_delta,
    }
    return jwt.encode(payload, settings.get_jwt_secret(), algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> Dict[str, Any]:
    """
    Verify and decode a JWT access token with clock skew tolerance.
    Raises jwt.ExpiredSignatureError or jwt.InvalidTokenError if invalid.
    """
    return jwt.decode(
        token,
        settings.get_jwt_secret(),
        algorithms=[settings.JWT_ALGORITHM],
        leeway=settings.JWT_CLOCK_LEEWAY_SECONDS,
    )


@lru_cache(maxsize=4)
def _get_supabase_jwk_client(jwks_url: str) -> PyJWKClient:
    """Cached JWKS client for asymmetric Supabase JWT verification."""
    return PyJWKClient(jwks_url, cache_keys=True)


def verify_supabase_access_token(token: str) -> Dict[str, Any]:
    """
    Verify a Supabase Auth access token (JWKS RS256/ES256 or optional HS256 secret)
    and return normalized verified identity claims.
    """
    supabase_url = settings.get_supabase_url()
    expected_issuer = f"{supabase_url}/auth/v1"
    header = jwt.get_unverified_header(token)
    alg = str(header.get("alg") or "")

    leeway = max(0, int(getattr(settings, "JWT_CLOCK_LEEWAY_SECONDS", 60)))

    if alg.startswith("HS"):
        jwt_secret = settings.SUPABASE_JWT_SECRET.strip().strip('"\'')
        if not jwt_secret:
            raise jwt.InvalidTokenError(
                "Supabase token uses HS256 but SUPABASE_JWT_SECRET is not configured."
            )
        claims = jwt.decode(
            token,
            jwt_secret,
            algorithms=[alg],
            issuer=expected_issuer,
            audience=settings.SUPABASE_JWT_AUDIENCE,
            leeway=leeway,
        )
    else:
        jwk_client = _get_supabase_jwk_client(f"{expected_issuer}/.well-known/jwks.json")
        signing_key = jwk_client.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256", "ES256"],
            issuer=expected_issuer,
            audience=settings.SUPABASE_JWT_AUDIENCE,
            leeway=leeway,
        )

    supabase_uid = str(claims.get("sub") or "").strip()
    email = str(claims.get("email") or "").strip().lower()
    app_meta = claims.get("app_metadata") or {}
    user_meta = claims.get("user_metadata") or {}

    if not supabase_uid or not email:
        raise ValueError("Supabase token is missing required user identity or email.")

    raw_verified = (
        claims.get("email_verified")
        if "email_verified" in claims
        else user_meta.get("email_verified")
    )
    if raw_verified is False:
        raise PermissionError("Please verify your email address before signing in.")

    provider = str(app_meta.get("provider") or "email").strip().lower()
    suggested_name = str(user_meta.get("full_name") or user_meta.get("name") or "").strip()

    return {
        "supabase_uid": supabase_uid,
        "email": email,
        "provider": provider,
        "email_verified": True,
        "suggested_name": suggested_name,
    }
