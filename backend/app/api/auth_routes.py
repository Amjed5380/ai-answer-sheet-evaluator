from datetime import datetime
import secrets
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
import jwt
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, require_teacher
from app.database import get_db
from app.models import TeacherAccessCode, User
from app.schemas import (
    SupabaseAuthExchangeRequest,
    SupabaseAuthExchangeResponse,
    TeacherAccessCodeCreateRequest,
    TeacherAccessCodeResponse,
    TeacherIdVerifyRequest,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from app.services.auth_service import (
    create_access_token,
    hash_password,
    verify_password,
    verify_supabase_access_token,
)
from app.utils.logging_config import logger

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


def _validate_teacher_code(db: Session, teacher_unique_id: str | None) -> str:
    """Validate that an authorized, active Teacher Unique ID exists in PostgreSQL."""
    if not teacher_unique_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A valid Teacher Unique ID is required to create a teacher account.",
        )

    code_row = (
        db.query(TeacherAccessCode)
        .filter(TeacherAccessCode.code == teacher_unique_id)
        .first()
    )
    if code_row is None or code_row.is_used:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid Teacher Unique ID. Contact an existing teacher or administrator to obtain the authorized Teacher ID.",
        )
    return code_row.code


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register_user(payload: UserRegisterRequest, db: Session = Depends(get_db)):
    """
    Register a new teacher or student account.
    Teacher accounts require an authorized, unused Teacher Unique ID stored in the database.
    Hashes the password with bcrypt and returns a signed JWT access token.
    """
    existing = db.query(User).filter(User.email == payload.email).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    assigned_teacher_id = (
        _validate_teacher_code(db, payload.teacher_unique_id)
        if payload.role == "teacher"
        else None
    )

    new_user = User(
        email=payload.email,
        name=payload.name,
        hashed_password=hash_password(payload.password),
        role=payload.role,
        teacher_unique_id=assigned_teacher_id,
        auth_provider="local",
        email_verified=False,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    token = create_access_token(user_id=new_user.id, role=new_user.role, email=new_user.email)
    logger.info(f"Registered new {new_user.role} account (user_id={new_user.id}).")

    return TokenResponse(
        access_token=token,
        user=UserResponse.model_validate(new_user),
    )


@router.post("/login", response_model=TokenResponse)
def login_user(payload: UserLoginRequest, db: Session = Depends(get_db)):
    """
    Authenticate an existing teacher or student using email and password.
    Returns a signed JWT access token on success.
    """
    user = db.query(User).filter(User.email == payload.email).first()
    if user is not None and not user.hashed_password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="This account uses Google Sign-In or verified email login. Please sign in with Google or reset your password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if user is None or not verify_password(payload.password, user.hashed_password):
        # Use identical error message whether email or password fails to prevent user enumeration
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    expires_minutes = None if payload.remember_me else 60 * 12
    token = create_access_token(
        user_id=user.id,
        role=user.role,
        email=user.email,
        expires_minutes=expires_minutes,
    )
    logger.info(f"User logged in (user_id={user.id}, role={user.role}).")

    return TokenResponse(
        access_token=token,
        user=UserResponse.model_validate(user),
    )


@router.post("/verify-teacher-id")
def verify_teacher_id(payload: TeacherIdVerifyRequest, db: Session = Depends(get_db)):
    """Pre-validate a Teacher Unique ID before initiating Supabase signup."""
    _validate_teacher_code(db, payload.teacher_unique_id)
    return {"valid": True}


@router.post("/supabase", response_model=SupabaseAuthExchangeResponse)
def exchange_supabase_session(
    payload: SupabaseAuthExchangeRequest,
    db: Session = Depends(get_db),
):
    """
    Verify a Supabase Auth JWT (email verification or Google OAuth), securely link or
    create the corresponding PostgreSQL User record, enforce Teacher Unique ID on new
    teacher accounts, and issue the application's standard session JWT.
    """
    try:
        claims = verify_supabase_access_token(payload.access_token)
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Supabase session expired. Please sign in again.",
        )
    except jwt.ImmatureSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                "Sign-in failed because your device or server clock is out of sync "
                "(token issued ahead of current time: iat). "
                "Please sync your device's system clock automatically and try again."
            ),
        )
    except PermissionError as e:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(e),
        )
    except (jwt.InvalidTokenError, ValueError) as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e) or "Invalid Supabase authentication token.",
        )

    supabase_uid = claims["supabase_uid"]
    email = claims["email"]
    provider = claims["provider"]

    user = db.query(User).filter(User.supabase_uid == supabase_uid).first()
    if user is None:
        user = db.query(User).filter(User.email == email).first()

    if user is not None:
        if user.supabase_uid and user.supabase_uid != supabase_uid:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This email is already linked to a different login identity.",
            )
        changed = False
        if user.supabase_uid != supabase_uid:
            user.supabase_uid = supabase_uid
            changed = True
        if not user.email_verified:
            user.email_verified = True
            changed = True
        if user.auth_provider == "local" and provider == "google" and not user.hashed_password:
            user.auth_provider = "google"
            changed = True
        if changed:
            db.commit()
            db.refresh(user)
    else:
        if payload.role is None:
            return SupabaseAuthExchangeResponse(
                needs_onboarding=True,
                email=email,
                suggested_name=claims["suggested_name"] or email.split("@")[0],
            )

        assigned_teacher_id = (
            _validate_teacher_code(db, payload.teacher_unique_id)
            if payload.role == "teacher"
            else None
        )
        raw_name = payload.name or claims["suggested_name"] or email.split("@")[0]
        final_name = raw_name.strip()[:255]
        if len(final_name) < 2:
            final_name = f"{final_name} User"

        user = User(
            email=email,
            name=final_name,
            hashed_password=None,
            role=payload.role,
            teacher_unique_id=assigned_teacher_id,
            supabase_uid=supabase_uid,
            auth_provider=provider,
            email_verified=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        logger.info(
            f"Provisioned Supabase-authenticated {user.role} account (user_id={user.id}, provider={provider})."
        )

    expires_minutes = None if payload.remember_me else 60 * 12
    token = create_access_token(
        user_id=user.id,
        role=user.role,
        email=user.email,
        expires_minutes=expires_minutes,
    )
    return SupabaseAuthExchangeResponse(
        needs_onboarding=False,
        access_token=token,
        user=UserResponse.model_validate(user),
    )


@router.get("/me", response_model=UserResponse)
def get_me(current_user: User = Depends(get_current_user)):
    """Return the currently authenticated user's profile."""
    return UserResponse.model_validate(current_user)


@router.get("/students", response_model=List[UserResponse])
def list_registered_students(
    db: Session = Depends(get_db),
    _: User = Depends(require_teacher),
):
    """Teacher-only endpoint listing registered student accounts for assigning answer sheets."""
    students = (
        db.query(User)
        .filter(User.role == "student")
        .order_by(User.name.asc())
        .all()
    )
    return [UserResponse.model_validate(s) for s in students]


@router.get("/teacher-ids", response_model=List[TeacherAccessCodeResponse])
def list_teacher_access_codes(
    db: Session = Depends(get_db),
    _: User = Depends(require_teacher),
):
    """Teacher-only endpoint listing stored Teacher Unique IDs in PostgreSQL."""
    codes = (
        db.query(TeacherAccessCode)
        .order_by(TeacherAccessCode.is_used.asc(), TeacherAccessCode.created_at.desc())
        .all()
    )
    return [TeacherAccessCodeResponse.model_validate(c) for c in codes]


@router.post(
    "/teacher-ids",
    response_model=TeacherAccessCodeResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_teacher_access_code(
    payload: TeacherAccessCodeCreateRequest,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Generate or register a reusable Teacher Unique ID in PostgreSQL for onboarding teachers."""
    if payload.code:
        candidate = payload.code
        exists = (
            db.query(TeacherAccessCode).filter(TeacherAccessCode.code == candidate).first() is not None
        )
        if exists:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Teacher Unique ID '{candidate}' already exists.",
            )
    else:
        candidate = f"TCH-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}"
        while (
            db.query(TeacherAccessCode).filter(TeacherAccessCode.code == candidate).first() is not None
        ):
            candidate = f"TCH-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}"

    row = TeacherAccessCode(
        code=candidate,
        label=payload.label,
        is_used=False,
        created_by=teacher.id,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    logger.info(f"Teacher user_id={teacher.id} created new Teacher Unique ID '{row.code}'.")
    return TeacherAccessCodeResponse.model_validate(row)


@router.delete("/teacher-ids/{code_id}")
def delete_teacher_access_code(
    code_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_teacher),
):
    """Revoke an unused Teacher Unique ID from PostgreSQL."""
    row = db.query(TeacherAccessCode).filter(TeacherAccessCode.id == code_id).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Teacher Unique ID not found.",
        )
    db.delete(row)
    db.commit()
    return {"message": f"Teacher Unique ID '{row.code}' removed."}
