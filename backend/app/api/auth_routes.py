from datetime import datetime, timezone
import secrets
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, require_teacher
from app.database import get_db
from app.models import TeacherAccessCode, User
from app.schemas import (
    TeacherAccessCodeCreateRequest,
    TeacherAccessCodeResponse,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from app.services.auth_service import create_access_token, hash_password, verify_password
from app.utils.logging_config import logger

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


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

    assigned_teacher_id = None
    code_row = None

    if payload.role == "teacher":
        if not payload.teacher_unique_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="A valid Teacher Unique ID is required to create a teacher account.",
            )

        code_row = (
            db.query(TeacherAccessCode)
            .filter(TeacherAccessCode.code == payload.teacher_unique_id)
            .first()
        )
        if code_row is None or code_row.is_used:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid Teacher Unique ID. Contact an existing teacher or administrator to obtain the authorized Teacher ID.",
            )
        assigned_teacher_id = code_row.code

    new_user = User(
        email=payload.email,
        name=payload.name,
        hashed_password=hash_password(payload.password),
        role=payload.role,
        teacher_unique_id=assigned_teacher_id,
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
    if user is None or not verify_password(payload.password, user.hashed_password):
        # Use identical error message whether email or password fails to prevent user enumeration
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(user_id=user.id, role=user.role, email=user.email)
    logger.info(f"User logged in (user_id={user.id}, role={user.role}).")

    return TokenResponse(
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
