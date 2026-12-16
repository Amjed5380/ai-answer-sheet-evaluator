from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch
from cryptography.hazmat.primitives.asymmetric import rsa
import jwt
import pytest
from fastapi import Depends
from fastapi.testclient import TestClient

from app.api.dependencies import require_student, require_teacher
from app.config import settings
from app.database import get_db
from app.main import app
from app.models import TeacherAccessCode, User
from app.services.auth_service import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
    verify_supabase_access_token,
)


# ------------------------------------------------------------------------------
# Lightweight In-Memory DB Mock (keeps live Supabase PostgreSQL untouched)
# ------------------------------------------------------------------------------

class FakeQuery:
    def __init__(self, store, filter_fn=None):
        self._store = store
        self._filter_fn = filter_fn

    def filter(self, criterion):
        # Extract column name and value from SQLAlchemy BinaryExpression
        col_name = criterion.left.name
        val = criterion.right.value
        return FakeQuery(
            self._store,
            lambda u: getattr(u, col_name) == val,
        )

    def order_by(self, *args, **kwargs):
        return self

    def all(self):
        return [item for item in self._store if self._filter_fn is None or self._filter_fn(item)]

    def first(self):
        for item in self._store:
            if self._filter_fn is None or self._filter_fn(item):
                return item
        return None


class FakeDBSession:
    def __init__(self):
        self.users = []
        self.teacher_codes = [
            TeacherAccessCode(id=1, code="TCH-TEST-001", label="Seeded Test ID", is_used=False),
            TeacherAccessCode(id=2, code="TCH-TEST-002", label="Second Test ID", is_used=False),
        ]
        self._next_user_id = 1
        self._next_code_id = 3
        self._pending = []

    def query(self, model):
        if model is User:
            return FakeQuery(self.users)
        if model is TeacherAccessCode:
            return FakeQuery(self.teacher_codes)
        raise AssertionError(f"Unsupported model query: {model}")

    def add(self, obj):
        self._pending.append(obj)

    def delete(self, obj):
        if isinstance(obj, TeacherAccessCode) and obj in self.teacher_codes:
            self.teacher_codes.remove(obj)

    def commit(self):
        for obj in self._pending:
            if isinstance(obj, User):
                if obj.id is None:
                    obj.id = self._next_user_id
                    self._next_user_id += 1
                if obj.created_at is None:
                    obj.created_at = datetime.now(timezone.utc)
                if obj not in self.users:
                    self.users.append(obj)
            elif isinstance(obj, TeacherAccessCode):
                if obj.id is None:
                    obj.id = self._next_code_id
                    self._next_code_id += 1
                if obj.created_at is None:
                    obj.created_at = datetime.now(timezone.utc)
                if obj not in self.teacher_codes:
                    self.teacher_codes.append(obj)
        self._pending = []

    def refresh(self, obj):
        pass

    def close(self):
        pass


@pytest.fixture
def auth_client():
    fake_db = FakeDBSession()

    def override_get_db():
        try:
            yield fake_db
        finally:
            fake_db.close()

    # Temporary RBAC test endpoints registered only on test app or via router check
    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)
    yield client, fake_db
    app.dependency_overrides.clear()


# ------------------------------------------------------------------------------
# 1. Password Hashing & JWT Unit Tests
# ------------------------------------------------------------------------------

def test_password_hashing_and_salting():
    h1 = hash_password("SecretPass123")
    h2 = hash_password("SecretPass123")
    assert h1 != h2  # Salted hashes must differ
    assert h1 != "SecretPass123"
    assert verify_password("SecretPass123", h1) is True
    assert verify_password("WrongPass", h1) is False


def test_password_length_limit():
    with pytest.raises(ValueError, match="72 bytes"):
        hash_password("a" * 73)


def test_jwt_create_and_decode():
    token = create_access_token(user_id=42, role="teacher", email="prof@college.edu")
    payload = decode_access_token(token)
    assert payload["sub"] == "42"
    assert payload["role"] == "teacher"
    assert payload["email"] == "prof@college.edu"


def test_jwt_expired_token_rejected():
    expired_token = create_access_token(
        user_id=42, role="student", email="s@college.edu", expires_minutes=-1
    )
    with pytest.raises(jwt.ExpiredSignatureError):
        decode_access_token(expired_token)


# ------------------------------------------------------------------------------
# 2. Auth API Endpoint Tests (/register, /login, /me)
# ------------------------------------------------------------------------------

def test_register_and_login_teacher(auth_client):
    client, fake_db = auth_client

    # Register teacher with authorized Teacher Unique ID (case-insensitive normalized)
    reg_resp = client.post(
        "/api/auth/register",
        json={
            "email": "Prof.Sharma@College.edu",
            "name": "Prof. Sharma",
            "password": "StrongPassword123",
            "role": "teacher",
            "teacher_unique_id": "tch-test-001",
        },
    )
    assert reg_resp.status_code == 201
    data = reg_resp.json()
    assert data["token_type"] == "bearer"
    assert data["user"]["email"] == "prof.sharma@college.edu"  # Normalized lowercase
    assert data["user"]["role"] == "teacher"
    assert data["user"]["teacher_unique_id"] == "TCH-TEST-001"
    assert "hashed_password" not in data["user"]
    assert "password" not in data["user"]
    # Unified code remains reusable for additional teachers
    assert fake_db.teacher_codes[0].is_used is False

    # Login with email + password only (Teacher Unique ID is only required during registration)
    login_resp = client.post(
        "/api/auth/login",
        json={
            "email": "prof.sharma@college.edu",
            "password": "StrongPassword123",
            "remember_me": True,
        },
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    remember_claims = decode_access_token(token)

    # Short-lived session when remember_me=False (12h vs 7d)
    short_login = client.post(
        "/api/auth/login",
        json={
            "email": "prof.sharma@college.edu",
            "password": "StrongPassword123",
            "remember_me": False,
        },
    )
    assert short_login.status_code == 200
    short_claims = decode_access_token(short_login.json()["access_token"])
    assert (remember_claims["exp"] - remember_claims["iat"]) > (short_claims["exp"] - short_claims["iat"])

    # Access /api/auth/me with Bearer token
    me_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "prof.sharma@college.edu"
    assert me_resp.json()["role"] == "teacher"
    assert me_resp.json()["teacher_unique_id"] == "TCH-TEST-001"


def test_duplicate_email_returns_409(auth_client):
    client, _ = auth_client
    payload = {
        "email": "student1@college.edu",
        "name": "Student One",
        "password": "Password123",
        "role": "student",
    }
    assert client.post("/api/auth/register", json=payload).status_code == 201
    dup = client.post("/api/auth/register", json=payload)
    assert dup.status_code == 409
    assert "already exists" in dup.json()["detail"]


def test_invalid_role_rejected(auth_client):
    client, _ = auth_client
    resp = client.post(
        "/api/auth/register",
        json={
            "email": "hacker@college.edu",
            "name": "Hacker",
            "password": "Password123",
            "role": "admin",
        },
    )
    assert resp.status_code == 422


def test_login_invalid_credentials_returns_401(auth_client):
    client, _ = auth_client
    client.post(
        "/api/auth/register",
        json={
            "email": "rahul@college.edu",
            "name": "Rahul",
            "password": "CorrectPassword",
            "role": "student",
        },
    )
    bad_pw = client.post(
        "/api/auth/login",
        json={"email": "rahul@college.edu", "password": "WrongPassword"},
    )
    assert bad_pw.status_code == 401
    assert bad_pw.json()["detail"] == "Incorrect email or password."

    missing_user = client.post(
        "/api/auth/login",
        json={"email": "nobody@college.edu", "password": "CorrectPassword"},
    )
    assert missing_user.status_code == 401
    assert missing_user.json()["detail"] == "Incorrect email or password."


def test_me_requires_valid_token(auth_client):
    client, _ = auth_client

    # Missing token
    assert client.get("/api/auth/me").status_code == 401

    # Tampered token
    bad_resp = client.get(
        "/api/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"}
    )
    assert bad_resp.status_code == 401


# ------------------------------------------------------------------------------
# 3. Role-Based Access Control (RBAC) Dependency Tests
# ------------------------------------------------------------------------------

def test_rbac_teacher_and_student_guards(auth_client):
    client, fake_db = auth_client

    # Register one teacher and one student
    t_resp = client.post(
        "/api/auth/register",
        json={
            "email": "t@c.edu",
            "name": "Teacher",
            "password": "Password1",
            "role": "teacher",
            "teacher_unique_id": "TCH-TEST-001",
        },
    )
    assert t_resp.status_code == 201
    s_resp = client.post(
        "/api/auth/register",
        json={"email": "s@c.edu", "name": "Student", "password": "Password1", "role": "student"},
    )
    assert s_resp.status_code == 201
    t_user = fake_db.users[0]
    s_user = fake_db.users[1]

    # Teacher guard allows teacher, blocks student with 403
    assert require_teacher(current_user=t_user) is t_user
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        require_teacher(current_user=s_user)
    assert exc_info.value.status_code == 403

    # Student guard allows student, blocks teacher with 403
    assert require_student(current_user=s_user) is s_user
    with pytest.raises(HTTPException) as exc_info2:
        require_student(current_user=t_user)
    assert exc_info2.value.status_code == 403


def test_teacher_unique_id_enforcement_and_management(auth_client):
    client, _ = auth_client

    # 1. Teacher signup without Teacher Unique ID -> 400
    missing_resp = client.post(
        "/api/auth/register",
        json={
            "email": "unauth@college.edu",
            "name": "Unauthorized",
            "password": "Password123",
            "role": "teacher",
        },
    )
    assert missing_resp.status_code == 400

    # 2. Teacher signup with unknown Teacher Unique ID -> 403
    invalid_resp = client.post(
        "/api/auth/register",
        json={
            "email": "unauth@college.edu",
            "name": "Unauthorized",
            "password": "Password123",
            "role": "teacher",
            "teacher_unique_id": "TCH-FAKE-999",
        },
    )
    assert invalid_resp.status_code == 403

    # 3. Multiple teachers can register with the same unified code and sign in with email + password
    t1_resp = client.post(
        "/api/auth/register",
        json={
            "email": "t1@college.edu",
            "name": "Teacher One",
            "password": "Password123",
            "role": "teacher",
            "teacher_unique_id": "TCH-TEST-001",
        },
    )
    assert t1_resp.status_code == 201
    t1_token = t1_resp.json()["access_token"]

    t2_resp = client.post(
        "/api/auth/register",
        json={
            "email": "t2@college.edu",
            "name": "Teacher Two",
            "password": "Password123",
            "role": "teacher",
            "teacher_unique_id": "TCH-TEST-001",
        },
    )
    assert t2_resp.status_code == 201
    assert t2_resp.json()["user"]["teacher_unique_id"] == "TCH-TEST-001"

    t2_login = client.post(
        "/api/auth/login",
        json={
            "email": "t2@college.edu",
            "password": "Password123",
        },
    )
    assert t2_login.status_code == 200

    # 4. Student cannot access /api/auth/teacher-ids
    s_resp = client.post(
        "/api/auth/register",
        json={"email": "stu@college.edu", "name": "Student", "password": "Password123", "role": "student"},
    )
    s_token = s_resp.json()["access_token"]
    assert client.get("/api/auth/teacher-ids", headers={"Authorization": f"Bearer {s_token}"}).status_code == 403

    # 5. Teacher can create/rotate an additional unified code in DB
    gen_resp = client.post(
        "/api/auth/teacher-ids",
        headers={"Authorization": f"Bearer {t1_token}"},
        json={"code": "TCH-DEPT-2026", "label": "Physics Faculty"},
    )
    assert gen_resp.status_code == 201
    assert gen_resp.json()["code"] == "TCH-DEPT-2026"
    assert gen_resp.json()["is_used"] is False


# ------------------------------------------------------------------------------
# 4. Supabase Auth Token Verification & Exchange Tests
# ------------------------------------------------------------------------------

def test_verify_supabase_rs256_jwt_and_unverified_rejection(monkeypatch):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    monkeypatch.setattr(settings, "SUPABASE_URL", "https://demo-proj.supabase.co")

    now = datetime.now(timezone.utc)
    valid_token = jwt.encode(
        {
            "sub": "sb-uid-123",
            "email": "Student@Gmail.com",
            "iss": "https://demo-proj.supabase.co/auth/v1",
            "aud": "authenticated",
            "exp": now + timedelta(minutes=10),
            "app_metadata": {"provider": "google"},
            "user_metadata": {"full_name": "Ananya", "email_verified": True},
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "kid-1"},
    )
    unverified_token = jwt.encode(
        {
            "sub": "sb-uid-456",
            "email": "unverified@gmail.com",
            "iss": "https://demo-proj.supabase.co/auth/v1",
            "aud": "authenticated",
            "exp": now + timedelta(minutes=10),
            "app_metadata": {"provider": "email"},
            "user_metadata": {"email_verified": False},
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "kid-1"},
    )

    fake_jwk_client = MagicMock()
    fake_jwk_client.get_signing_key_from_jwt.return_value = MagicMock(key=public_key)

    with patch("app.services.auth_service._get_supabase_jwk_client", return_value=fake_jwk_client):
        claims = verify_supabase_access_token(valid_token)
        assert claims["supabase_uid"] == "sb-uid-123"
        assert claims["email"] == "student@gmail.com"
        assert claims["provider"] == "google"
        assert claims["suggested_name"] == "Ananya"

        with pytest.raises(PermissionError, match="verify your email"):
            verify_supabase_access_token(unverified_token)


def test_supabase_google_onboarding_teacher_guard_and_account_linking(auth_client):
    client, fake_db = auth_client

    # Pre-check teacher ID endpoint
    assert client.post("/api/auth/verify-teacher-id", json={"teacher_unique_id": "TCH-TEST-001"}).status_code == 200
    assert client.post("/api/auth/verify-teacher-id", json={"teacher_unique_id": "BAD-CODE"}).status_code == 403

    # 1. New Google user without role -> returns needs_onboarding=True (no DB user created yet)
    google_claims = {
        "supabase_uid": "sb-google-1",
        "email": "new.student@gmail.com",
        "provider": "google",
        "email_verified": True,
        "suggested_name": "Meera",
    }
    with patch("app.api.auth_routes.verify_supabase_access_token", return_value=google_claims):
        r1 = client.post("/api/auth/supabase", json={"access_token": "tok_1234567890"})
        assert r1.status_code == 200
        assert r1.json()["needs_onboarding"] is True
        assert r1.json()["email"] == "new.student@gmail.com"
        assert len(fake_db.users) == 0

        # Cannot onboard as teacher without valid unified code
        r_bad_t = client.post(
            "/api/auth/supabase",
            json={"access_token": "tok_1234567890", "role": "teacher", "teacher_unique_id": "WRONG"},
        )
        assert r_bad_t.status_code == 403

        # Complete onboarding as student
        r2 = client.post(
            "/api/auth/supabase",
            json={"access_token": "tok_1234567890", "role": "student", "name": "Meera Nair"},
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["needs_onboarding"] is False
        assert b2["user"]["role"] == "student"
        assert b2["user"]["auth_provider"] == "google"
        assert b2["user"]["email_verified"] is True

    # Passwordless Google account rejects local password login cleanly (401, no crash)
    pw_attempt = client.post(
        "/api/auth/login",
        json={"email": "new.student@gmail.com", "password": "anything"},
    )
    assert pw_attempt.status_code == 401

    # 2. Existing legacy student signs in via verified Supabase token -> links UID without changing role
    legacy_reg = client.post(
        "/api/auth/register",
        json={"email": "legacy@gmail.com", "name": "Legacy Student", "password": "LegacyPass123", "role": "student"},
    )
    assert legacy_reg.status_code == 201
    legacy_id = legacy_reg.json()["user"]["id"]

    link_claims = {
        "supabase_uid": "sb-legacy-link-1",
        "email": "legacy@gmail.com",
        "provider": "google",
        "email_verified": True,
        "suggested_name": "Legacy Student",
    }
    with patch("app.api.auth_routes.verify_supabase_access_token", return_value=link_claims):
        link_resp = client.post(
            "/api/auth/supabase",
            json={"access_token": "tok_1234567890", "role": "teacher", "teacher_unique_id": "TCH-TEST-001"},
        )
        assert link_resp.status_code == 200
        linked_user = link_resp.json()["user"]
        assert linked_user["id"] == legacy_id
        assert linked_user["role"] == "student"  # Existing role must never escalate!
        assert linked_user["email_verified"] is True

    # Different supabase_uid attempting to claim the same email is rejected (409)
    hijack_claims = {**link_claims, "supabase_uid": "sb-different-uid"}
    with patch("app.api.auth_routes.verify_supabase_access_token", return_value=hijack_claims):
        hijack_resp = client.post("/api/auth/supabase", json={"access_token": "tok_1234567890"})
        assert hijack_resp.status_code == 409

    # Legacy password login still works for existing linked user
    legacy_login = client.post(
        "/api/auth/login",
        json={"email": "legacy@gmail.com", "password": "LegacyPass123"},
    )
    assert legacy_login.status_code == 200

    # 3. Unverified email rejected (403) and expired token rejected (401)
    with patch("app.api.auth_routes.verify_supabase_access_token", side_effect=PermissionError("Please verify your email.")):
        assert client.post("/api/auth/supabase", json={"access_token": "tok_1234567890"}).status_code == 403
    with patch("app.api.auth_routes.verify_supabase_access_token", side_effect=jwt.ExpiredSignatureError("expired")):
        assert client.post("/api/auth/supabase", json={"access_token": "tok_1234567890"}).status_code == 401
    with patch("app.api.auth_routes.verify_supabase_access_token", side_effect=jwt.ImmatureSignatureError("The token is not yet valid (iat)")):
        skew_resp = client.post("/api/auth/supabase", json={"access_token": "tok_1234567890"})
        assert skew_resp.status_code == 401
        assert "sync your device" in skew_resp.json()["detail"].lower()


def test_supabase_jwt_clock_skew_leeway(monkeypatch):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    monkeypatch.setattr(settings, "SUPABASE_URL", "https://demo-proj.supabase.co")
    monkeypatch.setattr(settings, "JWT_CLOCK_LEEWAY_SECONDS", 60)

    now = datetime.now(timezone.utc)
    # Token issued 25s in the future (within 60s leeway) -> MUST succeed
    skew_ok_token = jwt.encode(
        {
            "sub": "sb-uid-skew-ok",
            "email": "skewok@gmail.com",
            "iss": "https://demo-proj.supabase.co/auth/v1",
            "aud": "authenticated",
            "iat": now + timedelta(seconds=25),
            "exp": now + timedelta(minutes=10),
            "app_metadata": {"provider": "email"},
            "user_metadata": {"email_verified": True},
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "kid-1"},
    )
    # Token issued 120s in the future (beyond 60s leeway) -> MUST raise ImmatureSignatureError
    skew_bad_token = jwt.encode(
        {
            "sub": "sb-uid-skew-bad",
            "email": "skewbad@gmail.com",
            "iss": "https://demo-proj.supabase.co/auth/v1",
            "aud": "authenticated",
            "iat": now + timedelta(seconds=120),
            "exp": now + timedelta(minutes=10),
            "app_metadata": {"provider": "email"},
            "user_metadata": {"email_verified": True},
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "kid-1"},
    )

    fake_jwk_client = MagicMock()
    fake_jwk_client.get_signing_key_from_jwt.return_value = MagicMock(key=public_key)

    with patch("app.services.auth_service._get_supabase_jwk_client", return_value=fake_jwk_client):
        claims = verify_supabase_access_token(skew_ok_token)
        assert claims["email"] == "skewok@gmail.com"
        with pytest.raises(jwt.ImmatureSignatureError):
            verify_supabase_access_token(skew_bad_token)
