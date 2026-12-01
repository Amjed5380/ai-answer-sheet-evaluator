from datetime import datetime, timezone
import jwt
import pytest
from fastapi import Depends
from fastapi.testclient import TestClient

from app.api.dependencies import require_student, require_teacher
from app.database import get_db
from app.main import app
from app.models import User
from app.services.auth_service import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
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

    def first(self):
        for item in self._store:
            if self._filter_fn is None or self._filter_fn(item):
                return item
        return None


class FakeDBSession:
    def __init__(self):
        self.users = []
        self._next_id = 1

    def query(self, model):
        assert model is User
        return FakeQuery(self.users)

    def add(self, obj):
        self._pending = obj

    def commit(self):
        if hasattr(self, "_pending") and self._pending is not None:
            obj = self._pending
            if obj.id is None:
                obj.id = self._next_id
                self._next_id += 1
            if obj.created_at is None:
                obj.created_at = datetime.now(timezone.utc)
            if obj not in self.users:
                self.users.append(obj)
            self._pending = None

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
    client, _ = auth_client

    # Register teacher
    reg_resp = client.post(
        "/api/auth/register",
        json={
            "email": "Prof.Sharma@College.edu",
            "name": "Prof. Sharma",
            "password": "StrongPassword123",
            "role": "teacher",
        },
    )
    assert reg_resp.status_code == 201
    data = reg_resp.json()
    assert data["token_type"] == "bearer"
    assert data["user"]["email"] == "prof.sharma@college.edu"  # Normalized lowercase
    assert data["user"]["role"] == "teacher"
    assert "hashed_password" not in data["user"]
    assert "password" not in data["user"]

    # Login with same credentials
    login_resp = client.post(
        "/api/auth/login",
        json={"email": "prof.sharma@college.edu", "password": "StrongPassword123"},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]

    # Access /api/auth/me with Bearer token
    me_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "prof.sharma@college.edu"
    assert me_resp.json()["role"] == "teacher"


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
    assert bad_pw.json()["detail"] == "Invalid email or password."

    missing_user = client.post(
        "/api/auth/login",
        json={"email": "nobody@college.edu", "password": "CorrectPassword"},
    )
    assert missing_user.status_code == 401
    assert missing_user.json()["detail"] == "Invalid email or password."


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
        json={"email": "t@c.edu", "name": "Teacher", "password": "Password1", "role": "teacher"},
    )
    s_resp = client.post(
        "/api/auth/register",
        json={"email": "s@c.edu", "name": "Student", "password": "Password1", "role": "student"},
    )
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
