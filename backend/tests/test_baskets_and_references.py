from datetime import datetime, timezone
from unittest.mock import patch
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.api.basket_routes import reference_service as route_ref_service
from app.database import get_db
from app.main import app
from app.models import Basket, ReferenceDocument, User
from app.services.auth_service import create_access_token
from app.services.chunking_service import (
    chunk_reference_document,
    extract_text_from_bytes,
)
from app.services.reference_service import ReferenceService
from app.services.storage_service import LocalStorageProvider
from app.services.vector_store import VectorStore


# ------------------------------------------------------------------------------
# Fake Embedding & In-Memory DB Helpers (Zero Network / Zero Live Supabase Calls)
# ------------------------------------------------------------------------------

class FakeEmbeddingProvider:
    def embed_documents(self, texts):
        return [[float(len(t) % 10 + 1)] * 8 for t in texts]

    def embed_query(self, text):
        return [float(len(text) % 10 + 1)] * 8


class InMemoryQuery:
    def __init__(self, items, filters=None):
        self._items = list(items)
        if filters:
            for attr, val in filters:
                self._items = [x for x in self._items if getattr(x, attr) == val]

    def filter(self, *criteria):
        new_filters = []
        for c in criteria:
            new_filters.append((c.left.name, c.right.value))
        return InMemoryQuery(self._items, new_filters)

    def order_by(self, *args):
        return self

    def first(self):
        return self._items[0] if self._items else None

    def all(self):
        return list(self._items)


class InMemoryDB:
    def __init__(self):
        self.users = []
        self.baskets = []
        self.references = []
        self._ids = {User: 1, Basket: 1, ReferenceDocument: 1}
        self._pending = []

    def _store_for(self, model):
        return {
            User: self.users,
            Basket: self.baskets,
            ReferenceDocument: self.references,
        }[model]

    def query(self, model):
        return InMemoryQuery(self._store_for(model))

    def add(self, obj):
        self._pending.append(obj)

    def flush(self):
        for obj in list(self._pending):
            model = type(obj)
            store = self._store_for(model)
            if obj.id is None:
                obj.id = self._ids[model]
                self._ids[model] += 1
            if hasattr(obj, "created_at") and obj.created_at is None:
                obj.created_at = datetime.now(timezone.utc)
            if hasattr(obj, "uploaded_at") and obj.uploaded_at is None:
                obj.uploaded_at = datetime.now(timezone.utc)
            if obj not in store:
                store.append(obj)
            if isinstance(obj, Basket):
                if obj.reference_documents is None:
                    obj.reference_documents = []
                if obj.answer_sheets is None:
                    obj.answer_sheets = []
            if isinstance(obj, ReferenceDocument):
                for b in self.baskets:
                    if b.id == obj.basket_id and obj not in b.reference_documents:
                        b.reference_documents.append(obj)
        self._pending.clear()

    def commit(self):
        self.flush()

    def refresh(self, obj):
        pass

    def rollback(self):
        # Remove any flushed uncommitted reference docs not committed? For unit rollback test, discard pending
        self._pending.clear()

    def delete(self, obj):
        store = self._store_for(type(obj))
        if obj in store:
            store.remove(obj)
        if isinstance(obj, ReferenceDocument):
            for b in self.baskets:
                if obj in b.reference_documents:
                    b.reference_documents.remove(obj)

    def close(self):
        pass


# ------------------------------------------------------------------------------
# 1. StorageProvider Tests
# ------------------------------------------------------------------------------

def test_local_storage_provider_crud_and_security(tmp_path):
    storage = LocalStorageProvider(base_dir=tmp_path)

    key = storage.save_file("baskets/1/references/rubric.txt", b"Award 5 marks")
    assert key == "baskets/1/references/rubric.txt"
    assert storage.exists(key) is True
    assert storage.read_file(key) == b"Award 5 marks"

    assert storage.delete_file(key) is True
    assert storage.exists(key) is False
    assert storage.delete_file(key) is False

    # Prevent path traversal outside STORAGE_DIR
    with pytest.raises(ValueError, match="outside base directory"):
        storage.save_file("../../evil.txt", b"hack")


# ------------------------------------------------------------------------------
# 2. Structural Chunking & PDF Text Extraction Tests
# ------------------------------------------------------------------------------

def test_extract_text_from_pdf_and_txt():
    # Generate a real in-memory PDF with PyMuPDF
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Question 1(a) [5 Marks]\nOSI model has 7 layers.")
    pdf_bytes = doc.tobytes()
    doc.close()

    extracted = extract_text_from_bytes("key.pdf", pdf_bytes)
    assert "Question 1(a)" in extracted
    assert "7 layers" in extracted

    txt_extracted = extract_text_from_bytes("notes.md", b"# TCP Notes\nSliding window protocol.")
    assert "Sliding window protocol" in txt_extracted

    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_text_from_bytes("malware.exe", b"123")

    with pytest.raises(ValueError, match="empty"):
        extract_text_from_bytes("empty.txt", b"")


def test_structural_chunking_marking_scheme_preserves_internal_steps():
    rubric = (
        "Midterm Marking Scheme\n\n"
        "Question 1(a) [5 marks]\n"
        "1. Award 3 marks for listing all 7 OSI layers.\n"
        "2. Award 2 marks for a neat layer diagram.\n\n"
        "Question 2(b) (10 Marks)\n"
        "Compare TCP and UDP headers."
    )
    chunks = chunk_reference_document(
        text=rubric,
        basket_id=1,
        doc_id="ref_10",
        doc_type="marking_scheme",
        file_name="scheme.txt",
    )
    # Expect preamble ("general"), Q1(a), and Q2(b)
    q_chunks = [c for c in chunks if c.metadata["question_no"] != "general"]
    assert len(q_chunks) == 2

    assert q_chunks[0].metadata["question_no"] == "1"
    assert q_chunks[0].metadata["sub_question"] == "a"
    assert q_chunks[0].metadata["max_marks"] == 5.0
    # Internal numbered list (1., 2.) stayed together inside Q1(a)
    assert "1. Award 3 marks" in q_chunks[0].text
    assert "2. Award 2 marks" in q_chunks[0].text

    assert q_chunks[1].metadata["question_no"] == "2"
    assert q_chunks[1].metadata["sub_question"] == "b"
    assert q_chunks[1].metadata["max_marks"] == 10.0


def test_lecture_notes_sliding_window_chunking():
    long_notes = "\n\n".join([f"Paragraph {i}: " + ("networking concept " * 20) for i in range(6)])
    chunks = chunk_reference_document(
        text=long_notes,
        basket_id=2,
        doc_id="ref_20",
        doc_type="lecture_notes",
        file_name="notes.txt",
    )
    assert len(chunks) >= 2
    assert all(c.metadata["question_no"] == "general" for c in chunks)
    assert all(c.metadata["doc_type"] == "lecture_notes" for c in chunks)


# ------------------------------------------------------------------------------
# 3. ReferenceService + Chroma Integration & Rollback Tests
# ------------------------------------------------------------------------------

def test_reference_service_ingest_and_delete(tmp_path):
    db = InMemoryDB()
    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())
    service = ReferenceService(storage=storage, vector_store=vstore)

    ref_doc, count = service.ingest_reference(
        db=db,
        basket_id=5,
        doc_type="answer_key",
        filename="midterm_key.txt",
        content=b"Question 1 [4 marks]\nTCP uses three-way handshake.\n\nQuestion 2 [6 marks]\nUDP is connectionless.",
    )
    assert count == 2
    assert storage.exists(ref_doc.file_path) is True

    # Verify exact filter lookup in Chroma
    q1 = vstore.get_by_filter(
        VectorStore.COLLECTION_REFERENCE_CHUNKS,
        where={"basket_id": 5, "question_no": "1"},
    )
    assert len(q1) == 1
    assert "three-way handshake" in q1[0]["text"]

    # Delete reference removes file, DB row, and Chroma chunks
    service.delete_reference(db, ref_doc)
    assert storage.exists(ref_doc.file_path) is False
    assert len(db.references) == 0
    assert len(vstore.get_by_filter(VectorStore.COLLECTION_REFERENCE_CHUNKS, where={"basket_id": 5})) == 0


def test_reference_service_rolls_back_file_on_chroma_failure(tmp_path):
    db = InMemoryDB()
    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())
    service = ReferenceService(storage=storage, vector_store=vstore)

    with patch.object(vstore, "add_chunks", side_effect=RuntimeError("Chroma disk full")):
        with pytest.raises(RuntimeError, match="Chroma disk full"):
            service.ingest_reference(
                db=db,
                basket_id=5,
                doc_type="answer_key",
                filename="key.txt",
                content=b"Question 1: Sample text.",
            )
    # File must be cleaned up when indexing fails
    saved_files = list((tmp_path / "storage").rglob("*.*"))
    assert len(saved_files) == 0


# ------------------------------------------------------------------------------
# 4. Teacher Basket & Reference API Endpoint Tests
# ------------------------------------------------------------------------------

@pytest.fixture
def basket_api_client(tmp_path):
    fake_db = InMemoryDB()
    teacher_a = User(id=1, email="ta@college.edu", name="Teacher A", hashed_password="pw", role="teacher")
    teacher_b = User(id=2, email="tb@college.edu", name="Teacher B", hashed_password="pw", role="teacher")
    student = User(id=3, email="s@college.edu", name="Student", hashed_password="pw", role="student")
    fake_db.users.extend([teacher_a, teacher_b, student])

    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())

    def override_get_db():
        try:
            yield fake_db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with patch.object(route_ref_service, "storage", storage), patch.object(route_ref_service, "_vector_store", vstore):
        client = TestClient(app)
        yield client, fake_db, vstore
    app.dependency_overrides.clear()


def test_basket_routes_rbac_and_ownership(basket_api_client):
    client, _, _ = basket_api_client
    ta_token = create_access_token(1, "teacher", "ta@college.edu")
    tb_token = create_access_token(2, "teacher", "tb@college.edu")
    s_token = create_access_token(3, "student", "s@college.edu")

    # Unauthenticated -> 401
    assert client.post("/api/baskets", json={"name": "Exam 1", "subject": "CS"}).status_code == 401

    # Student -> 403 Forbidden
    assert client.post(
        "/api/baskets",
        json={"name": "Exam 1", "subject": "CS"},
        headers={"Authorization": f"Bearer {s_token}"},
    ).status_code == 403

    # Teacher A creates basket -> 201
    create_resp = client.post(
        "/api/baskets",
        json={"name": "Midterm 2026", "subject": "Computer Networks", "class_name": "CS-A"},
        headers={"Authorization": f"Bearer {ta_token}"},
    )
    assert create_resp.status_code == 201
    basket_id = create_resp.json()["id"]

    # Teacher B tries to access or delete Teacher A's basket -> 403 Forbidden
    assert client.get(
        f"/api/baskets/{basket_id}",
        headers={"Authorization": f"Bearer {tb_token}"},
    ).status_code == 403

    assert client.delete(
        f"/api/baskets/{basket_id}",
        headers={"Authorization": f"Bearer {tb_token}"},
    ).status_code == 403


def test_teacher_upload_list_and_delete_reference_workflow(basket_api_client):
    client, _, vstore = basket_api_client
    ta_token = create_access_token(1, "teacher", "ta@college.edu")
    headers = {"Authorization": f"Bearer {ta_token}"}

    # 1. Create basket
    b_resp = client.post(
        "/api/baskets",
        json={"name": "OS Final", "subject": "Operating Systems"},
        headers=headers,
    )
    assert b_resp.status_code == 201
    basket_id = b_resp.json()["id"]

    # 2. Invalid doc_type -> 400
    bad_type = client.post(
        f"/api/baskets/{basket_id}/references",
        data={"doc_type": "invalid_type"},
        files={"file": ("rubric.txt", b"Q1: Deadlock", "text/plain")},
        headers=headers,
    )
    assert bad_type.status_code == 400

    # 3. Upload valid marking scheme
    up_resp = client.post(
        f"/api/baskets/{basket_id}/references",
        data={"doc_type": "marking_scheme"},
        files={"file": ("os_rubric.txt", b"Question 1 [5 marks]\nExplain 4 Coffman conditions.", "text/plain")},
        headers=headers,
    )
    assert up_resp.status_code == 201
    ref_data = up_resp.json()
    assert ref_data["chunks_indexed"] == 1
    assert ref_data["doc_type"] == "marking_scheme"
    ref_id = ref_data["id"]

    # Verify Chroma has the indexed chunk
    chunks = vstore.get_by_filter(
        VectorStore.COLLECTION_REFERENCE_CHUNKS,
        where={"basket_id": basket_id, "question_no": "1"},
    )
    assert len(chunks) == 1

    # 4. List references
    list_resp = client.get(f"/api/baskets/{basket_id}/references", headers=headers)
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    # 5. Delete reference & verify Chroma cleanup
    del_resp = client.delete(f"/api/baskets/{basket_id}/references/{ref_id}", headers=headers)
    assert del_resp.status_code == 200
    assert len(vstore.get_by_filter(VectorStore.COLLECTION_REFERENCE_CHUNKS, where={"basket_id": basket_id})) == 0

    # 6. Delete basket
    del_basket = client.delete(f"/api/baskets/{basket_id}", headers=headers)
    assert del_basket.status_code == 200


def test_reference_persists_cloud_urls_and_rejects_localhost_or_blob(basket_api_client):
    """Ensure question_paper_url / rubric_url / file_url persist and localhost/blob URLs are rejected."""
    client, _, _ = basket_api_client
    headers = {"Authorization": f"Bearer {create_access_token(1, 'teacher', 'ta@college.edu')}"}
    b_resp = client.post("/api/baskets", json={"name": "Cloud URL Exam", "subject": "DB"}, headers=headers)
    assert b_resp.status_code == 201
    basket_id = b_resp.json()["id"]

    # Reject localhost and blob URLs
    bad = client.post(
        f"/api/baskets/{basket_id}/references",
        data={"doc_type": "marking_scheme", "file_url": "http://localhost:5173/rubric.pdf"},
        files={"file": ("rubric.txt", b"Q1: 5 marks", "text/plain")},
        headers=headers,
    )
    assert bad.status_code == 400

    bad_blob = client.post(
        f"/api/baskets/{basket_id}/references",
        data={"doc_type": "marking_scheme", "file_url": "blob:http://localhost:5173/abc"},
        files={"file": ("rubric.txt", b"Q1: 5 marks", "text/plain")},
        headers=headers,
    )
    assert bad_blob.status_code == 400

    # Valid cloud Supabase public URL saves to reference_documents.file_url and baskets.rubric_url
    cloud_url = "https://example.supabase.co/storage/v1/object/public/answer-sheets/rubrics/1/1700_scheme.txt"
    ok = client.post(
        f"/api/baskets/{basket_id}/references",
        data={"doc_type": "marking_scheme", "file_url": cloud_url},
        files={"file": ("scheme.txt", b"Question 1 [5 marks]\nExplain B+ Trees.", "text/plain")},
        headers=headers,
    )
    assert ok.status_code == 201
    assert ok.json()["file_url"] == cloud_url

    basket_detail = client.get(f"/api/baskets/{basket_id}", headers=headers)
    assert basket_detail.status_code == 200
    assert basket_detail.json()["rubric_url"] == cloud_url


def test_cloud_storage_provider_and_supabase_upload_helper(monkeypatch):
    """Ensure CloudOnlyStorageProvider never writes to disk and upload_pdf_to_supabase uses answer-sheets bucket prefixes."""
    from unittest.mock import MagicMock
    from app.services.storage_service import CloudOnlyStorageProvider, upload_pdf_to_supabase
    from app.config import settings

    cloud = CloudOnlyStorageProvider()
    key = cloud.save_file("baskets/1/sheets/demo.pdf", b"%PDF-1.4\n")
    assert cloud.read_file(key) == b"%PDF-1.4\n"
    assert cloud.delete_file(key) is True

    monkeypatch.setattr(settings, "SUPABASE_URL", "https://proj.supabase.co")
    monkeypatch.setattr(settings, "SUPABASE_ANON_KEY", "test-anon-key")
    monkeypatch.setattr(settings, "SUPABASE_PDF_BUCKET", "answer-sheets")

    fake_resp = MagicMock(status_code=200, text="OK")
    with patch("app.services.storage_service.httpx.post", return_value=fake_resp) as mock_post:
        url = upload_pdf_to_supabase(b"%PDF-1.4", "My Sheet (1).pdf", "answer-sheets", exam_id=42, student_id=9)
        assert url is not None
        assert url.startswith("https://proj.supabase.co/storage/v1/object/public/answer-sheets/answer-sheets/42/9/")
        assert url.endswith("_My_Sheet__1_.pdf")
        qp_url = upload_pdf_to_supabase(b"%PDF-1.4", "qp.pdf", "question-papers", exam_id=42)
        assert qp_url.startswith("https://proj.supabase.co/storage/v1/object/public/answer-sheets/question-papers/42/")
        qe_url = upload_pdf_to_supabase(b"%PDF-1.4", "scan.pdf", "quick-extractor", user_id=7)
        assert qe_url.startswith("https://proj.supabase.co/storage/v1/object/public/answer-sheets/quick-extractor/7/")
        assert mock_post.call_count == 3

