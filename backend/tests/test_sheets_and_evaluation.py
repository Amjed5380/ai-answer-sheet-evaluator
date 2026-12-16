from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.api.sheet_routes import evaluation_service as route_eval_service
from app.database import get_db
from app.main import app
from app.models import AnswerSheet, Basket, Evaluation, User
from app.schemas import (
    Answer,
    BatchEvaluationOutput,
    ContentBlock,
    ExtractionResponse,
    ExtractionResult,
    QuestionEvaluationOutput,
    SingleQuestionBatchEval,
    StepMarkItem,
    StudentMetadata,
    TokenUsage,
)
from app.services.auth_service import create_access_token
from app.services.chunking_service import parse_question_label
from app.services.evaluation_service import EvaluationService, format_answer_content
from app.services.llm_provider import LLMExecutionMetadata
from app.services.reference_service import ReferenceService
from app.services.storage_service import LocalStorageProvider
from app.services.vector_store import VectorStore


def _make_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Student Handwritten Sheet Page 1")
    data = doc.tobytes()
    doc.close()
    return data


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
        new_filters = [(c.left.name, c.right.value) for c in criteria]
        return InMemoryQuery(self._items, new_filters)

    def order_by(self, *args):
        return self

    def first(self):
        return self._items[0] if self._items else None

    def all(self):
        return list(self._items)


class InMemorySheetDB:
    def __init__(self):
        self.users = []
        self.baskets = []
        self.references = []
        self.sheets = []
        self.evaluations = []
        self._ids = {
            User: 1,
            Basket: 1,
            AnswerSheet: 1,
            Evaluation: 1,
        }
        self._pending = []

    def _store_for(self, model):
        from app.models import ReferenceDocument
        mapping = {
            User: self.users,
            Basket: self.baskets,
            ReferenceDocument: self.references,
            AnswerSheet: self.sheets,
            Evaluation: self.evaluations,
        }
        return mapping[model]

    def query(self, model):
        return InMemoryQuery(self._store_for(model))

    def add(self, obj):
        self._pending.append(obj)

    def flush(self):
        for obj in list(self._pending):
            model = type(obj)
            store = self._store_for(model)
            if obj.id is None:
                obj.id = self._ids.get(model, len(store) + 1)
                self._ids[model] = obj.id + 1
            if hasattr(obj, "created_at") and obj.created_at is None:
                obj.created_at = datetime.now(timezone.utc)
            if obj not in store:
                store.append(obj)
            if isinstance(obj, AnswerSheet) and obj.evaluations is None:
                obj.evaluations = []
            if isinstance(obj, Evaluation):
                for s in self.sheets:
                    if s.id == obj.answer_sheet_id and obj not in s.evaluations:
                        s.evaluations.append(obj)
        self._pending.clear()

    def commit(self):
        self.flush()

    def refresh(self, obj):
        pass

    def rollback(self):
        self._pending.clear()

    def delete(self, obj):
        store = self._store_for(type(obj))
        if obj in store:
            store.remove(obj)
        if isinstance(obj, Evaluation):
            for s in self.sheets:
                if obj in s.evaluations:
                    s.evaluations.remove(obj)

    def close(self):
        pass


# ------------------------------------------------------------------------------
# 1. Helper Unit Tests
# ------------------------------------------------------------------------------

def test_parse_question_label_normalization():
    assert parse_question_label("1") == ("1", "")
    assert parse_question_label("Q1(a)") == ("1", "a")
    assert parse_question_label("Question 2b") == ("2", "b")
    assert parse_question_label("3.") == ("3", "")
    assert parse_question_label("1(ii)") == ("1", "ii")


def test_format_answer_content_preserves_order():
    ans = {
        "question_number": "1(a)",
        "content_blocks": [
            {"type": "text", "text": "OSI has 7 layers. [struck: 5 layers]"},
            {
                "type": "visual",
                "visual_type": "diagram",
                "exact_labels_written": ["Physical", "Data Link"],
                "detailed_description": "Vertical stack of 7 boxes.",
            },
            {"type": "text", "text": "Application layer sits at the top."},
        ],
    }
    formatted = format_answer_content(ans)
    assert formatted.index("OSI has 7 layers") < formatted.index("[Visual (diagram)")
    assert formatted.index("[Visual (diagram)") < formatted.index("Application layer sits at the top")
    assert "Physical, Data Link" in formatted


def test_format_answer_content_renders_structured_table():
    ans = {
        "question_number": "1",
        "content_blocks": [
            {
                "type": "visual",
                "visual_type": "table",
                "table_headers": ["Function oriented design", "Object oriented design"],
                "table_rows": [
                    {"cells": ["Top-down decomposition", "Bottom-up approach"]},
                    {"cells": ["DFD is used", "UML is used"]},
                ],
                "detailed_description": "2 columns, 2 data rows.",
            }
        ],
    }
    formatted = format_answer_content(ans)
    assert "| Function oriented design | Object oriented design |" in formatted
    assert "| Top-down decomposition | Bottom-up approach |" in formatted
    assert "| DFD is used | UML is used |" in formatted


def test_format_answer_content_renders_deep_structured_table():
    ans = {
        "question_number": "1",
        "content_blocks": [
            {
                "type": "visual",
                "visual_type": "table",
                "structured_table": {
                    "table_id": "table_1",
                    "page_number": 1,
                    "table_title": "3-Col Comparison",
                    "column_count": 3,
                    "row_count": 1,
                    "columns": [
                        {"column_index": 0, "column_id": "col_0", "header": "Feature"},
                        {"column_index": 1, "column_id": "col_1", "header": "FOD"},
                        {"column_index": 2, "column_id": "col_2", "header": "OOD"},
                    ],
                    "rows": [
                        {
                            "row_index": 0,
                            "cells": [
                                {
                                    "column_index": 0,
                                    "column_id": "col_0",
                                    "text": "State",
                                    "segments": [{"segment_type": "heading", "text": "State"}],
                                },
                                {
                                    "column_index": 1,
                                    "column_id": "col_1",
                                    "text": "Centralized\nin functions",
                                    "lines": ["Centralized", "in functions"],
                                },
                                {
                                    "column_index": 2,
                                    "column_id": "col_2",
                                    "text": "",
                                    "lines": [],
                                },
                            ],
                        }
                    ],
                },
                "detailed_description": "3-column table.",
            }
        ],
    }
    formatted = format_answer_content(ans)
    assert "3 cols x 1 rows" in formatted
    assert "| Feature | FOD | OOD |" in formatted
    assert "| **State** | Centralized<br>in functions | (empty) |" in formatted


def test_format_answer_content_renders_logical_points_and_diagram_connections():
    ans = {
        "question_number": "3",
        "content_blocks": [
            {
                "type": "visual",
                "visual_type": "table",
                "structured_table": {
                    "table_id": "q1_table_1",
                    "page_number": 1,
                    "column_count": 2,
                    "row_count": 1,
                    "columns": [
                        {"column_index": 0, "column_id": "col_1", "header": "FOD"},
                        {"column_index": 1, "column_id": "col_2", "header": "OOD"},
                    ],
                    "logical_points": [
                        {
                            "point_id": 1,
                            "cells": [
                                {"column_index": 0, "column_id": "col_1", "text": "Top-down"},
                                {"column_index": 1, "column_id": "col_2", "text": "Bottom-up"},
                            ],
                        },
                        {
                            "point_id": 2,
                            "cells": [
                                {"column_index": 0, "column_id": "col_1", "text": "DFD is used"},
                                {"column_index": 1, "column_id": "col_2", "text": "UML is used"},
                            ],
                        },
                    ],
                },
            },
            {
                "type": "visual",
                "visual_type": "block_diagram",
                "structured_diagram": {
                    "visual_type": "block_diagram",
                    "visual_description": "JVM architecture block diagram.",
                    "components": [
                        {"id": "c1", "label": "class loader", "position": "top"},
                        {"id": "c2", "label": "memory area", "position": "middle"},
                    ],
                    "connections": [
                        {
                            "source": "c1",
                            "target": "c2",
                            "direction": "bidirectional",
                            "orientation": "vertical",
                        }
                    ],
                },
            },
        ],
    }
    formatted = format_answer_content(ans)
    assert "Logical Comparison Points:" in formatted
    assert "Point 1: FOD: Top-down | OOD: Bottom-up" in formatted
    assert "Point 2: FOD: DFD is used | OOD: UML is used" in formatted
    assert "Diagram Components:" in formatted
    assert "class loader <-> memory area (bidirectional, vertical)" in formatted


# ------------------------------------------------------------------------------
# 2. End-to-End EvaluationService & API Tests
# ------------------------------------------------------------------------------

@pytest.fixture
def sheet_api_env(tmp_path):
    fake_db = InMemorySheetDB()
    teacher_a = User(id=1, email="prof@college.edu", name="Prof A", hashed_password="pw", role="teacher")
    teacher_b = User(id=2, email="other@college.edu", name="Prof B", hashed_password="pw", role="teacher")
    student_1 = User(id=3, email="rahul@college.edu", name="Rahul Verma", hashed_password="pw", role="student")
    fake_db.users.extend([teacher_a, teacher_b, student_1])

    basket = Basket(id=10, name="CN Midterm", subject="Networks", created_by=1)
    basket.reference_documents = []
    basket.answer_sheets = []
    fake_db.baskets.append(basket)

    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())

    # Index Question Paper first + Marking Scheme (Q1(a), Q3, Q4) + Lecture Notes
    ref_service = ReferenceService(storage=storage, vector_store=vstore)
    ref_service.ingest_reference(
        db=fake_db,
        basket_id=10,
        doc_type="question_paper",
        filename="question_paper.txt",
        content=(
            b"CN Midterm Exam\nMax. Marks: 25\n\n"
            b"Q1(a) [5 marks] Explain the 7 layers of the OSI model with a neat diagram.\n\n"
            b"Q2 [10 marks] Describe IP addressing and subnetting.\n\n"
            b"Q3 [4 marks] Define TCP three-way handshake.\n\n"
            b"Q4 [6 marks] Explain UDP header fields."
        ),
    )
    ref_service.ingest_reference(
        db=fake_db,
        basket_id=10,
        doc_type="marking_scheme",
        filename="scheme.txt",
        content=(
            b"General Exam Rules: Deduct marks for factual mistakes.\n\n"
            b"Question 1(a) [5 marks]\nAward 3 marks for 7 layers, 2 marks for diagram.\n\n"
            b"Question 3 [4 marks]\nDefine TCP three-way handshake.\n\n"
            b"Question 4 [6 marks]\nExplain UDP header fields."
        ),
    )
    ref_service.ingest_reference(
        db=fake_db,
        basket_id=10,
        doc_type="lecture_notes",
        filename="notes.txt",
        content=b"The OSI reference model divides network communication into seven logical layers.",
    )

    mock_extraction = MagicMock()
    mock_extraction.process_pdf.return_value = ExtractionResponse(
        success=True,
        model="gemini-mock",
        processing_time_seconds=1.1,
        usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
        extraction=ExtractionResult(
            student_metadata=StudentMetadata(name="Rahul Verma", roll_number="CS101", total_pages_processed=1),
            answers=[
                Answer(
                    question_number="Q1(a)",
                    page_numbers=[1],
                    content_blocks=[
                        ContentBlock(type="text", text="The OSI model contains 7 layers."),
                        ContentBlock(
                            type="visual",
                            visual_type="diagram",
                            exact_labels_written=["Physical", "Application"],
                            detailed_description="7 stacked layers connected vertically.",
                        ),
                    ],
                ),
                Answer(
                    question_number="2",
                    page_numbers=[1],
                    content_blocks=[],  # Blank question -> 0-token deterministic path
                ),
                Answer(
                    question_number="3",
                    page_numbers=[1],
                    content_blocks=[ContentBlock(type="text", text="TCP uses SYN.")],  # Short 1-sentence partial answer
                ),
                # Notice Question 4 is completely omitted from student's extracted answers!
            ],
        ),
    )

    mock_llm = MagicMock()
    # Batch response covering BOTH Q1(a) and Q3 in ONE single LLM call!
    # Intentionally return 8.0 marks on Q1(a) (max 5.0) to verify clamping!
    mock_batch_output = BatchEvaluationOutput(
        evaluations=[
            SingleQuestionBatchEval(
                question_label="1(a)",
                max_marks=5.0,
                awarded_marks=8.0,
                step_breakdown=[
                    StepMarkItem(criterion="7 layers", max_marks=3.0, awarded_marks=3.0, comment="Correct"),
                    StepMarkItem(criterion="Diagram", max_marks=2.0, awarded_marks=2.0, comment="Clear stack"),
                ],
                deduction_reasons=["Should be cleared when clamped to full marks"],
                improvement_feedback="Complete answer meeting all marking criteria.",
                confidence=0.95,
            ),
            SingleQuestionBatchEval(
                question_label="3",
                max_marks=4.0,
                awarded_marks=1.0,
                step_breakdown=[
                    StepMarkItem(criterion="Handshake steps", max_marks=4.0, awarded_marks=1.0, comment="Only SYN mentioned"),
                ],
                deduction_reasons=["Missing SYN-ACK and ACK steps (-3 marks)"],
                improvement_feedback="Explain all three handshake steps (SYN, SYN-ACK, ACK).",
                confidence=0.9,
            ),
        ]
    )
    mock_meta = LLMExecutionMetadata(
        primary_model="google/gemma-4-31b-it:free",
        fallback_model="nvidia/nemotron-3.5-lightning:free",
        model_used="nvidia/nemotron-3.5-lightning:free",
        fallback_activated=True,
        fallback_reason="rate_limit: 429",
        attempts=2,
        duration_seconds=1.4,
        status="fallback_success",
    )
    mock_llm.generate_json_with_metadata.return_value = (mock_batch_output, mock_meta)

    def override_get_db():
        try:
            yield fake_db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with (
        patch.object(route_eval_service, "storage", storage),
        patch.object(route_eval_service, "_vector_store", vstore),
        patch.object(route_eval_service, "_extraction_service", mock_extraction),
        patch.object(route_eval_service, "_llm_provider", mock_llm),
    ):
        client = TestClient(app)
        yield client, fake_db, vstore, mock_llm, mock_extraction
    app.dependency_overrides.clear()


def test_upload_digitize_and_evaluate_full_flow(sheet_api_env):
    client, fake_db, vstore, mock_llm, mock_extraction = sheet_api_env
    ta_token = create_access_token(1, "teacher", "prof@college.edu")
    headers = {"Authorization": f"Bearer {ta_token}"}
    pdf_bytes = _make_sample_pdf_bytes()

    # 1. Teacher can list registered students
    stud_resp = client.get("/api/auth/students", headers=headers)
    assert stud_resp.status_code == 200
    assert len(stud_resp.json()) == 1
    assert stud_resp.json()[0]["email"] == "rahul@college.edu"

    # 2. Upload answer sheet linked by student_email
    up_resp = client.post(
        "/api/baskets/10/sheets",
        data={"student_email": "rahul@college.edu", "roll_number": "CS101"},
        files={"file": ("rahul_cn.pdf", pdf_bytes, "application/pdf")},
        headers=headers,
    )
    assert up_resp.status_code == 201
    sheet_data = up_resp.json()
    assert sheet_data["student_id"] == 3
    assert sheet_data["student_name"] == "Rahul Verma"
    assert sheet_data["status"] == "uploaded"
    sheet_id = sheet_data["id"]

    # 2b. Teacher can stream uploaded PDF back for side-by-side preview
    pdf_resp = client.get(f"/api/sheets/{sheet_id}/pdf", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")

    # 3. Evaluate directly (should auto-digitize first!)
    eval_resp = client.post(f"/api/sheets/{sheet_id}/evaluate", headers=headers)
    assert eval_resp.status_code == 200
    detail = eval_resp.json()
    assert detail["status"] == "evaluated"
    assert mock_extraction.process_pdf.call_count == 1

    # BOTH attempted questions (Q1(a) and Q3) graded in 1 SINGLE LLM call!
    # Blank Q2 and unattempted Q4 skipped LLM completely (0 tokens).
    assert mock_llm.generate_json_with_metadata.call_count == 1
    call_kwargs = mock_llm.generate_json_with_metadata.call_args[1]
    assert call_kwargs["schema"] is BatchEvaluationOutput
    # Prompt must include retrieved marking scheme, general rubric, lecture note, visual diagram, and Q3
    assert "General Exam Rules" in call_kwargs["prompt"]
    assert "Award 3 marks for 7 layers" in call_kwargs["prompt"]
    assert "seven logical layers" in call_kwargs["prompt"]
    assert "[Visual (diagram)" in call_kwargs["prompt"]
    assert "TCP uses SYN." in call_kwargs["prompt"]

    # Verify all 4 questions evaluated: Q1(a), Q2 (blank), Q3 (1-sentence partial), Q4 (unattempted!)
    assert len(detail["evaluations"]) == 4
    q1_eval = detail["evaluations"][0]
    assert q1_eval["question_number"] == "1"
    assert q1_eval["sub_question"] == "a"
    assert q1_eval["max_marks"] == 5.0
    assert q1_eval["awarded_marks"] == 5.0  # Clamped from 8.0
    assert q1_eval["evidence"]["deduction_reasons"] == []  # Cleared when full marks awarded
    assert "strengths" not in q1_eval["evidence"]
    assert q1_eval["evidence"]["model_audit"]["fallback_activated"] is True
    assert q1_eval["evidence"]["model_audit"]["model_used"] == "nvidia/nemotron-3.5-lightning:free"
    assert q1_eval["evidence"]["model_audit"]["batch_questions_count"] == 2

    # Blank Q2 received 0.0 deterministically
    q2_eval = detail["evaluations"][1]
    assert q2_eval["question_number"] == "2"
    assert q2_eval["awarded_marks"] == 0.0
    assert q2_eval["evidence"]["attempted"] is False

    # Short 1-sentence Q3 graded proportionally with clear deduction reason
    q3_eval = detail["evaluations"][2]
    assert q3_eval["question_number"] == "3"
    assert q3_eval["max_marks"] == 4.0
    assert q3_eval["awarded_marks"] == 1.0
    assert q3_eval["evidence"]["deduction_reasons"] == ["Missing SYN-ACK and ACK steps (-3 marks)"]

    # Unattempted Q4 (missing from student PDF, present in Marking Scheme) scored 0.0 / 6.0!
    q4_eval = detail["evaluations"][3]
    assert q4_eval["question_number"] == "4"
    assert q4_eval["max_marks"] == 6.0
    assert q4_eval["awarded_marks"] == 0.0
    assert q4_eval["evidence"]["attempted"] is False

    # Verify student answers indexed in Chroma student_answers collection
    indexed_ans = vstore.get_by_filter(
        VectorStore.COLLECTION_STUDENT_ANSWERS,
        where={"sheet_id": sheet_id},
    )
    assert len(indexed_ans) == 2

    # 4. Re-evaluating does not duplicate evaluations
    re_eval = client.post(f"/api/sheets/{sheet_id}/evaluate", headers=headers)
    assert re_eval.status_code == 200
    assert len(re_eval.json()["evaluations"]) == 4


def test_chunked_batch_evaluation_scales_beyond_20_questions(tmp_path):
    """Verify a 24-question exam is evaluated in only 3 LLM calls (batch_size=8), avoiding 20 req/min limit."""
    db = InMemorySheetDB()
    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())

    answers = [
        {
            "question_number": str(i),
            "page_numbers": [1],
            "content_blocks": [{"type": "text", "text": f"Student answer for question {i}."}],
        }
        for i in range(1, 25)  # 24 questions
    ]
    sheet = AnswerSheet(
        id=99,
        basket_id=50,
        pdf_path="dummy.pdf",
        extracted_data={"student_metadata": {"total_pages_processed": 5}, "answers": answers},
        status="extracted",
    )
    sheet.evaluations = []
    db.sheets.append(sheet)

    def fake_batch_llm(prompt, schema, system_prompt="", **kwargs):
        # Parse question labels requested in this batch prompt
        import re
        labels = re.findall(r"### Question Label: `([^`]+)`", prompt)
        items = [
            SingleQuestionBatchEval(
                question_label=lbl,
                max_marks=2.0,
                awarded_marks=2.0,
                improvement_feedback="Complete answer.",
                confidence=0.9,
            )
            for lbl in labels
        ]
        meta = LLMExecutionMetadata(
            primary_model="test-primary",
            fallback_model="test-fallback",
            model_used="test-primary",
            fallback_activated=False,
            fallback_reason=None,
            attempts=1,
            duration_seconds=0.5,
            status="success",
        )
        return BatchEvaluationOutput(evaluations=items), meta

    mock_llm = MagicMock()
    mock_llm.generate_json_with_metadata.side_effect = fake_batch_llm

    svc = EvaluationService(storage=storage, vector_store=vstore, llm_provider=mock_llm, batch_size=8)
    updated = svc.evaluate_answer_sheet(db=db, sheet=sheet, default_max_marks=2.0)

    # 24 questions / batch_size 8 = ONLY 3 LLM calls (well under 20 req/min)!
    assert mock_llm.generate_json_with_metadata.call_count == 3
    assert len(updated.evaluations) == 24
    assert all(e.awarded_marks == 2.0 for e in updated.evaluations)


def test_sheet_routes_enforce_rbac_and_ownership(sheet_api_env):
    client, _, _, _, _ = sheet_api_env
    ta_token = create_access_token(1, "teacher", "prof@college.edu")
    tb_token = create_access_token(2, "teacher", "other@college.edu")
    s_token = create_access_token(3, "student", "rahul@college.edu")

    pdf_bytes = _make_sample_pdf_bytes()
    up_resp = client.post(
        "/api/baskets/10/sheets",
        files={"file": ("sheet.pdf", pdf_bytes, "application/pdf")},
        headers={"Authorization": f"Bearer {ta_token}"},
    )
    sheet_id = up_resp.json()["id"]

    # Student blocked from teacher routes (403)
    assert client.get(
        "/api/auth/students", headers={"Authorization": f"Bearer {s_token}"}
    ).status_code == 403
    assert client.post(
        f"/api/sheets/{sheet_id}/evaluate", headers={"Authorization": f"Bearer {s_token}"}
    ).status_code == 403

    # Teacher B blocked from Teacher A's sheet (403)
    assert client.get(
        f"/api/sheets/{sheet_id}", headers={"Authorization": f"Bearer {tb_token}"}
    ).status_code == 403
    assert client.delete(
        f"/api/sheets/{sheet_id}", headers={"Authorization": f"Bearer {tb_token}"}
    ).status_code == 403


def test_upload_sheet_rejects_bad_pdf_or_unknown_student(sheet_api_env):
    client, _, _, _, _ = sheet_api_env
    ta_token = create_access_token(1, "teacher", "prof@college.edu")
    headers = {"Authorization": f"Bearer {ta_token}"}

    # Non-PDF rejected
    bad_ext = client.post(
        "/api/baskets/10/sheets",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        headers=headers,
    )
    assert bad_ext.status_code == 400

    # Unknown student email rejected
    bad_stud = client.post(
        "/api/baskets/10/sheets",
        data={"student_email": "unknown@college.edu"},
        files={"file": ("sheet.pdf", _make_sample_pdf_bytes(), "application/pdf")},
        headers=headers,
    )
    assert bad_stud.status_code == 400


def test_evaluate_sheet_stream_sse_endpoint(sheet_api_env):
    """SSE endpoint streams question-wise structured results (no raw JSON deltas) and final total summary."""
    import json

    client, _, _, mock_llm, _ = sheet_api_env
    ta_token = create_access_token(1, "teacher", "prof@college.edu")
    headers = {"Authorization": f"Bearer {ta_token}"}

    up_resp = client.post(
        "/api/baskets/10/sheets",
        data={"student_email": "rahul@college.edu", "roll_number": "CS202"},
        files={"file": ("stream_test.pdf", _make_sample_pdf_bytes(), "application/pdf")},
        headers=headers,
    )
    assert up_resp.status_code == 201
    sheet_id = up_resp.json()["id"]

    meta = LLMExecutionMetadata(
        primary_model="nvidia/nemotron-3.5-lightning:free",
        fallback_model="google/gemma-4-31b-it:free",
        model_used="google/gemma-4-31b-it:free",
        fallback_activated=True,
        fallback_reason="rate_limit: 429",
        attempts=2,
        duration_seconds=0.9,
        status="fallback_success",
    )

    def fake_batch_stream(*args, **kwargs):
        assert kwargs.get("emit_raw_deltas") is False
        yield {"event": "model_started", "model": "nvidia/nemotron-3.5-lightning:free", "message": "Connecting..."}
        yield {
            "event": "fallback",
            "primary_model": "nvidia/nemotron-3.5-lightning:free",
            "fallback_model": "google/gemma-4-31b-it:free",
            "error_category": "rate_limit",
            "message": "Switching to fallback...",
        }
        batch_res = BatchEvaluationOutput(
            evaluations=[
                SingleQuestionBatchEval(
                    question_label=str(q_no),
                    max_marks=5.0,
                    awarded_marks=4.0,
                    step_breakdown=[StepMarkItem(criterion="Layers", max_marks=5.0, awarded_marks=4.0)],
                    missing_points=["Transport layer port mapping"],
                    improvement_feedback="Include Transport layer port details.",
                )
                for q_no in range(1, 5)
            ]
        )
        yield {"event": "result", "result": batch_res, "metadata": meta}

    mock_llm.stream_json_with_metadata.side_effect = fake_batch_stream

    parsed_events = []
    with client.stream("POST", f"/api/sheets/{sheet_id}/evaluate/stream", headers=headers) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        for line in resp.iter_lines():
            if line.startswith("data:"):
                parsed_events.append(json.loads(line[5:].strip()))

    assert mock_llm.stream_json_with_metadata.call_count == 1
    event_names = [e["event"] for e in parsed_events]
    assert "evaluation_started" in event_names
    assert "question_started" in event_names
    assert "question_completed" in event_names
    assert "question_feedback" in event_names
    assert "fallback" in event_names
    assert "content_delta" not in event_names
    assert "reasoning_delta" not in event_names
    assert event_names[-1] == "evaluation_completed"

    completed_sheet = parsed_events[-1]["sheet"]
    assert completed_sheet["status"] == "evaluated"
    assert len(completed_sheet["evaluations"]) == 4


def test_parallel_streaming_balanced_batches_and_batched_lecture_notes(tmp_path):
    """Verify 18 attempted questions stream in 3 balanced parallel batches (6+6+6) and batch-embed lecture notes."""
    import re
    import threading
    import time

    db = InMemorySheetDB()
    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())
    vstore.add_chunks(
        VectorStore.COLLECTION_REFERENCE_CHUNKS,
        chunks=[f"Lecture note chunk {i}" for i in range(1, 5)],
        metadatas=[
            {"basket_id": 60, "doc_id": f"note_{i}", "doc_type": "lecture_notes"}
            for i in range(1, 5)
        ],
    )

    answers = [
        {
            "question_number": str(i),
            "page_numbers": [1],
            "content_blocks": [{"type": "text", "text": f"Answer for question {i}."}],
        }
        for i in range(1, 19)
    ]
    sheet = AnswerSheet(
        id=101,
        basket_id=60,
        pdf_path="dummy.pdf",
        extracted_data={"student_metadata": {"total_pages_processed": 4}, "answers": answers},
        status="extracted",
    )
    sheet.evaluations = []
    db.sheets.append(sheet)

    active_calls = 0
    max_concurrent = 0
    lock = threading.Lock()
    batch_sizes_seen = []

    def fake_stream(prompt, schema, system_prompt="", **kwargs):
        nonlocal active_calls, max_concurrent
        labels = re.findall(r"### Question Label: `([^`]+)`", prompt)
        with lock:
            batch_sizes_seen.append(len(labels))
            active_calls += 1
            if active_calls > max_concurrent:
                max_concurrent = active_calls
        yield {"event": "model_started", "model": "test-primary", "message": "Connecting..."}
        time.sleep(0.08)
        items = [
            SingleQuestionBatchEval(
                question_label=lbl,
                max_marks=5.0,
                awarded_marks=5.0,
                improvement_feedback="",
                confidence=0.95,
            )
            for lbl in labels
        ]
        meta = LLMExecutionMetadata(
            primary_model="test-primary",
            fallback_model="test-fallback",
            model_used="test-primary",
            fallback_activated=False,
            fallback_reason=None,
            attempts=1,
            duration_seconds=0.08,
            status="success",
        )
        with lock:
            active_calls -= 1
        yield {"event": "result", "result": BatchEvaluationOutput(evaluations=items), "metadata": meta}

    mock_llm = MagicMock()
    mock_llm.stream_json_with_metadata.side_effect = fake_stream

    svc = EvaluationService(storage=storage, vector_store=vstore, llm_provider=mock_llm)
    with patch.object(vstore, "query_similar_batch", wraps=vstore.query_similar_batch) as spy_batch_rag:
        events = list(svc.evaluate_answer_sheet_stream(db=db, sheet=sheet, default_max_marks=5.0))

    # Lecture notes similarity ran in ONE batched call instead of 18 separate calls
    assert spy_batch_rag.call_count == 1
    assert len(spy_batch_rag.call_args[1]["query_texts"]) == 18

    # 18 questions -> 3 balanced batches of 6, run concurrently (max_concurrent > 1)
    assert sorted(batch_sizes_seen) == [6, 6, 6]
    assert max_concurrent >= 2
    completed_ev = [e for e in events if e["event"] == "question_completed"]
    assert len(completed_ev) == 18
    assert events[-1]["event"] == "evaluation_completed"
    assert events[-1]["total_awarded_marks"] == 90.0

