from unittest.mock import MagicMock
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(element, compiler, **kw):
    return "JSON"

from app.api import basket_routes, sheet_routes
from app.database import Base, get_db
from app.main import app
from app.models import AnswerSheet, Basket, ReferenceDocument, User
from app.schemas import (
    Answer,
    BatchEvaluationOutput,
    ContentBlock,
    ExtractionResponse,
    ExtractionResult,
    InternalChoiceGroup,
    QuestionPaperQuestion,
    QuestionPaperStructure,
    SingleQuestionBatchEval,
    StepMarkItem,
    StudentMetadata,
    TokenUsage,
)
from app.services.auth_service import create_access_token
from app.services.evaluation_service import EvaluationService
from app.services.llm_provider import LLMExecutionMetadata
from app.services.reference_service import ReferenceService
from app.services.storage_service import LocalStorageProvider
from app.services.vector_store import VectorStore


def _make_pdf(text: str = "Exam PDF") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), text)
    data = doc.tobytes()
    doc.close()
    return data


class _FakeEmbedder:
    def embed_documents(self, texts):
        return [[float((len(t) + i) % 9 + 1) for i in range(8)] for t in texts]

    def embed_query(self, text):
        return [float((len(text) + i) % 9 + 1) for i in range(8)]


@pytest.fixture
def sqlite_env(tmp_path):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = TestingSessionLocal()

    teacher = User(id=1, email="prof@college.edu", name="Prof", hashed_password="x", role="teacher")
    teacher2 = User(id=2, email="other@college.edu", name="Other", hashed_password="x", role="teacher")
    stud_a = User(id=3, email="alice@college.edu", name="Alice", hashed_password="x", role="student")
    stud_b = User(id=4, email="bob@college.edu", name="Bob", hashed_password="x", role="student")
    db.add_all([teacher, teacher2, stud_a, stud_b])

    basket = Basket(id=101, name="Java Finals", subject="Java", created_by=1)
    db.add(basket)
    db.commit()

    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=_FakeEmbedder())
    ref_svc = ReferenceService(storage=storage, vector_store=vstore)
    mock_extraction = MagicMock()
    mock_llm = MagicMock()
    eval_svc = EvaluationService(
        storage=storage,
        extraction_service=mock_extraction,
        llm_provider=mock_llm,
        vector_store=vstore,
    )

    orig_ref = basket_routes.reference_service
    orig_eval = sheet_routes.evaluation_service
    orig_overrides = dict(app.dependency_overrides)

    basket_routes.reference_service = ref_svc
    sheet_routes.evaluation_service = eval_svc
    app.dependency_overrides[get_db] = lambda: db

    client = TestClient(app)
    try:
        yield client, db, basket, mock_extraction, mock_llm
    finally:
        basket_routes.reference_service = orig_ref
        sheet_routes.evaluation_service = orig_eval
        app.dependency_overrides = orig_overrides
        db.close()


def test_mandatory_reference_gates_and_question_paper_first_extraction(sqlite_env):
    client, db, basket, mock_extraction, mock_llm = sqlite_env
    headers = {"Authorization": f"Bearer {create_access_token(1, 'teacher', 'prof@college.edu')}"}

    # Upload an answer sheet first
    up = client.post(
        f"/api/baskets/{basket.id}/sheets",
        data={"student_email": "alice@college.edu", "roll_number": "JAVA01"},
        files={"file": ("alice.pdf", _make_pdf("Q1 answer"), "application/pdf")},
        headers=headers,
    )
    assert up.status_code == 201
    sheet_id = up.json()["id"]

    # Gate 1: Neither QP nor Marking Scheme uploaded -> digitize & evaluate MUST reject (400)
    assert client.post(f"/api/sheets/{sheet_id}/digitize", headers=headers).status_code == 400
    assert client.post(f"/api/sheets/{sheet_id}/evaluate", headers=headers).status_code == 400

    # Upload ONLY Question Paper -> still blocked until Marking Scheme & Official Answer Key is uploaded
    qp_txt = (
        b"Java Programming End Exam\nMax. Marks: 20\n"
        b"Q1 [7 marks] Differentiate between Function-Oriented and Object-Oriented Design.\n"
        b"Q2 [6 marks] Explain JVM architecture.\n"
        b"Q3 [7 marks] Explain Polymorphism in Java.\n"
        b"OR\n"
        b"Q4 [7 marks] Explain Inheritance and Interfaces in Java."
    )
    qp_res = client.post(
        f"/api/baskets/{basket.id}/references",
        data={"doc_type": "question_paper"},
        files={"file": ("qp.txt", qp_txt, "text/plain")},
        headers=headers,
    )
    assert qp_res.status_code == 201
    b_mid = client.get(f"/api/baskets/{basket.id}", headers=headers).json()
    assert b_mid["has_question_paper"] is True
    assert b_mid["has_marking_scheme_answer_key"] is False

    assert client.post(f"/api/sheets/{sheet_id}/digitize", headers=headers).status_code == 400

    # Set authoritative QP with internal choice Q3 OR Q4 directly (1 required out of 2, max 7 marks)
    basket.question_paper_structure = QuestionPaperStructure(
        exam_title="Java Programming End Exam",
        total_max_marks=20.0,
        internal_choice_groups=[
            InternalChoiceGroup(
                group_id="choice_q3_q4",
                description="Answer Q3 OR Q4",
                question_labels=["3", "4"],
                required_count=1,
                max_group_marks=7.0,
            )
        ],
        questions=[
            QuestionPaperQuestion(question_number="1", label="Q1", question_text="FOD vs OOD", max_marks=7.0),
            QuestionPaperQuestion(question_number="2", label="Q2", question_text="JVM architecture", max_marks=6.0),
            QuestionPaperQuestion(
                question_number="3", label="Q3", question_text="Polymorphism", max_marks=7.0,
                is_compulsory=False, choice_group_id="choice_q3_q4",
            ),
            QuestionPaperQuestion(
                question_number="4", label="Q4", question_text="Inheritance", max_marks=7.0,
                is_compulsory=False, choice_group_id="choice_q3_q4",
            ),
        ],
    ).model_dump()
    db.commit()

    # Upload combined Marking Scheme & Official Answer Key -> now ready!
    scheme_txt = (
        b"Question 1 [7 marks]\n7 points FOD, 7 points OOD (0.5 each).\n\n"
        b"Question 2 [6 marks]\nClass loader 2, Memory 2, Execution engine 2.\n\n"
        b"Question 3 [7 marks]\nCompile time and runtime polymorphism.\n\n"
        b"Question 4 [7 marks]\nSingle, multilevel and interface inheritance."
    )
    ms_res = client.post(
        f"/api/baskets/{basket.id}/references",
        data={"doc_type": "marking_scheme_answer_key"},
        files={"file": ("scheme_and_key.txt", scheme_txt, "text/plain")},
        headers=headers,
    )
    assert ms_res.status_code == 201
    b_ready = client.get(f"/api/baskets/{basket.id}", headers=headers).json()
    assert b_ready["has_question_paper"] is True
    assert b_ready["has_marking_scheme_answer_key"] is True

    # Student writes Q1, Q3, AND Q4 (violating OR choice) PLUS an invented Q9 not in QP!
    mock_extraction.process_pdf.return_value = ExtractionResponse(
        success=True,
        model="gemini-mock",
        processing_time_seconds=0.8,
        usage=TokenUsage(input_tokens=50, output_tokens=40, total_tokens=90),
        extraction=ExtractionResult(
            student_metadata=StudentMetadata(name="Alice", roll_number="JAVA01", total_pages_processed=2),
            answers=[
                Answer(question_number="1", page_numbers=[1], content_blocks=[ContentBlock(type="text", text="FOD vs OOD points.")]),
                Answer(question_number="3", page_numbers=[1], content_blocks=[ContentBlock(type="text", text="Method overloading and overriding.")]),
                Answer(question_number="4", page_numbers=[2], content_blocks=[ContentBlock(type="text", text="Inheritance reuse example.")]),
                Answer(question_number="9", page_numbers=[2], content_blocks=[ContentBlock(type="text", text="Extra non-existent Q9 answer.")]),
            ],
        ),
    )

    # Digitize first and assert question_paper_context was passed to Gemini pipeline
    dig_resp = client.post(f"/api/sheets/{sheet_id}/digitize", headers=headers)
    assert dig_resp.status_code == 200
    assert mock_extraction.process_pdf.call_count == 1
    assert "AUTHORITATIVE OFFICIAL QUESTION PAPER STRUCTURE" in (
        mock_extraction.process_pdf.call_args.kwargs.get("question_paper_context") or ""
    )

    # Evaluate: LLM over-awards Q1=10 (max 7), Q3=6/7, Q4=4/7; Q9 MUST NOT be graded at all!
    mock_llm.generate_json_with_metadata.return_value = (
        BatchEvaluationOutput(
            evaluations=[
                SingleQuestionBatchEval(
                    question_label="1", max_marks=10.0, awarded_marks=10.0,
                    step_breakdown=[StepMarkItem(criterion="Points", max_marks=7.0, awarded_marks=10.0)],
                    confidence=0.9,
                ),
                SingleQuestionBatchEval(
                    question_label="3", max_marks=7.0, awarded_marks=6.0, confidence=0.9,
                ),
                SingleQuestionBatchEval(
                    question_label="4", max_marks=7.0, awarded_marks=4.0, confidence=0.9,
                ),
            ]
        ),
        LLMExecutionMetadata(
            primary_model="nvidia/nemotron-3.5-lightning:free",
            fallback_model="google/gemma-4-31b-it:free",
            model_used="nvidia/nemotron-3.5-lightning:free",
            fallback_activated=False,
            fallback_reason=None,
            attempts=1,
            duration_seconds=0.5,
            status="success",
        ),
    )

    ev_resp = client.post(f"/api/sheets/{sheet_id}/evaluate", headers=headers)
    assert ev_resp.status_code == 200
    detail = ev_resp.json()

    eval_by_q = {e["question_number"]: e for e in detail["evaluations"]}
    # Q9 must NOT be created as an evaluation row
    assert "9" not in eval_by_q
    assert set(eval_by_q.keys()) == {"1", "2", "3", "4"}
    # Q1 clamped strictly to 7.0 max marks
    assert eval_by_q["1"]["max_marks"] == 7.0
    assert eval_by_q["1"]["awarded_marks"] == 7.0
    # Unmapped Q9 flagged cleanly inside rubric_verification
    unmapped = eval_by_q["1"]["evidence"]["rubric_verification"]["unmapped_answers"]
    assert any(u["question_label"] == "9" for u in unmapped)
    # Internal choice Q3 vs Q4: highest scoring Q3 (6.0) kept, lower-scoring Q4 (4.0) excluded (0.0)
    assert eval_by_q["3"]["awarded_marks"] == 6.0
    assert eval_by_q["4"]["awarded_marks"] == 0.0
    assert eval_by_q["4"]["evidence"].get("choice_excluded") is True
    # Total never exceeds exam max 20.0 (7 + 0 + 6 + 0 = 13.0)
    assert sum(e["awarded_marks"] for e in detail["evaluations"]) == 13.0


def test_exam_bulk_release_permissions_and_withdraw(sqlite_env):
    client, db, basket, mock_extraction, mock_llm = sqlite_env
    ta_headers = {"Authorization": f"Bearer {create_access_token(1, 'teacher', 'prof@college.edu')}"}
    tb_headers = {"Authorization": f"Bearer {create_access_token(2, 'teacher', 'other@college.edu')}"}
    stud_a_headers = {"Authorization": f"Bearer {create_access_token(3, 'student', 'alice@college.edu')}"}
    stud_b_headers = {"Authorization": f"Bearer {create_access_token(4, 'student', 'bob@college.edu')}"}

    # Seed evaluated & linked Sheet 1 (Alice), evaluated & unlinked Sheet 2, incomplete Sheet 3 (Bob)
    from app.models import Evaluation

    sh1 = AnswerSheet(
        id=201, basket_id=basket.id, student_id=3, student_name="Alice", roll_number="A1",
        pdf_path="dummy1.pdf", status="evaluated", is_published=False,
    )
    sh2 = AnswerSheet(
        id=202, basket_id=basket.id, student_id=None, student_name="Unlinked Student", roll_number="U1",
        pdf_path="dummy2.pdf", status="evaluated", is_published=False,
    )
    sh3 = AnswerSheet(
        id=203, basket_id=basket.id, student_id=4, student_name="Bob", roll_number="B1",
        pdf_path="dummy3.pdf", status="extracted", is_published=False,
    )
    db.add_all([sh1, sh2, sh3])
    db.flush()
    db.add(Evaluation(answer_sheet_id=201, question_number="1", max_marks=10.0, awarded_marks=8.0, feedback="Good"))
    db.add(Evaluation(answer_sheet_id=202, question_number="1", max_marks=10.0, awarded_marks=7.0, feedback="Good"))
    db.commit()

    # Check basket release counts before release
    b_info = client.get(f"/api/baskets/{basket.id}", headers=ta_headers).json()
    assert b_info["release_status"] == "ready_to_release"
    assert b_info["ready_to_release_count"] == 1
    assert b_info["incomplete_sheet_count"] == 1
    assert b_info["unlinked_sheet_count"] == 1

    # Unauthorized roles cannot bulk release
    assert client.post(f"/api/baskets/{basket.id}/release", headers=tb_headers).status_code == 403
    assert client.post(f"/api/baskets/{basket.id}/release", headers=stud_a_headers).status_code == 403

    # Before release, Alice cannot open sheet 201 results (403) and dashboard hides marks
    pre_list = client.get("/api/student/exams", headers=stud_a_headers).json()
    assert len(pre_list) == 1
    assert pre_list[0]["is_published"] is False
    assert pre_list[0]["marks_obtained"] is None
    assert client.get("/api/student/exams/201", headers=stud_a_headers).status_code == 403

    # Bulk Release -> releases ONLY sh1 cleanly, skips incomplete sh3 & unlinked sh2
    rel = client.post(f"/api/baskets/{basket.id}/release", headers=ta_headers)
    assert rel.status_code == 200
    rel_json = rel.json()
    assert rel_json["action"] == "released"
    assert rel_json["released_count"] == 1
    assert rel_json["skipped_incomplete_count"] == 1
    assert rel_json["skipped_unlinked_count"] == 1
    assert rel_json["release_status"] == "released"

    # Alice can now open her released sh1; Bob cannot access sh1 and his sh3 remains unpublished
    alice_detail = client.get("/api/student/exams/201", headers=stud_a_headers)
    assert alice_detail.status_code == 200
    assert alice_detail.json()["total_marks_obtained"] == 8.0
    assert client.get("/api/student/exams/201", headers=stud_b_headers).status_code in (403, 404)
    assert client.get("/api/student/exams/203", headers=stud_b_headers).status_code == 403

    # Duplicate bulk release blocked cleanly
    dup = client.post(f"/api/baskets/{basket.id}/release", headers=ta_headers)
    assert dup.status_code == 400

    # Controlled exam-level unpublish withdraws student access atomically
    unpub = client.post(f"/api/baskets/{basket.id}/unpublish", headers=ta_headers)
    assert unpub.status_code == 200
    assert unpub.json()["unpublished_count"] == 1
    assert client.get(f"/api/student/exams/201", headers=stud_a_headers).status_code == 403


def test_question_paper_standalone_marks_fallback_and_gemini_schema_compat():
    from google.genai._transformers import t_schema
    from pydantic import ValidationError
    from app.services.question_paper_service import parse_question_paper_text_fallback

    # 1. Gemini SDK schema transformation must NOT fail on exclusiveMinimum
    schema_obj = t_schema(None, QuestionPaperStructure)
    assert schema_obj is not None

    # Positive mark validation still enforced in Python
    with pytest.raises(ValidationError):
        QuestionPaperQuestion(question_number="1", label="Q1", question_text="x", max_marks=0.0)

    # 2. Standalone "<N> marks" lines + inline subparts extract exact per-question marks
    qp_text = (
        "MOHANDAS COLLEGE OF ENGINEERING AND TECHNOLOGY\n"
        "PYTHON PROGRAMMING - QUESTION PAPER\n"
        "Maximum Marks: 50\n"
        "Q1.\nExplain collection types: List, Tuple, Set and Dictionary.\n6 marks\n"
        "Q2.\nExplain any two built-in data types.\n3 marks\n"
        "Q3.\nWhat is type conversion?\n5 marks\n"
        "Q4.\nExplain five features of Python.\n5 marks\n"
        "Q5.\nWhat are functions in Python?\n7 marks\n"
        "Q6.\nWhat is a lambda function?\n5 marks\n"
        "Q7.\nExplain exception handling.\n5 marks\n"
        "Q8.\nExplain file handling.\n5 marks\n"
        "Q9.\nDefine class and object.\n5 marks\n"
        "Q10. Explain the following OOP concepts:\n"
        "(a) Inheritance \xa0\xa0\xa0\xa0 (b) Polymorphism\n4 marks\n"
    )
    qp = parse_question_paper_text_fallback(qp_text, filename="Python_QP.pdf")
    assert qp.total_max_marks == 50.0
    marks_by_q = {q.question_number: q.max_marks for q in qp.questions}
    assert marks_by_q == {
        "1": 6.0, "2": 3.0, "3": 5.0, "4": 5.0, "5": 7.0,
        "6": 5.0, "7": 5.0, "8": 5.0, "9": 5.0, "10": 4.0,
    }
    q10 = next(q for q in qp.questions if q.question_number == "10")
    assert [(sq.label, sq.max_marks) for sq in q10.sub_questions] == [
        ("10(a)", 2.0),
        ("10(b)", 2.0),
    ]


def test_subquestion_leaf_max_marks_not_inherited_from_parent_scheme(sqlite_env):
    from app.schemas import QuestionPaperSubQuestion

    client, db, basket, mock_extraction, mock_llm = sqlite_env
    headers = {"Authorization": f"Bearer {create_access_token(1, 'teacher', 'prof@college.edu')}"}

    # Configure a 50-mark QP where Q1..Q9 sum to 46 and Q10 (4 marks) splits into 10(a)=2, 10(b)=2
    basket.question_paper_structure = QuestionPaperStructure(
        exam_title="Python 50 Marks",
        total_max_marks=50.0,
        questions=[
            QuestionPaperQuestion(question_number="1", label="Q1", question_text="Collections", max_marks=6.0),
            QuestionPaperQuestion(question_number="2", label="Q2", question_text="Data types", max_marks=3.0),
            QuestionPaperQuestion(question_number="3", label="Q3", question_text="Type conversion", max_marks=5.0),
            QuestionPaperQuestion(question_number="4", label="Q4", question_text="Features", max_marks=5.0),
            QuestionPaperQuestion(question_number="5", label="Q5", question_text="Functions", max_marks=7.0),
            QuestionPaperQuestion(question_number="6", label="Q6", question_text="Lambda", max_marks=5.0),
            QuestionPaperQuestion(question_number="7", label="Q7", question_text="Exceptions", max_marks=5.0),
            QuestionPaperQuestion(question_number="8", label="Q8", question_text="File handling", max_marks=5.0),
            QuestionPaperQuestion(question_number="9", label="Q9", question_text="Class & Object", max_marks=5.0),
            QuestionPaperQuestion(
                question_number="10",
                label="Q10",
                question_text="OOP concepts",
                max_marks=4.0,
                sub_questions=[
                    QuestionPaperSubQuestion(sub_question="a", label="10(a)", question_text="Inheritance", max_marks=2.0),
                    QuestionPaperSubQuestion(sub_question="b", label="10(b)", question_text="Polymorphism", max_marks=2.0),
                ],
            ),
        ],
    ).model_dump()
    basket.question_paper_status = "processed"
    db.add(
        ReferenceDocument(
            basket_id=basket.id,
            doc_type="question_paper",
            file_name="qp.pdf",
            file_path="qp.pdf",
            processing_status="processed",
            structured_data=basket.question_paper_structure,
        )
    )
    db.commit()

    # Marking Scheme defines combined parent Question 10 [Max Marks: 4]
    scheme_txt = (
        b"Maximum Marks: 50\n\n"
        b"Question 1 [Max Marks: 6]\nCollections.\n\n"
        b"Question 2 [Max Marks: 3]\nData types.\n\n"
        b"Question 3 [Max Marks: 5]\nConversion.\n\n"
        b"Question 4 [Max Marks: 5]\nFeatures.\n\n"
        b"Question 5 [Max Marks: 7]\nFunctions.\n\n"
        b"Question 6 [Max Marks: 5]\nLambda.\n\n"
        b"Question 7 [Max Marks: 5]\nExceptions.\n\n"
        b"Question 8 [Max Marks: 5]\nFiles.\n\n"
        b"Question 9 [Max Marks: 5]\nClass.\n\n"
        b"Question 10 [Max Marks: 4]\nInheritance - 2 marks\nPolymorphism - 2 marks\n"
    )
    ms_res = client.post(
        f"/api/baskets/{basket.id}/references",
        data={"doc_type": "marking_scheme_answer_key"},
        files={"file": ("scheme.txt", scheme_txt, "text/plain")},
        headers=headers,
    )
    assert ms_res.status_code == 201

    up = client.post(
        f"/api/baskets/{basket.id}/sheets",
        data={"student_email": "alice@college.edu", "roll_number": "PY01"},
        files={"file": ("alice.pdf", _make_pdf("Q1..Q10"), "application/pdf")},
        headers=headers,
    )
    assert up.status_code == 201
    sheet_id = up.json()["id"]

    mock_extraction.process_pdf.return_value = ExtractionResponse(
        success=True,
        model="gemini-mock",
        processing_time_seconds=0.5,
        usage=TokenUsage(input_tokens=10, output_tokens=10, total_tokens=20),
        extraction=ExtractionResult(
            student_metadata=StudentMetadata(name="Alice", roll_number="PY01", total_pages_processed=1),
            answers=[
                Answer(question_number="1", page_numbers=[1], content_blocks=[ContentBlock(type="text", text="Collections answer")]),
                Answer(question_number="10(a)", page_numbers=[1], content_blocks=[ContentBlock(type="text", text="Inheritance answer")]),
                Answer(question_number="10(b)", page_numbers=[1], content_blocks=[ContentBlock(type="text", text="Polymorphism answer")]),
            ],
        ),
    )

    dig_resp = client.post(f"/api/sheets/{sheet_id}/digitize", headers=headers)
    assert dig_resp.status_code == 200
    qp_ctx = mock_extraction.process_pdf.call_args.kwargs.get("question_paper_context") or ""
    assert "CANONICAL LEAF QUESTION IDs:" in qp_ctx
    assert "10(a)" in qp_ctx and "10(b)" in qp_ctx

    # Simulate LLM over-reporting max_marks=4.0 and awarded_marks=3.0 for leaf 10(a)
    mock_llm.generate_json_with_metadata.return_value = (
        BatchEvaluationOutput(
            evaluations=[
                SingleQuestionBatchEval(question_label="1", max_marks=6.0, awarded_marks=4.0, confidence=0.9),
                SingleQuestionBatchEval(question_label="10(a)", max_marks=4.0, awarded_marks=3.0, confidence=0.9),
                SingleQuestionBatchEval(question_label="10(b)", max_marks=2.0, awarded_marks=2.0, confidence=0.9),
            ]
        ),
        LLMExecutionMetadata(
            primary_model="mock-primary",
            fallback_model="mock-fallback",
            model_used="mock-primary",
            fallback_activated=False,
            fallback_reason=None,
            attempts=1,
            duration_seconds=0.3,
            status="success",
        ),
    )

    ev_resp = client.post(f"/api/sheets/{sheet_id}/evaluate", headers=headers)
    assert ev_resp.status_code == 200
    detail = ev_resp.json()

    # Denominator MUST be exactly 50.0 (not 54.0!), and no false rubric discrepancy warning
    assert detail["total_max_marks"] == 50.0
    assert detail["official_total_marks"] == 50.0
    assert detail["rubric_warnings"] == []

    eval_map = {f"{e['question_number']}({e['sub_question']})" if e["sub_question"] else e["question_number"]: e for e in detail["evaluations"]}
    assert "10" not in eval_map
    assert eval_map["10(a)"]["max_marks"] == 2.0
    assert eval_map["10(a)"]["awarded_marks"] == 2.0  # Clamped from 3.0 to [0, 2.0]
    assert eval_map["10(b)"]["max_marks"] == 2.0
    assert eval_map["10(b)"]["awarded_marks"] == 2.0
    assert detail["total_awarded_marks"] == 8.0  # 4.0 + 2.0 + 2.0 + 0 unattempted
