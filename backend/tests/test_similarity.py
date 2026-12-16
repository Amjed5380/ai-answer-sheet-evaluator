import json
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

from app.api import similarity_routes, sheet_routes
from app.database import Base, get_db
from app.main import app
from app.models import AnswerSheet, Basket, Evaluation, User
from app.schemas import AISimilarityReportOutput, AISimilarityQuestionFinding
from app.services.ai_similarity_service import AISimilarityService
from app.services.auth_service import create_access_token
from app.services.evaluation_service import EvaluationService
from app.services.llm_provider import LLMExecutionMetadata
from app.services.similarity_service import SimilarityService
from app.services.storage_service import LocalStorageProvider


def _make_sample_pdf(label: str) -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((50, 60), f"{label} - Page 1")
    p2 = doc.new_page()
    p2.insert_text((50, 60), f"{label} - Page 2")
    raw = doc.tobytes()
    doc.close()
    return raw


@pytest.fixture
def sim_env(tmp_path):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = TestingSessionLocal()

    teacher_a = User(id=1, email="prof@college.edu", name="Prof A", hashed_password="x", role="teacher")
    teacher_b = User(id=2, email="other@college.edu", name="Prof B", hashed_password="x", role="teacher")
    student = User(id=3, email="stud@college.edu", name="Student", hashed_password="x", role="student")
    db.add_all([teacher_a, teacher_b, student])

    basket = Basket(id=50, name="OOP Midterm", subject="Java", created_by=1)
    db.add(basket)
    db.commit()

    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    path_a = storage.save_file("baskets/50/sheets/a.pdf", _make_sample_pdf("Student A"))
    path_b = storage.save_file("baskets/50/sheets/b.pdf", _make_sample_pdf("Student B"))
    path_c = storage.save_file("baskets/50/sheets/c.pdf", _make_sample_pdf("Student C"))
    path_d = storage.save_file("baskets/50/sheets/d.pdf", _make_sample_pdf("Student D"))

    # Sheet A & B: identical copied paragraph on Q1 + shared unusual mistake on Q2, while A & C differ cleanly!
    copied_q1 = (
        "In enterprise software engineering, the monolithic memory allocator binds each recursive widget handler "
        "directly inside an immutable circular dispatcher queue before flushing asynchronous journal checkpoints "
        "to disk storage buckets."
    )
    # Independent standard technical answer on Q3 for C & B
    std_q3_c = "Polymorphism is the ability of an object to take different forms in Java programs."
    std_q3_b = "Polymorphism allows objects to take different forms through method overloading."

    sh_a = AnswerSheet(
        id=301, basket_id=50, student_name="Alice", roll_number="CS01", pdf_path=path_a, status="evaluated",
        extracted_data={
            "answers": [
                {"question_number": "1", "content_blocks": [{"type": "text", "page_number": 1, "text": copied_q1}]},
                {
                    "question_number": "2",
                    "content_blocks": [
                        {
                            "type": "text",
                            "page_number": 2,
                            "text": "The compiler executes bytecode directly inside the relational kernel cache via polymorphsim.",
                        }
                    ],
                },
                {"question_number": "3", "content_blocks": [{"type": "text", "page_number": 2, "text": std_q3_b}]},
            ]
        },
    )
    sh_b = AnswerSheet(
        id=302, basket_id=50, student_name="Bob", roll_number="CS02", pdf_path=path_b, status="evaluated",
        extracted_data={
            "answers": [
                # Identical Q1 copy with tiny filler change
                {"question_number": "1", "content_blocks": [{"type": "text", "page_number": 1, "text": copied_q1}]},
                {
                    "question_number": "2",
                    "content_blocks": [
                        {
                            "type": "text",
                            "page_number": 2,
                            "text": "The compiler executes bytecode directly inside the relational kernel cache via polymorphsim!",
                        }
                    ],
                },
                {"question_number": "3", "content_blocks": [{"type": "text", "page_number": 2, "text": std_q3_b}]},
            ]
        },
    )
    sh_c = AnswerSheet(
        id=303, basket_id=50, student_name="Charlie", roll_number="CS03", pdf_path=path_c, status="evaluated",
        extracted_data={
            "answers": [
                {
                    "question_number": "1",
                    "content_blocks": [
                        {
                            "type": "text",
                            "page_number": 1,
                            "text": "Object oriented systems model domain entities independently using classes and encapsulated behaviors.",
                        }
                    ],
                },
                {
                    "question_number": "2",
                    "content_blocks": [
                        {
                            "type": "text",
                            "page_number": 1,
                            "text": "The JVM loads class bytecode using ClassLoader, verifies it, and executes it with JIT.",
                        }
                    ],
                },
                {"question_number": "3", "content_blocks": [{"type": "text", "page_number": 2, "text": std_q3_c}]},
            ]
        },
    )
    # Sheet D: not yet evaluated -> must appear cleanly in ineligible_details!
    sh_d = AnswerSheet(
        id=304, basket_id=50, student_name="Diana", roll_number="CS04", pdf_path=path_d, status="extracted",
        extracted_data={"answers": [{"question_number": "1", "content_blocks": [{"type": "text", "text": "Draft"}]}]},
    )

    db.add_all([sh_a, sh_b, sh_c, sh_d])
    db.flush()

    shared_err = ["Claimed compiler executes bytecode directly inside relational kernel cache (polymorphsim typo)"]
    db.add_all([
        Evaluation(answer_sheet_id=301, question_number="1", max_marks=10.0, awarded_marks=9.0, evidence={"attempted": True}),
        Evaluation(answer_sheet_id=301, question_number="2", max_marks=10.0, awarded_marks=3.0, evidence={"attempted": True, "incorrect_points": shared_err}),
        Evaluation(answer_sheet_id=301, question_number="3", max_marks=5.0, awarded_marks=5.0, evidence={"attempted": True}),
        Evaluation(answer_sheet_id=302, question_number="1", max_marks=10.0, awarded_marks=9.0, evidence={"attempted": True}),
        Evaluation(answer_sheet_id=302, question_number="2", max_marks=10.0, awarded_marks=3.0, evidence={"attempted": True, "incorrect_points": shared_err}),
        Evaluation(answer_sheet_id=302, question_number="3", max_marks=5.0, awarded_marks=5.0, evidence={"attempted": True}),
        Evaluation(answer_sheet_id=303, question_number="1", max_marks=10.0, awarded_marks=8.0, evidence={"attempted": True}),
        Evaluation(answer_sheet_id=303, question_number="2", max_marks=10.0, awarded_marks=9.0, evidence={"attempted": True}),
        Evaluation(answer_sheet_id=303, question_number="3", max_marks=5.0, awarded_marks=5.0, evidence={"attempted": True}),
    ])
    db.commit()

    mock_llm = MagicMock()
    sim_svc = SimilarityService(storage=storage)
    ai_sim_svc = AISimilarityService(llm_provider=mock_llm)
    eval_svc = EvaluationService(storage=storage)

    orig_sim = similarity_routes.similarity_service
    orig_ai_sim = similarity_routes.ai_similarity_service
    orig_eval = sheet_routes.evaluation_service
    orig_overrides = dict(app.dependency_overrides)

    similarity_routes.similarity_service = sim_svc
    similarity_routes.ai_similarity_service = ai_sim_svc
    sheet_routes.evaluation_service = eval_svc
    app.dependency_overrides[get_db] = lambda: db

    client = TestClient(app)
    try:
        yield client, db, basket, mock_llm
    finally:
        similarity_routes.similarity_service = orig_sim
        similarity_routes.ai_similarity_service = orig_ai_sim
        sheet_routes.evaluation_service = orig_eval
        app.dependency_overrides = orig_overrides
        db.close()


def test_algorithmic_similarity_cohort_caching_and_no_false_positive(sim_env):
    client, db, basket, mock_llm = sim_env
    ta_headers = {"Authorization": f"Bearer {create_access_token(1, 'teacher', 'prof@college.edu')}"}

    # 1. Run algorithmic similarity (zero LLM calls!)
    run_resp = client.post(f"/api/baskets/{basket.id}/similarity/run", json={}, headers=ta_headers)
    assert run_resp.status_code == 200
    assert mock_llm.generate_json_with_metadata.call_count == 0
    data = run_resp.json()

    # 3 eligible sheets -> N(N-1)/2 = 3 unique pairs, plus Diana listed cleanly as ineligible
    assert data["eligible_sheet_count"] == 3
    assert data["ineligible_sheet_count"] == 1
    assert data["total_pairs"] == 3
    assert data["cached"] is False
    assert data["ineligible_details"][0]["student_name"] == "Diana"

    # Pairs ranked highest first -> Alice vs Bob is #1 with high similarity + shared unusual error
    top_pair = data["pairs"][0]
    assert {top_pair["sheet_a_id"], top_pair["sheet_b_id"]} == {301, 302}
    assert top_pair["risk_level"] == "high"
    assert top_pair["overall_score"] >= 0.65
    assert top_pair["matching_phrase_count"] >= 2
    assert top_pair["shared_mistake_count"] >= 1

    # Bob vs Charlie only shares standard short Q3 definition -> must stay low similarity (< 0.35)!
    other_pairs = [p for p in data["pairs"] if {p["sheet_a_id"], p["sheet_b_id"]} == {302, 303}]
    assert len(other_pairs) == 1
    assert other_pairs[0]["risk_level"] == "low"
    assert other_pairs[0]["overall_score"] < 0.35

    # 2. Cached run returns cached=True automatically
    run2 = client.post(f"/api/baskets/{basket.id}/similarity/run", json={}, headers=ta_headers)
    assert run2.status_code == 200
    assert run2.json()["id"] == data["id"]
    assert run2.json()["cached"] is True

    # 3. Updating underlying sheet's extracted_data auto-invalidates cache!
    sh_c = db.query(AnswerSheet).filter(AnswerSheet.id == 303).first()
    sh_c.extracted_data = {
        "answers": [
            {"question_number": "1", "content_blocks": [{"type": "text", "page_number": 1, "text": "Updated independent Q1."}]},
        ]
    }
    db.commit()
    run3 = client.post(f"/api/baskets/{basket.id}/similarity/run", json={}, headers=ta_headers)
    assert run3.status_code == 200
    assert run3.json()["cached"] is False
    assert run3.json()["id"] != data["id"]


def test_side_by_side_png_rbac_and_isolated_ai_investigation(sim_env):
    client, db, basket, mock_llm = sim_env
    ta_headers = {"Authorization": f"Bearer {create_access_token(1, 'teacher', 'prof@college.edu')}"}
    tb_headers = {"Authorization": f"Bearer {create_access_token(2, 'teacher', 'other@college.edu')}"}
    stud_headers = {"Authorization": f"Bearer {create_access_token(3, 'student', 'stud@college.edu')}"}

    run_data = client.post(f"/api/baskets/{basket.id}/similarity/run", json={}, headers=ta_headers).json()
    top_pair_id = run_data["pairs"][0]["id"]

    # RBAC: Teacher B & Student forbidden from Teacher A's similarity routes
    assert client.get(f"/api/baskets/{basket.id}/similarity", headers=tb_headers).status_code == 403
    assert client.get(f"/api/baskets/{basket.id}/similarity", headers=stud_headers).status_code == 403
    assert client.get(f"/api/similarity/comparisons/{top_pair_id}/papers", headers=tb_headers).status_code == 403
    assert client.post(f"/api/similarity/comparisons/{top_pair_id}/investigate", json={}, headers=stud_headers).status_code == 403

    # Side-by-side papers endpoint returns both digitized sets + PDF page counts + question matches
    papers_resp = client.get(f"/api/similarity/comparisons/{top_pair_id}/papers", headers=ta_headers)
    assert papers_resp.status_code == 200
    pdata = papers_resp.json()
    assert pdata["sheet_a"]["total_pages"] == 2
    assert pdata["sheet_b"]["total_pages"] == 2
    q1_match = next(q for q in pdata["question_matches"] if q["question_label"] == "1")
    assert q1_match["matching_phrases"][0]["a_start"] < q1_match["matching_phrases"][0]["a_end"]

    # Original handwritten PNG page rendering endpoint works cleanly for side-by-side viewer
    png_resp = client.get(f"/api/sheets/{pdata['sheet_a']['sheet_id']}/pages/1", headers=ta_headers)
    assert png_resp.status_code == 200
    assert png_resp.headers["content-type"] == "image/png"
    assert png_resp.content.startswith(b"\x89PNG")

    # Manual review status saves cleanly
    rev_resp = client.patch(
        f"/api/similarity/comparisons/{top_pair_id}/review",
        json={"review_status": "flagged_confirmed", "review_notes": "Identical typo verified on page 2."},
        headers=ta_headers,
    )
    assert rev_resp.status_code == 200
    assert rev_resp.json()["review_status"] == "flagged_confirmed"

    # Trigger Optional Independent AI Investigation ("Analyze with AI")
    mock_llm.generate_json_with_metadata.return_value = (
        AISimilarityReportOutput(
            classification="likely_similar_source",
            confidence=0.91,
            executive_summary="Both answers contain verbatim identical non-textbook Q1 phrasing and the same erroneous term 'polymorphsim'.",
            question_wise_findings=[
                AISimilarityQuestionFinding(
                    question_label="1",
                    assessment="Verbatim match on non-standard phrasing.",
                    identical_passages=["monolithic memory allocator binds each recursive widget handler"],
                )
            ],
            exact_matching_passages=["monolithic memory allocator binds each recursive widget handler"],
            shared_mistakes=["Both wrote 'polymorphsim' and referenced relational kernel cache"],
            differences=["Minor punctuation variation at end of Q2"],
            common_technical_content_note="Q3 uses common Java textbook definitions and is not suspicious.",
            potential_copying_indicators=["Verbatim non-standard Q1 sentence", "Identical Q2 typo"],
            final_conclusion="Strong textual overlap beyond standard subject vocabulary.",
            recommendation_for_teacher="Manually inspect original handwritten pages side by side.",
        ),
        LLMExecutionMetadata(
            primary_model="nvidia/nemotron-3.5-lightning:free",
            fallback_model="google/gemma-4-31b-it:free",
            model_used="nvidia/nemotron-3.5-lightning:free",
            fallback_activated=False,
            fallback_reason=None,
            attempts=1,
            duration_seconds=1.1,
            status="success",
        ),
    )

    ai_resp = client.post(
        f"/api/similarity/comparisons/{top_pair_id}/investigate",
        json={},
        headers=ta_headers,
    )
    assert ai_resp.status_code == 200
    ai_json = ai_resp.json()
    assert ai_json["classification"] == "likely_similar_source"
    assert "not proof of academic misconduct" in ai_json["disclaimer"].lower()
    assert mock_llm.generate_json_with_metadata.call_count == 1

    # CRITICAL ISOLATION VERIFICATION: prompt sent ONLY digitized answers — NO algorithmic scores or marks!
    sent_prompt = mock_llm.generate_json_with_metadata.call_args.kwargs["prompt"]
    assert "monolithic memory allocator" in sent_prompt
    assert "ngram_score" not in sent_prompt
    assert "overall_score" not in sent_prompt
    assert "awarded_marks" not in sent_prompt
    assert "shared_mistake_score" not in sent_prompt
    assert "rare_phrase_score" not in sent_prompt

    # Subsequent calls reuse persisted PostgreSQL report without triggering another LLM request!
    ai_cached = client.post(
        f"/api/similarity/comparisons/{top_pair_id}/investigate",
        json={},
        headers=ta_headers,
    )
    assert ai_cached.status_code == 200
    assert ai_cached.json()["id"] == ai_json["id"]
    assert mock_llm.generate_json_with_metadata.call_count == 1


def test_ai_similarity_cleans_escaped_newlines_and_caps_bullets():
    from app.models import SimilarityAIReport
    from app.services.ai_similarity_service import AISimilarityService

    raw = SimilarityAIReport(
        id=99,
        comparison_id=10,
        classification="inconclusive",
        confidence=0.65,
        report_data={
            "executive_summary": "Both used similar code.\\n\\nCheck page 2.",
            "exact_matching_passages": [
                "for i in range(5):\\n  print(i)",
                "Point 2",
                "Point 3",
                "Point 4",
                "Point 5 overflow",
            ],
            "differences": ["Diff 1\\tline", "Diff 2", "Diff 3", "Diff 4", "Diff 5"],
            "final_conclusion": "",
            "recommendation_for_teacher": "",
        },
    )
    res = AISimilarityService.serialize_report(raw)
    assert "\\n" not in res.report_data["executive_summary"]
    assert len(res.report_data["exact_matching_passages"]) == 4
    assert "\\n" not in res.report_data["exact_matching_passages"][0]
    assert len(res.report_data["differences"]) == 4
    assert "\\t" not in res.report_data["differences"][0]

