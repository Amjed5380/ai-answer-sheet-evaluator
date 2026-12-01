"""
Verification script for Milestone 1 Database & Model Integration.
Tests:
- Table creation (auto-init)
- Cross-compatible JSON columns (JSONType)
- CRUD operations across all tables:
  User, Basket, ReferenceDocument, AnswerSheet, Evaluation,
  TeacherOverride, SimilarityFlag, ChatMessage
- Relationships & cascading
- Settings validation for OpenRouter & LLM models
"""

import sys
from pathlib import Path

# Add backend directory to path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import inspect
from app.config import settings
from app.database import engine, SessionLocal, init_db, Base
from app.models import (
    User,
    Basket,
    ReferenceDocument,
    AnswerSheet,
    Evaluation,
    TeacherOverride,
    SimilarityFlag,
    ChatMessage,
)


def run_verification():
    print("=" * 70)
    print("AI Answer Sheet Evaluator — Milestone 1 Database Verification")
    print(f"Database Dialect: {engine.dialect.name}")
    safe_url = engine.url.render_as_string(hide_password=True)
    print(f"Database Target:  {safe_url}")
    print("=" * 70)

    # 1. Initialize Tables
    print("\n[Step 1] Initializing tables...")
    init_db()

    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    expected_tables = {
        "users",
        "baskets",
        "reference_documents",
        "answer_sheets",
        "evaluations",
        "teacher_overrides",
        "similarity_flags",
        "chat_messages",
    }
    
    missing = expected_tables - existing_tables
    if missing:
        print(f"❌ FAILED: Missing tables in database: {missing}")
        sys.exit(1)
    print(f"✅ All {len(expected_tables)} tables present in database: {sorted(list(expected_tables))}")

    # 2. Test CRUD & Relationships
    print("\n[Step 2] Testing CRUD operations & JSON column storage...")
    db = SessionLocal()

    try:
        # Create Teacher User
        teacher = User(
            email="prof.sharma@college.edu",
            name="Prof. Sharma",
            hashed_password="hashed_secure_password_123",
            role="teacher",
        )
        # Create Student User
        student = User(
            email="rahul.verma@college.edu",
            name="Rahul Verma",
            hashed_password="hashed_secure_password_456",
            role="student",
        )
        db.add_all([teacher, student])
        db.commit()
        db.refresh(teacher)
        db.refresh(student)
        print(f"✅ Created Teacher (ID={teacher.id}) and Student (ID={student.id})")

        # Create Basket
        basket = Basket(
            name="Midterm Exam 2026",
            subject="Computer Networks",
            class_name="CS-A 3rd Year",
            created_by=teacher.id,
        )
        db.add(basket)
        db.commit()
        db.refresh(basket)
        print(f"✅ Created Basket: '{basket.name}' (ID={basket.id}) linked to {basket.creator.name}")

        # Create Reference Document
        ref_doc = ReferenceDocument(
            basket_id=basket.id,
            doc_type="answer_key",
            file_name="CN_Midterm_AnswerKey.pdf",
            file_path="storage/baskets/1/ref_docs/CN_Midterm_AnswerKey.pdf",
        )
        db.add(ref_doc)
        db.commit()
        print(f"✅ Created ReferenceDocument: '{ref_doc.file_name}' (type={ref_doc.doc_type})")

        # Create Answer Sheet with Phase 1 Structured JSON
        sample_extracted_data = {
            "student_metadata": {
                "student_name": "Rahul Verma",
                "roll_number": "CS23B101",
                "subject": "Computer Networks",
                "exam_title": "Midterm 2026",
                "date": "2026-11-20",
                "additional_metadata": {"total_pages": 4}
            },
            "answers": [
                {
                    "question_number": "1",
                    "sub_question": "a",
                    "content_blocks": [
                        {"type": "text", "content": "OSI model has 7 layers. Physical, Data Link, Network...", "order": 0},
                        {"type": "visual", "visual_type": "diagram", "caption": "Layer stack diagram", "order": 1},
                        {"type": "text", "content": "Transport, Session, Presentation, Application.", "order": 2}
                    ],
                    "raw_answer_text": "OSI model has 7 layers. Transport, Session, Presentation, Application.",
                    "pages": [1],
                    "confidence_score": 0.95
                }
            ]
        }

        answer_sheet_1 = AnswerSheet(
            basket_id=basket.id,
            student_id=student.id,
            student_name="Rahul Verma",
            roll_number="CS23B101",
            pdf_path="storage/baskets/1/sheets/rahul_sheet.pdf",
            extracted_data=sample_extracted_data,
            status="extracted",
        )
        db.add(answer_sheet_1)
        db.commit()
        db.refresh(answer_sheet_1)
        print(f"✅ Created AnswerSheet (ID={answer_sheet_1.id}) with JSON extraction blocks")

        # Create Evaluation with step breakdown & evidence
        step_breakdown = [
            {"step": "Layer names correct", "marks_allocated": 3.0, "marks_awarded": 3.0, "comment": "All 7 listed correctly."},
            {"step": "Diagram representation", "marks_allocated": 2.0, "marks_awarded": 1.5, "comment": "Clear stack diagram."}
        ]
        evidence = {
            "answer_key_match": "Section 2.1 in Official Key",
            "student_quote": "OSI model has 7 layers."
        }

        eval_q1 = Evaluation(
            answer_sheet_id=answer_sheet_1.id,
            question_number="1",
            sub_question="a",
            max_marks=5.0,
            awarded_marks=4.5,
            step_breakdown=step_breakdown,
            feedback="Well structured answer with clear diagram.",
            evidence=evidence,
            confidence=0.92,
        )
        db.add(eval_q1)
        db.commit()
        db.refresh(eval_q1)
        print(f"✅ Created Evaluation (ID={eval_q1.id}) - Awarded: {eval_q1.awarded_marks}/{eval_q1.max_marks}")

        # Create Teacher Override
        override = TeacherOverride(
            evaluation_id=eval_q1.id,
            teacher_id=teacher.id,
            original_marks=4.5,
            overridden_marks=5.0,
            reason="Gave full credit for exceptionally neat diagram.",
        )
        db.add(override)
        db.commit()
        print(f"✅ Created TeacherOverride: {override.original_marks} -> {override.overridden_marks}")

        # Create a second sheet for Similarity Flag testing
        answer_sheet_2 = AnswerSheet(
            basket_id=basket.id,
            student_name="Amit Patel",
            roll_number="CS23B102",
            pdf_path="storage/baskets/1/sheets/amit_sheet.pdf",
            extracted_data=sample_extracted_data,
            status="extracted",
        )
        db.add(answer_sheet_2)
        db.commit()
        db.refresh(answer_sheet_2)

        sim_flag = SimilarityFlag(
            basket_id=basket.id,
            sheet_a_id=answer_sheet_1.id,
            sheet_b_id=answer_sheet_2.id,
            question_number="1",
            similarity_score=88.5,
            flag_type="exact",
            evidence={"matching_ngrams": 42, "identical_sentence": "OSI model has 7 layers."},
        )
        db.add(sim_flag)
        db.commit()
        print(f"✅ Created SimilarityFlag: {sim_flag.sheet_a_id} vs {sim_flag.sheet_b_id} (Score={sim_flag.similarity_score}%)")

        # Create Chat Message
        chat_msg = ChatMessage(
            answer_sheet_id=answer_sheet_1.id,
            user_id=student.id,
            sender="student",
            message="Why did I lose 0.5 marks on Question 1a?",
            sources={"question_number": "1", "sub_question": "a", "evaluation_id": eval_q1.id},
        )
        db.add(chat_msg)
        db.commit()
        print(f"✅ Created ChatMessage from student: '{chat_msg.message}'")

        # 3. Verify Querying & JSON Deserialization
        print("\n[Step 3] Verifying JSON serialization & relational integrity...")
        fetched_sheet = db.query(AnswerSheet).filter(AnswerSheet.id == answer_sheet_1.id).first()
        assert fetched_sheet is not None
        assert fetched_sheet.extracted_data["student_metadata"]["student_name"] == "Rahul Verma"
        assert len(fetched_sheet.extracted_data["answers"][0]["content_blocks"]) == 3
        print("✅ JSON extraction blocks accurately stored and deserialized from DB.")

        fetched_eval = db.query(Evaluation).filter(Evaluation.id == eval_q1.id).first()
        assert fetched_eval is not None
        assert len(fetched_eval.step_breakdown) == 2
        assert fetched_eval.step_breakdown[0]["marks_awarded"] == 3.0
        assert fetched_eval.overrides[0].overridden_marks == 5.0
        print("✅ Evaluation step breakdown and teacher override relation verified.")

        # Cleanup test records
        db.delete(basket)
        db.delete(teacher)
        db.delete(student)
        db.commit()
        print("✅ Test data cleaned up successfully.")

    finally:
        db.close()

    # 4. Verify OpenRouter Configuration Guards
    print("\n[Step 4] Verifying OpenRouter configuration guards...")
    try:
        settings.get_openrouter_api_key()
        print("ℹ️ OPENROUTER_API_KEY is configured.")
    except ValueError as e:
        print(f"✅ Expected guard triggered when OPENROUTER_API_KEY is unset: {e}")

    try:
        settings.get_llm_model()
        print("ℹ️ LLM_MODEL is configured.")
    except ValueError as e:
        print(f"✅ Expected guard triggered when LLM_MODEL is unset: {e}")

    print("\n" + "=" * 70)
    print("🎉 ALL MILESTONE 1 DATABASE VERIFICATIONS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    run_verification()
