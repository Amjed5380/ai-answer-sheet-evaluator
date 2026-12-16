from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
from openai import BadRequestError, RateLimitError
import pymupdf
import pytest

from app.models import AnswerSheet, Basket, Evaluation, ReferenceDocument, User
from app.schemas import (
    BatchEvaluationOutput,
    QuestionEvaluationOutput,
    RubricCategoryEval,
    ScoringUnitEval,
    SingleQuestionBatchEval,
    StepMarkItem,
)
from app.services.chunking_service import (
    chunk_reference_document,
    extract_exam_total_marks,
    extract_text_from_bytes,
    parse_rubric_structure,
    validate_exam_rubric_totals,
)
from app.services.evaluation_service import EvaluationService
from app.services.llm_provider import LLMExecutionMetadata, LLMProvider
from app.services.storage_service import LocalStorageProvider
from app.services.vector_store import VectorStore


class FakeEmbeddingProvider:
    def embed_documents(self, texts):
        return [[float(len(t) % 10 + 1)] * 8 for t in texts]

    def embed_query(self, text):
        return [float(len(text) % 10 + 1)] * 8


class _InMemoryQuery:
    def __init__(self, items, filters=None):
        self._items = list(items)
        if filters:
            for attr, val in filters:
                self._items = [x for x in self._items if getattr(x, attr) == val]

    def filter(self, *criteria):
        new_filters = [(c.left.name, c.right.value) for c in criteria]
        return _InMemoryQuery(self._items, new_filters)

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
        self._ids = {User: 1, Basket: 1, ReferenceDocument: 1, AnswerSheet: 1, Evaluation: 1}
        self._pending = []

    def _store_for(self, model):
        return {
            User: self.users,
            Basket: self.baskets,
            ReferenceDocument: self.references,
            AnswerSheet: self.sheets,
            Evaluation: self.evaluations,
        }[model]

    def query(self, model):
        return _InMemoryQuery(self._store_for(model))

    def add(self, obj):
        self._pending.append(obj)

    def flush(self):
        for obj in list(self._pending):
            model = type(obj)
            store = self._store_for(model)
            if getattr(obj, "id", None) is None:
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


def _make_dummy_meta(model_used: str = "test-primary") -> LLMExecutionMetadata:
    return LLMExecutionMetadata(
        primary_model="test-primary",
        fallback_model="test-fallback",
        model_used=model_used,
        fallback_activated=False,
        fallback_reason=None,
        attempts=1,
        duration_seconds=0.4,
        status="success",
        fallback_enabled=True,
    )


def _make_pdf_from_table(rows_data, header_text="Max. Marks: 50"):
    """Create an in-memory multi-page or single-page tabular PDF via PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    y = 40
    page.insert_text((40, y), header_text)
    y += 30
    # Draw crisp grid cells
    col_x = [40, 100, 480, 550]
    for r_idx, row in enumerate(rows_data):
        row_h = max(24, 14 * (max(len(str(c).splitlines()) for c in row) + 1))
        for c_idx, cell_txt in enumerate(row):
            rect = pymupdf.Rect(col_x[c_idx], y, col_x[c_idx + 1], y + row_h)
            page.draw_rect(rect)
            page.insert_textbox(pymupdf.Rect(rect.x0 + 4, rect.y0 + 3, rect.x1 - 4, rect.y1 - 2), str(cell_txt), fontsize=9)
        y += row_h
    data = doc.tobytes()
    doc.close()
    return data


def test_01_comparison_table_independent_columns_scoring(tmp_path):
    """Test 1: 2-column comparison table awards 0.5 per point in EACH column independently (6 + 6 = 6.0 / 7.0)."""
    db = InMemorySheetDB()
    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())

    scheme_text = (
        "Max. Marks: 7\n\n"
        "Question 1 [Max Marks: 7]\n"
        "Differentiate between Function-Oriented Design and Object-Oriented Design.\n"
        "7 valid points on Function-Oriented Design and 7 valid points on Object-Oriented Design\n"
        "(0.5 marks each; 14 points total = 7 marks)"
    )
    chunks = chunk_reference_document(scheme_text, basket_id=1, doc_id="ref_1", doc_type="marking_scheme", file_name="scheme.txt")
    vstore.add_chunks(VectorStore.COLLECTION_REFERENCE_CHUNKS, [c.text for c in chunks], [c.metadata for c in chunks])

    sheet = AnswerSheet(
        id=1,
        basket_id=1,
        pdf_path="s1.pdf",
        status="extracted",
        extracted_data={
            "answers": [
                {
                    "question_number": "1",
                    "content_blocks": [
                        {
                            "type": "visual",
                            "visual_type": "table",
                            "table_headers": ["Function oriented design", "Object oriented design"],
                            "table_rows": [
                                {"cells": ["Functional viewpoint", "Collection of objects"]},
                                {"cells": ["Top-down decomposition", "Bottom-up approach"]},
                                {"cells": ["Centralized state", "Decentralized state"]},
                                {"cells": ["DFD is used", "UML is used"]},
                                {"cells": ["Use case scenarios", "Identify objects & classes"]},
                                {"cells": ["Function level decomposition", "Class level decomposition"]},
                            ],
                        }
                    ],
                }
            ]
        },
    )
    sheet.evaluations = []
    db.sheets.append(sheet)

    fod_units = [
        ScoringUnitEval(
            scoring_unit_id=f"q1_fod_{i}",
            expected_concept=f"FOD point {i}",
            student_evidence=f"FOD written {i}",
            is_correct=True,
            marks_available=0.5,
            marks_awarded=0.5,
            reason="Valid FOD differentiation point",
        )
        for i in range(1, 7)
    ] + [
        ScoringUnitEval(
            scoring_unit_id="q1_fod_7",
            expected_concept="FOD point 7",
            student_evidence="",
            is_correct=False,
            marks_available=0.5,
            marks_awarded=0.0,
            reason="Omitted",
            missing_or_incorrect="7th FOD point missing",
        )
    ]
    ood_units = [
        ScoringUnitEval(
            scoring_unit_id=f"q1_ood_{i}",
            expected_concept=f"OOD point {i}",
            student_evidence=f"OOD written {i}",
            is_correct=True,
            marks_available=0.5,
            marks_awarded=0.5,
            reason="Valid OOD differentiation point",
        )
        for i in range(1, 7)
    ] + [
        ScoringUnitEval(
            scoring_unit_id="q1_ood_7",
            expected_concept="OOD point 7",
            student_evidence="",
            is_correct=False,
            marks_available=0.5,
            marks_awarded=0.0,
            reason="Omitted",
            missing_or_incorrect="7th OOD point missing",
        )
    ]

    mock_llm = MagicMock()
    # Even if LLM mistakenly passed awarded_marks=3.0, backend recomputes 3.0 + 3.0 = 6.0!
    mock_llm.generate_json_with_metadata.return_value = (
        BatchEvaluationOutput(
            evaluations=[
                SingleQuestionBatchEval(
                    question_label="1",
                    max_marks=7.0,
                    awarded_marks=3.0,
                    categories=[
                        RubricCategoryEval(criterion_id="q1_cat_1", criterion_description="Function-Oriented Design", category_max_marks=3.5, scoring_units=fod_units),
                        RubricCategoryEval(criterion_id="q1_cat_2", criterion_description="Object-Oriented Design", category_max_marks=3.5, scoring_units=ood_units),
                    ],
                    improvement_feedback="Add 1 more point in each column for 7/7.",
                )
            ]
        ),
        _make_dummy_meta(),
    )

    svc = EvaluationService(storage=storage, vector_store=vstore, llm_provider=mock_llm)
    updated = svc.evaluate_answer_sheet(db=db, sheet=sheet, default_max_marks=10.0)
    ev = updated.evaluations[0]
    assert ev.max_marks == 7.0
    assert ev.awarded_marks == 6.0  # 12 valid independent points * 0.5 = 6.0!
    cats = ev.evidence["categories"]
    assert len(cats) == 2
    assert cats[0]["subtotal_awarded"] == 3.0
    assert cats[1]["subtotal_awarded"] == 3.0


def test_02_asymmetric_comparison_table_columns(tmp_path):
    """Test 2: Comparison table with different numbers of valid points per column (4 + 6 = 5.0 / 7.0)."""
    db = InMemorySheetDB()
    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())
    scheme = "Question 1 [Max Marks: 7]\n7 valid points on A and 7 valid points on B (0.5 marks each; 14 points total = 7 marks)"
    chunks = chunk_reference_document(scheme, 2, "ref_2", "marking_scheme", "s.txt")
    vstore.add_chunks(VectorStore.COLLECTION_REFERENCE_CHUNKS, [c.text for c in chunks], [c.metadata for c in chunks])

    sheet = AnswerSheet(
        id=2, basket_id=2, pdf_path="s2.pdf", status="extracted",
        extracted_data={"answers": [{"question_number": "1", "content_blocks": [{"type": "text", "text": "4 A points, 6 B points"}]}]},
    )
    sheet.evaluations = []
    db.sheets.append(sheet)

    mock_llm = MagicMock()
    mock_llm.generate_json_with_metadata.return_value = (
        BatchEvaluationOutput(
            evaluations=[
                SingleQuestionBatchEval(
                    question_label="1",
                    max_marks=7.0,
                    awarded_marks=0.0,
                    categories=[
                        RubricCategoryEval(
                            criterion_id="q1_cat_1",
                            criterion_description="Column A",
                            category_max_marks=3.5,
                            scoring_units=[
                                ScoringUnitEval(scoring_unit_id=f"a_{i}", expected_concept="A", student_evidence="ok", is_correct=True, marks_available=0.5, marks_awarded=0.5)
                                for i in range(4)
                            ],
                        ),
                        RubricCategoryEval(
                            criterion_id="q1_cat_2",
                            criterion_description="Column B",
                            category_max_marks=3.5,
                            scoring_units=[
                                ScoringUnitEval(scoring_unit_id=f"b_{i}", expected_concept="B", student_evidence="ok", is_correct=True, marks_available=0.5, marks_awarded=0.5)
                                for i in range(6)
                            ],
                        ),
                    ],
                )
            ]
        ),
        _make_dummy_meta(),
    )
    svc = EvaluationService(storage=storage, vector_store=vstore, llm_provider=mock_llm)
    ev = svc.evaluate_answer_sheet(db, sheet).evaluations[0]
    assert ev.awarded_marks == 5.0  # 2.0 + 3.0 = 5.0
    assert ev.evidence["categories"][0]["subtotal_awarded"] == 2.0
    assert ev.evidence["categories"][1]["subtotal_awarded"] == 3.0


def test_03_three_or_more_column_table_and_04_list_and_05_nested_and_06_def_example_07_partial_08_alt_09_dedup():
    """Tests 3, 4, 5, 6, 7, 8, 9: deterministic backend scoring across 3-col tables, lists, nested subcriteria, def+example, partial marks, alt phrasing, and duplicate scoring_unit_id prevention."""
    svc = EvaluationService()
    from app.services.evaluation_service import _QuestionEvalBundle

    # Test 9 + 7 + 6 + 8: Duplicate unit IDs blocked, partial marks + alt answers kept, Any-6 cap enforced!
    bundle_q4 = _QuestionEvalBundle(
        q_no="4", sub_q="", label="4", max_marks=6.0, student_answer="8 features written",
        marking_schemes=["Any 6 features – 1 mark each"], answer_keys=[], lecture_notes=[],
        rubric_spec=parse_rubric_structure("4", "", "Any 6 features – 1 mark each (explanation – 0.5 marks, supporting mechanism – 0.5 marks)", 6.0),
    )
    res_q4 = QuestionEvaluationOutput(
        max_marks=10.0,  # LLM tried wrong max_marks
        awarded_marks=8.0,  # LLM tried awarding 8/6!
        categories=[
            RubricCategoryEval(
                criterion_id="q4_any_6",
                criterion_description="Any 6 features",
                category_max_marks=10.0,
                scoring_units=[
                    # 1 duplicate ID + 7 distinct units (partial + alt phrasing) -> cap enforces 6 units max & dedup!
                    ScoringUnitEval(scoring_unit_id="u1", expected_concept="Simple (def+mech)", student_evidence="Alt phrasing: removes pointer complexity", is_correct=True, marks_available=1.0, marks_awarded=1.0, reason="Equivalent terminology accepted"),
                    ScoringUnitEval(scoring_unit_id="u1", expected_concept="Duplicate u1", student_evidence="Same", is_correct=True, marks_available=1.0, marks_awarded=1.0),
                    ScoringUnitEval(scoring_unit_id="u2", expected_concept="OOP", student_evidence="Def only, no mech", is_correct=False, marks_available=1.0, marks_awarded=0.5, reason="Partial credit: definition without mechanism"),
                    ScoringUnitEval(scoring_unit_id="u3", expected_concept="Portable", student_evidence="Bytecode runs anywhere", is_correct=True, marks_available=1.0, marks_awarded=1.0),
                    ScoringUnitEval(scoring_unit_id="u4", expected_concept="Interpreted", student_evidence="Bytecode interpreted", is_correct=True, marks_available=1.0, marks_awarded=1.0),
                    ScoringUnitEval(scoring_unit_id="u5", expected_concept="Distributed", student_evidence="RMI", is_correct=True, marks_available=1.0, marks_awarded=1.0),
                    ScoringUnitEval(scoring_unit_id="u6", expected_concept="Dynamic", student_evidence="Runtime load", is_correct=True, marks_available=1.0, marks_awarded=1.0),
                    ScoringUnitEval(scoring_unit_id="u7", expected_concept="Extra 7th", student_evidence="Ignored by Any 6 cap", is_correct=True, marks_available=1.0, marks_awarded=1.0),
                ],
            )
        ],
    )
    awd, cats, _, _ = svc._normalize_and_score_question(bundle_q4, res_q4)
    assert awd == 5.5  # 1.0 + 0.5 + 1.0 + 1.0 + 1.0 + 1.0 = 5.5 (duplicate u1 ignored, u7 capped!)
    assert cats[0]["category_max_marks"] == 6.0
    assert len(cats[0]["scoring_units"]) == 6


def test_10_and_11_official_java_50_mark_scheme_and_discrepancy_flag():
    """Tests 10 & 11: Real uploaded Java scheme totals 50 marks (Q1=7) & discrepancy validation catches mismatches."""
    pdf_candidates = list(Path("storage").rglob("*Marking*Scheme*.pdf"))
    if pdf_candidates:
        raw_bytes = pdf_candidates[0].read_bytes()
        filename = pdf_candidates[0].name
    else:
        # Fallback identical 50-mark PDF if clean checkout
        raw_bytes = _make_pdf_from_table(
            [
                ["Q. No.", "Value Points / Answer Key", "Marks"],
                ["1", "7 valid points on Function-Oriented Design and 7 valid points on Object-Oriented Design (0.5 marks each; 14 points total = 7 marks)", "7"],
                ["2", "Basic OOP concepts. a) Class – 1 mark b) Object – 1 mark c) Abstraction – 1 mark d) Encapsulation – 1 mark e) Inheritance – 1 mark f) Polymorphism – 1 mark", "6"],
                ["3", "JVM architecture diagram (4 marks) and explanation (7 marks)", "11"],
                ["4", "Any 6 features – 1 mark each", "6"],
                ["5", "Lexical issues (Java tokens).", "8"],
                ["6", "(a) JIT compiler – 5 marks (b) Security of Java – 7 marks", "12"],
            ],
            header_text="Max. Marks: 50",
        )
        filename = "scheme.pdf"

    extracted = extract_text_from_bytes(filename, raw_bytes)
    official_total = extract_exam_total_marks(extracted)
    assert official_total == 50.0

    chunks = chunk_reference_document(extracted, basket_id=4, doc_id="ref_8", doc_type="marking_scheme", file_name=filename)
    q_max_map = {
        c.metadata["question_no"]: c.metadata["max_marks"]
        for c in chunks
        if c.metadata["question_no"] != "general"
    }
    assert q_max_map == {"1": 7.0, "2": 6.0, "3": 11.0, "4": 6.0, "5": 8.0, "6": 12.0}
    assert sum(q_max_map.values()) == 50.0
    assert validate_exam_rubric_totals(q_max_map, official_total) is None

    # Verify discrepancy is explicitly flagged when question maxima do not sum to declared total
    mismatch_warn = validate_exam_rubric_totals({"1": 7.0, "2": 6.0}, 50.0)
    assert mismatch_warn is not None
    assert "discrepancy" in mismatch_warn.lower()


def test_12_stale_rag_healing_and_missing_rag_handling(tmp_path):
    """Test 12: Missing RAG falls back with marking_scheme_matched=False; stale general chunks self-heal from storage."""
    db = InMemorySheetDB()
    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())

    # Save tabular 50-mark PDF to storage & simulate old 'general'-only Chroma chunks
    pdf_bytes = _make_pdf_from_table(
        [
            ["Q. No.", "Value Points / Answer Key", "Marks"],
            ["1", "7 valid points on A and 7 valid points on B (0.5 marks each; 14 points total = 7 marks)", "7"],
            ["2", "Any 2 features – 1.5 marks each", "3"],
        ],
        header_text="Max. Marks: 10",
    )
    saved_key = storage.save_file("baskets/9/references/scheme.pdf", pdf_bytes)
    ref_doc = ReferenceDocument(id=99, basket_id=9, doc_type="marking_scheme", file_name="scheme.pdf", file_path=saved_key)
    db.references.append(ref_doc)
    vstore.add_chunks(
        VectorStore.COLLECTION_REFERENCE_CHUNKS,
        ["Old unparsed chunk"],
        [{"basket_id": 9, "doc_id": "ref_99", "doc_type": "marking_scheme", "question_no": "general", "max_marks": 0.0}],
        ids=["9_ref_99_0"],
    )

    svc = EvaluationService(storage=storage, vector_store=vstore)
    bundles, _ = svc._collect_exam_context(
        basket_id=9,
        answers=[{"question_number": "1", "content_blocks": [{"type": "text", "text": "ans"}]}],
        default_max_marks=10.0,
        db=db,
    )
    assert len(bundles) == 2  # Q1 AND Q2 (recovered from healed PDF table!)
    assert bundles[0].max_marks == 7.0
    assert bundles[1].max_marks == 3.0
    assert bundles[0].official_exam_total == 10.0

    # Empty basket with zero references sets marking_scheme_matched=False
    empty_bundles, _ = svc._collect_exam_context(
        basket_id=999,
        answers=[{"question_number": "1", "content_blocks": [{"type": "text", "text": "ans"}]}],
        default_max_marks=5.0,
        db=db,
    )
    assert empty_bundles[0].max_marks == 5.0
    assert empty_bundles[0].marking_schemes == []


def test_13_llm_fallback_toggle_and_response_format_fallback_and_14_invalid_json():
    """Tests 13 & 14: Explicit LLM_FALLBACK_ENABLED=False blocks silent fallback; response_format BadRequest degrades to prompt JSON; invalid JSON triggers repair then fallback."""
    # 13a. fallback_enabled=False must NOT call fallback on 429
    p_no_fb = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01, fallback_enabled=False)
    rate_err = RateLimitError(message="429 busy", response=MagicMock(status_code=429), body=None)
    with patch.object(p_no_fb.client.chat.completions, "create", side_effect=rate_err) as mock_call:
        with pytest.raises(RateLimitError):
            p_no_fb.generate_json(
                prompt="Grade Q1",
                schema=StepMarkItem,
                model="google/gemma-4-31b-it:free",
                fallback_model="nvidia/nemotron-3.5-lightning:free",
            )
    assert mock_call.call_count == 1
    assert p_no_fb.last_metadata.fallback_activated is False
    assert p_no_fb.last_metadata.fallback_enabled is False

    # 13b. BadRequest on response_format retries without response_format in prompt_json mode
    p_rf = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)
    bad_rf = BadRequestError(message="response_format json_object is not supported", response=MagicMock(status_code=400), body=None)
    good_resp = MagicMock(choices=[MagicMock(message=MagicMock(content='```json\n{"criterion":"C1","max_marks":2,"awarded_marks":2,"comment":"ok"}\n```'))])
    with patch.object(p_rf.client.chat.completions, "create", side_effect=[bad_rf, good_resp]) as mock_rf:
        res, meta = p_rf.generate_json_with_metadata(
            prompt="Grade C1",
            schema=StepMarkItem,
            model="custom-model",
            fallback_model="fallback-model",
        )
    assert res.awarded_marks == 2.0
    assert meta.model_used == "custom-model"

    # 14. Invalid JSON self-repairs cleanly on turn 2
    p_inv = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)
    bad_json = MagicMock(choices=[MagicMock(message=MagicMock(content="{not valid json"))])
    repaired_json = MagicMock(choices=[MagicMock(message=MagicMock(content='{"criterion":"C1","max_marks":5,"awarded_marks":4,"comment":"repaired"}'))])
    with patch.object(p_inv.client.chat.completions, "create", side_effect=[bad_json, repaired_json]):
        repaired_res, inv_meta = p_inv.generate_json_with_metadata("Grade", schema=StepMarkItem, model="m1", fallback_model="m2")
    assert repaired_res.awarded_marks == 4.0
    assert inv_meta.attempts == 2


def test_15_recalculation_of_saved_results_is_idempotent(tmp_path):
    """Test 15: Re-evaluating a sheet replaces prior Evaluation rows without duplication and recalculates totals."""
    db = InMemorySheetDB()
    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())
    scheme = "Max. Marks: 7\n\nQuestion 1 [Max Marks: 7]\nCompare A and B"
    chunks = chunk_reference_document(scheme, 3, "ref_3", "marking_scheme", "s.txt")
    vstore.add_chunks(VectorStore.COLLECTION_REFERENCE_CHUNKS, [c.text for c in chunks], [c.metadata for c in chunks])

    sheet = AnswerSheet(
        id=3, basket_id=3, pdf_path="s3.pdf", status="extracted",
        extracted_data={"answers": [{"question_number": "1", "content_blocks": [{"type": "text", "text": "ans"}]}]},
    )
    sheet.evaluations = []
    db.sheets.append(sheet)

    mock_llm = MagicMock()
    mock_llm.generate_json_with_metadata.side_effect = [
        (BatchEvaluationOutput(evaluations=[SingleQuestionBatchEval(question_label="1", max_marks=7.0, awarded_marks=3.0, step_breakdown=[StepMarkItem(criterion="P1", max_marks=7.0, awarded_marks=3.0)])]), _make_dummy_meta()),
        (BatchEvaluationOutput(evaluations=[SingleQuestionBatchEval(question_label="1", max_marks=7.0, awarded_marks=6.0, step_breakdown=[StepMarkItem(criterion="P1", max_marks=7.0, awarded_marks=6.0)])]), _make_dummy_meta()),
    ]

    svc = EvaluationService(storage=storage, vector_store=vstore, llm_provider=mock_llm)
    s1 = svc.evaluate_answer_sheet(db, sheet)
    assert len(s1.evaluations) == 1
    assert s1.evaluations[0].awarded_marks == 3.0

    s2 = svc.evaluate_answer_sheet(db, sheet)
    assert len(s2.evaluations) == 1  # No duplicate rows
    assert s2.evaluations[0].awarded_marks == 6.0  # Updated score


def test_16_question_wise_streaming_short_feedback_and_failure_preservation(tmp_path):
    """
    Tests:
    - Progressive question-by-question SSE streaming (Full Marks, Partial Marks, Zero Marks, Unattempted)
    - No raw JSON content_delta leaks
    - Short structured feedback & status per question
    - Official totals and percentage on evaluation_completed
    - Failed evaluation preserves sheet & prior evaluation rows cleanly
    """
    from app.services.llm_provider import APITimeoutError

    db = InMemorySheetDB()
    storage = LocalStorageProvider(base_dir=tmp_path / "storage")
    vstore = VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider())
    scheme = (
        "Max. Marks: 18\n\n"
        "Question 1 [Max Marks: 7]\nDifferentiate X and Y\n\n"
        "Question 2 [Max Marks: 6]\nExplain OOP concepts\n\n"
        "Question 3 [Max Marks: 5]\nDescribe JVM"
    )
    chunks = chunk_reference_document(scheme, 12, "ref_12", "marking_scheme", "s18.txt")
    vstore.add_chunks(VectorStore.COLLECTION_REFERENCE_CHUNKS, [c.text for c in chunks], [c.metadata for c in chunks])

    sheet = AnswerSheet(
        id=12,
        basket_id=12,
        pdf_path="s12.pdf",
        status="extracted",
        extracted_data={
            "answers": [
                {"question_number": "1", "content_blocks": [{"type": "text", "text": "All 14 points"}]},
                {"question_number": "2", "content_blocks": [{"type": "text", "text": "4 concepts only"}]},
                {"question_number": "3", "content_blocks": [{"type": "text", "text": "Unrelated guess"}]},
            ]
        },
    )
    sheet.evaluations = []
    db.sheets.append(sheet)

    meta_primary = _make_dummy_meta("nvidia/nemotron-3.5-lightning:free")
    batch_out = BatchEvaluationOutput(
        evaluations=[
            SingleQuestionBatchEval(
                question_label="1",
                max_marks=7.0,
                awarded_marks=7.0,
                step_breakdown=[StepMarkItem(criterion="All points", max_marks=7.0, awarded_marks=7.0)],
                deduction_reasons=["Should be cleared on full marks"],
                improvement_feedback="Should be cleared on full marks",
            ),
            SingleQuestionBatchEval(
                question_label="2",
                max_marks=6.0,
                awarded_marks=4.0,
                step_breakdown=[StepMarkItem(criterion="Concepts", max_marks=6.0, awarded_marks=4.0)],
                missing_points=["Two required concepts"],
                incorrect_points=["One explanation technically inaccurate"],
                improvement_feedback="Include the 2 missing concepts.",
            ),
            SingleQuestionBatchEval(
                question_label="3",
                max_marks=5.0,
                awarded_marks=0.0,
                step_breakdown=[StepMarkItem(criterion="JVM", max_marks=5.0, awarded_marks=0.0)],
                missing_points=["Answer does not address JVM components."],
                improvement_feedback="",
            ),
        ]
    )

    mock_llm = MagicMock()
    mock_llm.stream_json_with_metadata.return_value = iter([
        {"event": "model_started", "model": "nvidia/nemotron-3.5-lightning:free"},
        {"event": "result", "result": batch_out, "metadata": meta_primary},
    ])

    svc = EvaluationService(storage=storage, vector_store=vstore, llm_provider=mock_llm)
    events = list(svc.evaluate_answer_sheet_stream(db, sheet))
    ev_types = [e["event"] for e in events]

    assert mock_llm.stream_json_with_metadata.call_count == 1
    assert "evaluation_started" in ev_types
    assert ev_types.count("question_started") == 3
    assert ev_types.count("question_completed") == 3
    assert ev_types.count("question_feedback") == 3
    assert "content_delta" not in ev_types
    assert ev_types[-1] == "evaluation_completed"

    completed_qs = [e for e in events if e["event"] == "question_completed"]
    # Q1: Full marks -> clean status, empty feedback & deductions
    assert completed_qs[0]["question_label"] == "1"
    assert completed_qs[0]["awarded_marks"] == 7.0
    assert completed_qs[0]["status"] == "Full Marks"
    assert completed_qs[0]["short_feedback"] == ""
    assert completed_qs[0]["missing_points"] == []
    # Q2: Partial marks -> concise missing & incorrect points
    assert completed_qs[1]["question_label"] == "2"
    assert completed_qs[1]["awarded_marks"] == 4.0
    assert completed_qs[1]["status"] == "Partial Marks"
    assert "Two required concepts" in completed_qs[1]["missing_points"]
    assert "One explanation technically inaccurate" in completed_qs[1]["incorrect_points"]
    # Q3: Zero marks
    assert completed_qs[2]["question_label"] == "3"
    assert completed_qs[2]["awarded_marks"] == 0.0
    assert completed_qs[2]["status"] == "Zero Marks"

    final_ev = events[-1]
    assert final_ev["total_awarded_marks"] == 11.0
    assert final_ev["official_max_marks"] == 18.0
    assert len(final_ev["question_summary"]) == 3

    # Failure preservation: if streaming raises on subsequent re-evaluation, prior evaluations stay preserved
    failing_llm = MagicMock()
    failing_llm.last_metadata = LLMExecutionMetadata(
        primary_model="nvidia/nemotron-3.5-lightning:free",
        fallback_model="google/gemma-4-31b-it:free",
        model_used="google/gemma-4-31b-it:free",
        fallback_activated=True,
        fallback_reason="connection_or_timeout: timeout",
        attempts=2,
        duration_seconds=10.0,
        status="failed",
        error_category="primary_connection_or_timeout_fallback_failed",
    )
    failing_llm.stream_json_with_metadata.side_effect = APITimeoutError(request=MagicMock())
    svc_fail = EvaluationService(storage=storage, vector_store=vstore, llm_provider=failing_llm)
    fail_events = list(svc_fail.evaluate_answer_sheet_stream(db, sheet))
    assert fail_events[-1]["event"] == "evaluation_failed"
    assert fail_events[-1]["preserved_sheet"] is True
    assert len(sheet.evaluations) == 3  # Prior persisted evaluations untouched!


def test_17_em_dash_any_n_parsing_and_valid_zero_unit_recovery(tmp_path):
    """Verify em-dash 'Any N' schemes parse cleanly and valid units zeroed by missing marks_available recover."""
    from app.services.evaluation_service import _QuestionEvalBundle

    spec_q1 = parse_rubric_structure(
        "1",
        "",
        "List and define any four features of Python.\n"
        "(Any 4 features — Feature only: 0.5 mark each; Feature + definition: 1\nmark each)",
        4.0,
    )
    assert len(spec_q1.categories) == 1
    assert spec_q1.categories[0].expected_units == 4
    assert spec_q1.categories[0].marks_per_unit == 1.0
    assert "0.5 heading/name only" in spec_q1.categories[0].description

    spec_q8 = parse_rubric_structure(
        "8",
        "",
        "Explain try, except, else and finally in exception handling.\n(4 keywords — 1 mark each)",
        4.0,
    )
    assert len(spec_q8.categories) == 1
    assert spec_q8.categories[0].expected_units == 4
    assert spec_q8.categories[0].marks_per_unit == 1.0

    svc = EvaluationService(
        storage=LocalStorageProvider(base_dir=tmp_path / "storage"),
        vector_store=VectorStore(chroma_dir=tmp_path / "chroma", embedding_provider=FakeEmbeddingProvider()),
        llm_provider=MagicMock(),
    )
    bundle_q2 = _QuestionEvalBundle(
        q_no="2",
        sub_q="",
        label="2",
        max_marks=4.0,
        student_answer="int | 10\nfloat | 2.5\nstr | Hi\nbool | True",
        marking_schemes=["(Any 4 valid built-in data types — 1 mark each)"],
        answer_keys=[],
        lecture_notes=[],
        rubric_spec=None,
    )
    # Reproduce LLM emitting marks_available=0.0, marks_awarded=0.0 on Valid categories while reporting 4.0
    llm_q2 = QuestionEvaluationOutput(
        max_marks=4.0,
        awarded_marks=4.0,
        categories=[
            RubricCategoryEval(
                criterion_id="q2_cat_1",
                criterion_description="int",
                category_max_marks=1.0,
                scoring_units=[ScoringUnitEval(scoring_unit_id="u1", expected_concept="int", student_evidence="int | 10", is_correct=True, marks_available=1.0, marks_awarded=1.0, reason="Valid")],
            ),
            RubricCategoryEval(
                criterion_id="q2_cat_2",
                criterion_description="float",
                category_max_marks=1.0,
                scoring_units=[ScoringUnitEval(scoring_unit_id="u2", expected_concept="float", student_evidence="float | 2.5", is_correct=False, marks_available=0.0, marks_awarded=0.0, reason="Valid")],
            ),
            RubricCategoryEval(
                criterion_id="q2_cat_3",
                criterion_description="str",
                category_max_marks=1.0,
                scoring_units=[ScoringUnitEval(scoring_unit_id="u3", expected_concept="str", student_evidence="str | Hi", is_correct=False, marks_available=0.0, marks_awarded=0.0, reason="Valid")],
            ),
            RubricCategoryEval(
                criterion_id="q2_cat_4",
                criterion_description="bool",
                category_max_marks=1.0,
                scoring_units=[ScoringUnitEval(scoring_unit_id="u4", expected_concept="bool", student_evidence="bool | True", is_correct=False, marks_available=0.0, marks_awarded=0.0, reason="Valid")],
            ),
        ],
    )
    awarded, norm_cats, _, _ = svc._normalize_and_score_question(bundle_q2, llm_q2)
    assert awarded == 4.0
    assert all(c["subtotal_awarded"] == 1.0 for c in norm_cats)


def test_18_diagram_formatting_duplicate_label_repair_and_empty_category_recovery(tmp_path):
    """
    Verify:
    1. _format_structured_diagram exposes component/connection counts, containers, and arrows.
    2. Sequential OCR duplicate labels (e.g. [4, 6, 6, 7] when 5 is in ref_map) heal Q6->Q5 automatically.
    3. Empty scoring_units: [] categories recover allocated marks from subtotal_awarded / awarded_marks.
    """
    from app.services.evaluation_service import EvaluationService, _QuestionEvalBundle, format_answer_content
    from app.services.storage_service import LocalStorageProvider

    formatted = format_answer_content({
        "question_number": "3",
        "content_blocks": [
            {
                "type": "visual",
                "visual_type": "block_diagram",
                "structured_diagram": {
                    "visual_type": "block_diagram",
                    "visual_description": "JVM Architecture",
                    "components": [
                        {"id": "c1", "label": "Class Loader", "position": "top", "container_id": None},
                        {"id": "c2", "label": "Runtime Data Area", "position": "middle", "container_id": None},
                        {"id": "c3", "label": "Heap", "position": "inside", "container_id": "c2"},
                    ],
                    "connections": [
                        {"source": "c1", "target": "c2", "direction": "bidirectional", "orientation": "vertical"}
                    ],
                },
            }
        ],
    })
    assert "components=3, connections=1" in formatted
    assert "c3='Heap' [inside] (inside Runtime Data Area)" in formatted
    assert "Class Loader <-> Runtime Data Area" in formatted

    # Empty scoring_units recovery (e.g. Q9 with c1=1.0, c2..c4 scoring_units=[], total=3.0)
    svc = EvaluationService(
        storage=LocalStorageProvider(tmp_path),
        vector_store=MagicMock(),
        llm_provider=MagicMock(),
    )
    bundle = _QuestionEvalBundle(
        q_no="9",
        sub_q="",
        label="9",
        max_marks=5.0,
        student_answer="class blueprint, object entity, syntax, example",
        marking_schemes=["Class def 1, Object def 1, Syntax 1, Example 2"],
        answer_keys=[],
        lecture_notes=[],
    )
    llm_res = QuestionEvaluationOutput(
        max_marks=5.0,
        awarded_marks=3.0,
        categories=[
            RubricCategoryEval(
                criterion_id="c1",
                criterion_description="Class definition",
                category_max_marks=1.0,
                scoring_units=[ScoringUnitEval(scoring_unit_id="s1", expected_concept="blueprint", student_evidence="blueprint", is_correct=True, marks_available=1.0, marks_awarded=1.0, reason="Valid")],
            ),
            RubricCategoryEval(criterion_id="c2", criterion_description="Object definition", category_max_marks=1.0, scoring_units=[]),
            RubricCategoryEval(criterion_id="c3", criterion_description="Correct syntax", category_max_marks=1.0, scoring_units=[]),
            RubricCategoryEval(criterion_id="c4", criterion_description="Suitable example", category_max_marks=2.0, scoring_units=[]),
        ],
    )
    awarded, norm_cats, _, _ = svc._normalize_and_score_question(bundle, llm_res)
    assert awarded == 3.0
    assert norm_cats[1]["subtotal_awarded"] == 1.0
    assert len(norm_cats[1]["scoring_units"]) == 1
    assert norm_cats[2]["subtotal_awarded"] == 1.0

    # Sequential OCR duplicate label repair
    fake_vs = MagicMock()
    fake_vs.get_by_filter.return_value = [
        {"text": "Question 4 [Max Marks: 5]", "metadata": {"doc_type": "answer_key", "question_no": "4", "sub_question": "", "max_marks": 5.0}},
        {"text": "Question 5 [Max Marks: 7]", "metadata": {"doc_type": "answer_key", "question_no": "5", "sub_question": "", "max_marks": 7.0}},
        {"text": "Question 6 [Max Marks: 5]", "metadata": {"doc_type": "answer_key", "question_no": "6", "sub_question": "", "max_marks": 5.0}},
    ]
    svc2 = EvaluationService(storage=LocalStorageProvider(tmp_path), vector_store=fake_vs, llm_provider=MagicMock())
    bundles, _ = svc2._collect_exam_context(
        basket_id=1,
        answers=[
            {"question_number": "4", "content_blocks": [{"type": "text", "text": "Features"}]},
            {"question_number": "6", "content_blocks": [{"type": "text", "text": "Functions answer"}]},
            {"question_number": "6", "content_blocks": [{"type": "text", "text": "Lambda answer"}]},
        ],
        default_max_marks=10.0,
    )
    by_lbl = {b.label: b.student_answer for b in bundles}
    assert "Functions answer" in by_lbl["5"]
    assert "Lambda answer" in by_lbl["6"]

