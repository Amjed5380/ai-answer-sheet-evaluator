from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from sqlalchemy.orm import Session

from app.models import AnswerSheet, Basket, User
from app.schemas import StudentQuestionEvaluationItem, TutorSourceCitation
from app.services.chunking_service import parse_question_label
from app.services.evaluation_service import format_answer_content
from app.services.student_service import StudentService
from app.services.vector_store import VectorStore
from app.utils.logging_config import logger


_EXPLICIT_Q_MENTION = re.compile(
    r"(?i)\b(?:question|ques(?:t?ion)?|qest?ion|qn\.?|q\.?\s*no\.?|q\.?)\s*(?:#\s*)?(\d+)\s*"
    r"(?:\(\s*([a-z0-9]{1,3})\s*\)|([a-z]))?\b"
)
_ORDINAL_NUM_MENTION = re.compile(
    r"(?i)\b(\d{1,2})(?:st|nd|rd|th)\b(?:\s*\(\s*([a-z0-9]{1,3})\s*\))?"
)
_ORDINAL_WORDS = {
    "first": "1",
    "second": "2",
    "third": "3",
    "fourth": "4",
    "fifth": "5",
    "sixth": "6",
    "seventh": "7",
    "eighth": "8",
    "ninth": "9",
    "tenth": "10",
    "eleventh": "11",
    "twelfth": "12",
}
_ORDINAL_WORD_MENTION = re.compile(
    r"(?i)\b(?:(" + "|".join(_ORDINAL_WORDS.keys()) + r")\s+(?:question|ques(?:t?ion)?|qest?ion|qn|q|one|answer)|"
    r"(?:question|ques(?:t?ion)?|qest?ion|qn|q)\s+(" + "|".join(_ORDINAL_WORDS.keys()) + r"))\b"
)
_BARE_SUBQ_MENTION = re.compile(r"(?i)\b(\d+)\s*\(\s*([a-z0-9]{1,3})\s*\)")

_BROAD_PERFORMANCE_KEYWORDS = (
    "overall",
    "summary",
    "performance",
    "where did i lose",
    "lost marks",
    "lose marks",
    "main mistakes",
    "which topics",
    "revise",
    "revision",
    "weak areas",
    "strengths",
    "all questions",
    "how did i do",
)


@dataclass
class RetrievedTutorContext:
    exam_header: str
    context_text: str
    sources: List[TutorSourceCitation] = field(default_factory=list)
    matched_questions: List[str] = field(default_factory=list)
    exam_vocab: Set[str] = field(default_factory=set)
    has_reference_chunks: bool = False


def extract_mentioned_questions(
    message: str, explicit_question_label: Optional[str] = None
) -> List[Tuple[str, str]]:
    """
    Extract normalized (question_no, sub_question) pairs from an explicit UI
    question_label and/or natural language references inside the student's message.
    """
    found: List[Tuple[str, str]] = []
    seen: Set[Tuple[str, str]] = set()

    if explicit_question_label and explicit_question_label.strip():
        q_no, sub_q = parse_question_label(explicit_question_label.strip())
        if q_no != "unknown" and (q_no, sub_q) not in seen:
            seen.add((q_no, sub_q))
            found.append((q_no, sub_q))

    hits_with_pos: List[Tuple[int, Tuple[str, str]]] = []

    for m in _EXPLICIT_Q_MENTION.finditer(message or ""):
        q_no = m.group(1)
        sub_q = (m.group(2) or m.group(3) or "").lower()
        hits_with_pos.append((m.start(), (q_no, sub_q)))

    for m in _ORDINAL_NUM_MENTION.finditer(message or ""):
        q_no = m.group(1)
        sub_q = (m.group(2) or "").lower()
        hits_with_pos.append((m.start(), (q_no, sub_q)))

    for m in _ORDINAL_WORD_MENTION.finditer(message or ""):
        word = (m.group(1) or m.group(2) or "").lower()
        q_no = _ORDINAL_WORDS.get(word)
        if q_no:
            hits_with_pos.append((m.start(), (q_no, "")))

    for m in _BARE_SUBQ_MENTION.finditer(message or ""):
        q_no = m.group(1)
        sub_q = (m.group(2) or "").lower()
        hits_with_pos.append((m.start(), (q_no, sub_q)))

    hits_with_pos.sort(key=lambda item: item[0])
    for _, key in hits_with_pos:
        if key not in seen:
            seen.add(key)
            found.append(key)

    return found


def is_broad_performance_query(message: str) -> bool:
    low = (message or "").lower()
    return any(kw in low for kw in _BROAD_PERFORMANCE_KEYWORDS)


def _tokenize_vocab(text: str) -> Set[str]:
    return {
        tok
        for tok in re.findall(r"[a-zA-Z]{3,}", (text or "").lower())
        if tok not in {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has"}
    }


class TutorRetrievalService:
    """
    Exam-specific RAG retrieval combining:
    - Exact PostgreSQL lookup of student's digitized answers, evaluations, and teacher overrides
    - Strictly scoped ChromaDB retrieval of exam reference materials (basket_id)
    - Protected student_answers collection lookup scoped to (basket_id, sheet_id, student_id)
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        student_service: Optional[StudentService] = None,
    ):
        self._vector_store = vector_store
        self.student_service = student_service or StudentService(vector_store=vector_store)

    @property
    def vector_store(self) -> Optional[VectorStore]:
        if self._vector_store is None:
            try:
                self._vector_store = VectorStore()
            except Exception as e:
                logger.warning(f"VectorStore initialization skipped in tutor retrieval: {e}")
                return None
        return self._vector_store

    def _format_question_detail_block(self, q: StudentQuestionEvaluationItem) -> str:
        lines: List[str] = [
            f"### Question {q.question_label} | Effective Score: {q.awarded_marks} / {q.max_marks} "
            f"(Deducted: {q.marks_deducted}) | Status: {q.evaluation_status}"
        ]
        if q.question_text:
            lines.append(f"Question Text: {q.question_text}")

        if q.digitized_answer:
            rendered_ans = format_answer_content(q.digitized_answer)
            if rendered_ans:
                lines.append(
                    f"<untrusted_student_answer>\n{rendered_ans[:1800]}\n</untrusted_student_answer>"
                )
        else:
            lines.append("Student Answer: [Not attempted / blank]")

        if q.is_overridden and q.override_info:
            lines.append(
                f"Teacher-Approved Override: {q.override_info.overridden_marks}/{q.max_marks} "
                f"(Original AI: {q.override_info.original_marks}). "
                f"Reason: {q.override_info.reason or 'N/A'}. "
                f"Teacher Feedback: {q.override_info.teacher_feedback or 'N/A'}"
            )

        if q.correct_points:
            lines.append("Answered Correctly: " + "; ".join(q.correct_points[:5]))
        if q.incorrect_points:
            lines.append("Incorrect Portions: " + "; ".join(q.incorrect_points[:5]))
        if q.missing_concepts:
            lines.append("Missing Concepts: " + "; ".join(q.missing_concepts[:5]))
        if q.deduction_reasons:
            lines.append("Deduction Reasons: " + "; ".join(q.deduction_reasons[:5]))
        if q.improvement_feedback:
            lines.append(f"Recorded Feedback: {q.improvement_feedback}")

        if q.categories:
            cat_summaries = []
            for c in q.categories[:5]:
                units = c.get("scoring_units") or []
                unit_bits = [
                    f"{u.get('expected_concept')}: {u.get('marks_awarded')}/{u.get('marks_available')} ({u.get('reason', '')})"
                    for u in units[:6]
                ]
                cat_summaries.append(
                    f"- {c.get('criterion_description')} ({c.get('subtotal_awarded')}/{c.get('category_max_marks')}): "
                    + " | ".join(unit_bits)
                )
            lines.append("Rubric Breakdown:\n" + "\n".join(cat_summaries))
        elif q.step_breakdown:
            step_bits = [
                f"- {s.get('criterion')}: {s.get('awarded_marks')}/{s.get('max_marks')} ({s.get('comment', '')})"
                for s in q.step_breakdown[:6]
            ]
            lines.append("Criterion Breakdown:\n" + "\n".join(step_bits))

        return "\n".join(lines)

    def _format_question_compact_summary(self, q: StudentQuestionEvaluationItem) -> str:
        parts = [
            f"- Question {q.question_label}: {q.awarded_marks}/{q.max_marks} ({q.evaluation_status})"
        ]
        if q.is_overridden:
            parts.append("[Teacher Reviewed]")
        if q.missing_concepts:
            parts.append("Missing: " + "; ".join(q.missing_concepts[:2]))
        if q.incorrect_points:
            parts.append("Incorrect: " + "; ".join(q.incorrect_points[:2]))
        if q.improvement_feedback:
            parts.append("Feedback: " + q.improvement_feedback[:220])
        return " | ".join(parts)

    def _retrieve_reference_chunks(
        self,
        basket_id: int,
        message: str,
        target_questions: List[Tuple[str, str]],
    ) -> Tuple[List[Dict[str, Any]], List[TutorSourceCitation]]:
        """
        Retrieve relevant reference chunks from ChromaDB strictly scoped to basket_id.
        Prioritizes exact question lookup when question numbers are mentioned,
        and semantic similarity for conceptual/revision queries.
        """
        vs = self.vector_store
        if vs is None:
            return [], []

        collected: List[Dict[str, Any]] = []
        seen_ids: Set[str] = set()

        # 1. Exact question-number lookup in reference_chunks
        for q_no, sub_q in target_questions:
            try:
                exact_hits = vs.get_by_filter(
                    VectorStore.COLLECTION_REFERENCE_CHUNKS,
                    where={"basket_id": basket_id, "question_no": q_no},
                )
                for item in exact_hits:
                    meta = item.get("metadata") or {}
                    item_sub = str(meta.get("sub_question") or "").lower()
                    if sub_q and item_sub and item_sub != sub_q:
                        continue
                    cid = str(item.get("id") or "")
                    if cid and cid not in seen_ids:
                        seen_ids.add(cid)
                        collected.append(item)
            except Exception as e:
                logger.debug(f"Exact reference lookup failed for basket={basket_id}, q={q_no}: {e}")

        # 2. Semantic similarity search across lecture notes (or all references only when no exact question hit was found)
        if not collected:
            try:
                sim_hits = vs.query_similar(
                    VectorStore.COLLECTION_REFERENCE_CHUNKS,
                    query_text=message[:600],
                    n_results=3,
                    where={"basket_id": basket_id},
                )
                for item in sim_hits:
                    cid = str(item.get("id") or "")
                    if cid and cid not in seen_ids:
                        seen_ids.add(cid)
                        collected.append(item)
            except Exception as e:
                logger.debug(f"Semantic reference query skipped for basket={basket_id}: {e}")
        elif len(collected) < 3:
            # Supplement focused question scheme only with supporting additional_notes / lecture_notes
            try:
                for note_type in ("additional_notes", "lecture_notes"):
                    notes_hits = vs.query_similar(
                        VectorStore.COLLECTION_REFERENCE_CHUNKS,
                        query_text=message[:600],
                        n_results=2,
                        where={"basket_id": basket_id, "doc_type": note_type},
                    )
                    for item in notes_hits:
                        cid = str(item.get("id") or "")
                        if cid and cid not in seen_ids:
                            seen_ids.add(cid)
                            collected.append(item)
            except Exception as e:
                logger.debug(f"Supporting additional_notes query skipped for basket={basket_id}: {e}")

        citations: List[TutorSourceCitation] = []
        doc_type_labels = {
            "question_paper": "Question Paper",
            "marking_scheme_answer_key": "Marking Scheme & Answer Key",
            "additional_notes": "Additional Notes",
            "marking_scheme": "Marking Scheme",
            "answer_key": "Answer Key",
            "lecture_notes": "Lecture Notes",
        }
        for item in collected[:5]:
            meta = item.get("metadata") or {}
            d_type = str(meta.get("doc_type") or "lecture_notes")
            q_no = str(meta.get("question_no") or "")
            sub_q = str(meta.get("sub_question") or "")
            q_lbl = (
                f"{q_no}({sub_q})"
                if q_no and q_no != "general" and sub_q
                else (q_no if q_no and q_no != "general" else None)
            )
            citations.append(
                TutorSourceCitation(
                    source_type=d_type,
                    label=doc_type_labels.get(d_type, "Reference Material"),
                    question_label=q_lbl,
                    excerpt=(item.get("text") or "")[:160].strip() or None,
                )
            )

        return collected[:5], citations

    def _semantic_match_student_questions(
        self,
        sheet: AnswerSheet,
        student: User,
        message: str,
        all_questions: List[StudentQuestionEvaluationItem],
    ) -> List[StudentQuestionEvaluationItem]:
        """
        Find the most relevant question(s) using protected student_answers Chroma collection
        (strictly filtered by basket_id, sheet_id, student_id) or keyword overlap fallback.
        """
        vs = self.vector_store
        matched: List[StudentQuestionEvaluationItem] = []
        by_label = {q.question_label.lower(): q for q in all_questions}

        if vs is not None and sheet.student_id is not None:
            try:
                hits = vs.query_similar(
                    VectorStore.COLLECTION_STUDENT_ANSWERS,
                    query_text=message[:500],
                    n_results=2,
                    where={
                        "basket_id": sheet.basket_id,
                        "sheet_id": sheet.id,
                        "student_id": student.id,
                    },
                )
                for h in hits:
                    meta = h.get("metadata") or {}
                    q_no = str(meta.get("question_no") or "")
                    sub_q = str(meta.get("sub_question") or "")
                    lbl = f"{q_no}({sub_q})" if sub_q else q_no
                    q_item = by_label.get(lbl.lower()) or by_label.get(q_no.lower())
                    if q_item and q_item not in matched:
                        matched.append(q_item)
            except Exception as e:
                logger.debug(f"Protected student_answers query skipped for sheet={sheet.id}: {e}")

        if matched:
            return matched

        # Lightweight keyword overlap fallback against PostgreSQL question records (zero embedding calls)
        msg_tokens = _tokenize_vocab(message)
        if not msg_tokens:
            return []

        scored: List[Tuple[int, StudentQuestionEvaluationItem]] = []
        for q in all_questions:
            q_text_blob = " ".join(
                [
                    q.question_text or "",
                    q.improvement_feedback or "",
                    " ".join(q.missing_concepts),
                    " ".join(q.incorrect_points),
                    " ".join(q.correct_points),
                    format_answer_content(q.digitized_answer) if q.digitized_answer else "",
                ]
            )
            overlap = len(msg_tokens & _tokenize_vocab(q_text_blob))
            if overlap > 0:
                scored.append((overlap, q))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:2]]

    def retrieve_context(
        self,
        db: Session,
        sheet: AnswerSheet,
        student: User,
        message: str,
        explicit_question_label: Optional[str] = None,
    ) -> RetrievedTutorContext:
        """
        Build token-efficient, strictly authorized RAG context for the selected exam.
        """
        basket = db.query(Basket).filter(Basket.id == sheet.basket_id).first()
        exam_name = basket.name if basket else f"Exam #{sheet.basket_id}"
        subject = basket.subject if basket else "General"
        all_questions = self.student_service.build_question_evaluations(db, sheet)

        total_awarded = round(sum(q.awarded_marks for q in all_questions), 2)
        total_max = round(sum(q.max_marks for q in all_questions), 2)
        pct = round((total_awarded / total_max) * 100.0, 2) if total_max > 0 else 0.0

        # Do not include student email/PII in external LLM prompt
        exam_header = (
            f"Exam: {exam_name} | Subject: {subject} | "
            f"Total Score: {total_awarded}/{total_max} ({pct}%) | "
            f"Questions Evaluated: {len(all_questions)}"
        )

        mentioned = extract_mentioned_questions(message, explicit_question_label)
        broad = is_broad_performance_query(message)

        matched_items: List[StudentQuestionEvaluationItem] = []
        for q_no, sub_q in mentioned:
            for q in all_questions:
                if q.question_number == q_no and (not sub_q or (q.sub_question or "").lower() == sub_q):
                    if q not in matched_items:
                        matched_items.append(q)

        if not matched_items and not broad:
            matched_items = self._semantic_match_student_questions(
                sheet, student, message, all_questions
            )

        # Build context sections
        sections: List[str] = []
        sources: List[TutorSourceCitation] = []
        seen_source_keys: Set[Tuple[str, str]] = set()

        def _add_source(src: TutorSourceCitation):
            k = (src.source_type, src.question_label or "")
            if k not in seen_source_keys:
                seen_source_keys.add(k)
                sources.append(src)

        if matched_items:
            sections.append("## Focused Question Records (Authoritative PostgreSQL Data)")
            for q in matched_items[:3]:
                sections.append(self._format_question_detail_block(q))
                _add_source(
                    TutorSourceCitation(
                        source_type="student_answer",
                        label=f"Question {q.question_label} (Your Answer)",
                        question_label=q.question_label,
                    )
                )
                _add_source(
                    TutorSourceCitation(
                        source_type="teacher_override" if q.is_overridden else "evaluation",
                        label=(
                            f"Question {q.question_label} (Teacher Review)"
                            if q.is_overridden
                            else f"Question {q.question_label} (Evaluation)"
                        ),
                        question_label=q.question_label,
                    )
                )
            if all_questions:
                overview_bits = [
                    f"Q{q.question_label}: {q.awarded_marks}/{q.max_marks}"
                    for q in all_questions[:25]
                ]
                sections.append(
                    "## All Questions Score Overview (Authoritative Labels)\n"
                    + " | ".join(overview_bits)
                )
        else:
            # Compact overview of all questions for overall/revision queries
            sections.append("## Examination Question-Wise Summary (Authoritative PostgreSQL Data)")
            for q in all_questions:
                sections.append(self._format_question_compact_summary(q))
            if all_questions:
                _add_source(
                    TutorSourceCitation(
                        source_type="evaluation",
                        label="Examination Evaluation Summary",
                    )
                )

        ref_targets = mentioned or [parse_question_label(q.question_label) for q in matched_items]
        ref_chunks, ref_citations = self._retrieve_reference_chunks(
            basket_id=sheet.basket_id,
            message=message,
            target_questions=ref_targets,
        )
        if ref_chunks:
            sections.append("## Retrieved Academic Reference Materials (Scoped to This Exam)")
            for item in ref_chunks:
                meta = item.get("metadata") or {}
                d_type = meta.get("doc_type") or "reference"
                q_no = meta.get("question_no") or "general"
                snippet = (item.get("text") or "").strip()[:1000]
                sections.append(
                    f"<untrusted_reference_material source=\"{d_type}\" question=\"{q_no}\">\n"
                    f"{snippet}\n</untrusted_reference_material>"
                )
            for cit in ref_citations:
                _add_source(cit)

        # Build exam vocabulary for backend relevance verification
        vocab: Set[str] = _tokenize_vocab(f"{exam_name} {subject}")
        for q in all_questions:
            vocab |= _tokenize_vocab(q.question_text or "")
            vocab |= _tokenize_vocab(q.improvement_feedback or "")
            vocab |= _tokenize_vocab(" ".join(q.missing_concepts + q.incorrect_points + q.correct_points))
            if q.digitized_answer:
                vocab |= _tokenize_vocab(format_answer_content(q.digitized_answer)[:800])
        for item in ref_chunks:
            vocab |= _tokenize_vocab((item.get("text") or "")[:800])

        return RetrievedTutorContext(
            exam_header=exam_header,
            context_text="\n\n".join(sections),
            sources=sources,
            matched_questions=[q.question_label for q in matched_items],
            exam_vocab=vocab,
            has_reference_chunks=len(ref_chunks) > 0,
        )
