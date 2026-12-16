from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional, Tuple
from fastapi import HTTPException, status
from sqlalchemy.orm import Session, defer, joinedload, selectinload

from app.models import AnswerSheet, Basket, Evaluation, TeacherOverride, User
from app.schemas import (
    StudentDashboardResponse,
    StudentDashboardSummary,
    StudentExamDetailResponse,
    StudentExamItem,
    StudentOverrideInfo,
    StudentQuestionEvaluationItem,
    UserResponse,
)
from app.services.chunking_service import parse_question_label
from app.services.pdf_service import PDFService
from app.services.question_paper_service import build_authoritative_question_map
from app.services.storage_service import StorageProvider, get_storage_provider
from app.services.vector_store import VectorStore
from app.utils.logging_config import logger


def get_latest_override(ev: Evaluation, db: Optional[Session] = None) -> Optional[TeacherOverride]:
    """Return the most recent TeacherOverride for an Evaluation, if any."""
    overrides = list(getattr(ev, "overrides", None) or [])
    if not overrides and db is not None and getattr(ev, "id", None) is not None:
        overrides = (
            db.query(TeacherOverride)
            .filter(TeacherOverride.evaluation_id == ev.id)
            .all()
        )
    if not overrides:
        return None
    return max(
        overrides,
        key=lambda o: (
            o.created_at or datetime.min.replace(tzinfo=timezone.utc),
            o.id or 0,
        ),
    )


def resolve_effective_evaluation(
    ev: Evaluation, db: Optional[Session] = None
) -> Dict[str, Any]:
    """
    Compute effective marks and feedback for an Evaluation while preserving
    the original AI evaluation record and any TeacherOverride audit history.
    """
    latest = get_latest_override(ev, db=db)
    ai_marks = round(float(ev.awarded_marks), 2)
    max_marks = round(float(ev.max_marks), 2)

    if latest is not None:
        effective_marks = round(max(0.0, min(float(latest.overridden_marks), max_marks)), 2)
        is_overridden = True
        teacher_fb = (latest.teacher_feedback or "").strip() or (latest.reason or "").strip() or None
        effective_feedback = teacher_fb or (ev.feedback or "").strip() or None
    else:
        effective_marks = ai_marks
        is_overridden = False
        effective_feedback = (ev.feedback or "").strip() or None

    evidence = dict(ev.evidence or {})
    if is_overridden:
        if max_marks > 0 and effective_marks >= max_marks:
            eval_status = "Full Marks"
        elif effective_marks > 0:
            eval_status = "Partial Marks"
        else:
            eval_status = "Zero Marks"
    else:
        eval_status = evidence.get("evaluation_status") or (
            "Full Marks"
            if max_marks > 0 and effective_marks >= max_marks
            else ("Partial Marks" if effective_marks > 0 else "Zero Marks")
        )

    return {
        "ai_awarded_marks": ai_marks,
        "effective_marks": effective_marks,
        "max_marks": max_marks,
        "marks_deducted": round(max(0.0, max_marks - effective_marks), 2),
        "is_overridden": is_overridden,
        "latest_override": latest,
        "effective_feedback": effective_feedback,
        "ai_feedback": (ev.feedback or "").strip() or None,
        "evaluation_status": eval_status,
        "evidence": evidence,
    }


def compute_sheet_totals(
    evals: List[Evaluation],
    db: Optional[Session] = None,
    qp_structure: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float, Optional[float], List[str], bool]:
    """
    Compute effective awarded total, evaluated max total, official exam total,
    rubric warnings, and whether any teacher override exists on the sheet.

    Aggregates strictly over unique leaf question nodes (preventing parent+subpart
    or choice-group max-mark double counting) and clamps each node to [0, max_marks].
    """
    if qp_structure is None and evals:
        first_sheet = getattr(evals[0], "answer_sheet", None)
        first_basket = getattr(first_sheet, "basket", None) if first_sheet is not None else None
        qp_structure = getattr(first_basket, "question_paper_structure", None) if first_basket is not None else None

    auth_map, qp_total, qp_choice_groups = build_authoritative_question_map(qp_structure)
    choice_group_max_by_id: Dict[str, float] = {
        str(g.get("group_id")): float(g.get("max_group_marks") or g.get("max_marks") or 0.0)
        for g in (qp_choice_groups or [])
        if g.get("group_id")
    }

    # Normalize & deduplicate evaluations so parent (q, '') and subparts (q, 'a') never double-count
    entries: List[Tuple[Tuple[str, str], Evaluation, Dict[str, Any]]] = []
    seen_keys: set[Tuple[str, str]] = set()
    for ev in evals:
        q_no, parsed_sub = parse_question_label(str(ev.question_number or ""))
        sub_q = str(ev.sub_question or parsed_sub or "").strip().lower()
        key = (q_no, sub_q)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        entries.append((key, ev, resolve_effective_evaluation(ev, db=db)))

    parents_with_leaves = {k[0] for k, _, _ in entries if k[1]}
    leaf_entries = [item for item in entries if item[0][1] or item[0][0] not in parents_with_leaves]

    total_awarded = 0.0
    total_max = 0.0
    official_total: Optional[float] = float(qp_total) if (qp_total and qp_total > 0) else None
    rubric_warnings: List[str] = []
    has_overrides = False
    seen_choice_groups: set[str] = set()

    for key, _, resolved in leaf_entries:
        node = auth_map.get(key) if auth_map else None
        node_max = float(node["max_marks"]) if (node and float(node.get("max_marks") or 0.0) > 0.0) else float(resolved["max_marks"])
        clamped_awarded = round(max(0.0, min(float(resolved["effective_marks"]), node_max)), 2)

        total_awarded += clamped_awarded
        if resolved["is_overridden"]:
            has_overrides = True

        rv = resolved["evidence"].get("rubric_verification") or {}
        if rv.get("official_exam_total_marks") and official_total is None:
            official_total = float(rv["official_exam_total_marks"])
        warn = rv.get("discrepancy_warning")
        if warn and warn not in rubric_warnings:
            rubric_warnings.append(warn)

        choice_gid = (node.get("choice_group_id") if node else None) or rv.get("choice_group_id")
        if choice_gid:
            gid_str = str(choice_gid)
            if gid_str in seen_choice_groups:
                continue
            seen_choice_groups.add(gid_str)
            grp_max = choice_group_max_by_id.get(gid_str, 0.0)
            total_max += grp_max if grp_max > 0.0 else node_max
        else:
            total_max += node_max

    total_max = round(total_max, 2)
    total_awarded = round(total_awarded, 2)
    if total_max > 0.0 and total_awarded > total_max:
        total_awarded = total_max

    return (
        total_awarded,
        total_max,
        official_total,
        rubric_warnings,
        has_overrides,
    )


def _question_sort_key(ev: Evaluation):
    q_no = str(ev.question_number or "")
    sub_q = str(ev.sub_question or "")
    if q_no.isdigit():
        return (0, int(q_no), sub_q, ev.id or 0)
    return (1, q_no, sub_q, ev.id or 0)


def _format_question_label(q_no: str, sub_q: Optional[str]) -> str:
    return f"{q_no}({sub_q})" if sub_q else str(q_no)


def _extract_safe_question_header(chunk_text: str) -> Optional[str]:
    """
    Extract only the question prompt/title header from a marking scheme chunk,
    avoiding exposing full model answers or confidential grading notes.
    """
    if not chunk_text:
        return None
    for raw_line in chunk_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"(?i)^(?:Question|Ques\.?|Q\.?)\s*\d+", line):
            # Strip trailing marks annotations only if cleanly formatted; keep descriptive prompt
            cleaned = re.sub(r"\s*\|\s*Max\s*Marks?.*$", "", line, flags=re.IGNORECASE).strip()
            if len(cleaned) > 12:
                return cleaned[:300]
    return None


class StudentService:
    """
    Read-only Student Portal service enforcing strict student ownership and
    teacher result-release checks across PostgreSQL and StorageProvider.
    """

    def __init__(
        self,
        storage: Optional[StorageProvider] = None,
        vector_store: Optional[VectorStore] = None,
    ):
        self.storage = storage or get_storage_provider()
        self._vector_store = vector_store

    @property
    def vector_store(self) -> Optional[VectorStore]:
        return self._vector_store

    def get_owned_sheet(
        self,
        db: Session,
        sheet_id: int,
        student: User,
        require_published: bool = True,
        eager_details: bool = False,
    ) -> AnswerSheet:
        """
        Verify AnswerSheet exists, belongs to the authenticated student,
        and (when require_published=True) has been explicitly released by the teacher.
        """
        query = db.query(AnswerSheet)
        if eager_details and hasattr(query, "options"):
            query = query.options(
                joinedload(AnswerSheet.basket),
                selectinload(AnswerSheet.evaluations).selectinload(Evaluation.overrides),
            )
        sheet = query.filter(AnswerSheet.id == sheet_id).first()
        if sheet is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Examination record {sheet_id} not found.",
            )
        if sheet.student_id != student.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: you are not authorized to view this answer sheet.",
            )
        if require_published and not bool(getattr(sheet, "is_published", False)):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This examination result has not been released by your teacher yet.",
            )
        return sheet

    def _build_exam_item(
        self, db: Session, sheet: AnswerSheet, basket: Optional[Basket]
    ) -> StudentExamItem:
        is_published = bool(getattr(sheet, "is_published", False))
        evals = list(sheet.evaluations or [])
        exam_name = basket.name if basket else f"Exam #{sheet.basket_id}"
        subject = basket.subject if basket else None
        class_name = basket.class_name if basket else None

        if not is_published:
            result_status = (
                "awaiting_release"
                if sheet.status in ("evaluated", "reviewed") and len(evals) > 0
                else "pending_evaluation"
            )
            return StudentExamItem(
                sheet_id=sheet.id,
                basket_id=sheet.basket_id,
                exam_name=exam_name,
                subject=subject,
                class_name=class_name,
                exam_date=sheet.created_at,
                published_at=None,
                roll_number=sheet.roll_number,
                pdf_url=getattr(sheet, "pdf_url", None),
                is_published=False,
                result_status=result_status,
                marks_obtained=None,
                max_marks=None,
                official_total_marks=None,
                percentage=None,
                evaluated_questions=None,
                has_teacher_overrides=False,
            )

        qp_struct = getattr(basket, "question_paper_structure", None) if basket is not None else None
        total_awarded, total_max, official_total, _, has_overrides = compute_sheet_totals(
            evals, db=db, qp_structure=qp_struct
        )
        effective_max = total_max if total_max > 0 else (official_total or 0.0)
        pct = round((total_awarded / effective_max) * 100.0, 2) if effective_max > 0 else 0.0

        return StudentExamItem(
            sheet_id=sheet.id,
            basket_id=sheet.basket_id,
            exam_name=exam_name,
            subject=subject,
            class_name=class_name,
            exam_date=sheet.created_at,
            published_at=getattr(sheet, "published_at", None),
            roll_number=sheet.roll_number,
            pdf_url=getattr(sheet, "pdf_url", None),
            is_published=True,
            result_status="released",
            marks_obtained=total_awarded,
            max_marks=effective_max,
            official_total_marks=official_total,
            percentage=pct,
            evaluated_questions=len(evals),
            has_teacher_overrides=has_overrides,
        )

    def list_student_exams(self, db: Session, student: User) -> List[StudentExamItem]:
        """List all examination sheets linked to the authenticated student."""
        query = db.query(AnswerSheet)
        if hasattr(query, "options"):
            query = query.options(
                defer(AnswerSheet.extracted_data),
                joinedload(AnswerSheet.basket),
                selectinload(AnswerSheet.evaluations)
                .defer(Evaluation.step_breakdown)
                .selectinload(Evaluation.overrides),
            )
        sheets = (
            query.filter(AnswerSheet.student_id == student.id)
            .order_by(AnswerSheet.created_at.desc())
            .all()
        )
        basket_cache: Dict[int, Optional[Basket]] = {}
        items: List[StudentExamItem] = []
        for s in sheets:
            basket = getattr(s, "basket", None)
            if basket is None:
                if s.basket_id not in basket_cache:
                    basket_cache[s.basket_id] = (
                        db.query(Basket).filter(Basket.id == s.basket_id).first()
                    )
                basket = basket_cache[s.basket_id]
            items.append(self._build_exam_item(db, s, basket))
        return items

    def get_dashboard(self, db: Session, student: User) -> StudentDashboardResponse:
        """Build personalized student dashboard summary and examination list."""
        exams = self.list_student_exams(db, student)
        released = [e for e in exams if e.is_published and e.percentage is not None]
        pending_count = len(exams) - len(released)

        if released:
            avg_pct = round(
                sum(float(e.percentage or 0.0) for e in released) / len(released), 2
            )
            best_pct = round(max(float(e.percentage or 0.0) for e in released), 2)
            total_obtained = round(sum(float(e.marks_obtained or 0.0) for e in released), 2)
            total_max = round(sum(float(e.max_marks or 0.0) for e in released), 2)
        else:
            avg_pct = None
            best_pct = None
            total_obtained = 0.0
            total_max = 0.0

        summary = StudentDashboardSummary(
            total_assigned_exams=len(exams),
            released_exams_count=len(released),
            pending_exams_count=pending_count,
            average_percentage=avg_pct,
            best_percentage=best_pct,
            total_marks_obtained=total_obtained,
            total_max_marks=total_max,
        )
        return StudentDashboardResponse(
            student=UserResponse.model_validate(student),
            summary=summary,
            exams=exams,
        )

    def _index_digitized_answers(
        self, extracted_data: Optional[Dict[str, Any]]
    ) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """Map normalized (question_number, sub_question) -> digitized answer dict."""
        mapping: Dict[Tuple[str, str], Dict[str, Any]] = {}
        answers = (extracted_data or {}).get("answers") or []
        for ans in answers:
            q_no, sub_q = parse_question_label(str(ans.get("question_number") or ""))
            key = (q_no, sub_q)
            if key not in mapping:
                mapping[key] = {
                    "question_number": ans.get("question_number") or _format_question_label(q_no, sub_q),
                    "page_numbers": list(ans.get("page_numbers") or []),
                    "content_blocks": list(ans.get("content_blocks") or []),
                    "legibility_notes": ans.get("legibility_notes"),
                }
            else:
                existing = mapping[key]
                for p in ans.get("page_numbers") or []:
                    if p not in existing["page_numbers"]:
                        existing["page_numbers"].append(p)
                existing["content_blocks"].extend(ans.get("content_blocks") or [])
                if ans.get("legibility_notes"):
                    existing["legibility_notes"] = (
                        f"{existing['legibility_notes']}; {ans['legibility_notes']}"
                        if existing.get("legibility_notes")
                        else ans["legibility_notes"]
                    )
        return mapping

    def _lookup_question_headers(self, basket_id: int) -> Dict[Tuple[str, str], str]:
        """Safely fetch optional question text headers from reference chunks without failing."""
        headers: Dict[Tuple[str, str], str] = {}
        if self._vector_store is None:
            return headers
        try:
            chunks = self._vector_store.get_by_filter(
                VectorStore.COLLECTION_REFERENCE_CHUNKS,
                where={"basket_id": basket_id},
            )
            for item in chunks:
                meta = item.get("metadata") or {}
                if meta.get("doc_type") not in (
                    "question_paper",
                    "marking_scheme_answer_key",
                    "marking_scheme",
                    "answer_key",
                ):
                    continue
                q_no = str(meta.get("question_no") or "")
                sub_q = str(meta.get("sub_question") or "").lower()
                if not q_no or q_no == "general":
                    continue
                header = _extract_safe_question_header(item.get("text") or "")
                if header and (q_no, sub_q) not in headers:
                    headers[(q_no, sub_q)] = header
        except Exception as e:
            logger.debug(f"Non-fatal question header lookup skipped for basket={basket_id}: {e}")
        return headers

    def build_question_evaluations(
        self, db: Session, sheet: AnswerSheet
    ) -> List[StudentQuestionEvaluationItem]:
        """Assemble ordered question-wise evaluation items combining digitized answers, AI evals, and teacher overrides."""
        evals = sorted(list(sheet.evaluations or []), key=_question_sort_key)
        digitized_map = self._index_digitized_answers(sheet.extracted_data)
        header_map = self._lookup_question_headers(sheet.basket_id)

        items: List[StudentQuestionEvaluationItem] = []
        for ev in evals:
            q_no = str(ev.question_number or "")
            sub_q = str(ev.sub_question or "")
            q_label = _format_question_label(q_no, sub_q)
            resolved = resolve_effective_evaluation(ev, db=db)
            evidence = resolved["evidence"]
            categories = list(evidence.get("categories") or [])
            step_breakdown = list(ev.step_breakdown or [])

            # Collect what the student answered correctly from scoring units or step breakdown
            correct_pts: List[str] = []
            for cat in categories:
                for u in cat.get("scoring_units") or []:
                    if u.get("is_correct") or float(u.get("marks_awarded") or 0.0) > 0:
                        concept = (u.get("expected_concept") or "").strip()
                        ev_txt = (u.get("student_evidence") or "").strip()
                        if concept and ev_txt:
                            correct_pts.append(f"{concept}: {ev_txt}")
                        elif concept:
                            correct_pts.append(concept)
            if not correct_pts and step_breakdown:
                for step in step_breakdown:
                    if float(step.get("awarded_marks") or 0.0) > 0:
                        crit = (step.get("criterion") or "").strip()
                        if crit:
                            correct_pts.append(crit)
            if not correct_pts and resolved["effective_marks"] >= resolved["max_marks"] and resolved["max_marks"] > 0:
                correct_pts.append("All required rubric points for this question were satisfied.")

            incorrect_pts = [
                str(x).strip() for x in (evidence.get("incorrect_points") or []) if str(x).strip()
            ]
            missing_pts = [
                str(x).strip() for x in (evidence.get("missing_points") or []) if str(x).strip()
            ]
            deduction_reasons = [
                str(x).strip() for x in (evidence.get("deduction_reasons") or []) if str(x).strip()
            ]
            areas_to_improve = [
                str(x).strip() for x in (evidence.get("areas_to_improve") or []) if str(x).strip()
            ]

            override_info: Optional[StudentOverrideInfo] = None
            latest_ov: Optional[TeacherOverride] = resolved["latest_override"]
            if latest_ov is not None:
                override_info = StudentOverrideInfo(
                    original_marks=float(latest_ov.original_marks),
                    overridden_marks=float(latest_ov.overridden_marks),
                    reason=(latest_ov.reason or "").strip() or None,
                    teacher_feedback=(latest_ov.teacher_feedback or "").strip() or None,
                    updated_at=latest_ov.created_at,
                )
                if latest_ov.reason and latest_ov.reason.strip():
                    ov_note = f"Teacher review: {latest_ov.reason.strip()}"
                    if ov_note not in deduction_reasons and resolved["marks_deducted"] > 0:
                        deduction_reasons = [ov_note] + deduction_reasons

            digitized = digitized_map.get((q_no, sub_q.lower()))
            if digitized is None and sub_q:
                digitized = digitized_map.get((q_no, ""))

            q_text = header_map.get((q_no, sub_q.lower())) or header_map.get((q_no, ""))

            items.append(
                StudentQuestionEvaluationItem(
                    evaluation_id=ev.id,
                    question_number=q_no,
                    sub_question=sub_q or None,
                    question_label=q_label,
                    question_text=q_text,
                    digitized_answer=digitized,
                    max_marks=resolved["max_marks"],
                    ai_awarded_marks=resolved["ai_awarded_marks"],
                    awarded_marks=resolved["effective_marks"],
                    marks_deducted=resolved["marks_deducted"],
                    is_overridden=resolved["is_overridden"],
                    override_info=override_info,
                    evaluation_status=resolved["evaluation_status"],
                    categories=categories,
                    step_breakdown=step_breakdown,
                    correct_points=list(dict.fromkeys(correct_pts)),
                    incorrect_points=list(dict.fromkeys(incorrect_pts)),
                    missing_concepts=list(dict.fromkeys(missing_pts)),
                    deduction_reasons=list(dict.fromkeys(deduction_reasons)),
                    areas_to_improve=list(dict.fromkeys(areas_to_improve)),
                    improvement_feedback=resolved["effective_feedback"],
                    ai_feedback=resolved["ai_feedback"],
                )
            )

        return items

    def get_exam_detail(
        self, db: Session, sheet_id: int, student: User
    ) -> StudentExamDetailResponse:
        """Return complete released examination detail for the authenticated student."""
        sheet = self.get_owned_sheet(
            db, sheet_id, student, require_published=True, eager_details=True
        )
        basket = getattr(sheet, "basket", None) or db.query(Basket).filter(Basket.id == sheet.basket_id).first()
        evals = list(sheet.evaluations or [])
        qp_struct = getattr(basket, "question_paper_structure", None) if basket is not None else None
        total_awarded, total_max, official_total, _, has_overrides = compute_sheet_totals(
            evals, db=db, qp_structure=qp_struct
        )
        effective_max = total_max if total_max > 0 else (official_total or 0.0)
        pct = round((total_awarded / effective_max) * 100.0, 2) if effective_max > 0 else 0.0

        questions = self.build_question_evaluations(db, sheet)

        overall_strengths: List[str] = []
        overall_improvements: List[str] = []
        for q in questions:
            if q.max_marks > 0 and q.awarded_marks >= q.max_marks:
                overall_strengths.append(
                    f"Question {q.question_label}: Full marks ({q.awarded_marks}/{q.max_marks})."
                )
            elif q.correct_points:
                overall_strengths.append(
                    f"Question {q.question_label}: {q.correct_points[0]}"
                )

            if q.marks_deducted > 0:
                if q.improvement_feedback:
                    overall_improvements.append(
                        f"Question {q.question_label}: {q.improvement_feedback}"
                    )
                elif q.missing_concepts:
                    overall_improvements.append(
                        f"Question {q.question_label} missing concepts: {', '.join(q.missing_concepts[:2])}"
                    )
                elif q.incorrect_points:
                    overall_improvements.append(
                        f"Question {q.question_label} corrections needed: {', '.join(q.incorrect_points[:2])}"
                    )

        return StudentExamDetailResponse(
            sheet_id=sheet.id,
            basket_id=sheet.basket_id,
            exam_name=basket.name if basket else f"Exam #{sheet.basket_id}",
            subject=basket.subject if basket else None,
            class_name=basket.class_name if basket else None,
            exam_date=sheet.created_at,
            published_at=getattr(sheet, "published_at", None),
            student_name=sheet.student_name or student.name,
            roll_number=sheet.roll_number,
            pdf_url=getattr(sheet, "pdf_url", None),
            total_marks_obtained=total_awarded,
            max_marks=effective_max,
            official_total_marks=official_total,
            percentage=pct,
            questions_evaluated=len(questions),
            has_teacher_overrides=has_overrides,
            overall_strengths=overall_strengths[:8],
            overall_improvements=overall_improvements[:8],
            questions=questions,
        )

    def get_sheet_pdf_bytes(
        self, db: Session, sheet_id: int, student: User
    ) -> Tuple[bytes, str]:
        """
        Securely load the student's PDF bytes via StorageProvider without exposing
        local file paths. Validates ownership and result release status.
        """
        sheet = self.get_owned_sheet(db, sheet_id, student, require_published=True)
        try:
            pdf_bytes = PDFService.read_sheet_pdf(self.storage, sheet)
        except FileNotFoundError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Original answer sheet PDF is currently unavailable.",
            )
        safe_download_name = f"answer_sheet_exam_{sheet.basket_id}_sheet_{sheet.id}.pdf"
        return pdf_bytes, safe_download_name
