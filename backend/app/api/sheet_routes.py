from datetime import datetime, timezone
import json
from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, defer, joinedload, selectinload

from app.api.basket_routes import _get_owned_basket, compute_basket_release_summary
from app.api.dependencies import require_teacher
from app.database import get_db
from app.models import AnswerSheet, Basket, Evaluation, TeacherOverride, User
from app.schemas import (
    AnswerSheetDetailResponse,
    AnswerSheetSummaryResponse,
    AssignStudentRequest,
    BasketBulkReleaseResponse,
    EvaluationItemResponse,
    TeacherOverrideRequest,
    TeacherOverrideSummary,
)
from app.services.evaluation_service import EvaluationService
from app.services.pdf_service import PDFService, PDFValidationError
from app.services.reference_service import get_basket_reference_status
from app.services.student_service import _question_sort_key, compute_sheet_totals, resolve_effective_evaluation
from app.utils.logging_config import logger
from app.utils.retry import GeminiExtractionError

router = APIRouter(prefix="/api", tags=["Teacher Answer Sheets & Evaluation"])
evaluation_service = EvaluationService()


def _get_owned_sheet(
    db: Session,
    sheet_id: int,
    teacher: User,
    eager_details: bool = False,
) -> AnswerSheet:
    """Fetch an AnswerSheet and verify the authenticated teacher owns its parent basket."""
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
            detail=f"Answer sheet {sheet_id} not found.",
        )
    basket = (
        getattr(sheet, "basket", None) if eager_details else None
    ) or db.query(Basket).filter(Basket.id == sheet.basket_id).first()
    if basket is None or basket.created_by != teacher.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you do not own the exam basket for this answer sheet.",
        )
    return sheet


def _to_sheet_summary(sheet: AnswerSheet) -> AnswerSheetSummaryResponse:
    evals = sheet.evaluations or []
    basket = getattr(sheet, "basket", None)
    qp_struct = getattr(basket, "question_paper_structure", None) if basket is not None else None
    total_awarded, total_max, official_total, rubric_warnings, has_overrides = compute_sheet_totals(
        evals, qp_structure=qp_struct
    )

    return AnswerSheetSummaryResponse(
        id=sheet.id,
        basket_id=sheet.basket_id,
        student_id=sheet.student_id,
        student_name=sheet.student_name,
        roll_number=sheet.roll_number,
        pdf_path=sheet.pdf_path,
        pdf_url=getattr(sheet, "pdf_url", None),
        status=sheet.status,
        is_published=bool(getattr(sheet, "is_published", False)),
        published_at=getattr(sheet, "published_at", None),
        has_teacher_overrides=has_overrides,
        created_at=sheet.created_at,
        total_awarded_marks=total_awarded,
        total_max_marks=total_max,
        evaluated_questions=len(evals),
        official_total_marks=official_total,
        rubric_warnings=rubric_warnings,
    )


def _to_eval_item(ev: Evaluation) -> EvaluationItemResponse:
    resolved = resolve_effective_evaluation(ev)
    latest = resolved["latest_override"]
    return EvaluationItemResponse(
        id=ev.id,
        answer_sheet_id=ev.answer_sheet_id,
        question_number=ev.question_number,
        sub_question=ev.sub_question,
        max_marks=ev.max_marks,
        awarded_marks=ev.awarded_marks,
        effective_awarded_marks=resolved["effective_marks"],
        is_overridden=resolved["is_overridden"],
        latest_override=TeacherOverrideSummary.model_validate(latest) if latest else None,
        step_breakdown=ev.step_breakdown,
        feedback=ev.feedback,
        evidence=ev.evidence,
        confidence=ev.confidence,
        created_at=ev.created_at,
    )


def _to_sheet_detail(sheet: AnswerSheet) -> AnswerSheetDetailResponse:
    summary = _to_sheet_summary(sheet)
    sorted_evals = sorted(list(sheet.evaluations or []), key=_question_sort_key)
    eval_items = [_to_eval_item(e) for e in sorted_evals]
    return AnswerSheetDetailResponse(
        **summary.model_dump(),
        extracted_data=sheet.extracted_data,
        evaluations=eval_items,
    )


@router.post(
    "/baskets/{basket_id}/sheets",
    response_model=AnswerSheetSummaryResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_answer_sheet(
    basket_id: int,
    file: UploadFile = File(...),
    student_id: Optional[int] = Form(default=None),
    student_email: Optional[str] = Form(default=None),
    student_name: Optional[str] = Form(default=None),
    roll_number: Optional[str] = Form(default=None),
    pdf_url: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Upload a student's handwritten PDF answer sheet into an exam basket."""
    _get_owned_basket(db, basket_id, teacher)

    filename = file.filename or "answer_sheet.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted for handwritten answer sheets.",
        )

    pdf_bytes = await file.read()
    try:
        sheet = evaluation_service.upload_answer_sheet(
            db=db,
            basket_id=basket_id,
            filename=filename,
            pdf_bytes=pdf_bytes,
            student_id=student_id,
            student_email=student_email,
            student_name=student_name,
            roll_number=roll_number,
            pdf_url=pdf_url,
        )
    except (PDFValidationError, ValueError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to upload answer sheet into basket={basket_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload answer sheet.",
        )

    return _to_sheet_summary(sheet)


@router.get("/baskets/{basket_id}/sheets", response_model=List[AnswerSheetSummaryResponse])
def list_basket_sheets(
    basket_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """List all uploaded student answer sheets in an exam basket."""
    _get_owned_basket(db, basket_id, teacher)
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
        query.filter(AnswerSheet.basket_id == basket_id)
        .order_by(AnswerSheet.created_at.desc())
        .all()
    )
    return [_to_sheet_summary(s) for s in sheets]


@router.get("/sheets/{sheet_id}", response_model=AnswerSheetDetailResponse)
def get_sheet_detail(
    sheet_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Retrieve full digitized content and question-wise evaluations for an answer sheet."""
    sheet = _get_owned_sheet(db, sheet_id, teacher, eager_details=True)
    return _to_sheet_detail(sheet)


@router.get("/sheets/{sheet_id}/pdf")
def get_sheet_pdf(
    sheet_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Stream the stored answer sheet PDF for authenticated teacher preview."""
    sheet = _get_owned_sheet(db, sheet_id, teacher)
    try:
        pdf_bytes = PDFService.read_sheet_pdf(evaluation_service.storage, sheet)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored PDF file could not be found.",
        )
    return Response(content=pdf_bytes, media_type="application/pdf")


@router.get("/sheets/{sheet_id}/pages/{page_number}")
def render_sheet_page_png(
    sheet_id: int,
    page_number: int,
    dpi: int = Query(default=180, ge=72, le=300),
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Render a single page of an answer sheet PDF as a PNG image for side-by-side comparison."""
    if page_number < 1:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="page_number must be >= 1.")
    sheet = _get_owned_sheet(db, sheet_id, teacher)
    try:
        pdf_bytes = PDFService.read_sheet_pdf(evaluation_service.storage, sheet)
    except FileNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored PDF file could not be found.")
    try:
        png_bytes = PDFService.render_page_image(pdf_bytes, page_number=page_number, dpi=dpi)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    return Response(content=png_bytes, media_type="image/png")


def _require_ready_references(db: Session, basket_id: int, action_label: str) -> None:
    """Enforce mandatory Question Paper + Marking Scheme & Answer Key readiness before digitization or evaluation."""
    ref_status = get_basket_reference_status(db, basket_id)
    if action_label == "digitization" and not ref_status["ready_for_digitization"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=ref_status.get("blocking_reason")
            or "Upload and process both the Question Paper and Marking Scheme & Official Answer Key before digitizing answer sheets.",
        )
    if action_label == "evaluation" and not ref_status["ready_for_evaluation"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=ref_status.get("blocking_reason")
            or "Upload and process both the Question Paper and Marking Scheme & Official Answer Key before evaluating answer sheets.",
        )


@router.post("/sheets/{sheet_id}/digitize", response_model=AnswerSheetDetailResponse)
def digitize_sheet(
    sheet_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Run Phase 1 Gemini single-pass digitization on an uploaded answer sheet."""
    sheet = _get_owned_sheet(db, sheet_id, teacher)
    _require_ready_references(db, sheet.basket_id, "digitization")
    try:
        updated = evaluation_service.digitize_answer_sheet(db, sheet)
    except GeminiExtractionError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))
    except Exception as e:
        logger.error(f"Digitization failed for sheet={sheet_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Digitization failed. Please check Gemini API configuration and try again.",
        )
    return _to_sheet_detail(updated)


@router.post("/sheets/{sheet_id}/digitize/stream")
def digitize_sheet_stream(
    sheet_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """
    Stream live question-by-question extracted answers over Server-Sent Events (`text/event-stream`)
    while Gemini digitizes the uploaded answer sheet PDF, ending with a `done` event containing the full sheet.
    """
    sheet = _get_owned_sheet(db, sheet_id, teacher)
    _require_ready_references(db, sheet.basket_id, "digitization")

    def event_stream():
        try:
            for ev in evaluation_service.digitize_answer_sheet_stream(db=db, sheet=sheet):
                if ev.get("event") == "digitization_completed":
                    payload = {
                        "event": "done",
                        "sheet_id": ev["sheet_id"],
                        "status": ev["status"],
                        "total_questions": ev.get("total_questions", 0),
                        "message": ev.get("message", "Digitization complete."),
                        "sheet": _to_sheet_detail(ev["sheet"]).model_dump(mode="json"),
                    }
                else:
                    payload = ev
                yield f"data: {json.dumps(payload, default=str)}\n\n"
        except Exception as e:
            err_text = str(e)
            logger.error(f"Streaming digitization failed for sheet={sheet_id}: {err_text}")
            err_payload = {
                "event": "digitization_failed",
                "message": (
                    err_text
                    if isinstance(e, GeminiExtractionError)
                    else "Digitization failed. Please check Gemini API configuration and try again."
                ),
            }
            yield f"data: {json.dumps(err_payload)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _format_evaluation_error_detail(err_text: str) -> str:
    """Return a clear, user-friendly evaluation error message without exposing raw provider dumps."""
    low = (err_text or "").lower()
    if "429" in low or "rate limit" in low or "rate-limited" in low:
        return (
            "AI provider rate limit reached (HTTP 429). Please wait a few seconds and retry evaluation."
        )
    if "503" in low or "unavailable" in low or "overloaded" in low:
        return (
            "AI provider is temporarily unavailable. Please wait a moment and retry evaluation."
        )
    if "timed out" in low or "timeout" in low or "apitimeouterror" in low:
        return (
            "Primary model took longer than expected and the fallback model could not finish in time. Evaluation failed — please retry."
        )
    if "401" in low or "403" in low or "api key" in low or "unauthorized" in low:
        return (
            "AI provider authentication or permission error. Please verify backend API configuration."
        )
    return "Evaluation failed across primary and fallback AI models. Please retry evaluation."


@router.post("/sheets/{sheet_id}/evaluate", response_model=AnswerSheetDetailResponse)
def evaluate_sheet(
    sheet_id: int,
    default_max_marks: float = Query(default=10.0, gt=0.0, le=100.0),
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """
    Evaluate an answer sheet question-by-question using exam-specific references
    (marking scheme, answer key, lecture notes) and LLMProvider with fallback.
    Automatically digitizes first if the sheet has not been extracted yet.
    """
    sheet = _get_owned_sheet(db, sheet_id, teacher)
    _require_ready_references(db, sheet.basket_id, "evaluation")
    try:
        updated = evaluation_service.evaluate_answer_sheet(
            db=db, sheet=sheet, default_max_marks=default_max_marks
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except GeminiExtractionError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))
    except Exception as e:
        err_text = str(e)
        logger.error(f"Evaluation failed for sheet={sheet_id}: {err_text}")
        if "429" in err_text or "rate limit" in err_text.lower() or "rate-limited" in err_text.lower():
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=_format_evaluation_error_detail(err_text),
            )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=_format_evaluation_error_detail(err_text),
        )
    return _to_sheet_detail(updated)


@router.post("/sheets/{sheet_id}/evaluate/stream")
def evaluate_sheet_stream(
    sheet_id: int,
    default_max_marks: float = Query(default=10.0, gt=0.0, le=100.0),
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """
    Stream live question-wise evaluation progress, validated question results,
    and final summary via Server-Sent Events (`text/event-stream`).
    """
    sheet = _get_owned_sheet(db, sheet_id, teacher)
    _require_ready_references(db, sheet.basket_id, "evaluation")

    def event_stream():
        try:
            for ev in evaluation_service.evaluate_answer_sheet_stream(
                db=db, sheet=sheet, default_max_marks=default_max_marks
            ):
                ev_type = ev.get("event")
                if ev_type in ("evaluation_completed", "completed"):
                    payload = {
                        **ev,
                        "event": "evaluation_completed",
                        "sheet": _to_sheet_detail(ev["sheet"]).model_dump(mode="json"),
                    }
                elif ev_type == "evaluation_failed":
                    raw_err = ev.get("error") or ev.get("message") or "Evaluation failed."
                    safe_msg = _format_evaluation_error_detail(raw_err)
                    payload = {
                        **ev,
                        "event": "evaluation_failed",
                        "error": safe_msg,
                        "message": safe_msg,
                    }
                else:
                    payload = ev
                yield f"data: {json.dumps(payload, default=str)}\n\n"
        except Exception as e:
            err_text = str(e)
            logger.error(f"Streaming evaluation failed for sheet={sheet_id}: {err_text}")
            error_payload = {
                "event": "evaluation_failed",
                "message": _format_evaluation_error_detail(err_text),
                "preserved_sheet": True,
            }
            yield f"data: {json.dumps(error_payload)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/sheets/{sheet_id}/publish", response_model=AnswerSheetDetailResponse)
def publish_sheet_results(
    sheet_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Explicitly release evaluated answer sheet results so the assigned student can view them."""
    sheet = _get_owned_sheet(db, sheet_id, teacher)
    evals = list(sheet.evaluations or [])
    if sheet.status not in ("evaluated", "reviewed") or len(evals) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only evaluated answer sheets with question evaluations can be released to students.",
        )
    if sheet.student_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please assign a registered student account to this answer sheet before releasing results.",
        )
    sheet.is_published = True
    sheet.published_at = datetime.now(timezone.utc)
    if sheet.status == "evaluated":
        sheet.status = "reviewed"
    db.commit()
    db.refresh(sheet)
    logger.info(f"Teacher {teacher.id} released results for sheet_id={sheet_id} to student_id={sheet.student_id}.")
    return _to_sheet_detail(sheet)


@router.post("/sheets/{sheet_id}/unpublish", response_model=AnswerSheetDetailResponse)
def unpublish_sheet_results(
    sheet_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Withdraw student access to an answer sheet's results."""
    sheet = _get_owned_sheet(db, sheet_id, teacher)
    sheet.is_published = False
    sheet.published_at = None
    db.commit()
    db.refresh(sheet)
    logger.info(f"Teacher {teacher.id} unpublished results for sheet_id={sheet_id}.")
    return _to_sheet_detail(sheet)


@router.patch("/sheets/{sheet_id}/assign-student", response_model=AnswerSheetSummaryResponse)
def assign_student_to_sheet(
    sheet_id: int,
    payload: AssignStudentRequest,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Link or update the registered student account associated with an answer sheet."""
    sheet = _get_owned_sheet(db, sheet_id, teacher)
    resolved_student: Optional[User] = None
    if payload.student_id is not None:
        resolved_student = (
            db.query(User).filter(User.id == payload.student_id, User.role == "student").first()
        )
        if resolved_student is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Student account {payload.student_id} not found.",
            )
    elif payload.student_email and payload.student_email.strip():
        norm_email = payload.student_email.strip().lower()
        resolved_student = (
            db.query(User).filter(User.email == norm_email, User.role == "student").first()
        )
        if resolved_student is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No registered student account found with email '{norm_email}'.",
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide student_id or student_email.",
        )

    sheet.student_id = resolved_student.id
    if not sheet.student_name:
        sheet.student_name = resolved_student.name
    db.commit()
    db.refresh(sheet)
    logger.info(f"Teacher {teacher.id} assigned sheet_id={sheet_id} to student_id={resolved_student.id}.")
    return _to_sheet_summary(sheet)


@router.post("/evaluations/{evaluation_id}/override", response_model=EvaluationItemResponse)
def override_question_evaluation(
    evaluation_id: int,
    payload: TeacherOverrideRequest,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """
    Record a teacher mark override and optional feedback for a question evaluation.
    Preserves the original AI evaluation record and full TeacherOverride history.
    """
    ev = db.query(Evaluation).filter(Evaluation.id == evaluation_id).first()
    if ev is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation {evaluation_id} not found.",
        )
    sheet = _get_owned_sheet(db, ev.answer_sheet_id, teacher)

    if payload.overridden_marks > float(ev.max_marks):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Overridden marks ({payload.overridden_marks}) cannot exceed max marks ({ev.max_marks}).",
        )

    override = TeacherOverride(
        evaluation_id=ev.id,
        teacher_id=teacher.id,
        original_marks=float(ev.awarded_marks),
        overridden_marks=round(float(payload.overridden_marks), 2),
        reason=(payload.reason or "").strip() or None,
        teacher_feedback=(payload.teacher_feedback or "").strip() or None,
    )
    db.add(override)
    sheet.status = "reviewed"
    db.commit()
    db.refresh(ev)
    if getattr(ev, "overrides", None) is not None and override not in ev.overrides:
        ev.overrides.append(override)
    logger.info(
        f"Teacher {teacher.id} overrode evaluation_id={ev.id} "
        f"({ev.awarded_marks} -> {override.overridden_marks}/{ev.max_marks})."
    )
    return _to_eval_item(ev)


@router.post("/baskets/{basket_id}/release", response_model=BasketBulkReleaseResponse)
def bulk_release_basket_results(
    basket_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """
    Atomically release all eligible evaluated answer sheets in an exam basket to their linked students.
    Prevents partial releases, excludes incomplete/failed/unlinked sheets, and guards against duplicate releases.
    """
    basket = _get_owned_basket(db, basket_id, teacher)
    sheets = (
        db.query(AnswerSheet)
        .filter(AnswerSheet.basket_id == basket.id)
        .order_by(AnswerSheet.id.asc())
        .all()
    )
    if not sheets:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No answer sheets found in this exam to release.",
        )

    eligible_to_release: List[AnswerSheet] = []
    already_published = 0
    incomplete_count = 0
    unlinked_count = 0

    for sh in sheets:
        has_evals = bool(sh.evaluations and len(sh.evaluations) > 0)
        if sh.status not in ("evaluated", "reviewed") or not has_evals:
            incomplete_count += 1
            continue
        if sh.student_id is None:
            unlinked_count += 1
            continue
        if sh.is_published:
            already_published += 1
            continue
        eligible_to_release.append(sh)

    if not eligible_to_release:
        if already_published > 0 and incomplete_count == 0 and unlinked_count == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="All eligible evaluated results for this exam are already released.",
            )
        if already_published > 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"No additional evaluated sheets ready for release "
                    f"({already_published} already released, {incomplete_count} incomplete/failed, {unlinked_count} unlinked)."
                ),
            )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"No eligible evaluated sheets are ready for release "
                f"({incomplete_count} incomplete/not evaluated, {unlinked_count} missing registered student link)."
            ),
        )

    released_ids: List[int] = []
    now_utc = datetime.now(timezone.utc)
    try:
        for sh in eligible_to_release:
            sh.is_published = True
            sh.published_at = now_utc
            if sh.status == "evaluated":
                sh.status = "reviewed"
            released_ids.append(sh.id)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.error(f"Atomic bulk release failed for basket={basket_id}: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Bulk release transaction failed; zero sheets were modified.",
        )

    db.refresh(basket)
    summary = compute_basket_release_summary(basket)
    logger.info(
        f"Teacher {teacher.id} bulk-released {len(released_ids)} sheet(s) in basket={basket_id}."
    )
    return BasketBulkReleaseResponse(
        basket_id=basket.id,
        action="released",
        release_status=summary["release_status"],
        released_count=len(released_ids),
        already_released_count=already_published,
        unpublished_count=0,
        skipped_incomplete_count=incomplete_count,
        skipped_unlinked_count=unlinked_count,
        message=f"Successfully released {len(released_ids)} student result(s).",
    )


@router.post("/baskets/{basket_id}/unpublish", response_model=BasketBulkReleaseResponse)
def bulk_unpublish_basket_results(
    basket_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Withdraw student result visibility across all published sheets in an exam basket atomically."""
    basket = _get_owned_basket(db, basket_id, teacher)
    published_sheets = (
        db.query(AnswerSheet)
        .filter(AnswerSheet.basket_id == basket.id, AnswerSheet.is_published == True)
        .all()
    )
    if not published_sheets:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No released results exist in this exam to withdraw.",
        )

    withdrawn_ids: List[int] = []
    try:
        for sh in published_sheets:
            sh.is_published = False
            sh.published_at = None
            withdrawn_ids.append(sh.id)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.error(f"Atomic bulk unpublish failed for basket={basket_id}: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to withdraw exam results cleanly.",
        )

    db.refresh(basket)
    summary = compute_basket_release_summary(basket)
    logger.info(f"Teacher {teacher.id} withdrew {len(withdrawn_ids)} released sheet(s) in basket={basket_id}.")
    return BasketBulkReleaseResponse(
        basket_id=basket.id,
        action="unpublished",
        release_status=summary["release_status"],
        released_count=0,
        already_released_count=0,
        unpublished_count=len(withdrawn_ids),
        skipped_incomplete_count=summary["incomplete_sheet_count"],
        skipped_unlinked_count=summary["unlinked_sheet_count"],
        message=f"Withdrew student access for {len(withdrawn_ids)} result(s).",
    )


@router.delete("/sheets/{sheet_id}")
def delete_sheet(
    sheet_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Delete an answer sheet and its associated evaluations and PDF file."""
    sheet = _get_owned_sheet(db, sheet_id, teacher)
    evaluation_service.delete_answer_sheet(db, sheet)
    return {"message": f"Answer sheet {sheet_id} deleted successfully."}
