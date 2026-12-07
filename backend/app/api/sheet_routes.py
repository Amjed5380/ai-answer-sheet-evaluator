import json
from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.basket_routes import _get_owned_basket
from app.api.dependencies import require_teacher
from app.database import get_db
from app.models import AnswerSheet, Basket, User
from app.schemas import (
    AnswerSheetDetailResponse,
    AnswerSheetSummaryResponse,
    EvaluationItemResponse,
)
from app.services.evaluation_service import EvaluationService
from app.services.pdf_service import PDFValidationError
from app.utils.logging_config import logger
from app.utils.retry import GeminiExtractionError

router = APIRouter(prefix="/api", tags=["Teacher Answer Sheets & Evaluation"])
evaluation_service = EvaluationService()


def _get_owned_sheet(db: Session, sheet_id: int, teacher: User) -> AnswerSheet:
    """Fetch an AnswerSheet and verify the authenticated teacher owns its parent basket."""
    sheet = db.query(AnswerSheet).filter(AnswerSheet.id == sheet_id).first()
    if sheet is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Answer sheet {sheet_id} not found.",
        )
    basket = db.query(Basket).filter(Basket.id == sheet.basket_id).first()
    if basket is None or basket.created_by != teacher.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you do not own the exam basket for this answer sheet.",
        )
    return sheet


def _to_sheet_summary(sheet: AnswerSheet) -> AnswerSheetSummaryResponse:
    evals = sheet.evaluations or []
    total_awarded = round(sum(float(e.awarded_marks) for e in evals), 2)
    total_max = round(sum(float(e.max_marks) for e in evals), 2)

    official_total: Optional[float] = None
    rubric_warnings: List[str] = []
    for e in evals:
        rv = (e.evidence or {}).get("rubric_verification") or {}
        if rv.get("official_exam_total_marks") and official_total is None:
            official_total = float(rv["official_exam_total_marks"])
        warn = rv.get("discrepancy_warning")
        if warn and warn not in rubric_warnings:
            rubric_warnings.append(warn)

    return AnswerSheetSummaryResponse(
        id=sheet.id,
        basket_id=sheet.basket_id,
        student_id=sheet.student_id,
        student_name=sheet.student_name,
        roll_number=sheet.roll_number,
        pdf_path=sheet.pdf_path,
        status=sheet.status,
        created_at=sheet.created_at,
        total_awarded_marks=total_awarded,
        total_max_marks=total_max,
        evaluated_questions=len(evals),
        official_total_marks=official_total,
        rubric_warnings=rubric_warnings,
    )


def _to_sheet_detail(sheet: AnswerSheet) -> AnswerSheetDetailResponse:
    summary = _to_sheet_summary(sheet)
    eval_items = [EvaluationItemResponse.model_validate(e) for e in (sheet.evaluations or [])]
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
    sheets = (
        db.query(AnswerSheet)
        .filter(AnswerSheet.basket_id == basket_id)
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
    sheet = _get_owned_sheet(db, sheet_id, teacher)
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
        pdf_bytes = evaluation_service.storage.read_file(sheet.pdf_path)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored PDF file could not be found.",
        )
    return Response(content=pdf_bytes, media_type="application/pdf")


@router.post("/sheets/{sheet_id}/digitize", response_model=AnswerSheetDetailResponse)
def digitize_sheet(
    sheet_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Run Phase 1 Gemini single-pass digitization on an uploaded answer sheet."""
    sheet = _get_owned_sheet(db, sheet_id, teacher)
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


def _format_evaluation_error_detail(err_text: str) -> str:
    if "429" in err_text or "rate limit" in err_text.lower() or "rate-limited" in err_text.lower():
        return (
            "Upstream AI rate limit (HTTP 429): both primary and fallback models are temporarily busy. "
            "Wait ~30 seconds or set LLM_FALLBACK_MODEL in .env to a different provider "
            "(e.g. google/gemma-4-31b-it:free)."
        )
    return f"AI evaluation failed: {err_text[:240]}"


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
                    payload = {
                        **ev,
                        "event": "evaluation_failed",
                        "message": _format_evaluation_error_detail(raw_err),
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
