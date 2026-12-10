import json
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.dependencies import require_student
from app.database import get_db
from app.models import User
from app.schemas import (
    StudentDashboardResponse,
    StudentExamDetailResponse,
    StudentExamItem,
    StudentQuestionEvaluationItem,
    TutorChatHistoryResponse,
    TutorChatReplyResponse,
    TutorChatRequest,
)
from app.services.student_service import StudentService
from app.services.tutor_service import TutorService

router = APIRouter(prefix="/api/student", tags=["Student Portal"])
student_service = StudentService()
tutor_service = TutorService(student_service=student_service)


@router.get("/dashboard", response_model=StudentDashboardResponse)
def get_student_dashboard(
    db: Session = Depends(get_db),
    student: User = Depends(require_student),
):
    """
    Return the authenticated student's profile, overall academic performance summary,
    and list of associated examinations (hiding unreleased marks/feedback).
    """
    return student_service.get_dashboard(db, student)


@router.get("/exams", response_model=List[StudentExamItem])
def list_student_exams(
    db: Session = Depends(get_db),
    student: User = Depends(require_student),
):
    """List all examinations associated with the authenticated student."""
    return student_service.list_student_exams(db, student)


@router.get("/exams/{sheet_id}", response_model=StudentExamDetailResponse)
def get_student_exam_detail(
    sheet_id: int,
    db: Session = Depends(get_db),
    student: User = Depends(require_student),
):
    """
    Return full released examination result, overall strengths/improvements,
    digitized answers, and question-wise evaluations (reflecting teacher overrides).
    """
    return student_service.get_exam_detail(db, sheet_id, student)


@router.get("/exams/{sheet_id}/questions", response_model=List[StudentQuestionEvaluationItem])
def get_student_exam_questions(
    sheet_id: int,
    db: Session = Depends(get_db),
    student: User = Depends(require_student),
):
    """Return ordered question-wise evaluation feedback and digitized answers for a released exam."""
    sheet = student_service.get_owned_sheet(db, sheet_id, student, require_published=True)
    return student_service.build_question_evaluations(db, sheet)


@router.get("/exams/{sheet_id}/pdf")
def get_student_exam_pdf(
    sheet_id: int,
    download: bool = Query(default=False),
    db: Session = Depends(get_db),
    student: User = Depends(require_student),
):
    """
    Stream or download the authenticated student's original handwritten PDF.
    Enforces student ownership and result publication without exposing server paths.
    """
    pdf_bytes, safe_filename = student_service.get_sheet_pdf_bytes(db, sheet_id, student)
    disposition = f'attachment; filename="{safe_filename}"' if download else f'inline; filename="{safe_filename}"'
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": disposition},
    )


@router.get("/exams/{sheet_id}/chat", response_model=TutorChatHistoryResponse)
def get_tutor_chat_history(
    sheet_id: int,
    db: Session = Depends(get_db),
    student: User = Depends(require_student),
):
    """Retrieve examination-specific AI tutor conversation history for the authenticated student."""
    return tutor_service.get_history(db, sheet_id, student)


@router.post("/exams/{sheet_id}/chat", response_model=TutorChatReplyResponse)
def send_tutor_chat_message(
    sheet_id: int,
    payload: TutorChatRequest,
    db: Session = Depends(get_db),
    student: User = Depends(require_student),
):
    """Submit a question to the exam-specific RAG AI Tutor."""
    try:
        return tutor_service.ask_tutor(
            db=db,
            sheet_id=sheet_id,
            student=student,
            message=payload.message,
            question_label=payload.question_label,
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))


@router.post("/exams/{sheet_id}/chat/stream")
def send_tutor_chat_message_stream(
    sheet_id: int,
    payload: TutorChatRequest,
    db: Session = Depends(get_db),
    student: User = Depends(require_student),
):
    """Stream ExamBuddy search status, token deltas, and final persisted turn via SSE."""
    student_service.get_owned_sheet(db, sheet_id, student, require_published=True)

    def event_stream():
        try:
            for ev in tutor_service.ask_tutor_stream(
                db=db,
                sheet_id=sheet_id,
                student=student,
                message=payload.message,
                question_label=payload.question_label,
            ):
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        except (ValueError, RuntimeError) as e:
            yield f"data: {json.dumps({'event': 'error', 'message': str(e)})}\n\n"
        except Exception:
            yield (
                f"data: {json.dumps({'event': 'error', 'message': 'ExamBuddy could not respond right now. Please try again in a moment.'})}\n\n"
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.delete("/exams/{sheet_id}/chat")
def reset_tutor_chat_history(
    sheet_id: int,
    db: Session = Depends(get_db),
    student: User = Depends(require_student),
):
    """Clear conversation history for this student and examination."""
    deleted = tutor_service.reset_history(db, sheet_id, student)
    return {"message": "Conversation history cleared.", "deleted_count": deleted}
