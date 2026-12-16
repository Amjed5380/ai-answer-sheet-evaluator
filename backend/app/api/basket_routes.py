from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response
from sqlalchemy.orm import Session, defer, selectinload

from app.api.dependencies import require_teacher
from app.database import get_db
from app.models import AnswerSheet, Basket, ReferenceDocument, User
from app.schemas import (
    BasketCreateRequest,
    BasketResponse,
    BasketUpdateRequest,
    ReferenceDocumentResponse,
)
from app.services.chunking_service import (
    VALID_DOC_TYPES,
    is_notes_doc,
    is_question_paper_doc,
    is_scheme_or_key_doc,
)
from app.services.pdf_service import PDFService
from app.services.reference_service import ReferenceService
from app.utils.logging_config import logger

router = APIRouter(prefix="/api/baskets", tags=["Teacher Exam Baskets & References"])
reference_service = ReferenceService()


def _basket_summary_options():
    return (
        selectinload(Basket.reference_documents).defer(ReferenceDocument.structured_data),
        selectinload(Basket.answer_sheets)
        .defer(AnswerSheet.extracted_data)
        .selectinload(AnswerSheet.evaluations),
    )


def _get_owned_basket(
    db: Session,
    basket_id: int,
    teacher: User,
    eager_summary: bool = False,
) -> Basket:
    """Fetch a basket and verify the authenticated teacher owns it."""
    query = db.query(Basket)
    if eager_summary and hasattr(query, "options"):
        query = query.options(*_basket_summary_options())
    basket = query.filter(Basket.id == basket_id).first()
    if basket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Exam basket {basket_id} not found.",
        )
    if basket.created_by != teacher.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you do not own this exam basket.",
        )
    return basket


def compute_basket_release_summary(basket: Basket) -> dict:
    sheets = list(basket.answer_sheets or [])
    eligible = [
        s
        for s in sheets
        if s.status in ("evaluated", "reviewed")
        and len(list(s.evaluations or [])) > 0
        and s.student_id is not None
    ]
    published = [s for s in eligible if bool(getattr(s, "is_published", False))]
    pending_release = [s for s in eligible if not bool(getattr(s, "is_published", False))]
    incomplete = [
        s
        for s in sheets
        if s.status not in ("evaluated", "reviewed") or len(list(s.evaluations or [])) == 0
    ]
    unlinked = [
        s
        for s in sheets
        if s.status in ("evaluated", "reviewed")
        and len(list(s.evaluations or [])) > 0
        and s.student_id is None
    ]
    if not eligible:
        release_status = "draft"
    elif len(published) > 0 and len(pending_release) == 0:
        release_status = "released"
    else:
        release_status = "ready_to_release"

    return {
        "release_status": release_status,
        "ready_to_release_count": len(pending_release),
        "published_sheet_count": len(published),
        "incomplete_sheet_count": len(incomplete),
        "unlinked_sheet_count": len(unlinked),
    }


def _to_basket_response(basket: Basket) -> BasketResponse:
    refs = list(basket.reference_documents or [])
    qp_status = getattr(basket, "question_paper_status", None) or "pending"
    qp_struct = getattr(basket, "question_paper_structure", None)
    has_qp = bool(
        qp_status == "processed"
        and qp_struct
        and any(is_question_paper_doc(r.doc_type) and getattr(r, "processing_status", "processed") == "processed" for r in refs)
    )
    has_scheme_key = any(
        is_scheme_or_key_doc(r.doc_type) and getattr(r, "processing_status", "processed") == "processed"
        for r in refs
    )
    has_notes = any(is_notes_doc(r.doc_type) for r in refs)
    rel = compute_basket_release_summary(basket)

    return BasketResponse(
        id=basket.id,
        name=basket.name,
        subject=basket.subject,
        class_name=basket.class_name,
        created_by=basket.created_by,
        created_at=basket.created_at,
        reference_count=len(refs),
        sheet_count=len(basket.answer_sheets or []),
        has_question_paper=has_qp,
        has_marking_scheme_answer_key=has_scheme_key,
        has_additional_notes=has_notes,
        question_paper_status=qp_status,
        question_paper_error=getattr(basket, "question_paper_error", None),
        question_paper_url=getattr(basket, "question_paper_url", None),
        rubric_url=getattr(basket, "rubric_url", None),
        question_paper_structure=qp_struct,
        release_status=rel["release_status"],
        ready_to_release_count=rel["ready_to_release_count"],
        published_sheet_count=rel["published_sheet_count"],
        incomplete_sheet_count=rel["incomplete_sheet_count"],
        unlinked_sheet_count=rel["unlinked_sheet_count"],
    )


@router.post("", response_model=BasketResponse, status_code=status.HTTP_201_CREATED)
def create_basket(
    payload: BasketCreateRequest,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Create a new exam basket owned by the logged-in teacher."""
    basket = Basket(
        name=payload.name,
        subject=payload.subject,
        class_name=payload.class_name,
        created_by=teacher.id,
    )
    db.add(basket)
    db.commit()
    db.refresh(basket)
    logger.info(f"Teacher {teacher.id} created basket id={basket.id} ('{basket.name}').")
    return _to_basket_response(basket)


@router.get("", response_model=List[BasketResponse])
def list_baskets(
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """List all exam baskets created by the logged-in teacher."""
    query = db.query(Basket)
    if hasattr(query, "options"):
        query = query.options(*_basket_summary_options())
    baskets = (
        query.filter(Basket.created_by == teacher.id)
        .order_by(Basket.created_at.desc())
        .all()
    )
    return [_to_basket_response(b) for b in baskets]


@router.get("/{basket_id}", response_model=BasketResponse)
def get_basket(
    basket_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Get details of a specific exam basket."""
    basket = _get_owned_basket(db, basket_id, teacher, eager_summary=True)
    return _to_basket_response(basket)


@router.patch("/{basket_id}", response_model=BasketResponse)
def update_basket(
    basket_id: int,
    payload: BasketUpdateRequest,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Update exam basket details."""
    basket = _get_owned_basket(db, basket_id, teacher)
    if payload.name is not None:
        basket.name = payload.name.strip()
    if payload.subject is not None:
        basket.subject = payload.subject.strip()
    if payload.class_name is not None:
        basket.class_name = payload.class_name.strip() or None

    db.commit()
    db.refresh(basket)
    return _to_basket_response(basket)


@router.delete("/{basket_id}")
def delete_basket(
    basket_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Delete an exam basket along with its reference files and Chroma vectors."""
    basket = _get_owned_basket(db, basket_id, teacher)
    reference_service.cleanup_basket_assets(basket)
    db.delete(basket)
    db.commit()
    logger.info(f"Teacher {teacher.id} deleted basket id={basket_id}.")
    return {"message": f"Exam basket {basket_id} deleted successfully."}


@router.post(
    "/{basket_id}/references",
    response_model=ReferenceDocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_reference_document(
    basket_id: int,
    doc_type: str = Form(
        ...,
        description="question_paper, marking_scheme_answer_key, or additional_notes (legacy aliases also accepted)",
    ),
    file: UploadFile = File(...),
    file_url: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """
    Upload a Question Paper, Combined Marking Scheme & Official Answer Key, or Additional Notes
    (.pdf, .txt, .md) for an exam basket, process/structure it, and index it in ChromaDB.
    """
    _get_owned_basket(db, basket_id, teacher)

    if doc_type not in VALID_DOC_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid doc_type '{doc_type}'. Must be one of: {', '.join(sorted(VALID_DOC_TYPES))}.",
        )

    filename = file.filename or "reference.pdf"
    content = await file.read()

    try:
        ref_doc, chunk_count = reference_service.ingest_reference(
            db=db,
            basket_id=basket_id,
            doc_type=doc_type,
            filename=filename,
            content=content,
            file_url=file_url,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error ingesting reference '{filename}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process and index reference document.",
        )

    resp = ReferenceDocumentResponse.model_validate(ref_doc)
    resp.chunks_indexed = chunk_count
    return resp


@router.get("/{basket_id}/references", response_model=List[ReferenceDocumentResponse])
def list_reference_documents(
    basket_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """List all uploaded reference documents for an exam basket."""
    _get_owned_basket(db, basket_id, teacher)
    docs = (
        db.query(ReferenceDocument)
        .filter(ReferenceDocument.basket_id == basket_id)
        .order_by(ReferenceDocument.uploaded_at.desc())
        .all()
    )
    return [ReferenceDocumentResponse.model_validate(d) for d in docs]


@router.delete("/{basket_id}/references/{doc_id}")
def delete_reference_document(
    basket_id: int,
    doc_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Delete a reference document from PostgreSQL, disk storage, and ChromaDB."""
    _get_owned_basket(db, basket_id, teacher)
    ref_doc = (
        db.query(ReferenceDocument)
        .filter(ReferenceDocument.id == doc_id, ReferenceDocument.basket_id == basket_id)
        .first()
    )
    if ref_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Reference document {doc_id} not found in basket {basket_id}.",
        )
    reference_service.delete_reference(db, ref_doc)
    return {"message": f"Reference document {doc_id} deleted successfully."}


@router.get("/{basket_id}/references/{doc_id}/pdf")
def get_reference_document_pdf(
    basket_id: int,
    doc_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Fallback endpoint serving stored reference PDF bytes when legacy record has no public cloud file_url."""
    _get_owned_basket(db, basket_id, teacher)
    ref_doc = (
        db.query(ReferenceDocument)
        .filter(ReferenceDocument.id == doc_id, ReferenceDocument.basket_id == basket_id)
        .first()
    )
    if ref_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Reference document {doc_id} not found in basket {basket_id}.",
        )
    try:
        raw_bytes = PDFService.read_reference_bytes(reference_service.storage, ref_doc)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored reference file could not be found.",
        )
    media_type = "application/pdf" if (ref_doc.file_name or "").lower().endswith(".pdf") else "text/plain"
    return Response(content=raw_bytes, media_type=media_type)
