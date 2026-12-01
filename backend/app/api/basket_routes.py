from typing import List
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.api.dependencies import require_teacher
from app.database import get_db
from app.models import Basket, ReferenceDocument, User
from app.schemas import (
    BasketCreateRequest,
    BasketResponse,
    BasketUpdateRequest,
    ReferenceDocumentResponse,
)
from app.services.chunking_service import VALID_DOC_TYPES
from app.services.reference_service import ReferenceService
from app.utils.logging_config import logger

router = APIRouter(prefix="/api/baskets", tags=["Teacher Exam Baskets & References"])
reference_service = ReferenceService()


def _get_owned_basket(db: Session, basket_id: int, teacher: User) -> Basket:
    """Fetch a basket and verify the authenticated teacher owns it."""
    basket = db.query(Basket).filter(Basket.id == basket_id).first()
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


def _to_basket_response(basket: Basket) -> BasketResponse:
    return BasketResponse(
        id=basket.id,
        name=basket.name,
        subject=basket.subject,
        class_name=basket.class_name,
        created_by=basket.created_by,
        created_at=basket.created_at,
        reference_count=len(basket.reference_documents or []),
        sheet_count=len(basket.answer_sheets or []),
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
    baskets = (
        db.query(Basket)
        .filter(Basket.created_by == teacher.id)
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
    basket = _get_owned_basket(db, basket_id, teacher)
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
    doc_type: str = Form(..., description="answer_key, marking_scheme, or lecture_notes"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """
    Upload an Answer Key, Marking Scheme, or Lecture Notes file (.pdf, .txt, .md)
    for an exam basket, chunk it structurally, and index it in ChromaDB.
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
