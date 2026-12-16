from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status
from typing import Optional
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import QuickExtraction
from app.schemas import ExtractionResponse, HealthResponse
from app.services.pdf_service import PDFService, PDFValidationError
from app.services.extraction_service import ExtractionService
from app.services.storage_service import upload_pdf_to_supabase
from app.utils.retry import GeminiExtractionError
from app.utils.logging_config import logger

router = APIRouter(prefix="/api", tags=["Extraction"])
extraction_service = ExtractionService()

@router.get("/health", response_model=HealthResponse)
def health_check():
    """
    Returns API health status, configured Gemini model, and configuration state.
    Does not expose the API key.
    """
    is_cfg = extraction_service.gemini_service.is_configured()
    return HealthResponse(
        status="healthy",
        gemini_configured=is_cfg,
        model=settings.GEMINI_MODEL,
        max_pdf_size_mb=settings.MAX_PDF_SIZE_MB
    )

@router.post("/extract", response_model=ExtractionResponse)
async def extract_answer_sheet(
    file: UploadFile = File(...),
    pdf_url: Optional[str] = Form(default=None),
    user_id: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
):
    """
    Accepts one scanned student answer-sheet PDF, uploads/persists its URL in Supabase/PostgreSQL,
    sends the document to Gemini in a single model request, and returns verbatim extracted JSON.
    """
    # Quick content-type or filename check
    filename = file.filename or "uploaded.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file '{filename}' is not a PDF. Only PDF files are supported."
        )

    try:
        clean_pdf_url = PDFService.validate_remote_pdf_url(pdf_url)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    try:
        pdf_bytes = await file.read()
    except Exception as e:
        logger.error(f"Failed to read uploaded file: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to read uploaded file stream."
        )

    try:
        response = extraction_service.process_pdf(pdf_bytes=pdf_bytes, filename=filename)
        if not clean_pdf_url:
            clean_pdf_url = upload_pdf_to_supabase(
                content=pdf_bytes,
                filename=filename,
                category="quick-extractor",
                user_id=user_id or "guest",
            )
        response.pdf_url = clean_pdf_url

        try:
            record = QuickExtraction(
                file_name=filename,
                pdf_url=clean_pdf_url,
                pdf_data=pdf_bytes,
                model=response.model,
                processing_time_seconds=response.processing_time_seconds,
                usage_data=response.usage.model_dump() if response.usage else None,
                extraction_data=response.extraction.model_dump(),
            )
            db.add(record)
            db.commit()
        except Exception as db_err:
            db.rollback()
            logger.debug(f"QuickExtraction DB record save skipped: {db_err}")

        return response
    except PDFValidationError as pve:
        logger.warning(f"PDF validation error for '{filename}': {pve}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(pve)
        )
    except GeminiExtractionError as gee:
        logger.error(f"Gemini extraction error: {gee}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(gee)
        )
    except Exception as e:
        logger.exception(f"Unexpected server error during extraction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing the answer sheet: {str(e)}"
        )
