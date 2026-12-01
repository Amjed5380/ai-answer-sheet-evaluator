import os
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse, FileResponse
from typing import List, Dict, Any

from app.config import settings
from app.schemas import ExtractionResponse, HealthResponse
from app.services.pdf_service import PDFValidationError
from app.services.gemini_service import GeminiService
from app.services.extraction_service import ExtractionService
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
async def extract_answer_sheet(file: UploadFile = File(...)):
    """
    Accepts one scanned student answer-sheet PDF, sends the entire document
    to Gemini in a single model request, and returns verbatim extracted JSON.
    """
    # Quick content-type or filename check
    filename = file.filename or "uploaded.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file '{filename}' is not a PDF. Only PDF files are supported."
        )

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

@router.get("/results", response_model=List[Dict[str, Any]])
def list_saved_results():
    """
    Lists previously saved extraction result files from the output directory.
    """
    settings.ensure_output_dir()
    results = []
    for item in sorted(settings.OUTPUT_DIR.glob("*.json"), key=os.path.getmtime, reverse=True):
        results.append({
            "filename": item.name,
            "size_bytes": item.stat().st_size,
            "modified_at": os.path.getmtime(item)
        })
    return results

@router.get("/results/{filename}")
def download_saved_result(filename: str):
    """
    Downloads or views a previously saved extraction JSON file.
    """
    # Prevent directory traversal
    clean_filename = Path(filename).name
    target_path = settings.OUTPUT_DIR / clean_filename
    if not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Saved result '{clean_filename}' was not found."
        )
    return FileResponse(
        path=target_path,
        media_type="application/json",
        filename=clean_filename
    )
