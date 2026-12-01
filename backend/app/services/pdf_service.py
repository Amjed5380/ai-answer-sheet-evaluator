import io
from pathlib import Path
from typing import Tuple, Dict, Any
import pypdf
from app.config import settings
from app.utils.logging_config import logger

class PDFValidationError(Exception):
    """Raised when PDF validation fails."""
    pass

class PDFService:
    @staticmethod
    def validate_pdf_bytes(pdf_bytes: bytes, filename: str = "document.pdf") -> Dict[str, Any]:
        """
        Validates raw PDF bytes:
        - Checks size does not exceed MAX_PDF_SIZE_MB
        - Checks %PDF- magic bytes header
        - Validates page count with pypdf
        Returns dictionary with metadata (file_size_bytes, page_count, filename).
        """
        size_bytes = len(pdf_bytes)
        max_bytes = settings.MAX_PDF_SIZE_MB * 1024 * 1024
        
        if size_bytes == 0:
            raise PDFValidationError("The uploaded PDF file is empty (0 bytes).")
            
        if size_bytes > max_bytes:
            raise PDFValidationError(
                f"File size ({round(size_bytes / (1024 * 1024), 2)} MB) exceeds "
                f"the configured maximum limit of {settings.MAX_PDF_SIZE_MB} MB."
            )
            
        # Check PDF header magic bytes
        if not pdf_bytes.startswith(b"%PDF-"):
            raise PDFValidationError("Invalid file format. The file does not have a valid PDF header.")
            
        try:
            reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
            page_count = len(reader.pages)
            if page_count == 0:
                raise PDFValidationError("The PDF file contains 0 pages.")
        except Exception as e:
            if isinstance(e, PDFValidationError):
                raise
            raise PDFValidationError(f"Could not parse or validate PDF structure: {str(e)}")
            
        logger.info(f"Validated PDF '{filename}': {page_count} pages, {round(size_bytes / 1024, 1)} KB.")
        return {
            "filename": filename,
            "size_bytes": size_bytes,
            "page_count": page_count,
        }

    @staticmethod
    def validate_pdf_file(file_path: str | Path) -> Dict[str, Any]:
        """
        Validates a PDF file from a local file path.
        """
        path = Path(file_path)
        if not path.is_file():
            raise PDFValidationError(f"File not found: {file_path}")
            
        with open(path, "rb") as f:
            data = f.read()
            
        return PDFService.validate_pdf_bytes(data, filename=path.name)
