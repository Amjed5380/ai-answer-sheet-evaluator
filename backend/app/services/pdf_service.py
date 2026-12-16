import io
from pathlib import Path
from typing import Dict, Any, Optional, List
import httpx
import pymupdf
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

    @staticmethod
    def render_page_image(
        pdf_bytes: bytes,
        page_number: int,
        dpi: int = 220,
        crop_bbox: Optional[List[int]] = None,
    ) -> bytes:
        """
        Render a single 1-based PDF page (or normalized [ymin, xmin, ymax, xmax] 0-1000 crop)
        to high-clarity PNG bytes for targeted table or diagram re-extraction.
        """
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            if page_number < 1 or page_number > len(doc):
                raise PDFValidationError(f"Page number {page_number} out of range (1..{len(doc)}).")
            page = doc[page_number - 1]
            clip = None
            if crop_bbox and len(crop_bbox) == 4:
                rect = page.rect
                ymin, xmin, ymax, xmax = [max(0, min(1000, int(v))) for v in crop_bbox]
                if xmax > xmin and ymax > ymin:
                    clip = pymupdf.Rect(
                        rect.width * (xmin / 1000.0),
                        rect.height * (ymin / 1000.0),
                        rect.width * (xmax / 1000.0),
                        rect.height * (ymax / 1000.0),
                    )
            pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
            return pix.tobytes("png")
        finally:
            doc.close()

    @staticmethod
    def read_pdf_with_fallback(
        storage: Any,
        pdf_path: Optional[str],
        pdf_url: Optional[str] = None,
    ) -> bytes:
        """Read PDF bytes from local StorageProvider first, falling back to remote pdf_url."""
        if pdf_path:
            try:
                return storage.read_file(pdf_path)
            except FileNotFoundError:
                if not pdf_url:
                    raise

        clean_url = (pdf_url or "").strip()
        if clean_url.startswith(("http://", "https://")):
            try:
                response = httpx.get(clean_url, timeout=20.0, follow_redirects=True)
                if response.status_code == 200 and response.content:
                    return response.content
                logger.warning(
                    f"Remote PDF fallback HTTP {response.status_code} for url={clean_url[:120]}"
                )
            except Exception as exc:
                logger.warning(f"Remote PDF fallback failed for url={clean_url[:120]}: {exc}")

        raise FileNotFoundError("Stored PDF file could not be loaded locally or from pdf_url.")
