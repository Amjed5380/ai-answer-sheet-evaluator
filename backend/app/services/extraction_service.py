import json
import re
import datetime
from pathlib import Path
from typing import Dict, Any, Optional

from app.config import settings
from app.schemas import ExtractionResponse, ExtractionResult, TokenUsage
from app.services.pdf_service import PDFService, PDFValidationError
from app.services.gemini_service import GeminiService
from app.utils.logging_config import logger

class ExtractionService:
    def __init__(self, gemini_service: Optional[GeminiService] = None):
        self.gemini_service = gemini_service or GeminiService()

    def process_pdf(self, pdf_bytes: bytes, filename: str) -> ExtractionResponse:
        """
        Executes end-to-end extraction pipeline:
        1. Validates PDF format, size, and page count
        2. Dispatches whole-document single-pass request to Gemini
        3. Validates structured ExtractionResult schema
        4. Saves extraction output to extracted_results/
        5. Returns structured ExtractionResponse
        """
        # Step 1: Validate PDF
        pdf_meta = PDFService.validate_pdf_bytes(pdf_bytes, filename=filename)

        # Step 2: Send whole PDF to Gemini in single request
        extraction_result, usage, duration, retries = self.gemini_service.extract_from_pdf_bytes(
            pdf_bytes=pdf_bytes,
            filename=filename
        )

        # Update total_pages_processed if model missed it or reported 0
        if extraction_result.student_metadata.total_pages_processed <= 0:
            extraction_result.student_metadata.total_pages_processed = pdf_meta["page_count"]

        # Step 3: Save results locally
        saved_filepath = self._save_extraction_result(
            filename=filename,
            extraction=extraction_result,
            usage=usage,
            duration=duration,
            model=self.gemini_service.model_name
        )

        # Step 4: Construct and return response
        return ExtractionResponse(
            success=True,
            model=self.gemini_service.model_name,
            processing_time_seconds=round(duration, 2),
            usage=usage,
            extraction=extraction_result,
            saved_file=saved_filepath.name if saved_filepath else None,
            warnings=[]
        )

    def _save_extraction_result(
        self,
        filename: str,
        extraction: ExtractionResult,
        usage: TokenUsage,
        duration: float,
        model: str
    ) -> Optional[Path]:
        """
        Saves the validated extraction and execution metadata to extracted_results/
        with a timestamp-based non-colliding filename.
        """
        try:
            settings.ensure_output_dir()
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            # Sanitize filename
            clean_name = re.sub(r'[^a-zA-Z0-9_\-]', '_', Path(filename).stem)
            target_path = settings.OUTPUT_DIR / f"{timestamp}_{clean_name}.json"

            # Avoid collisions if called within same second
            counter = 1
            while target_path.exists():
                target_path = settings.OUTPUT_DIR / f"{timestamp}_{clean_name}_{counter}.json"
                counter += 1

            payload = {
                "saved_at": datetime.datetime.now().isoformat(),
                "original_filename": filename,
                "model": model,
                "processing_time_seconds": round(duration, 2),
                "usage": usage.model_dump(),
                "extraction": extraction.model_dump()
            }

            with open(target_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)

            logger.info(f"Saved extraction result to: {target_path}")
            return target_path
        except Exception as e:
            logger.error(f"Failed to save extraction result locally: {e}")
            return None
