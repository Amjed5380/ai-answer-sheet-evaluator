import io
import json
import tempfile
import os
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
from google import genai
from google.genai import types
from google.genai.errors import APIError

from app.config import settings
from app.schemas import ExtractionResult, TokenUsage
from app.prompts.extraction_prompt import EXACT_SYSTEM_INSTRUCTION, ADDITIONAL_EXTRACTION_GUIDELINES
from app.utils.logging_config import logger, log_api_metrics
from app.utils.retry import execute_with_retry, GeminiExtractionError

class GeminiService:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model_name = model or settings.GEMINI_MODEL
        
        if not self.api_key:
            logger.warning("GEMINI_API_KEY is not set. API calls will fail until configured.")
            self.client = None
        else:
            self.client = genai.Client(api_key=self.api_key)

    def is_configured(self) -> bool:
        return bool(self.api_key and self.client is not None)

    def extract_from_pdf_bytes(
        self,
        pdf_bytes: bytes,
        filename: str = "answersheet.pdf"
    ) -> Tuple[ExtractionResult, TokenUsage, float, int]:
        """
        Sends the complete PDF to Gemini in a SINGLE model request.
        Strategy:
        - If size < 20MB: send inline PDF bytes via types.Part.from_bytes.
        - If size >= 20MB: upload via client.files.upload(), reference file, then delete in finally.
        Returns: (ExtractionResult, TokenUsage, processing_time_seconds, retry_count)
        """
        import time
        if not self.is_configured():
            raise GeminiExtractionError(
                "Gemini API is not configured. Please set GEMINI_API_KEY in your .env file."
            )

        start_time = time.time()
        file_size = len(pdf_bytes)
        uploaded_file = None
        use_files_api = file_size >= settings.INLINE_BYTES_THRESHOLD_BYTES

        try:
            # Prepare contents
            prompt_text = (
                f"{ADDITIONAL_EXTRACTION_GUIDELINES}\n\n"
                f"Please transcribe and digitize the attached student answer sheet '{filename}' "
                f"completely and verbatim question-by-question according to the forensic rules."
            )
            prompt_part = types.Part.from_text(text=prompt_text)

            if use_files_api:
                logger.info(f"File size {file_size / (1024*1024):.1f}MB >= 20MB. Using Gemini Files API for upload...")
                # Write to a secure temporary file to upload via Files API
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                    tmp_file.write(pdf_bytes)
                    tmp_path = tmp_file.name

                try:
                    uploaded_file = self.client.files.upload(
                        file=tmp_path,
                        mime_type="application/pdf",
                    )
                    content_parts = [uploaded_file, prompt_part]
                    logger.info(f"Uploaded file to Gemini Files API: {uploaded_file.name}")
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
            else:
                logger.info(f"File size {file_size / 1024:.1f}KB < 20MB. Using inline PDF bytes for single-pass request.")
                pdf_part = types.Part.from_bytes(
                    data=pdf_bytes,
                    mime_type="application/pdf",
                )
                content_parts = [pdf_part, prompt_part]

            # Configure Generation Request: Temperature 0.0, Structured Output
            config = types.GenerateContentConfig(
                system_instruction=EXACT_SYSTEM_INSTRUCTION,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=ExtractionResult,
            )

            # Function executed with retry backoff
            def _call_gemini():
                return self.client.models.generate_content(
                    model=self.model_name,
                    contents=content_parts,
                    config=config,
                )

            logger.info(f"Dispatching single-pass extraction request to model '{self.model_name}'...")
            response, retries = execute_with_retry(_call_gemini, operation_name="Gemini PDF Extraction")

            duration = time.time() - start_time

            # Extract usage metadata
            usage = TokenUsage(
                input_tokens=getattr(response.usage_metadata, "prompt_token_count", None) if hasattr(response, "usage_metadata") and response.usage_metadata else None,
                output_tokens=getattr(response.usage_metadata, "candidates_token_count", None) if hasattr(response, "usage_metadata") and response.usage_metadata else None,
                total_tokens=getattr(response.usage_metadata, "total_token_count", None) if hasattr(response, "usage_metadata") and response.usage_metadata else None,
            )

            log_api_metrics(
                model=self.model_name,
                pdf_size_bytes=file_size,
                processing_time_seconds=duration,
                status="SUCCESS",
                retry_count=retries,
                usage=usage.model_dump(),
            )

            # Validate extraction result
            extraction_result = self._parse_and_validate_response(response)
            return extraction_result, usage, duration, retries

        except Exception as e:
            duration = time.time() - start_time
            log_api_metrics(
                model=self.model_name,
                pdf_size_bytes=file_size,
                processing_time_seconds=duration,
                status="FAILED",
                usage=None,
            )
            # Map common errors to friendly descriptions
            err_msg = str(e)
            if "API_KEY_INVALID" in err_msg or "401" in err_msg or "forbidden" in err_msg.lower():
                raise GeminiExtractionError("Invalid or unauthorized Gemini API key. Please check your GEMINI_API_KEY.")
            elif "not found" in err_msg.lower() or "404" in err_msg:
                raise GeminiExtractionError(f"Model '{self.model_name}' was not found or is unavailable for your API tier.")
            raise GeminiExtractionError(f"Extraction failed: {err_msg}")

        finally:
            # Ensure temporary uploaded file cleanup in Files API
            if uploaded_file is not None:
                try:
                    logger.info(f"Cleaning up uploaded file '{uploaded_file.name}' from Gemini Files API...")
                    self.client.files.delete(name=uploaded_file.name)
                except Exception as cleanup_err:
                    logger.warning(f"Failed to cleanup uploaded file {uploaded_file.name}: {cleanup_err}")

    def _parse_and_validate_response(self, response) -> ExtractionResult:
        """
        Parses and validates the Gemini response against ExtractionResult.
        Supports both response.parsed and raw JSON fallback.
        """
        # If SDK parsed it directly
        if hasattr(response, "parsed") and response.parsed is not None:
            if isinstance(response.parsed, ExtractionResult):
                return response.parsed
            try:
                if isinstance(response.parsed, dict):
                    return ExtractionResult.model_validate(response.parsed)
            except Exception as e:
                logger.warning(f"Could not directly validate response.parsed: {e}. Falling back to text.")

        # Fallback to response.text parsing
        raw_text = response.text
        if not raw_text:
            raise GeminiExtractionError("Gemini returned an empty response.")

        clean_text = raw_text.strip()
        # Clean any accidental markdown code fences
        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        elif clean_text.startswith("```"):
            clean_text = clean_text[3:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]
        clean_text = clean_text.strip()

        try:
            return ExtractionResult.model_validate_json(clean_text)
        except Exception as val_err:
            logger.error(f"Failed to validate JSON response against ExtractionResult schema: {val_err}")
            raise GeminiExtractionError(f"Model output did not conform to the required JSON schema: {val_err}")
