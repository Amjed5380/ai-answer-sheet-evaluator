import json
import tempfile
import os
from typing import Tuple, Dict, Any, Optional, Type, TypeVar, Iterator, List
from google import genai
from google.genai import types
from google.genai.errors import ClientError
from pydantic import BaseModel

from app.config import settings
from app.schemas import (
    Answer,
    CompactAnswer,
    CompactExtractionResult,
    ExtractionResult,
    QuestionPaperStructure,
    StudentMetadata,
    TokenUsage,
)
from app.prompts.extraction_prompt import (
    EXACT_SYSTEM_INSTRUCTION,
    ADDITIONAL_EXTRACTION_GUIDELINES,
    QUESTION_PAPER_EXTRACTION_PROMPT,
)
from app.utils.logging_config import logger, log_api_metrics
from app.utils.retry import execute_with_retry, GeminiExtractionError

T = TypeVar("T", bound=BaseModel)


class _IncrementalAnswersParser:
    """
    Incremental state-machine JSON scanner extracting complete elements from `"answers": [ {...}, {...} ]`
    in a streamed JSON response without blocking until the full document finishes.
    """

    def __init__(self) -> None:
        self.buf = ""
        self.pos = 0
        self.found_answers_key = False
        self.in_array = False
        self.array_done = False
        self.in_obj = False
        self.obj_start = -1
        self.depth = 0
        self.in_string = False
        self.escape = False

    def feed(self, chunk_text: str) -> List[CompactAnswer]:
        if not chunk_text or self.array_done:
            return []
        self.buf += chunk_text
        emitted: List[CompactAnswer] = []

        if not self.found_answers_key:
            idx = self.buf.find('"answers"')
            if idx == -1:
                # Keep tail in case '"answers"' spans chunk boundary
                if len(self.buf) > 32:
                    self.pos = len(self.buf) - 16
                return emitted
            self.found_answers_key = True
            self.pos = idx + len('"answers"')

        n = len(self.buf)
        while self.pos < n and not self.array_done:
            ch = self.buf[self.pos]
            if not self.in_array:
                if ch == "[":
                    self.in_array = True
                self.pos += 1
                continue

            if not self.in_obj:
                if ch == "{":
                    self.in_obj = True
                    self.obj_start = self.pos
                    self.depth = 1
                    self.in_string = False
                    self.escape = False
                elif ch == "]":
                    self.array_done = True
                self.pos += 1
                continue

            # Inside an answer object
            if self.escape:
                self.escape = False
            elif self.in_string:
                if ch == "\\":
                    self.escape = True
                elif ch == '"':
                    self.in_string = False
            else:
                if ch == '"':
                    self.in_string = True
                elif ch == "{":
                    self.depth += 1
                elif ch == "}":
                    self.depth -= 1
                    if self.depth == 0:
                        raw_obj = self.buf[self.obj_start : self.pos + 1]
                        self.in_obj = False
                        self.obj_start = -1
                        try:
                            emitted.append(CompactAnswer.model_validate_json(raw_obj))
                        except Exception:
                            pass
            self.pos += 1

        return emitted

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

    def _build_generate_config(
        self,
        response_schema: Type[BaseModel],
        system_instruction: str = EXACT_SYSTEM_INSTRUCTION,
        use_high_res: bool = False,
        include_optional_tuning: bool = True,
    ) -> types.GenerateContentConfig:
        kwargs: Dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": 0.0,
            "response_mime_type": "application/json",
            "response_schema": response_schema,
        }
        if include_optional_tuning and use_high_res and hasattr(types, "MediaResolution"):
            kwargs["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_HIGH
        return types.GenerateContentConfig(**kwargs)

    def _generate_with_config_fallback(self, content_parts: list, schema: Type[T], operation_name: str, use_high_res: bool = True):
        config = self._build_generate_config(response_schema=schema, use_high_res=use_high_res, include_optional_tuning=True)

        def _call_gemini(cfg: types.GenerateContentConfig):
            return self.client.models.generate_content(
                model=self.model_name,
                contents=content_parts,
                config=cfg,
            )

        try:
            return execute_with_retry(lambda: _call_gemini(config), operation_name=operation_name)
        except ClientError as ce:
            if "INVALID_ARGUMENT" in str(ce) or getattr(ce, "code", None) == 400:
                logger.warning(
                    f"Model '{self.model_name}' rejected optional tuning config ({ce}); retrying with base schema config."
                )
                base_cfg = self._build_generate_config(
                    response_schema=schema, use_high_res=False, include_optional_tuning=False
                )
                return execute_with_retry(lambda: _call_gemini(base_cfg), operation_name=operation_name)
            raise

    def extract_structured_from_image(
        self,
        image_bytes: bytes,
        prompt: str,
        schema: Type[T],
        mime_type: str = "image/png",
    ) -> Tuple[T, TokenUsage, float, int]:
        """Targeted single-page or region extraction from high-DPI PNG bytes for surgical repair."""
        import time
        if not self.is_configured():
            raise GeminiExtractionError(
                "Gemini API is not configured. Please set GEMINI_API_KEY in your .env file."
            )

        start_time = time.time()
        img_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        prompt_part = types.Part.from_text(text=prompt)
        response, retries = self._generate_with_config_fallback(
            content_parts=[img_part, prompt_part],
            schema=schema,
            operation_name=f"Gemini Targeted {schema.__name__}",
            use_high_res=True,
        )
        duration = time.time() - start_time
        usage = TokenUsage(
            input_tokens=getattr(response.usage_metadata, "prompt_token_count", None) if hasattr(response, "usage_metadata") and response.usage_metadata else None,
            output_tokens=getattr(response.usage_metadata, "candidates_token_count", None) if hasattr(response, "usage_metadata") and response.usage_metadata else None,
            total_tokens=getattr(response.usage_metadata, "total_token_count", None) if hasattr(response, "usage_metadata") and response.usage_metadata else None,
        )
        parsed = self._parse_structured_response(response, schema)
        return parsed, usage, duration, retries

    def extract_question_paper_from_pdf(
        self,
        pdf_bytes: bytes,
        filename: str = "question_paper.pdf",
    ) -> Tuple[QuestionPaperStructure, TokenUsage, float, int]:
        """Extract structured hierarchy, marks, and choice groups from an official Question Paper PDF."""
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
            prompt_part = types.Part.from_text(
                text=f"{QUESTION_PAPER_EXTRACTION_PROMPT}\n\nQuestion Paper File: '{filename}'."
            )
            if use_files_api:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                    tmp_file.write(pdf_bytes)
                    tmp_path = tmp_file.name
                try:
                    uploaded_file = self.client.files.upload(file=tmp_path, mime_type="application/pdf")
                    content_parts = [uploaded_file, prompt_part]
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
            else:
                pdf_part = types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
                content_parts = [pdf_part, prompt_part]

            cfg = self._build_generate_config(
                response_schema=QuestionPaperStructure,
                system_instruction="You extract official exam question papers verbatim into structured JSON hierarchy.",
                use_high_res=False,
                include_optional_tuning=True,
            )
            try:
                response, retries = execute_with_retry(
                    lambda: self.client.models.generate_content(
                        model=self.model_name,
                        contents=content_parts,
                        config=cfg,
                    ),
                    operation_name="Gemini Question Paper Extraction",
                )
            except ClientError:
                base_cfg = self._build_generate_config(
                    response_schema=QuestionPaperStructure,
                    system_instruction="You extract official exam question papers verbatim into structured JSON hierarchy.",
                    use_high_res=False,
                    include_optional_tuning=False,
                )
                response, retries = execute_with_retry(
                    lambda: self.client.models.generate_content(
                        model=self.model_name,
                        contents=content_parts,
                        config=base_cfg,
                    ),
                    operation_name="Gemini Question Paper Extraction",
                )

            duration = time.time() - start_time
            usage = TokenUsage(
                input_tokens=getattr(response.usage_metadata, "prompt_token_count", None) if hasattr(response, "usage_metadata") and response.usage_metadata else None,
                output_tokens=getattr(response.usage_metadata, "candidates_token_count", None) if hasattr(response, "usage_metadata") and response.usage_metadata else None,
                total_tokens=getattr(response.usage_metadata, "total_token_count", None) if hasattr(response, "usage_metadata") and response.usage_metadata else None,
            )
            qp = self._parse_structured_response(response, QuestionPaperStructure)
            return qp, usage, duration, retries
        finally:
            if uploaded_file is not None:
                try:
                    self.client.files.delete(name=uploaded_file.name)
                except Exception:
                    pass

    def extract_from_pdf_bytes(
        self,
        pdf_bytes: bytes,
        filename: str = "answersheet.pdf",
        question_paper_context: Optional[str] = None,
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
            qp_block = f"\n\n{question_paper_context}\n" if question_paper_context else ""
            prompt_text = (
                f"{ADDITIONAL_EXTRACTION_GUIDELINES}"
                f"{qp_block}\n\n"
                f"Please transcribe and digitize the attached student answer sheet '{filename}' "
                f"completely and verbatim question-by-question according to the forensic rules."
            )
            prompt_part = types.Part.from_text(text=prompt_text)

            if use_files_api:
                logger.info(f"File size {file_size / (1024*1024):.1f}MB >= 20MB. Using Gemini Files API for upload...")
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

            logger.info(f"Dispatching single-pass extraction request to model '{self.model_name}'...")
            response, retries = self._generate_with_config_fallback(
                content_parts=content_parts,
                schema=CompactExtractionResult,
                operation_name="Gemini PDF Extraction",
                use_high_res=False,
            )

            duration = time.time() - start_time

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

            compact_result = self._parse_structured_response(response, CompactExtractionResult)
            extraction_result = compact_result.to_canonical()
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

    def stream_extract_from_pdf_bytes(
        self,
        pdf_bytes: bytes,
        filename: str = "answersheet.pdf",
        question_paper_context: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream PDF digitization incrementally using Gemini generate_content_stream,
        yielding each parsed Answer as soon as Gemini finishes writing that question object,
        followed by a final 'complete' event containing (ExtractionResult, TokenUsage, duration, retries).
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
            qp_block = f"\n\n{question_paper_context}\n" if question_paper_context else ""
            prompt_text = (
                f"{ADDITIONAL_EXTRACTION_GUIDELINES}"
                f"{qp_block}\n\n"
                f"Please transcribe and digitize the attached student answer sheet '{filename}' "
                f"completely and verbatim question-by-question according to the forensic rules."
            )
            prompt_part = types.Part.from_text(text=prompt_text)

            if use_files_api:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                    tmp_file.write(pdf_bytes)
                    tmp_path = tmp_file.name
                try:
                    uploaded_file = self.client.files.upload(file=tmp_path, mime_type="application/pdf")
                    content_parts = [uploaded_file, prompt_part]
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
            else:
                pdf_part = types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
                content_parts = [pdf_part, prompt_part]

            cfg = self._build_generate_config(
                response_schema=CompactExtractionResult,
                use_high_res=False,
                include_optional_tuning=True,
            )
            try:
                stream_resp = self.client.models.generate_content_stream(
                    model=self.model_name,
                    contents=content_parts,
                    config=cfg,
                )
            except ClientError:
                base_cfg = self._build_generate_config(
                    response_schema=CompactExtractionResult,
                    use_high_res=False,
                    include_optional_tuning=False,
                )
                stream_resp = self.client.models.generate_content_stream(
                    model=self.model_name,
                    contents=content_parts,
                    config=base_cfg,
                )

            parser = _IncrementalAnswersParser()
            text_parts: List[str] = []
            emitted_answers: List[Answer] = []
            last_usage = TokenUsage()

            for chunk in stream_resp:
                if hasattr(chunk, "usage_metadata") and chunk.usage_metadata:
                    last_usage = TokenUsage(
                        input_tokens=getattr(chunk.usage_metadata, "prompt_token_count", None),
                        output_tokens=getattr(chunk.usage_metadata, "candidates_token_count", None),
                        total_tokens=getattr(chunk.usage_metadata, "total_token_count", None),
                    )
                chunk_text = getattr(chunk, "text", None) or ""
                if not chunk_text:
                    continue
                text_parts.append(chunk_text)
                for compact_ans in parser.feed(chunk_text):
                    canon_ans = CompactExtractionResult(
                        student_metadata=StudentMetadata(total_pages_processed=1),
                        answers=[compact_ans],
                    ).to_canonical().answers[0]
                    emitted_answers.append(canon_ans)
                    yield {
                        "event": "answer",
                        "answer": canon_ans,
                        "index": len(emitted_answers),
                    }

            full_text = "".join(text_parts).strip()
            clean_text = full_text
            if clean_text.startswith("```json"):
                clean_text = clean_text[7:]
            elif clean_text.startswith("```"):
                clean_text = clean_text[3:]
            if clean_text.endswith("```"):
                clean_text = clean_text[:-3]
            clean_text = clean_text.strip()

            compact_result = CompactExtractionResult.model_validate_json(clean_text)
            extraction_result = compact_result.to_canonical()

            # Emit any trailing answers missed by incremental scanner
            if len(extraction_result.answers) > len(emitted_answers):
                for idx in range(len(emitted_answers), len(extraction_result.answers)):
                    ans = extraction_result.answers[idx]
                    emitted_answers.append(ans)
                    yield {"event": "answer", "answer": ans, "index": len(emitted_answers)}

            duration = time.time() - start_time
            log_api_metrics(
                model=self.model_name,
                pdf_size_bytes=file_size,
                processing_time_seconds=duration,
                status="SUCCESS",
                retry_count=0,
                usage=last_usage.model_dump(),
            )
            yield {
                "event": "complete",
                "extraction": extraction_result,
                "usage": last_usage,
                "duration": duration,
                "retries": 0,
            }

        except Exception as stream_err:
            logger.warning(
                f"Gemini streaming extraction fell back to single-pass request ({type(stream_err).__name__}: {stream_err})."
            )
            extraction_result, usage, duration, retries = self.extract_from_pdf_bytes(
                pdf_bytes=pdf_bytes,
                filename=filename,
                question_paper_context=question_paper_context,
            )
            for idx, ans in enumerate(extraction_result.answers, start=1):
                yield {"event": "answer", "answer": ans, "index": idx}
            yield {
                "event": "complete",
                "extraction": extraction_result,
                "usage": usage,
                "duration": duration,
                "retries": retries,
            }
        finally:
            if uploaded_file is not None:
                try:
                    self.client.files.delete(name=uploaded_file.name)
                except Exception:
                    pass

    def _parse_structured_response(self, response, schema: Type[T]) -> T:
        """Parse and validate a Gemini JSON response against any Pydantic schema."""
        if hasattr(response, "parsed") and response.parsed is not None:
            if isinstance(response.parsed, schema):
                return response.parsed
            try:
                if isinstance(response.parsed, dict):
                    return schema.model_validate(response.parsed)
            except Exception as e:
                logger.warning(f"Could not directly validate response.parsed for {schema.__name__}: {e}. Falling back to text.")

        raw_text = response.text
        if not raw_text:
            raise GeminiExtractionError("Gemini returned an empty response.")

        clean_text = raw_text.strip()
        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        elif clean_text.startswith("```"):
            clean_text = clean_text[3:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]
        clean_text = clean_text.strip()

        try:
            return schema.model_validate_json(clean_text)
        except Exception as val_err:
            logger.error(f"Failed to validate JSON response against {schema.__name__} schema: {val_err}")
            raise GeminiExtractionError(f"Model output did not conform to the required JSON schema: {val_err}")

    def _parse_and_validate_response(self, response) -> ExtractionResult:
        """Parses and validates the Gemini response against ExtractionResult."""
        return self._parse_structured_response(response, ExtractionResult)
