import json
import re
import datetime
from pathlib import Path
from typing import Optional, Iterator, Dict, Any

from app.config import settings
from app.prompts.extraction_prompt import (
    TARGETED_DIAGRAM_REEXTRACT_PROMPT,
    TARGETED_TABLE_REEXTRACT_PROMPT,
)
from app.schemas import (
    CompactTableRepair,
    ExtractionResponse,
    ExtractionResult,
    StructuredDiagram,
    StructuredTable,
    TokenUsage,
)
from app.services.extraction_validator import (
    BlockValidationIssue,
    build_structured_table_from_rows,
    normalize_extraction_result,
    validate_extraction_result,
)
from app.services.pdf_service import PDFService
from app.services.gemini_service import GeminiService
from app.utils.logging_config import logger

class ExtractionService:
    def __init__(self, gemini_service: Optional[GeminiService] = None):
        self.gemini_service = gemini_service or GeminiService()

    def _repair_flagged_blocks(
        self,
        pdf_bytes: bytes,
        extraction_result: ExtractionResult,
        issues: list[BlockValidationIssue],
        max_repairs: int = 3,
    ) -> float:
        """
        Render ONLY the flagged PDF page at 220 DPI and re-extract a single table or diagram
        without re-sending the whole multi-page PDF. Returns extra Gemini duration seconds.
        """
        extra_duration = 0.0
        repaired_count = 0
        for issue in issues:
            if not issue.needs_reextract or repaired_count >= max_repairs:
                continue
            try:
                block = extraction_result.answers[issue.answer_index].content_blocks[issue.block_index]
                crop_bbox = None
                if issue.kind == "table" and block.structured_table and block.structured_table.rows:
                    bboxes = [
                        c.bounding_box
                        for r in block.structured_table.rows
                        for c in r.cells
                        if c.bounding_box and len(c.bounding_box) == 4
                    ]
                    if bboxes:
                        crop_bbox = [
                            max(0, min(b[0] for b in bboxes) - 60),
                            max(0, min(b[1] for b in bboxes) - 40),
                            min(1000, max(b[2] for b in bboxes) + 40),
                            min(1000, max(b[3] for b in bboxes) + 40),
                        ]

                img_bytes = PDFService.render_page_image(
                    pdf_bytes,
                    page_number=issue.page_number,
                    dpi=280,
                    crop_bbox=crop_bbox,
                )
                issues_summary = "; ".join(issue.reasons)
                if issue.kind == "table":
                    prompt = TARGETED_TABLE_REEXTRACT_PROMPT.format(
                        page_number=issue.page_number,
                        question_number=issue.question_number,
                        issues=issues_summary,
                    )
                    repaired, _, dur, _ = self.gemini_service.extract_structured_from_image(
                        image_bytes=img_bytes,
                        prompt=prompt,
                        schema=CompactTableRepair,
                    )
                    repaired_st: Optional[StructuredTable] = None
                    if isinstance(repaired, CompactTableRepair):
                        existing_id = (
                            block.structured_table.table_id
                            if block.structured_table
                            else f"q{issue.question_number}_table_1"
                        )
                        repaired_st = build_structured_table_from_rows(
                            headers=repaired.headers,
                            rows=repaired.rows,
                            table_id=existing_id,
                            page_number=issue.page_number,
                            table_title=repaired.table_title,
                        )
                    elif isinstance(repaired, StructuredTable):
                        repaired.page_number = issue.page_number
                        repaired_st = repaired

                    if repaired_st is not None:
                        old_st = block.structured_table
                        old_headers_blank = bool(
                            old_st and old_st.columns and all(not (c.header or "").strip() for c in old_st.columns)
                        )
                        new_headers_ok = any((c.header or "").strip() for c in repaired_st.columns)
                        old_pts = len(old_st.logical_points) if old_st else 0
                        new_pts = len(repaired_st.logical_points)
                        if old_st is None or (new_headers_ok and (old_headers_blank or new_pts >= old_pts)):
                            block.structured_table = repaired_st
                            block.table_headers = []
                            block.table_rows = []
                            extra_duration += dur
                            repaired_count += 1
                            logger.info(
                                f"Targeted page-{issue.page_number} table repair succeeded for Q{issue.question_number} "
                                f"(cols={repaired_st.column_count}, rows={len(repaired_st.rows)}, logical_points={len(repaired_st.logical_points)})."
                            )
                elif issue.kind == "diagram":
                    prompt = TARGETED_DIAGRAM_REEXTRACT_PROMPT.format(
                        page_number=issue.page_number,
                        question_number=issue.question_number,
                        issues=issues_summary,
                    )
                    repaired, _, dur, _ = self.gemini_service.extract_structured_from_image(
                        image_bytes=img_bytes,
                        prompt=prompt,
                        schema=StructuredDiagram,
                    )
                    if isinstance(repaired, StructuredDiagram):
                        block.structured_diagram = repaired
                        block.exact_labels_written = []
                        block.detailed_description = None
                        extra_duration += dur
                        repaired_count += 1
                        logger.info(
                            f"Targeted page-{issue.page_number} diagram repair succeeded for Q{issue.question_number} "
                            f"(components={len(repaired.components)}, connections={len(repaired.connections)})."
                        )
            except Exception as repair_err:
                logger.warning(
                    f"Targeted {issue.kind} re-extraction skipped/failed on page {issue.page_number} "
                    f"(Q{issue.question_number}): {repair_err}"
                )
        return extra_duration

    def process_pdf(
        self,
        pdf_bytes: bytes,
        filename: str,
        question_paper_context: Optional[str] = None,
    ) -> ExtractionResponse:
        """
        Executes end-to-end extraction pipeline:
        1. Validates PDF format, size, and page count
        2. Dispatches whole-document single-pass request to Gemini (with Question Paper context when available)
        3. Normalizes and validates table/diagram/text structure
        4. Runs targeted single-page high-DPI image repair only on flagged tables/diagrams
        5. Saves extraction output to extracted_results/
        6. Returns structured ExtractionResponse with any remaining validation warnings
        """
        # Step 1: Validate PDF
        pdf_meta = PDFService.validate_pdf_bytes(pdf_bytes, filename=filename)

        # Step 2: Send whole PDF to Gemini in single request
        if question_paper_context:
            extraction_result, usage, duration, retries = self.gemini_service.extract_from_pdf_bytes(
                pdf_bytes=pdf_bytes,
                filename=filename,
                question_paper_context=question_paper_context,
            )
        else:
            extraction_result, usage, duration, retries = self.gemini_service.extract_from_pdf_bytes(
                pdf_bytes=pdf_bytes,
                filename=filename,
            )

        # Update total_pages_processed if model missed it or reported 0
        if extraction_result.student_metadata.total_pages_processed <= 0:
            extraction_result.student_metadata.total_pages_processed = pdf_meta["page_count"]

        # Step 3: Normalize deterministically & validate structure
        normalize_extraction_result(extraction_result)
        report = validate_extraction_result(extraction_result)

        # Step 4: Surgical single-page re-extraction for any flagged tables/diagrams
        if any(issue.needs_reextract for issue in report.block_issues):
            duration += self._repair_flagged_blocks(pdf_bytes, extraction_result, report.block_issues)
            normalize_extraction_result(extraction_result)
            report = validate_extraction_result(extraction_result, verify_multiline_tables=False)

        # Step 5: Save results locally
        saved_filepath = self._save_extraction_result(
            filename=filename,
            extraction=extraction_result,
            usage=usage,
            duration=duration,
            model=self.gemini_service.model_name
        )

        # Step 6: Construct and return response
        return ExtractionResponse(
            success=True,
            model=self.gemini_service.model_name,
            processing_time_seconds=round(duration, 2),
            usage=usage,
            extraction=extraction_result,
            saved_file=saved_filepath.name if saved_filepath else None,
            warnings=report.warnings,
        )

    def stream_process_pdf(
        self,
        pdf_bytes: bytes,
        filename: str,
        question_paper_context: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream question-by-question extracted Answer objects in real time while Gemini processes
        the PDF, then finalize normalization/validation/repair and yield the final ExtractionResponse.
        """
        pdf_meta = PDFService.validate_pdf_bytes(pdf_bytes, filename=filename)

        extraction_result = None
        usage = TokenUsage()
        duration = 0.0

        stream_args: Dict[str, Any] = {"pdf_bytes": pdf_bytes, "filename": filename}
        if question_paper_context:
            stream_args["question_paper_context"] = question_paper_context

        for ev in self.gemini_service.stream_extract_from_pdf_bytes(**stream_args):
            if ev.get("event") == "answer":
                yield {
                    "event": "digitized_question",
                    "answer": ev["answer"],
                    "index": ev.get("index", 1),
                }
            elif ev.get("event") == "complete":
                extraction_result = ev["extraction"]
                usage = ev["usage"]
                duration = float(ev.get("duration") or 0.0)

        if extraction_result is None:
            raise RuntimeError("PDF digitization stream finished without returning extraction results.")

        if extraction_result.student_metadata.total_pages_processed <= 0:
            extraction_result.student_metadata.total_pages_processed = pdf_meta["page_count"]

        normalize_extraction_result(extraction_result)
        report = validate_extraction_result(extraction_result)
        if any(issue.needs_reextract for issue in report.block_issues):
            duration += self._repair_flagged_blocks(pdf_bytes, extraction_result, report.block_issues)
            normalize_extraction_result(extraction_result)
            report = validate_extraction_result(extraction_result, verify_multiline_tables=False)
            for idx, repaired_ans in enumerate(extraction_result.answers, start=1):
                yield {
                    "event": "digitized_question",
                    "answer": repaired_ans,
                    "index": idx,
                    "repaired": True,
                }

        saved_filepath = self._save_extraction_result(
            filename=filename,
            extraction=extraction_result,
            usage=usage,
            duration=duration,
            model=self.gemini_service.model_name,
        )
        resp = ExtractionResponse(
            success=True,
            model=self.gemini_service.model_name,
            processing_time_seconds=round(duration, 2),
            usage=usage,
            extraction=extraction_result,
            saved_file=saved_filepath.name if saved_filepath else None,
            warnings=report.warnings,
        )
        yield {"event": "extraction_response", "response": resp}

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
