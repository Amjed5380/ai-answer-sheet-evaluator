import json
import re
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from app.models import AnswerSheet, SimilarityAIReport, SimilarityPairComparison
from app.prompts.ai_similarity_prompt import (
    AI_SIMILARITY_SYSTEM_PROMPT,
    build_ai_similarity_user_prompt,
)
from app.schemas import AISimilarityReportOutput, SimilarityAIReportResponse
from app.services.llm_provider import LLMProvider
from app.utils.logging_config import logger


def sanitize_digitized_answers_for_ai(extracted_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract strictly the digitized answer structures from `answer_sheets.extracted_data`.
    Deliberately excludes algorithmic scores, detected matches, precomputed mistakes, or evaluation marks
    so the AI conducts a completely independent comparison.
    """
    if not extracted_data or not isinstance(extracted_data, dict):
        return []

    clean_answers: List[Dict[str, Any]] = []
    for ans in extracted_data.get("answers") or []:
        clean_blocks: List[Dict[str, Any]] = []
        for blk in ans.get("content_blocks") or []:
            entry: Dict[str, Any] = {"type": blk.get("type", "text")}
            if blk.get("page_number") is not None:
                entry["page_number"] = blk.get("page_number")
            if blk.get("text"):
                entry["text"] = blk.get("text")
            if blk.get("detailed_description"):
                entry["detailed_description"] = blk.get("detailed_description")
            if blk.get("exact_labels_written"):
                entry["exact_labels_written"] = blk.get("exact_labels_written")
            if blk.get("structured_table"):
                entry["structured_table"] = blk.get("structured_table")
            elif blk.get("table_rows"):
                entry["table_headers"] = blk.get("table_headers")
                entry["table_rows"] = blk.get("table_rows")
            if blk.get("structured_diagram"):
                entry["structured_diagram"] = blk.get("structured_diagram")
            clean_blocks.append(entry)

        q_obj: Dict[str, Any] = {
            "question_number": ans.get("question_number", "unknown"),
            "content_blocks": clean_blocks,
        }
        if not clean_blocks and ans.get("verbatim_text"):
            q_obj["verbatim_text"] = ans.get("verbatim_text")
        clean_answers.append(q_obj)

    return clean_answers


class AISimilarityService:
    """
    Optional teacher-triggered AI similarity investigator.
    Reuses existing `LLMProvider` configuration and stores reports in `similarity_ai_reports`
    so re-opening never triggers duplicate LLM calls unless `force_reanalyze=True`.
    """

    def __init__(self, llm_provider: Optional[LLMProvider] = None):
        self._llm_provider = llm_provider

    @property
    def llm_provider(self) -> LLMProvider:
        if self._llm_provider is None:
            self._llm_provider = LLMProvider()
        return self._llm_provider

    @staticmethod
    def _clean_text(value: Optional[str]) -> str:
        """Replace literal escaped newline/tab sequences and collapse excess spacing for clean UI display."""
        if not value:
            return ""
        text = str(value)
        text = text.replace("\\r\\n", " ").replace("\\n", " ").replace("\\t", " ")
        text = text.replace("\r\n", " ").replace("\n", " ").replace("\t", " ")
        text = re.sub(r"\s{2,}", " ", text)
        return text.strip()

    @classmethod
    def _clean_report_data(cls, raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        data = dict(raw or {})
        if "executive_summary" in data:
            data["executive_summary"] = cls._clean_text(data.get("executive_summary"))
        if "common_technical_content_note" in data:
            data["common_technical_content_note"] = cls._clean_text(
                data.get("common_technical_content_note")
            )
        if "final_conclusion" in data:
            data["final_conclusion"] = cls._clean_text(data.get("final_conclusion"))
        if "recommendation_for_teacher" in data:
            data["recommendation_for_teacher"] = cls._clean_text(
                data.get("recommendation_for_teacher")
            )
        for key in ("exact_matching_passages", "differences", "shared_mistakes", "potential_copying_indicators"):
            if isinstance(data.get(key), list):
                cleaned_items = [cls._clean_text(x) for x in data[key] if cls._clean_text(x)]
                data[key] = cleaned_items[:4]
        return data

    @classmethod
    def serialize_report(cls, report: SimilarityAIReport) -> SimilarityAIReportResponse:
        return SimilarityAIReportResponse(
            id=report.id,
            comparison_id=report.comparison_id,
            classification=report.classification,
            confidence=round(float(report.confidence or 0.0), 3),
            report_data=cls._clean_report_data(report.report_data),
            model_audit=report.model_audit,
            created_at=report.created_at,
        )

    def get_existing_report(
        self, db: Session, comparison_id: int
    ) -> Optional[SimilarityAIReportResponse]:
        report = (
            db.query(SimilarityAIReport)
            .filter(SimilarityAIReport.comparison_id == comparison_id)
            .order_by(SimilarityAIReport.id.desc())
            .first()
        )
        return self.serialize_report(report) if report else None

    def run_investigation(
        self,
        db: Session,
        comparison: SimilarityPairComparison,
        teacher_id: int,
        force_reanalyze: bool = False,
    ) -> SimilarityAIReportResponse:
        """
        Execute independent AI similarity investigation using ONLY Student A & Student B's
        persisted Gemini digitized answers plus the investigation prompt.
        """
        if not force_reanalyze:
            existing = self.get_existing_report(db, comparison.id)
            if existing is not None:
                return existing

        sheet_a = comparison.sheet_a or db.query(AnswerSheet).filter(AnswerSheet.id == comparison.sheet_a_id).first()
        sheet_b = comparison.sheet_b or db.query(AnswerSheet).filter(AnswerSheet.id == comparison.sheet_b_id).first()
        if not sheet_a or not sheet_b:
            raise ValueError("One or both answer sheets for this comparison could not be found.")

        answers_a = sanitize_digitized_answers_for_ai(sheet_a.extracted_data)
        answers_b = sanitize_digitized_answers_for_ai(sheet_b.extracted_data)
        if not answers_a or not answers_b:
            raise ValueError("Both answer sheets must have persisted Gemini digitized answers before AI investigation.")

        label_a = f"Student A ({sheet_a.student_name or f'Sheet #{sheet_a.id}'})"
        label_b = f"Student B ({sheet_b.student_name or f'Sheet #{sheet_b.id}'})"

        user_prompt = build_ai_similarity_user_prompt(
            student_a_label=label_a,
            student_a_answers_json=json.dumps(answers_a, ensure_ascii=False, indent=2),
            student_b_label=label_b,
            student_b_answers_json=json.dumps(answers_b, ensure_ascii=False, indent=2),
        )

        report_out, meta = self.llm_provider.generate_json_with_metadata(
            prompt=user_prompt,
            schema=AISimilarityReportOutput,
            system_prompt=AI_SIMILARITY_SYSTEM_PROMPT,
        )

        report_dict = self._clean_report_data(report_out.model_dump())
        audit_dict = {
            "primary_model": meta.primary_model,
            "fallback_model": meta.fallback_model,
            "model_used": meta.model_used,
            "fallback_activated": meta.fallback_activated,
            "fallback_reason": meta.fallback_reason,
            "duration_seconds": meta.duration_seconds,
            "status": meta.status,
            "independent_inputs_only": True,
        }

        row = SimilarityAIReport(
            comparison_id=comparison.id,
            classification=report_out.classification,
            confidence=round(float(report_out.confidence), 3),
            report_data=report_dict,
            model_audit=audit_dict,
            created_by=teacher_id,
        )
        db.add(row)
        db.commit()
        db.refresh(row)

        logger.info(
            f"Generated independent AI similarity report id={row.id} for comparison_id={comparison.id}: "
            f"classification={row.classification} model={meta.model_used}"
        )
        return self.serialize_report(row)
