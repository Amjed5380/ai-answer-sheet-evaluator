from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.models import (
    AnswerSheet,
    Basket,
    ReferenceDocument,
    SimilarityAIReport,
    SimilarityPairComparison,
    SimilarityQuestionMatch,
    SimilarityRun,
)
from app.schemas import (
    SideBySidePapersResponse,
    SideBySideSheetPayload,
    SimilarityPairSummaryResponse,
    SimilarityQuestionMatchResponse,
    SimilarityRunDetailResponse,
)
from app.services.chunking_service import extract_text_from_bytes
from app.services.pdf_service import PDFService
from app.services.question_paper_service import canonicalize_question_key, render_question_paper_text
from app.services.similarity_engine import (
    DEFAULT_SIMILARITY_CONFIG,
    ExtractedQuestionAnswer,
    build_cohort_question_stats,
    build_reference_ngram_blacklist,
    classify_similarity_risk,
    extract_question_answer_map,
    score_question_pair,
)
from app.services.storage_service import StorageProvider, get_storage_provider
from app.utils.logging_config import logger


def _format_label(q_no: str, sub_q: Optional[str]) -> str:
    return f"{q_no}({sub_q})" if sub_q else q_no


def _compute_run_fingerprint(
    basket_id: int,
    eligible_sheets: List[AnswerSheet],
    refs: List[ReferenceDocument],
    config: Dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 fingerprint to invalidate cached similarity runs whenever inputs change."""
    payload = {
        "basket_id": basket_id,
        "config": config,
        "sheets": [
            {
                "id": sh.id,
                "status": sh.status,
                "extracted_hash": hashlib.sha256(
                    json.dumps(sh.extracted_data or {}, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest(),
                "eval_sig": [
                    (ev.id, ev.question_number, ev.sub_question, float(ev.awarded_marks or 0.0), (ev.evidence or {}).get("incorrect_points") or [])
                    for ev in sorted(sh.evaluations or [], key=lambda e: e.id)
                ],
            }
            for sh in sorted(eligible_sheets, key=lambda s: s.id)
        ],
        "refs": [
            (r.id, r.doc_type, r.processing_status)
            for r in sorted(refs, key=lambda r: r.id)
        ],
    }
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class SimilarityService:
    """Orchestrates cohort-level algorithmic similarity detection, caching, and side-by-side inspection."""

    def __init__(self, storage: Optional[StorageProvider] = None):
        self.storage = storage or get_storage_provider()

    def _collect_reference_texts(self, db: Session, basket: Basket) -> List[str]:
        """Collect processed reference texts (QP, marking scheme, answer key) to suppress textbook boilerplate."""
        texts: List[str] = []
        if basket.question_paper_structure:
            try:
                from app.schemas import QuestionPaperStructure
                qp = QuestionPaperStructure.model_validate(basket.question_paper_structure)
                texts.append(render_question_paper_text(qp))
            except Exception:
                texts.append(json.dumps(basket.question_paper_structure, default=str))

        refs = db.query(ReferenceDocument).filter(ReferenceDocument.basket_id == basket.id).all()
        for ref in refs:
            if ref.structured_data:
                texts.append(json.dumps(ref.structured_data, default=str))
            try:
                raw_bytes = self.storage.read_file(ref.file_path)
                txt = extract_text_from_bytes(ref.file_name, raw_bytes)
                if txt:
                    texts.append(txt)
            except Exception:
                pass
        return texts

    def _partition_sheets(
        self, sheets: List[AnswerSheet]
    ) -> Tuple[List[AnswerSheet], List[Dict[str, Any]]]:
        """Partition exam sheets into eligible (evaluated & digitized) vs ineligible with clear reasons."""
        eligible: List[AnswerSheet] = []
        ineligible: List[Dict[str, Any]] = []
        for sh in sorted(sheets, key=lambda s: s.id):
            has_answers = bool((sh.extracted_data or {}).get("answers"))
            is_evaluated = sh.status in ("evaluated", "reviewed") and bool(sh.evaluations)
            if is_evaluated and has_answers:
                eligible.append(sh)
            else:
                if not has_answers:
                    reason = "No Gemini-digitized answers persisted yet (digitization required)."
                elif not is_evaluated:
                    reason = f"Answer sheet status is '{sh.status}' (must complete evaluation first)."
                else:
                    reason = "Missing evaluation records."
                ineligible.append(
                    {
                        "sheet_id": sh.id,
                        "student_name": sh.student_name or f"Sheet #{sh.id}",
                        "roll_number": sh.roll_number,
                        "status": sh.status,
                        "reason": reason,
                    }
                )
        return eligible, ineligible

    @staticmethod
    def _serialize_pair_summary(pair: SimilarityPairComparison) -> SimilarityPairSummaryResponse:
        sa = pair.sheet_a
        sb = pair.sheet_b
        return SimilarityPairSummaryResponse(
            id=pair.id,
            run_id=pair.run_id,
            basket_id=pair.basket_id,
            sheet_a_id=pair.sheet_a_id,
            sheet_b_id=pair.sheet_b_id,
            student_a_name=(sa.student_name if sa else None) or f"Sheet #{pair.sheet_a_id}",
            student_a_roll=sa.roll_number if sa else None,
            student_b_name=(sb.student_name if sb else None) or f"Sheet #{pair.sheet_b_id}",
            student_b_roll=sb.roll_number if sb else None,
            overall_score=round(float(pair.overall_score or 0.0), 4),
            risk_level=pair.risk_level if pair.risk_level in ("low", "moderate", "high") else "low",
            matching_question_count=int(pair.matching_question_count or 0),
            matching_phrase_count=int(pair.matching_phrase_count or 0),
            shared_mistake_count=int(pair.shared_mistake_count or 0),
            review_status=pair.review_status or "unreviewed",
            review_notes=pair.review_notes,
            reviewed_at=pair.reviewed_at,
            has_ai_report=bool(pair.ai_reports and len(pair.ai_reports) > 0),
        )

    @staticmethod
    def serialize_run_detail(run: SimilarityRun, cached: bool = False) -> SimilarityRunDetailResponse:
        pairs_sorted = sorted(
            run.pair_comparisons or [],
            key=lambda p: float(p.overall_score or 0.0),
            reverse=True,
        )
        return SimilarityRunDetailResponse(
            id=run.id,
            basket_id=run.basket_id,
            status=run.status,
            eligible_sheet_count=run.eligible_sheet_count,
            ineligible_sheet_count=run.ineligible_sheet_count,
            total_pairs=run.total_pairs,
            flagged_pair_count=run.flagged_pair_count,
            cached=cached,
            ineligible_details=list(run.ineligible_details or []),
            config_snapshot=run.config_snapshot,
            created_at=run.created_at,
            completed_at=run.completed_at,
            pairs=[SimilarityService._serialize_pair_summary(p) for p in pairs_sorted],
        )

    def run_basket_similarity(
        self,
        db: Session,
        basket_id: int,
        teacher_id: int,
        force_recompute: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ) -> SimilarityRunDetailResponse:
        """
        Compute all N(N-1)/2 pairwise algorithmic similarity comparisons across evaluated papers in an exam.
        Reuses cached SimilarityRun unless extracted data/evaluations changed or `force_recompute=True`.
        Zero LLM calls.
        """
        basket = db.query(Basket).filter(Basket.id == basket_id).first()
        if basket is None:
            raise ValueError(f"Exam basket {basket_id} not found.")

        all_sheets = db.query(AnswerSheet).filter(AnswerSheet.basket_id == basket_id).all()
        eligible, ineligible = self._partition_sheets(all_sheets)
        if len(eligible) < 2:
            raise ValueError(
                f"At least 2 evaluated answer sheets with digitized content are required "
                f"(found {len(eligible)} eligible, {len(ineligible)} incomplete)."
            )

        cfg = config or DEFAULT_SIMILARITY_CONFIG
        refs = db.query(ReferenceDocument).filter(ReferenceDocument.basket_id == basket_id).all()
        fingerprint = _compute_run_fingerprint(basket_id, eligible, refs, cfg)

        if not force_recompute:
            cached_run = (
                db.query(SimilarityRun)
                .filter(
                    SimilarityRun.basket_id == basket_id,
                    SimilarityRun.content_fingerprint == fingerprint,
                    SimilarityRun.status == "completed",
                )
                .order_by(SimilarityRun.id.desc())
                .first()
            )
            if cached_run is not None:
                return self.serialize_run_detail(cached_run, cached=True)

        ref_texts = self._collect_reference_texts(db, basket)
        blacklist = build_reference_ngram_blacklist(ref_texts)

        # Build per-sheet canonical question maps reusing Gemini extracted_data + evaluation evidence
        q_maps: Dict[int, Dict[Tuple[str, str], ExtractedQuestionAnswer]] = {}
        for sh in eligible:
            q_maps[sh.id] = extract_question_answer_map(sh.extracted_data, sh.evaluations)

        idf_by_q, token_df_by_q, _ = build_cohort_question_stats(list(q_maps.values()), blacklist)

        # Compute all unique pairs C(N, 2)
        n = len(eligible)
        pair_payloads: List[Dict[str, Any]] = []
        min_flag_q = float(cfg.get("min_question_flag_score", 0.35))

        for idx_a in range(n):
            for idx_b in range(idx_a + 1, n):
                sh_a = eligible[idx_a]
                sh_b = eligible[idx_b]
                map_a = q_maps[sh_a.id]
                map_b = q_maps[sh_b.id]

                common_q_keys = sorted(
                    set(map_a.keys()) & set(map_b.keys()),
                    key=lambda k: (0, int(k[0]), k[1]) if k[0].isdigit() else (1, k[0], k[1]),
                )

                q_matches: List[Dict[str, Any]] = []
                weighted_num = 0.0
                weighted_den = 0.0
                matching_q_count = 0
                matching_phrase_count = 0
                shared_mistake_count = 0

                for q_key in common_q_keys:
                    res = score_question_pair(
                        q_key=q_key,
                        ans_a=map_a[q_key],
                        ans_b=map_b[q_key],
                        blacklist=blacklist,
                        idf_map=idf_by_q.get(q_key),
                        cohort_token_df=token_df_by_q.get(q_key),
                        config=cfg,
                    )
                    q_matches.append(res)
                    w = float(res.pop("token_weight", 1.0))
                    weighted_num += res["question_score"] * w
                    weighted_den += w

                    distinctive_phrases = [p for p in res["matching_phrases"] if not p.get("is_reference_boilerplate")]
                    if res["question_score"] >= min_flag_q or len(distinctive_phrases) >= 2:
                        matching_q_count += 1
                    matching_phrase_count += len(distinctive_phrases)
                    shared_mistake_count += len(res["shared_mistakes"])

                overall_score = round((weighted_num / weighted_den) if weighted_den > 0 else 0.0, 4)
                # Ensure high single-question verbatim copying still lifts pair above moderate floor when significant
                max_q_score = max((qm["question_score"] for qm in q_matches), default=0.0)
                if max_q_score >= 0.72 and overall_score < 0.38:
                    overall_score = round(min(1.0, 0.5 * overall_score + 0.5 * max_q_score), 4)

                risk_level = classify_similarity_risk(
                    overall_score=overall_score,
                    matching_question_count=matching_q_count,
                    shared_mistake_count=shared_mistake_count,
                    config=cfg,
                )

                pair_payloads.append(
                    {
                        "sheet_a": sh_a,
                        "sheet_b": sh_b,
                        "overall_score": overall_score,
                        "risk_level": risk_level,
                        "matching_question_count": matching_q_count,
                        "matching_phrase_count": matching_phrase_count,
                        "shared_mistake_count": shared_mistake_count,
                        "q_matches": q_matches,
                    }
                )

        flagged_pair_count = sum(1 for p in pair_payloads if p["risk_level"] in ("moderate", "high"))

        run = SimilarityRun(
            basket_id=basket_id,
            status="completed",
            eligible_sheet_count=len(eligible),
            ineligible_sheet_count=len(ineligible),
            total_pairs=len(pair_payloads),
            flagged_pair_count=flagged_pair_count,
            content_fingerprint=fingerprint,
            config_snapshot=cfg,
            ineligible_details=ineligible,
            created_by=teacher_id,
            completed_at=datetime.now(timezone.utc),
        )
        db.add(run)
        db.flush()

        for pp in sorted(pair_payloads, key=lambda x: x["overall_score"], reverse=True):
            comp = SimilarityPairComparison(
                run_id=run.id,
                basket_id=basket_id,
                sheet_a_id=pp["sheet_a"].id,
                sheet_b_id=pp["sheet_b"].id,
                overall_score=pp["overall_score"],
                risk_level=pp["risk_level"],
                matching_question_count=pp["matching_question_count"],
                matching_phrase_count=pp["matching_phrase_count"],
                shared_mistake_count=pp["shared_mistake_count"],
                review_status="unreviewed",
            )
            db.add(comp)
            db.flush()

            for qm in pp["q_matches"]:
                db.add(
                    SimilarityQuestionMatch(
                        comparison_id=comp.id,
                        question_number=qm["question_number"],
                        sub_question=qm["sub_question"],
                        question_score=qm["question_score"],
                        ngram_score=qm["ngram_score"],
                        jaccard_score=qm["jaccard_score"],
                        rare_phrase_score=qm["rare_phrase_score"],
                        shared_mistake_score=qm["shared_mistake_score"],
                        matching_phrases=qm["matching_phrases"],
                        shared_mistakes=qm["shared_mistakes"],
                        a_page_numbers=qm["a_page_numbers"],
                        b_page_numbers=qm["b_page_numbers"],
                    )
                )

        db.commit()
        db.refresh(run)
        logger.info(
            f"Completed similarity run_id={run.id} for basket={basket_id}: "
            f"{len(eligible)} sheets, {len(pair_payloads)} pairs ({flagged_pair_count} flagged)."
        )
        return self.serialize_run_detail(run, cached=False)

    def get_latest_basket_similarity(self, db: Session, basket_id: int) -> Optional[SimilarityRunDetailResponse]:
        run = (
            db.query(SimilarityRun)
            .filter(SimilarityRun.basket_id == basket_id, SimilarityRun.status == "completed")
            .order_by(SimilarityRun.id.desc())
            .first()
        )
        if run is None:
            return None
        return self.serialize_run_detail(run, cached=True)

    @staticmethod
    def serialize_question_matches(comp: SimilarityPairComparison) -> List[SimilarityQuestionMatchResponse]:
        matches = sorted(
            comp.question_matches or [],
            key=lambda m: (
                0 if str(m.question_number).isdigit() else 1,
                int(m.question_number) if str(m.question_number).isdigit() else 0,
                str(m.sub_question or ""),
            ),
        )
        return [
            SimilarityQuestionMatchResponse(
                id=m.id,
                question_number=m.question_number,
                sub_question=m.sub_question,
                question_label=_format_label(m.question_number, m.sub_question),
                question_score=float(m.question_score or 0.0),
                ngram_score=float(m.ngram_score or 0.0),
                jaccard_score=float(m.jaccard_score or 0.0),
                rare_phrase_score=float(m.rare_phrase_score or 0.0),
                shared_mistake_score=float(m.shared_mistake_score or 0.0),
                matching_phrases=list(m.matching_phrases or []),
                shared_mistakes=list(m.shared_mistakes or []),
                a_page_numbers=list(m.a_page_numbers or []),
                b_page_numbers=list(m.b_page_numbers or []),
            )
            for m in matches
        ]

    def _build_side_by_side_payload(self, sheet: AnswerSheet) -> SideBySideSheetPayload:
        q_map = extract_question_answer_map(sheet.extracted_data, sheet.evaluations)
        answers_out: List[Dict[str, Any]] = []
        max_page = 1

        for (_, _), item in sorted(
            q_map.items(),
            key=lambda kv: (
                0 if kv[0][0].isdigit() else 1,
                int(kv[0][0]) if kv[0][0].isdigit() else 0,
                kv[0][1],
            ),
        ):
            if item.pages:
                max_page = max(max_page, max(item.pages))
            answers_out.append(
                {
                    "question_number": item.q_no,
                    "sub_question": item.sub_q or None,
                    "question_label": item.label,
                    "rendered_text": item.text,
                    "page_numbers": item.pages,
                }
            )

        # Read actual PDF page count cleanly via PDFService without calling Gemini
        total_pages = max_page
        try:
            pdf_bytes = PDFService.read_pdf_with_fallback(
                self.storage, sheet.pdf_path, getattr(sheet, "pdf_url", None)
            )
            total_pages = max(1, PDFService.get_page_count(pdf_bytes))
        except Exception:
            pass

        return SideBySideSheetPayload(
            sheet_id=sheet.id,
            student_name=sheet.student_name or f"Sheet #{sheet.id}",
            roll_number=sheet.roll_number,
            total_pages=total_pages,
            answers=answers_out,
        )

    def get_side_by_side_papers(self, db: Session, comparison: SimilarityPairComparison) -> SideBySidePapersResponse:
        sheet_a = comparison.sheet_a or db.query(AnswerSheet).filter(AnswerSheet.id == comparison.sheet_a_id).first()
        sheet_b = comparison.sheet_b or db.query(AnswerSheet).filter(AnswerSheet.id == comparison.sheet_b_id).first()
        if not sheet_a or not sheet_b:
            raise ValueError("One or both answer sheets for this comparison no longer exist.")

        return SideBySidePapersResponse(
            comparison_id=comparison.id,
            basket_id=comparison.basket_id,
            sheet_a=self._build_side_by_side_payload(sheet_a),
            sheet_b=self._build_side_by_side_payload(sheet_b),
            question_matches=self.serialize_question_matches(comparison),
            review_status=comparison.review_status or "unreviewed",
            review_notes=comparison.review_notes,
        )

    def update_pair_review(
        self,
        db: Session,
        comparison: SimilarityPairComparison,
        teacher_id: int,
        review_status: str,
        review_notes: Optional[str] = None,
    ) -> SimilarityPairComparison:
        comparison.review_status = review_status
        comparison.review_notes = (review_notes or "").strip() or None
        comparison.reviewer_id = teacher_id
        comparison.reviewed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(comparison)
        return comparison
