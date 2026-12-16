from typing import Optional
from fastapi import APIRouter, Body, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.basket_routes import _get_owned_basket
from app.api.dependencies import require_teacher
from app.database import get_db
from app.models import Basket, SimilarityPairComparison, User
from app.schemas import (
    SideBySidePapersResponse,
    SimilarityAIReportResponse,
    SimilarityCompareRequest,
    SimilarityComparisonDetailResponse,
    SimilarityInvestigateRequest,
    SimilarityPairSummaryResponse,
    SimilarityReviewUpdateRequest,
    SimilarityRunDetailResponse,
)
from app.services.ai_similarity_service import AISimilarityService
from app.services.similarity_service import SimilarityService
from app.utils.logging_config import logger

router = APIRouter(prefix="/api", tags=["Answer Sheet Similarity & Copy Detection"])
similarity_service = SimilarityService()
ai_similarity_service = AISimilarityService()


def _get_owned_comparison(
    db: Session, comparison_id: int, teacher: User
) -> SimilarityPairComparison:
    comp = (
        db.query(SimilarityPairComparison)
        .filter(SimilarityPairComparison.id == comparison_id)
        .first()
    )
    if comp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Similarity comparison {comparison_id} not found.",
        )
    basket = db.query(Basket).filter(Basket.id == comp.basket_id).first()
    if basket is None or basket.created_by != teacher.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you do not own the exam basket for this similarity comparison.",
        )
    return comp


@router.post("/baskets/{basket_id}/similarity/run", response_model=SimilarityRunDetailResponse)
def run_basket_similarity(
    basket_id: int,
    payload: SimilarityCompareRequest = Body(default_factory=SimilarityCompareRequest),
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """
    Trigger independent algorithmic pairwise similarity detection across all evaluated sheets in an exam.
    Reuses cached results if underlying papers/evaluations have not changed unless `force_recompute=true`.
    """
    _get_owned_basket(db, basket_id, teacher)
    try:
        return similarity_service.run_basket_similarity(
            db=db,
            basket_id=basket_id,
            teacher_id=teacher.id,
            force_recompute=payload.force_recompute,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Similarity run failed for basket={basket_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to compute similarity run: {e}",
        )


@router.get("/baskets/{basket_id}/similarity", response_model=Optional[SimilarityRunDetailResponse])
def get_latest_basket_similarity(
    basket_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Fetch the latest saved algorithmic similarity run for an exam basket, or null if not yet run."""
    _get_owned_basket(db, basket_id, teacher)
    return similarity_service.get_latest_basket_similarity(db, basket_id)


@router.get("/similarity/comparisons/{comparison_id}", response_model=SimilarityComparisonDetailResponse)
def get_comparison_detail(
    comparison_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Fetch question-wise similarity metrics, matching phrases, and saved AI report for a student pair."""
    comp = _get_owned_comparison(db, comparison_id, teacher)
    summary = SimilarityService._serialize_pair_summary(comp)
    q_matches = SimilarityService.serialize_question_matches(comp)
    ai_report = ai_similarity_service.get_existing_report(db, comp.id)
    return SimilarityComparisonDetailResponse(
        **summary.model_dump(),
        question_matches=q_matches,
        ai_report=ai_report,
    )


@router.get("/similarity/comparisons/{comparison_id}/papers", response_model=SideBySidePapersResponse)
def get_side_by_side_comparison_papers(
    comparison_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Return Student A & Student B digitized texts, PDF page counts, and matching highlights for side-by-side inspection."""
    comp = _get_owned_comparison(db, comparison_id, teacher)
    try:
        return similarity_service.get_side_by_side_papers(db, comp)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.patch("/similarity/comparisons/{comparison_id}/review", response_model=SimilarityPairSummaryResponse)
def update_comparison_review(
    comparison_id: int,
    payload: SimilarityReviewUpdateRequest,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Persist teacher manual review status (`unreviewed` | `under_review` | `cleared` | `flagged_confirmed`) and notes."""
    comp = _get_owned_comparison(db, comparison_id, teacher)
    updated = similarity_service.update_pair_review(
        db=db,
        comparison=comp,
        teacher_id=teacher.id,
        review_status=payload.review_status,
        review_notes=payload.review_notes,
    )
    return SimilarityService._serialize_pair_summary(updated)


@router.post("/similarity/comparisons/{comparison_id}/investigate", response_model=SimilarityAIReportResponse)
def trigger_ai_similarity_investigation(
    comparison_id: int,
    payload: SimilarityInvestigateRequest = Body(default_factory=SimilarityInvestigateRequest),
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """
    Teacher-triggered independent AI investigation comparing ONLY Student A & Student B's
    persisted digitized answers (`answer_sheets.extracted_data`), saved cleanly in PostgreSQL.
    """
    comp = _get_owned_comparison(db, comparison_id, teacher)
    try:
        return ai_similarity_service.run_investigation(
            db=db,
            comparison=comp,
            teacher_id=teacher.id,
            force_reanalyze=payload.force_reanalyze,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"AI similarity investigation failed for comparison={comparison_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AI similarity investigation failed: {str(e)[:240]}",
        )


@router.get("/similarity/comparisons/{comparison_id}/investigation", response_model=Optional[SimilarityAIReportResponse])
def get_saved_ai_similarity_report(
    comparison_id: int,
    db: Session = Depends(get_db),
    teacher: User = Depends(require_teacher),
):
    """Retrieve the cached AI similarity investigation report for a student pair without invoking the LLM."""
    comp = _get_owned_comparison(db, comparison_id, teacher)
    return ai_similarity_service.get_existing_report(db, comp.id)
