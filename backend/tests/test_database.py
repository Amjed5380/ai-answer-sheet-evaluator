from unittest.mock import patch
import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable
from app.config import settings
from app.database import Base, JSONType, _get_normalized_db_url
import app.models  # noqa: F401 - register all 8 ORM models
from app.models import (
    User,
    Basket,
    ReferenceDocument,
    AnswerSheet,
    Evaluation,
    TeacherOverride,
    SimilarityFlag,
    ChatMessage,
    SimilarityRun,
    SimilarityPairComparison,
    SimilarityQuestionMatch,
    SimilarityAIReport,
)


def test_postgresql_models_registered():
    """Verify all relational tables (including similarity tables) are registered on SQLAlchemy Base."""
    expected_tables = {
        "users",
        "baskets",
        "reference_documents",
        "answer_sheets",
        "evaluations",
        "teacher_overrides",
        "similarity_flags",
        "chat_messages",
        "similarity_runs",
        "similarity_pair_comparisons",
        "similarity_question_matches",
        "similarity_ai_reports",
    }
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))


def test_postgresql_jsonb_ddl_compilation():
    """
    Verify all models compile cleanly to PostgreSQL DDL using native JSONB
    without touching the live Supabase database during unit tests.
    """
    pg_dialect = postgresql.dialect()

    # AnswerSheet should use JSONB for extracted_data
    sheet_ddl = str(CreateTable(AnswerSheet.__table__).compile(dialect=pg_dialect))
    assert "JSONB" in sheet_ddl
    assert "extracted_data" in sheet_ddl

    # Evaluation should use JSONB for step_breakdown and evidence
    eval_ddl = str(CreateTable(Evaluation.__table__).compile(dialect=pg_dialect))
    assert "step_breakdown JSONB" in eval_ddl
    assert "evidence JSONB" in eval_ddl

    # ChatMessage & new similarity/QP tables compile cleanly with JSONB
    chat_ddl = str(CreateTable(ChatMessage.__table__).compile(dialect=pg_dialect))
    assert "sources JSONB" in chat_ddl

    basket_ddl = str(CreateTable(Basket.__table__).compile(dialect=pg_dialect))
    assert "question_paper_structure JSONB" in basket_ddl

    sim_run_ddl = str(CreateTable(SimilarityRun.__table__).compile(dialect=pg_dialect))
    assert "config_snapshot JSONB" in sim_run_ddl

    ai_rep_ddl = str(CreateTable(SimilarityAIReport.__table__).compile(dialect=pg_dialect))
    assert "report_data JSONB" in ai_rep_ddl

    assert JSONType is postgresql.JSONB


def test_database_url_normalization():
    """Verify postgresql:// is normalized to postgresql+psycopg2:// for SQLAlchemy."""
    raw = "postgresql://postgres:secret@host.supabase.com:5432/postgres"
    assert _get_normalized_db_url(raw) == "postgresql+psycopg2://postgres:secret@host.supabase.com:5432/postgres"

    already_driver = "postgresql+psycopg2://postgres:secret@localhost:5432/db"
    assert _get_normalized_db_url(already_driver) == already_driver


def test_database_url_validation_guards():
    """Verify explicit ValueError when DATABASE_URL is missing, placeholder, or SQLite."""
    with patch.object(settings, "DATABASE_URL", ""):
        with pytest.raises(ValueError, match="DATABASE_URL is not configured"):
            settings.get_database_url()

    with patch.object(settings, "DATABASE_URL", "PASTE_YOUR_SUPABASE_POSTGRES_CONNECTION_STRING_HERE"):
        with pytest.raises(ValueError, match="DATABASE_URL is not configured"):
            settings.get_database_url()

    with patch.object(settings, "DATABASE_URL", "sqlite:///./app.db"):
        with pytest.raises(ValueError, match="only PostgreSQL URLs"):
            settings.get_database_url()


def test_openrouter_guards():
    """Verify explicit ValueError when LLM_MODEL is empty."""
    with patch.object(settings, "LLM_MODEL", ""):
        with pytest.raises(ValueError, match="LLM_MODEL is not configured"):
            settings.get_llm_model()
