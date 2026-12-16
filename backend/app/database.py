import secrets
import sqlalchemy as sa
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.dialects.postgresql import JSONB
from app.config import settings
from app.utils.logging_config import logger

# Native PostgreSQL JSONB type for high-performance indexing of extraction & rubric data
JSONType = JSONB


def _get_normalized_db_url(raw_url: str) -> str:
    """
    Ensures PostgreSQL connection URLs use the psycopg2 driver.
    Converts 'postgresql://' to 'postgresql+psycopg2://' if needed.
    """
    clean_url = raw_url.strip().strip('"\'')
    if clean_url.startswith("postgresql://"):
        return clean_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return clean_url


# Check whether a valid PostgreSQL URL has been configured
raw_url = settings.DATABASE_URL.strip().strip('"\'')
is_configured = (
    bool(raw_url)
    and "PASTE_YOUR_SUPABASE" not in raw_url
    and raw_url.startswith(("postgresql://", "postgresql+psycopg2://"))
)

if is_configured:
    db_url = _get_normalized_db_url(raw_url)
    # Production-grade PostgreSQL connection pooling
    engine = sa.create_engine(
        db_url,
        future=True,
        pool_pre_ping=True,       # Verifies connection health before checkout (fixes idle disconnects)
        pool_recycle=300,         # Recycles connections every 5 minutes to prevent stale cloud sockets
        pool_size=10,             # Persistent connection pool size
        max_overflow=20,          # Extra burst connections under high traffic
    )
else:
    # Unconnected placeholder PostgreSQL engine so module imports succeed before .env is filled;
    # no network call happens until get_db() or init_db() is invoked, both of which fail fast below.
    engine = sa.create_engine(
        "postgresql+psycopg2://unconfigured:unconfigured@localhost:5432/unconfigured",
        future=True,
    )

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    future=True,
)

Base = declarative_base()


def get_db():
    """FastAPI dependency yielding PostgreSQL database sessions."""
    if not is_configured:
        raise ValueError(
            "DATABASE_URL in .env is not configured for PostgreSQL. "
            "Please add your Supabase PostgreSQL connection string into .env."
        )
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """
    Initialize PostgreSQL tables safely on application startup.
    create_all is strictly non-destructive: it only creates tables that do not already exist.
    """
    if not is_configured:
        raise ValueError(
            "DATABASE_URL in .env is not configured for PostgreSQL. "
            "Please replace it with your Supabase PostgreSQL connection string."
        )
    import app.models  # noqa: F401 - ensure models are imported and registered with Base

    # Safe logging: mask credentials even if malformed
    safe_url_str = str(engine.url)
    if "@" in safe_url_str and "://" in safe_url_str:
        scheme, rest = safe_url_str.split("://", 1)
        _, host_part = rest.rsplit("@", 1)
        safe_db_url = f"{scheme}://***:***@{host_part}"
    else:
        safe_db_url = engine.url.render_as_string(hide_password=True)

    logger.info(f"Connecting to PostgreSQL database: {safe_db_url}...")

    Base.metadata.create_all(bind=engine)
    _apply_safe_migrations(engine)
    logger.info("PostgreSQL database tables verified and initialized successfully.")


def _apply_safe_migrations(target_engine) -> None:
    """
    Non-destructive idempotent schema migrations for existing PostgreSQL tables.
    Preserves all existing records and ensures newly added columns exist.
    """
    inspector = sa.inspect(target_engine)
    existing_tables = set(inspector.get_table_names())

    migrations: list[str] = []
    if "users" in existing_tables:
        user_cols = {col["name"] for col in inspector.get_columns("users")}
        if "teacher_unique_id" not in user_cols:
            migrations.append(
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS teacher_unique_id VARCHAR(64) NULL"
            )
        if "supabase_uid" not in user_cols:
            migrations.append(
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS supabase_uid VARCHAR(64) NULL"
            )
            migrations.append(
                "CREATE UNIQUE INDEX IF NOT EXISTS ix_users_supabase_uid ON users (supabase_uid)"
            )
        if "auth_provider" not in user_cols:
            migrations.append(
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS auth_provider VARCHAR(32) NOT NULL DEFAULT 'local'"
            )
        if "email_verified" not in user_cols:
            migrations.append(
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS email_verified BOOLEAN NOT NULL DEFAULT FALSE"
            )
        # Allow nullable hashed_password for Google OAuth / Supabase-verified users
        migrations.append(
            "ALTER TABLE users ALTER COLUMN hashed_password DROP NOT NULL"
        )
        # Ensure teacher_unique_id is indexed (non-unique) so multiple teachers can share the unified code
        migrations.append(
            "ALTER TABLE users DROP CONSTRAINT IF EXISTS users_teacher_unique_id_key"
        )
        migrations.append(
            "DROP INDEX IF EXISTS ix_users_teacher_unique_id"
        )
        migrations.append(
            "CREATE INDEX IF NOT EXISTS ix_users_teacher_unique_id ON users (teacher_unique_id)"
        )

    if "answer_sheets" in existing_tables:
        sheet_cols = {col["name"] for col in inspector.get_columns("answer_sheets")}
        if "is_published" not in sheet_cols:
            migrations.append(
                "ALTER TABLE answer_sheets ADD COLUMN IF NOT EXISTS is_published BOOLEAN NOT NULL DEFAULT FALSE"
            )
        if "published_at" not in sheet_cols:
            migrations.append(
                "ALTER TABLE answer_sheets ADD COLUMN IF NOT EXISTS published_at TIMESTAMPTZ NULL"
            )
        if "pdf_url" not in sheet_cols:
            migrations.append(
                "ALTER TABLE answer_sheets ADD COLUMN IF NOT EXISTS pdf_url VARCHAR(1024) NULL"
            )
        if "pdf_data" not in sheet_cols:
            migrations.append(
                "ALTER TABLE answer_sheets ADD COLUMN IF NOT EXISTS pdf_data BYTEA NULL"
            )

    if "reference_documents" in existing_tables:
        ref_cols = {col["name"] for col in inspector.get_columns("reference_documents")}
        if "file_data" not in ref_cols:
            migrations.append(
                "ALTER TABLE reference_documents ADD COLUMN IF NOT EXISTS file_data BYTEA NULL"
            )

    if "teacher_overrides" in existing_tables:
        override_cols = {col["name"] for col in inspector.get_columns("teacher_overrides")}
        if "teacher_feedback" not in override_cols:
            migrations.append(
                "ALTER TABLE teacher_overrides ADD COLUMN IF NOT EXISTS teacher_feedback TEXT NULL"
            )

    if "baskets" in existing_tables:
        basket_cols = {col["name"] for col in inspector.get_columns("baskets")}
        if "question_paper_structure" not in basket_cols:
            migrations.append(
                "ALTER TABLE baskets ADD COLUMN IF NOT EXISTS question_paper_structure JSONB NULL"
            )
        if "question_paper_status" not in basket_cols:
            migrations.append(
                "ALTER TABLE baskets ADD COLUMN IF NOT EXISTS question_paper_status VARCHAR(32) NOT NULL DEFAULT 'pending'"
            )
        if "question_paper_error" not in basket_cols:
            migrations.append(
                "ALTER TABLE baskets ADD COLUMN IF NOT EXISTS question_paper_error TEXT NULL"
            )
        if "question_paper_url" not in basket_cols:
            migrations.append(
                "ALTER TABLE baskets ADD COLUMN IF NOT EXISTS question_paper_url VARCHAR(1024) NULL"
            )
        if "rubric_url" not in basket_cols:
            migrations.append(
                "ALTER TABLE baskets ADD COLUMN IF NOT EXISTS rubric_url VARCHAR(1024) NULL"
            )

    if "reference_documents" in existing_tables:
        ref_cols = {col["name"] for col in inspector.get_columns("reference_documents")}
        if "file_url" not in ref_cols:
            migrations.append(
                "ALTER TABLE reference_documents ADD COLUMN IF NOT EXISTS file_url VARCHAR(1024) NULL"
            )
        if "processing_status" not in ref_cols:
            migrations.append(
                "ALTER TABLE reference_documents ADD COLUMN IF NOT EXISTS processing_status VARCHAR(32) NOT NULL DEFAULT 'processed'"
            )
        if "structured_data" not in ref_cols:
            migrations.append(
                "ALTER TABLE reference_documents ADD COLUMN IF NOT EXISTS structured_data JSONB NULL"
            )
        if "error_message" not in ref_cols:
            migrations.append(
                "ALTER TABLE reference_documents ADD COLUMN IF NOT EXISTS error_message TEXT NULL"
            )

    if migrations:
        with target_engine.begin() as conn:
            for stmt in migrations:
                conn.execute(sa.text(stmt))
                logger.info(f"Applied safe DB migration: {stmt}")

    _ensure_teacher_unique_ids(target_engine)


def _ensure_teacher_unique_ids(target_engine) -> None:
    """
    Ensure a unified reusable Teacher Registration Code exists in teacher_access_codes
    and backfill any legacy teacher account without teacher_unique_id.
    """
    from app.models import TeacherAccessCode, User

    with SessionLocal() as db:
        unified = (
            db.query(TeacherAccessCode)
            .filter(TeacherAccessCode.is_used.is_(False))
            .order_by(TeacherAccessCode.id.asc())
            .first()
        )
        if unified is None:
            unified_code = f"TCH-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}"
            while db.query(TeacherAccessCode).filter(TeacherAccessCode.code == unified_code).first() is not None:
                unified_code = f"TCH-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}"
            unified = TeacherAccessCode(
                code=unified_code,
                label="Unified Teacher Registration Code",
                is_used=False,
            )
            db.add(unified)
            db.commit()
            db.refresh(unified)
            logger.info(
                f"Created unified Teacher Registration Code in database: '{unified.code}'"
            )

        legacy_teachers = (
            db.query(User)
            .filter(User.role == "teacher", User.teacher_unique_id.is_(None))
            .order_by(User.id.asc())
            .all()
        )
        for teacher in legacy_teachers:
            teacher.teacher_unique_id = unified.code
            logger.info(
                f"Assigned unified Teacher Code '{unified.code}' to existing teacher user_id={teacher.id}."
            )

        db.commit()
