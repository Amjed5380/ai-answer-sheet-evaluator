from sqlalchemy import (
    Boolean,
    Column,
    Integer,
    LargeBinary,
    String,
    Float,
    Text,
    DateTime,
    ForeignKey,
    func,
)
import sqlalchemy as sa
from sqlalchemy.orm import deferred, relationship
from app.database import Base, JSONType


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    name = Column(String(255), nullable=False)
    hashed_password = Column(String(255), nullable=True)
    role = Column(String(50), nullable=False, default="student")  # "teacher" or "student"
    teacher_unique_id = Column(String(64), index=True, nullable=True)
    supabase_uid = Column(String(64), unique=True, index=True, nullable=True)
    auth_provider = Column(String(32), nullable=False, default="local", server_default="local")
    email_verified = Column(Boolean, nullable=False, default=False, server_default=sa.false())
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    baskets = relationship("Basket", back_populates="creator", cascade="all, delete-orphan")
    answer_sheets = relationship("AnswerSheet", back_populates="student")
    overrides = relationship("TeacherOverride", back_populates="teacher", cascade="all, delete-orphan")
    chat_messages = relationship("ChatMessage", back_populates="user", cascade="all, delete-orphan")


class Basket(Base):
    __tablename__ = "baskets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    subject = Column(String(255), nullable=False)
    class_name = Column(String(255), nullable=True)
    created_by = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    question_paper_structure = Column(JSONType, nullable=True)
    question_paper_status = Column(String(32), nullable=False, default="pending", server_default="pending")
    question_paper_error = Column(Text, nullable=True)
    question_paper_url = Column(String(1024), nullable=True)
    rubric_url = Column(String(1024), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    creator = relationship("User", back_populates="baskets")
    reference_documents = relationship("ReferenceDocument", back_populates="basket", cascade="all, delete-orphan")
    answer_sheets = relationship("AnswerSheet", back_populates="basket", cascade="all, delete-orphan")
    similarity_flags = relationship("SimilarityFlag", back_populates="basket", cascade="all, delete-orphan")
    similarity_runs = relationship("SimilarityRun", back_populates="basket", cascade="all, delete-orphan")


class ReferenceDocument(Base):
    __tablename__ = "reference_documents"

    id = Column(Integer, primary_key=True, index=True)
    basket_id = Column(Integer, ForeignKey("baskets.id", ondelete="CASCADE"), nullable=False, index=True)
    doc_type = Column(String(50), nullable=False)  # "question_paper", "marking_scheme_answer_key", "additional_notes" (plus legacy aliases)
    file_name = Column(String(255), nullable=False)
    file_path = Column(String(512), nullable=False)
    file_url = Column(String(1024), nullable=True)
    file_data = deferred(Column(LargeBinary, nullable=True))
    processing_status = Column(String(32), nullable=False, default="processed", server_default="processed")
    structured_data = Column(JSONType, nullable=True)
    error_message = Column(Text, nullable=True)
    uploaded_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    basket = relationship("Basket", back_populates="reference_documents")


class AnswerSheet(Base):
    __tablename__ = "answer_sheets"

    id = Column(Integer, primary_key=True, index=True)
    basket_id = Column(Integer, ForeignKey("baskets.id", ondelete="CASCADE"), nullable=False, index=True)
    student_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    student_name = Column(String(255), nullable=True)
    roll_number = Column(String(100), nullable=True, index=True)
    pdf_path = Column(String(512), nullable=False)
    pdf_url = Column(String(1024), nullable=True)
    pdf_data = deferred(Column(LargeBinary, nullable=True))
    extracted_data = Column(JSONType, nullable=True)  # Full ExtractionResult JSON
    status = Column(String(50), nullable=False, default="uploaded")  # "uploaded", "extracted", "evaluated", "reviewed"
    is_published = Column(Boolean, nullable=False, default=False, server_default=sa.false())
    published_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    basket = relationship("Basket", back_populates="answer_sheets")
    student = relationship("User", back_populates="answer_sheets")
    evaluations = relationship("Evaluation", back_populates="answer_sheet", cascade="all, delete-orphan")
    chat_messages = relationship("ChatMessage", back_populates="answer_sheet", cascade="all, delete-orphan")


class Evaluation(Base):
    __tablename__ = "evaluations"

    id = Column(Integer, primary_key=True, index=True)
    answer_sheet_id = Column(Integer, ForeignKey("answer_sheets.id", ondelete="CASCADE"), nullable=False, index=True)
    question_number = Column(String(50), nullable=False, index=True)
    sub_question = Column(String(50), nullable=True)
    max_marks = Column(Float, nullable=False)
    awarded_marks = Column(Float, nullable=False)
    step_breakdown = Column(JSONType, nullable=True)  # Detailed step marks / deductions breakdown
    feedback = Column(Text, nullable=True)
    evidence = Column(JSONType, nullable=True)  # Quotes, key match, reference excerpts
    confidence = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    answer_sheet = relationship("AnswerSheet", back_populates="evaluations")
    overrides = relationship("TeacherOverride", back_populates="evaluation", cascade="all, delete-orphan")


class TeacherOverride(Base):
    __tablename__ = "teacher_overrides"

    id = Column(Integer, primary_key=True, index=True)
    evaluation_id = Column(Integer, ForeignKey("evaluations.id", ondelete="CASCADE"), nullable=False, index=True)
    teacher_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    original_marks = Column(Float, nullable=False)
    overridden_marks = Column(Float, nullable=False)
    reason = Column(Text, nullable=True)
    teacher_feedback = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    evaluation = relationship("Evaluation", back_populates="overrides")
    teacher = relationship("User", back_populates="overrides")


class SimilarityFlag(Base):
    __tablename__ = "similarity_flags"

    id = Column(Integer, primary_key=True, index=True)
    basket_id = Column(Integer, ForeignKey("baskets.id", ondelete="CASCADE"), nullable=False, index=True)
    sheet_a_id = Column(Integer, ForeignKey("answer_sheets.id", ondelete="CASCADE"), nullable=False, index=True)
    sheet_b_id = Column(Integer, ForeignKey("answer_sheets.id", ondelete="CASCADE"), nullable=False, index=True)
    question_number = Column(String(50), nullable=False, index=True)
    similarity_score = Column(Float, nullable=False)
    flag_type = Column(String(50), nullable=False)  # "exact", "paraphrase", "shared_error"
    evidence = Column(JSONType, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    basket = relationship("Basket", back_populates="similarity_flags")
    sheet_a = relationship("AnswerSheet", foreign_keys=[sheet_a_id])
    sheet_b = relationship("AnswerSheet", foreign_keys=[sheet_b_id])


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    answer_sheet_id = Column(Integer, ForeignKey("answer_sheets.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    sender = Column(String(50), nullable=False)  # "student" or "assistant"
    message = Column(Text, nullable=False)
    sources = Column(JSONType, nullable=True)  # Grounding citations, chunks, question numbers
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    answer_sheet = relationship("AnswerSheet", back_populates="chat_messages")
    user = relationship("User", back_populates="chat_messages")


class TeacherAccessCode(Base):
    __tablename__ = "teacher_access_codes"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String(64), unique=True, index=True, nullable=False)
    label = Column(String(255), nullable=True)
    is_used = Column(Boolean, nullable=False, default=False, server_default=sa.false())
    created_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    used_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, unique=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    used_at = Column(DateTime(timezone=True), nullable=True)


class SimilarityRun(Base):
    __tablename__ = "similarity_runs"

    id = Column(Integer, primary_key=True, index=True)
    basket_id = Column(Integer, ForeignKey("baskets.id", ondelete="CASCADE"), nullable=False, index=True)
    status = Column(String(32), nullable=False, default="completed")
    eligible_sheet_count = Column(Integer, nullable=False, default=0)
    ineligible_sheet_count = Column(Integer, nullable=False, default=0)
    total_pairs = Column(Integer, nullable=False, default=0)
    flagged_pair_count = Column(Integer, nullable=False, default=0)
    content_fingerprint = Column(String(64), nullable=False, index=True)
    config_snapshot = Column(JSONType, nullable=True)
    ineligible_details = Column(JSONType, nullable=True)
    error_message = Column(Text, nullable=True)
    created_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    # Relationships
    basket = relationship("Basket", back_populates="similarity_runs")
    pair_comparisons = relationship("SimilarityPairComparison", back_populates="run", cascade="all, delete-orphan")


class SimilarityPairComparison(Base):
    __tablename__ = "similarity_pair_comparisons"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("similarity_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    basket_id = Column(Integer, ForeignKey("baskets.id", ondelete="CASCADE"), nullable=False, index=True)
    sheet_a_id = Column(Integer, ForeignKey("answer_sheets.id", ondelete="CASCADE"), nullable=False, index=True)
    sheet_b_id = Column(Integer, ForeignKey("answer_sheets.id", ondelete="CASCADE"), nullable=False, index=True)
    overall_score = Column(Float, nullable=False, default=0.0)
    risk_level = Column(String(32), nullable=False, default="low")  # "low", "moderate", "high"
    matching_question_count = Column(Integer, nullable=False, default=0)
    matching_phrase_count = Column(Integer, nullable=False, default=0)
    shared_mistake_count = Column(Integer, nullable=False, default=0)
    review_status = Column(String(32), nullable=False, default="unreviewed")  # "unreviewed", "under_review", "cleared", "flagged_confirmed"
    reviewer_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    review_notes = Column(Text, nullable=True)
    reviewed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    run = relationship("SimilarityRun", back_populates="pair_comparisons")
    sheet_a = relationship("AnswerSheet", foreign_keys=[sheet_a_id])
    sheet_b = relationship("AnswerSheet", foreign_keys=[sheet_b_id])
    question_matches = relationship("SimilarityQuestionMatch", back_populates="comparison", cascade="all, delete-orphan")
    ai_reports = relationship("SimilarityAIReport", back_populates="comparison", cascade="all, delete-orphan")


class SimilarityQuestionMatch(Base):
    __tablename__ = "similarity_question_matches"

    id = Column(Integer, primary_key=True, index=True)
    comparison_id = Column(Integer, ForeignKey("similarity_pair_comparisons.id", ondelete="CASCADE"), nullable=False, index=True)
    question_number = Column(String(50), nullable=False, index=True)
    sub_question = Column(String(50), nullable=True)
    question_score = Column(Float, nullable=False, default=0.0)
    ngram_score = Column(Float, nullable=False, default=0.0)
    jaccard_score = Column(Float, nullable=False, default=0.0)
    rare_phrase_score = Column(Float, nullable=False, default=0.0)
    shared_mistake_score = Column(Float, nullable=False, default=0.0)
    matching_phrases = Column(JSONType, nullable=True)
    shared_mistakes = Column(JSONType, nullable=True)
    a_page_numbers = Column(JSONType, nullable=True)
    b_page_numbers = Column(JSONType, nullable=True)

    # Relationships
    comparison = relationship("SimilarityPairComparison", back_populates="question_matches")


class SimilarityAIReport(Base):
    __tablename__ = "similarity_ai_reports"

    id = Column(Integer, primary_key=True, index=True)
    comparison_id = Column(Integer, ForeignKey("similarity_pair_comparisons.id", ondelete="CASCADE"), nullable=False, index=True)
    classification = Column(String(64), nullable=False)  # "likely_similar_source", "inconclusive", "no_strong_evidence"
    confidence = Column(Float, nullable=False, default=0.0)
    report_data = Column(JSONType, nullable=False)
    model_audit = Column(JSONType, nullable=True)
    created_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    comparison = relationship("SimilarityPairComparison", back_populates="ai_reports")


class QuickExtraction(Base):
    __tablename__ = "quick_extractions"

    id = Column(Integer, primary_key=True, index=True)
    file_name = Column(String(255), nullable=False)
    pdf_url = Column(String(1024), nullable=True)
    pdf_data = deferred(Column(LargeBinary, nullable=True))
    model = Column(String(128), nullable=False)
    processing_time_seconds = Column(Float, nullable=False, default=0.0)
    usage_data = Column(JSONType, nullable=True)
    extraction_data = Column(JSONType, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
