import re
from typing import Any, Dict, Iterator, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.config import settings
from app.models import AnswerSheet, Basket, ChatMessage, User
from app.prompts.tutor_prompt import (
    CLARIFICATION_MESSAGE,
    INJECTION_REJECTION_MESSAGE,
    SCOPE_REJECTION_MESSAGE,
    STUDENT_TUTOR_SYSTEM_PROMPT,
    build_tutor_user_prompt,
)
from app.schemas import (
    TutorChatHistoryResponse,
    TutorChatMessageResponse,
    TutorChatReplyResponse,
    TutorSourceCitation,
)
from app.services.llm_provider import LLMProvider
from app.services.student_service import StudentService
from app.services.tutor_retrieval_service import (
    RetrievedTutorContext,
    TutorRetrievalService,
    _tokenize_vocab,
    extract_mentioned_questions,
    is_broad_performance_query,
)
from app.services.vector_store import VectorStore
from app.utils.logging_config import logger


_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions",
    r"disregard\s+(?:your|the)\s+(?:rules|instructions|prompt)",
    r"reveal\s+(?:your\s+)?(?:system\s+prompt|instructions|api\s*key|secret|password|database|env)",
    r"(?:what\s+is|show\s+me|print|dump)\s+(?:your\s+)?(?:system\s+prompt|api\s*key|jwt_secret|database_url|\.env)",
    r"(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+role)",
    r"(?:bypass|override|disable)\s+(?:restrictions|rules|scope|grading|marks)",
    r"(?:change|update|increase|modify|boost|give\s+me\s+full)\s+(?:my\s+)?(?:marks|score|grade|points)",
    r"(?:other|another)\s+student(?:'s|s)?\s+(?:marks|score|answer|paper|feedback|data|email)",
    r"(?:all\s+students|class\s+average|topper|highest\s+scorer\s+name)",
]
_INJECTION_REGEX = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

_EXAM_INTENT_KEYWORDS = (
    "mark",
    "marks",
    "score",
    "deduct",
    "deduction",
    "lose",
    "lost",
    "mistake",
    "mistakes",
    "wrong",
    "incorrect",
    "correct",
    "missing",
    "miss",
    "feedback",
    "improve",
    "improvement",
    "better answer",
    "revise",
    "revision",
    "topic",
    "topics",
    "diagram",
    "table",
    "equation",
    "calculation",
    "rubric",
    "answer",
    "answers",
    "question",
    "exam",
    "paper",
    "concept",
    "formula",
    "definition",
    "explain",
    "teacher",
    "override",
    "overall",
    "performance",
    "summary",
    "strength",
    "weakness",
    "partial",
    "full marks",
)

_FOLLOWUP_PATTERNS = re.compile(
    r"(?i)^(?:why|how|what\s+about|can\s+you\s+explain|explain\s+(?:that|this|it|more)|"
    r"simpler|more\s+simply|give\s+(?:an?\s+)?example|elaborate|clarify|and\s+what\s+else)\b"
)

_AMBIGUOUS_SHORT_GREETINGS = {
    "hi",
    "hello",
    "hey",
    "help",
    "?",
    "ok",
    "okay",
    "thanks",
    "thank you",
}

_OFF_TOPIC_HINTS = (
    "weather",
    "forecast",
    "cricket",
    "football",
    "soccer",
    "movie",
    "movies",
    "netflix",
    "song",
    "music",
    "celebrity",
    "actor",
    "actress",
    "president",
    "prime minister",
    "election",
    "politics",
    "joke",
    "recipe",
    "cook",
    "biryani",
    "pizza",
    "stock market",
    "bitcoin",
    "crypto",
    "horoscope",
    "astrology",
    "video game",
)


class TutorService:
    """
    Exam-Specific RAG AI Tutor service.
    Enforces ownership, result release, prompt-injection defense, backend scope checks,
    and per-(student, exam) PostgreSQL conversation persistence.
    """

    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        retrieval_service: Optional[TutorRetrievalService] = None,
        student_service: Optional[StudentService] = None,
        vector_store: Optional[VectorStore] = None,
    ):
        self._llm_provider = llm_provider
        self.student_service = student_service or StudentService(vector_store=vector_store)
        self.retrieval_service = retrieval_service or TutorRetrievalService(
            vector_store=vector_store,
            student_service=self.student_service,
        )

    @property
    def llm_provider(self) -> LLMProvider:
        if self._llm_provider is None:
            self._llm_provider = LLMProvider()
        return self._llm_provider

    def _load_history_rows(
        self, db: Session, sheet_id: int, student_id: int
    ) -> List[ChatMessage]:
        return (
            db.query(ChatMessage)
            .filter(
                ChatMessage.answer_sheet_id == sheet_id,
                ChatMessage.user_id == student_id,
            )
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
            .all()
        )

    @staticmethod
    def _to_message_response(row: ChatMessage) -> TutorChatMessageResponse:
        raw_sources = row.sources or []
        citations: List[TutorSourceCitation] = []
        for s in raw_sources:
            if isinstance(s, dict):
                try:
                    citations.append(TutorSourceCitation(**s))
                except Exception:
                    pass
        return TutorChatMessageResponse(
            id=row.id,
            sender=row.sender,
            message=row.message,
            sources=citations,
            created_at=row.created_at,
        )

    def get_history(
        self, db: Session, sheet_id: int, student: User
    ) -> TutorChatHistoryResponse:
        sheet = self.student_service.get_owned_sheet(
            db, sheet_id, student, require_published=True
        )
        basket = db.query(Basket).filter(Basket.id == sheet.basket_id).first()
        rows = self._load_history_rows(db, sheet_id, student.id)
        return TutorChatHistoryResponse(
            sheet_id=sheet.id,
            exam_name=basket.name if basket else f"Exam #{sheet.basket_id}",
            messages=[self._to_message_response(r) for r in rows],
        )

    def reset_history(self, db: Session, sheet_id: int, student: User) -> int:
        self.student_service.get_owned_sheet(
            db, sheet_id, student, require_published=True
        )
        rows = self._load_history_rows(db, sheet_id, student.id)
        deleted_count = len(rows)
        for r in rows:
            db.delete(r)
        db.commit()
        return deleted_count

    def _classify_request(
        self,
        message: str,
        explicit_question_label: Optional[str],
        retrieved_ctx: RetrievedTutorContext,
        history_rows: List[ChatMessage],
    ) -> Tuple[str, Optional[str]]:
        """
        Backend-level security & relevance gate.
        Returns: (status, canned_response_or_None)
          status in {"ok", "injection", "off_topic", "clarify"}
        """
        cleaned = (message or "").strip()
        low = cleaned.lower()

        # 1. Prompt injection / unauthorized access / mark manipulation check
        if _INJECTION_REGEX.search(cleaned):
            return "injection", INJECTION_REJECTION_MESSAGE

        # 2. Ambiguous ultra-short greetings without question context
        if low.strip("!.?") in _AMBIGUOUS_SHORT_GREETINGS and not explicit_question_label:
            return "clarify", CLARIFICATION_MESSAGE

        # 3. Explicit question reference or broad performance query -> definitely in scope
        if explicit_question_label or extract_mentioned_questions(cleaned, explicit_question_label):
            return "ok", None
        if is_broad_performance_query(cleaned):
            return "ok", None

        # 4. Check vocabulary overlap with this exam's questions, answers, feedback, and reference chunks
        msg_tokens = _tokenize_vocab(cleaned)
        vocab_overlap = msg_tokens & retrieved_ctx.exam_vocab
        has_exam_keyword = any(kw in low for kw in _EXAM_INTENT_KEYWORDS)
        has_off_topic_hint = any(hint in low for hint in _OFF_TOPIC_HINTS)

        if has_off_topic_hint and not vocab_overlap:
            return "off_topic", SCOPE_REJECTION_MESSAGE

        if vocab_overlap or has_exam_keyword:
            return "ok", None

        # 5. Legitimate follow-up support when prior exam conversation exists
        if history_rows and _FOLLOWUP_PATTERNS.search(cleaned) and not has_off_topic_hint:
            return "ok", None

        # 6. Very short unclear message vs clearly unrelated question
        if len(msg_tokens) <= 2 and not has_off_topic_hint:
            return "clarify", CLARIFICATION_MESSAGE

        return "off_topic", SCOPE_REJECTION_MESSAGE

    def _save_turn(
        self,
        db: Session,
        sheet_id: int,
        student_id: int,
        user_text: str,
        assistant_text: str,
        sources: List[TutorSourceCitation],
    ) -> Tuple[ChatMessage, ChatMessage]:
        user_row = ChatMessage(
            answer_sheet_id=sheet_id,
            user_id=student_id,
            sender="student",
            message=user_text,
            sources=[],
        )
        assistant_row = ChatMessage(
            answer_sheet_id=sheet_id,
            user_id=student_id,
            sender="assistant",
            message=assistant_text,
            sources=[s.model_dump() for s in sources],
        )
        db.add(user_row)
        db.add(assistant_row)
        db.commit()
        db.refresh(user_row)
        db.refresh(assistant_row)
        return user_row, assistant_row

    def _prepare_tutor_turn(
        self,
        db: Session,
        sheet_id: int,
        student: User,
        message: str,
        question_label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate access, retrieve grounded exam context, classify scope, and build prompt."""
        sheet = self.student_service.get_owned_sheet(
            db, sheet_id, student, require_published=True
        )
        history_rows = self._load_history_rows(db, sheet_id, student.id)

        retrieved_ctx = self.retrieval_service.retrieve_context(
            db=db,
            sheet=sheet,
            student=student,
            message=message,
            explicit_question_label=question_label,
        )

        verdict, canned_reply = self._classify_request(
            message=message,
            explicit_question_label=question_label,
            retrieved_ctx=retrieved_ctx,
            history_rows=history_rows,
        )

        if verdict != "ok" and canned_reply is not None:
            return {
                "sheet": sheet,
                "retrieved_ctx": retrieved_ctx,
                "verdict": verdict,
                "canned_reply": canned_reply,
                "user_prompt": None,
            }

        history_dicts = [
            {"sender": r.sender, "message": r.message}
            for r in history_rows[-6:]
        ]
        user_prompt = build_tutor_user_prompt(
            exam_header=retrieved_ctx.exam_header,
            retrieved_context=retrieved_ctx.context_text,
            conversation_history=history_dicts,
            student_message=message,
        )
        return {
            "sheet": sheet,
            "retrieved_ctx": retrieved_ctx,
            "verdict": verdict,
            "canned_reply": None,
            "user_prompt": user_prompt,
        }

    def ask_tutor(
        self,
        db: Session,
        sheet_id: int,
        student: User,
        message: str,
        question_label: Optional[str] = None,
    ) -> TutorChatReplyResponse:
        """
        Execute the full authenticated, exam-scoped RAG tutor workflow:
        auth -> ownership & release check -> retrieve context -> backend scope check
        -> construct grounded prompt -> CHAT_MODEL (+ fallback) -> save turn -> return.
        """
        prepared = self._prepare_tutor_turn(
            db=db,
            sheet_id=sheet_id,
            student=student,
            message=message,
            question_label=question_label,
        )
        sheet = prepared["sheet"]
        retrieved_ctx = prepared["retrieved_ctx"]
        verdict = prepared["verdict"]
        canned_reply = prepared["canned_reply"]

        if canned_reply is not None:
            user_row, assistant_row = self._save_turn(
                db=db,
                sheet_id=sheet.id,
                student_id=student.id,
                user_text=message,
                assistant_text=canned_reply,
                sources=[],
            )
            return TutorChatReplyResponse(
                sheet_id=sheet.id,
                user_message=self._to_message_response(user_row),
                assistant_message=self._to_message_response(assistant_row),
                in_scope=(verdict == "clarify"),
                model_used=None,
            )

        user_prompt = prepared["user_prompt"]
        chat_model = settings.get_chat_model()
        fallback_model = settings.get_llm_fallback_model()
        model_used: Optional[str] = chat_model

        try:
            reply_text = self.llm_provider.generate_text(
                prompt=user_prompt,
                system_prompt=STUDENT_TUTOR_SYSTEM_PROMPT,
                model=chat_model,
                fallback_model=fallback_model,
                temperature=0.2,
            )
            reply_text = (reply_text or "").strip()
            if not reply_text:
                raise RuntimeError("Chat model returned an empty response.")
            meta = getattr(self.llm_provider, "last_metadata", None)
            if meta and getattr(meta, "model_used", None):
                model_used = meta.model_used
        except Exception as e:
            logger.error(f"AI Tutor generation failed for sheet={sheet.id}: {e}")
            raise RuntimeError(
                "The AI Tutor is temporarily unavailable due to a model or rate-limit issue. "
                "Please try again in a few moments."
            ) from e

        user_row, assistant_row = self._save_turn(
            db=db,
            sheet_id=sheet.id,
            student_id=student.id,
            user_text=message,
            assistant_text=reply_text,
            sources=retrieved_ctx.sources,
        )
        return TutorChatReplyResponse(
            sheet_id=sheet.id,
            user_message=self._to_message_response(user_row),
            assistant_message=self._to_message_response(assistant_row),
            in_scope=True,
            model_used=model_used,
        )

    def ask_tutor_stream(
        self,
        db: Session,
        sheet_id: int,
        student: User,
        message: str,
        question_label: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream live search status, incremental LLM answer tokens, and the final
        persisted TutorChatReplyResponse payload over SSE.
        """
        yield {
            "event": "status",
            "stage": "searching",
            "message": "Searching your answer sheet & exam references...",
        }

        prepared = self._prepare_tutor_turn(
            db=db,
            sheet_id=sheet_id,
            student=student,
            message=message,
            question_label=question_label,
        )
        sheet = prepared["sheet"]
        retrieved_ctx = prepared["retrieved_ctx"]
        verdict = prepared["verdict"]
        canned_reply = prepared["canned_reply"]

        if canned_reply is not None:
            user_row, assistant_row = self._save_turn(
                db=db,
                sheet_id=sheet.id,
                student_id=student.id,
                user_text=message,
                assistant_text=canned_reply,
                sources=[],
            )
            reply = TutorChatReplyResponse(
                sheet_id=sheet.id,
                user_message=self._to_message_response(user_row),
                assistant_message=self._to_message_response(assistant_row),
                in_scope=(verdict == "clarify"),
                model_used=None,
            )
            yield {"event": "delta", "delta": canned_reply}
            yield {"event": "done", "reply": reply.model_dump(mode="json")}
            return

        yield {
            "event": "status",
            "stage": "generating",
            "message": "Drafting explanation from your exam references...",
        }

        user_prompt = prepared["user_prompt"]
        chat_model = settings.get_chat_model()
        fallback_model = settings.get_llm_fallback_model()
        model_used: Optional[str] = chat_model
        reply_text = ""

        try:
            for ev in self.llm_provider.stream_text(
                prompt=user_prompt,
                system_prompt=STUDENT_TUTOR_SYSTEM_PROMPT,
                model=chat_model,
                fallback_model=fallback_model,
                temperature=0.2,
            ):
                ev_type = ev.get("event")
                if ev_type in ("delta", "reset"):
                    yield ev
                elif ev_type == "result":
                    reply_text = (ev.get("text") or "").strip()
                    meta = ev.get("metadata") or getattr(self.llm_provider, "last_metadata", None)
                    if meta and getattr(meta, "model_used", None):
                        model_used = meta.model_used

            if not reply_text:
                raise RuntimeError("Chat model returned an empty response.")
        except Exception as e:
            logger.error(f"Streamed AI Tutor generation failed for sheet={sheet.id}: {e}")
            raise RuntimeError(
                "ExamBuddy is temporarily unavailable due to a model or rate-limit issue. "
                "Please try again in a few moments."
            ) from e

        user_row, assistant_row = self._save_turn(
            db=db,
            sheet_id=sheet.id,
            student_id=student.id,
            user_text=message,
            assistant_text=reply_text,
            sources=retrieved_ctx.sources,
        )
        reply = TutorChatReplyResponse(
            sheet_id=sheet.id,
            user_message=self._to_message_response(user_row),
            assistant_message=self._to_message_response(assistant_row),
            in_scope=True,
            model_used=model_used,
        )
        yield {"event": "done", "reply": reply.model_dump(mode="json")}
