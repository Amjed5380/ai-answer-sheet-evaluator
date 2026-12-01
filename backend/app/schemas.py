from datetime import datetime
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator
from typing import Literal, Optional, List

class StudentMetadata(BaseModel):
    name: Optional[str] = Field(None, description="Student's name if written on the answer sheet, else null")
    roll_number: Optional[str] = Field(None, description="Student's roll/registration number if written, else null")
    total_pages_processed: int = Field(..., description="Total number of pages processed in the PDF")

class ContentBlock(BaseModel):
    type: str = Field(
        ...,
        description="Type of content block: 'text' for verbatim handwritten/printed text segments, or 'visual' for diagrams, flowcharts, graphs, tables, circuits, or sketches"
    )
    # Text block fields (when type == 'text')
    text: Optional[str] = Field(
        None,
        description="Word-for-word, character-for-character transcription of this text segment. Preserves spelling errors, grammatical mistakes, repeated words, incomplete sentences, unfinished formulas, LaTeX math ($...$ or $$...$$), [struck: ...] for crossed-out text, and [illegible] for unreadable handwriting. Omit or null for visual blocks."
    )
    # Visual block fields (when type == 'visual')
    visual_type: Optional[str] = Field(
        None,
        description="For 'visual' blocks: Type of visual: diagram, flowchart, graph, circuit, table, data structure, sketch, etc."
    )
    exact_labels_written: List[str] = Field(
        default_factory=list,
        description="For 'visual' blocks: Every exact label, text, number, variable, or symbol written inside or next to the visual"
    )
    detailed_description: Optional[str] = Field(
        None,
        description="For 'visual' blocks: Objective, highly detailed description of shapes, arrows, arrow directions, axes, connections, values, components, and layout"
    )

class VisualDescription(BaseModel):
    """Retained for backward compatibility and visual helper representations."""
    visual_type: str = Field(..., description="Type of visual: diagram, flowchart, graph, circuit, table, data structure, sketch, etc.")
    exact_labels_written: List[str] = Field(default_factory=list, description="Every exact label, text, number, or symbol written inside or next to the visual")
    detailed_description: str = Field(..., description="Objective, highly detailed description of shapes, arrows, directions, axes, connections, values, components, and layout")

class Answer(BaseModel):
    question_number: str = Field(..., description="Question label as written, e.g., '1', '2(a)', 'Q3', '3.', 'a)', 'i)', 'ii)'")
    page_numbers: List[int] = Field(..., description="List of 1-based page numbers where this answer appears (handles continuation across pages)")
    content_blocks: List[ContentBlock] = Field(
        default_factory=list,
        description="Ordered sequence of text and visual blocks preserving the exact chronological reading order and physical placement on the answer sheet (e.g. text before figure, figure, text after figure)"
    )
    legibility_notes: Optional[str] = Field(None, description="Notes on any handwriting ambiguity, unreadable sections, or confidence flags")

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_fields(cls, data):
        """Ensures backward compatibility if legacy answers with verbatim_text and visual_descriptions are parsed."""
        if isinstance(data, dict):
            if "content_blocks" not in data or not data.get("content_blocks"):
                blocks = []
                if data.get("verbatim_text"):
                    blocks.append({"type": "text", "text": data["verbatim_text"]})
                for v in data.get("visual_descriptions", []):
                    if isinstance(v, dict):
                        blocks.append({
                            "type": "visual",
                            "visual_type": v.get("visual_type"),
                            "exact_labels_written": v.get("exact_labels_written", []),
                            "detailed_description": v.get("detailed_description")
                        })
                    elif hasattr(v, "visual_type"):
                        blocks.append({
                            "type": "visual",
                            "visual_type": getattr(v, "visual_type", "diagram"),
                            "exact_labels_written": getattr(v, "exact_labels_written", []),
                            "detailed_description": getattr(v, "detailed_description", "")
                        })
                data["content_blocks"] = blocks
        return data

    @property
    def verbatim_text(self) -> str:
        """Aggregated verbatim text across all text blocks for convenience."""
        return "\n\n".join(b.text for b in self.content_blocks if b.type == "text" and b.text)

    @property
    def has_visuals(self) -> bool:
        """True if any content block is of type 'visual'."""
        return any(b.type == "visual" for b in self.content_blocks)

    @property
    def visual_descriptions(self) -> List[VisualDescription]:
        """Provides visual blocks as VisualDescription models for legacy consumers."""
        return [
            VisualDescription(
                visual_type=b.visual_type or "diagram",
                exact_labels_written=b.exact_labels_written,
                detailed_description=b.detailed_description or ""
            )
            for b in self.content_blocks if b.type == "visual"
        ]

class ExtractionResult(BaseModel):
    student_metadata: StudentMetadata = Field(..., description="Student and document metadata")
    answers: List[Answer] = Field(default_factory=list, description="List of segmented answers extracted question-wise with ordered content blocks")

# API response wrapper models
class TokenUsage(BaseModel):
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None

class ExtractionResponse(BaseModel):
    success: bool
    model: str
    processing_time_seconds: float
    usage: TokenUsage
    extraction: ExtractionResult
    saved_file: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)

class HealthResponse(BaseModel):
    status: str
    gemini_configured: bool
    model: str
    max_pdf_size_mb: int


# ------------------------------------------------------------------------------
# Authentication & User Schemas (Step 2)
# ------------------------------------------------------------------------------

class UserRegisterRequest(BaseModel):
    email: EmailStr
    name: str = Field(..., min_length=2, max_length=255)
    password: str = Field(..., min_length=6, max_length=72)
    role: Literal["teacher", "student"] = Field(default="student")

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Name must be at least 2 characters.")
        return cleaned


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=72)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        return v.strip().lower()


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    name: str
    role: str
    created_at: Optional[datetime] = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


# ------------------------------------------------------------------------------
# Exam Basket & Reference Document Schemas (Step 3)
# ------------------------------------------------------------------------------

class BasketCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=255)
    subject: str = Field(..., min_length=2, max_length=255)
    class_name: Optional[str] = Field(default=None, max_length=255)

    @field_validator("name", "subject")
    @classmethod
    def strip_required(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Must be at least 2 characters.")
        return cleaned

    @field_validator("class_name")
    @classmethod
    def strip_optional(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned if cleaned else None


class BasketUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=255)
    subject: Optional[str] = Field(default=None, min_length=2, max_length=255)
    class_name: Optional[str] = Field(default=None, max_length=255)


class BasketResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    subject: str
    class_name: Optional[str] = None
    created_by: int
    created_at: Optional[datetime] = None
    reference_count: int = 0
    sheet_count: int = 0


class ReferenceDocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    basket_id: int
    doc_type: str
    file_name: str
    file_path: str
    uploaded_at: Optional[datetime] = None
    chunks_indexed: Optional[int] = None
