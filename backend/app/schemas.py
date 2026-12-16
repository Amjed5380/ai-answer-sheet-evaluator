from datetime import datetime
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator
from typing import Any, Dict, Literal, Optional, List

class StudentMetadata(BaseModel):
    name: Optional[str] = Field(None, description="Student's name if written on the answer sheet, else null")
    roll_number: Optional[str] = Field(None, description="Student's roll/registration number if written, else null")
    total_pages_processed: int = Field(..., description="Total number of pages processed in the PDF")

class TableRow(BaseModel):
    """Represents a single horizontal row of cells inside an extracted table."""
    cells: List[str] = Field(
        default_factory=list,
        description="Cell texts in left-to-right column order aligned with table_headers. Use '' for empty cells."
    )


class TableColumn(BaseModel):
    """Column metadata inside a strictly preserved handwritten table."""
    column_index: int = Field(..., ge=0, description="0-based left-to-right column index")
    column_id: str = Field(..., description="Stable column identifier such as 'col_0', 'col_1'")
    header: str = Field(default="", description="Exact column header title written by the student, or '' if untitled")


class TableCellSegment(BaseModel):
    """Logical segment inside a table cell (keeps headings separate from explanations/examples)."""
    segment_type: str = Field(
        default="text",
        description="Segment kind inside cell: 'heading', 'explanation', 'example', 'bullet', or 'text'"
    )
    text: str = Field(default="", description="Verbatim text of this segment")


class TableCell(BaseModel):
    """Single physical table cell with strict row/column coordinates, line-level text, and segments."""
    column_index: int = Field(..., ge=0, description="0-based column index matching columns list")
    column_id: str = Field(..., description="Matching column_id from columns list (e.g. 'col_1')")
    row_span: int = Field(default=1, ge=1, description="Number of vertically merged rows (default 1)")
    col_span: int = Field(default=1, ge=1, description="Number of horizontally merged columns (default 1)")
    text: str = Field(default="", description="Complete cell text verbatim preserving line breaks ('' if empty cell)")
    lines: List[str] = Field(
        default_factory=list,
        description="Individual handwritten lines inside this cell in exact top-to-bottom order"
    )
    segments: List[TableCellSegment] = Field(
        default_factory=list,
        description="Ordered logical segments inside the cell (separate multiple logical points, headings, and explanations)"
    )
    bounding_box: Optional[List[int]] = Field(
        default=None,
        description="Optional normalized [ymin, xmin, ymax, xmax] bounding box (0-1000) only when derived from image; null if unavailable"
    )
    uncertain: bool = Field(default=False, description="True if any part of this cell contains [illegible] or uncertain text")
    ocr_confidence: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Optional confidence score (0.0-1.0) if available, else null"
    )


class StructuredTableRow(BaseModel):
    """Explicitly indexed physical table row preserving cell boundaries and reading order."""
    row_index: int = Field(..., ge=0, description="0-based physical data row index top-to-bottom")
    cells: List[TableCell] = Field(default_factory=list, description="Ordered cells belonging to this physical row")


class LogicalTableCell(BaseModel):
    """One column's answer point inside a logical comparison/data point."""
    column_index: int = Field(..., ge=0, description="0-based column index matching columns list")
    column_id: str = Field(..., description="Matching column_id from columns list")
    text: str = Field(default="", description="Verbatim text for this single logical point in this column")
    lines: List[str] = Field(default_factory=list, description="Handwritten lines making up this logical point")
    segment_type: str = Field(
        default="point",
        description="Logical point kind: 'point', 'heading', 'explanation', 'example', or 'empty'"
    )
    uncertain: bool = Field(default=False, description="True if part of this point is illegible or uncertain")


class LogicalPointRow(BaseModel):
    """Represents one distinct logical row/comparison point across columns, even if stacked inside a shared physical row."""
    point_id: int = Field(..., ge=1, description="1-based sequential logical point number top-to-bottom")
    physical_row_index: Optional[int] = Field(
        default=None, ge=0,
        description="0-based physical row index where this logical point appears, if applicable"
    )
    cells: List[LogicalTableCell] = Field(
        default_factory=list,
        description="Left-to-right cells aligned 1-to-1 with columns"
    )


class StructuredTable(BaseModel):
    """Strict structural table representation preserving physical rows, columns, cells, lines, segments, and logical points."""
    table_id: str = Field(..., description="Unique table identifier within the answer, e.g. 'q1_table_1'")
    page_number: int = Field(..., ge=1, description="1-based page number where the table appears")
    table_title: Optional[str] = Field(default=None, description="Title/caption written for the table if any, else null")
    visual_type: str = Field(default="comparison_table", description="Table subtype: 'comparison_table', 'data_table', 'matrix', etc.")
    column_count: int = Field(..., ge=1, description="Detected column count (do not assume 2 columns)")
    row_count: int = Field(..., ge=0, description="Detected number of physical data rows")
    columns: List[TableColumn] = Field(default_factory=list, description="Ordered left-to-right column definitions (headers row)")
    rows: List[StructuredTableRow] = Field(default_factory=list, description="Ordered physical data rows top-to-bottom")
    logical_points: List[LogicalPointRow] = Field(
        default_factory=list,
        description="Ordered logical comparison/data points (1 per distinct point, never merging two distinct points into one row)"
    )
    extraction_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Optional overall table confidence (0.0-1.0)")


class DiagramComponent(BaseModel):
    """One labeled box, node, block, or region inside a student's drawn diagram."""
    id: str = Field(..., description="Unique component ID within this diagram, e.g. 'component_1'")
    label: str = Field(..., description="Exact label written by the student (preserve typos/mistakes verbatim)")
    position: Optional[str] = Field(default=None, description="Spatial placement such as 'top', 'middle', 'bottom_left', 'inside_memory_area'")
    container_id: Optional[str] = Field(default=None, description="Parent enclosing component id if nested inside another box, else null")


class DiagramConnection(BaseModel):
    """Explicit arrow, line, or connection between two diagram components preserving direction & mistakes."""
    source: str = Field(..., description="Source component id (or label if unboxed)")
    target: str = Field(..., description="Target component id (or label if unboxed)")
    direction: str = Field(
        default="one_way",
        description="Arrow direction as drawn: 'one_way' (source -> target), 'bidirectional' (double-headed), or 'undirected' (plain line without arrowheads)"
    )
    orientation: Optional[str] = Field(default=None, description="'vertical', 'horizontal', or 'diagonal'")
    label: Optional[str] = Field(default=None, description="Optional text label written on/beside the arrow")
    uncertain: bool = Field(default=False, description="True if arrow connection or arrowhead is ambiguous/unclear")


class StructuredDiagram(BaseModel):
    """Structured representation of a handwritten diagram, flowchart, circuit, or architecture figure."""
    visual_type: str = Field(default="block_diagram", description="Diagram classification such as 'block_diagram', 'flowchart', 'circuit', 'uml_diagram'")
    visual_description: str = Field(
        ...,
        description="Concise factual description covering: subject, components, spatial placement/containment, every arrow's start/end/direction, and preserved student mistakes"
    )
    components: List[DiagramComponent] = Field(default_factory=list, description="All visible drawn components/boxes/nodes with exact written labels")
    connections: List[DiagramConnection] = Field(default_factory=list, description="All explicit arrows and connector lines between components")
    labels: List[str] = Field(default_factory=list, description="Additional standalone labels written in/around the figure")
    uncertain_elements: List[str] = Field(default_factory=list, description="Illegible labels or ambiguous arrow connections")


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
        description="For 'visual' blocks: Type of visual: table, block_diagram, flowchart, graph, circuit, uml_diagram, sketch, etc."
    )
    exact_labels_written: List[str] = Field(
        default_factory=list,
        description="For 'visual' blocks without structured_diagram/structured_table: every exact label, variable, or symbol written inside/next to the visual"
    )
    detailed_description: Optional[str] = Field(
        None,
        description="For 'visual' blocks without structured_diagram: concise objective description of visual layout and connections"
    )
    table_headers: List[str] = Field(
        default_factory=list,
        description="Legacy/summary column header titles (auto-synced from structured_table when structured_table is provided)."
    )
    table_rows: List[TableRow] = Field(
        default_factory=list,
        description="Legacy/summary rows (auto-synced from structured_table.logical_points or rows when structured_table is provided)."
    )
    structured_table: Optional[StructuredTable] = Field(
        default=None,
        description="For table visuals: strict structural table with headers/columns, physical rows, logical_points, line-level text, and segments."
    )
    structured_diagram: Optional[StructuredDiagram] = Field(
        default=None,
        description="For non-table visual diagrams/flowcharts/circuits: structured components, spatial relationships, arrow connections, labels, and uncertainties."
    )

    @model_validator(mode="after")
    def sync_table_fields(self) -> "ContentBlock":
        """Backfill summary/legacy visual fields deterministically from structured_table and structured_diagram."""
        if self.structured_table is not None:
            if not self.table_headers and self.structured_table.columns:
                self.table_headers = [col.header for col in self.structured_table.columns]
            if not self.table_rows:
                if self.structured_table.logical_points:
                    self.table_rows = [
                        TableRow(cells=[c.text for c in pt.cells])
                        for pt in self.structured_table.logical_points
                    ]
                elif self.structured_table.rows:
                    self.table_rows = [
                        TableRow(cells=[c.text for c in row.cells])
                        for row in self.structured_table.rows
                    ]
        if self.structured_diagram is not None:
            if not self.detailed_description and self.structured_diagram.visual_description:
                self.detailed_description = self.structured_diagram.visual_description
            if not self.exact_labels_written:
                merged_labels: List[str] = []
                for comp in self.structured_diagram.components:
                    if comp.label and comp.label not in merged_labels:
                        merged_labels.append(comp.label)
                for lbl in self.structured_diagram.labels:
                    if lbl and lbl not in merged_labels:
                        merged_labels.append(lbl)
                self.exact_labels_written = merged_labels
        return self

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


class CompactTableRepair(BaseModel):
    """Lean schema for high-accuracy single-page table extraction (expanded deterministically in Python)."""
    table_title: Optional[str] = Field(default=None, description="Table title/caption if written, else null")
    headers: List[str] = Field(..., description="Exact column header titles from the top row of the table")
    rows: List[TableRow] = Field(
        default_factory=list,
        description="One entry per distinct horizontal table row / comparison point top-to-bottom. Never merge two distinct points into one row."
    )


class CompactContentBlock(BaseModel):
    """Low-token whole-PDF content block for Gemini extraction before deterministic structural expansion."""
    type: str = Field(..., description="'text' or 'visual'")
    text: Optional[str] = Field(default=None, description="Verbatim text for 'text' blocks, null for 'visual'")
    visual_type: Optional[str] = Field(default=None, description="For 'visual': 'table', 'block_diagram', 'flowchart', 'circuit', etc.")
    table_title: Optional[str] = Field(default=None, description="For 'table' visuals: table title if written")
    table_headers: List[str] = Field(default_factory=list, description="For 'table' visuals: exact column header titles left-to-right")
    table_rows: List[TableRow] = Field(
        default_factory=list,
        description="For 'table' visuals: one entry per distinct horizontal row or comparison point top-to-bottom"
    )
    structured_diagram: Optional[StructuredDiagram] = Field(
        default=None,
        description="For non-table visuals (diagrams, flowcharts, circuits): components, connections, description, labels, uncertainties"
    )
    exact_labels_written: List[str] = Field(default_factory=list, description="Only when structured_diagram is null")
    detailed_description: Optional[str] = Field(default=None, description="Concise factual visual description")


class CompactAnswer(BaseModel):
    question_number: str = Field(..., description="Question label as written, e.g. '1', '2(a)', 'Q3'")
    page_numbers: List[int] = Field(..., description="1-based page numbers where this answer appears")
    content_blocks: List[CompactContentBlock] = Field(default_factory=list)
    legibility_notes: Optional[str] = Field(default=None)


class CompactExtractionResult(BaseModel):
    """Lean whole-PDF extraction result converted deterministically into canonical ExtractionResult."""
    student_metadata: StudentMetadata
    answers: List[CompactAnswer] = Field(default_factory=list)

    def to_canonical(self) -> ExtractionResult:
        canon_answers: List[Answer] = []
        for ans in self.answers:
            canon_blocks: List[ContentBlock] = []
            for blk in ans.content_blocks:
                canon_blocks.append(
                    ContentBlock(
                        type=blk.type,
                        text=blk.text,
                        visual_type=blk.visual_type,
                        exact_labels_written=blk.exact_labels_written,
                        detailed_description=blk.detailed_description,
                        table_headers=blk.table_headers,
                        table_rows=blk.table_rows,
                        structured_diagram=blk.structured_diagram,
                    )
                )
            canon_answers.append(
                Answer(
                    question_number=ans.question_number,
                    page_numbers=ans.page_numbers,
                    content_blocks=canon_blocks,
                    legibility_notes=ans.legibility_notes,
                )
            )
        return ExtractionResult(student_metadata=self.student_metadata, answers=canon_answers)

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
    pdf_url: Optional[str] = None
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
    teacher_unique_id: Optional[str] = Field(default=None, max_length=64)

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

    @field_validator("teacher_unique_id")
    @classmethod
    def normalize_teacher_id_register(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip().upper()
        return cleaned or None


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=72)
    remember_me: bool = Field(default=True)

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
    teacher_unique_id: Optional[str] = None
    auth_provider: Optional[str] = "local"
    email_verified: Optional[bool] = False
    created_at: Optional[datetime] = None

    @field_validator("auth_provider", mode="before")
    @classmethod
    def default_auth_provider(cls, v: Optional[str]) -> str:
        return v or "local"

    @field_validator("email_verified", mode="before")
    @classmethod
    def default_email_verified(cls, v: Optional[bool]) -> bool:
        return bool(v) if v is not None else False


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class TeacherIdVerifyRequest(BaseModel):
    teacher_unique_id: str = Field(..., min_length=4, max_length=64)

    @field_validator("teacher_unique_id")
    @classmethod
    def normalize_teacher_id_verify(cls, v: str) -> str:
        return v.strip().upper()


class SupabaseAuthExchangeRequest(BaseModel):
    access_token: str = Field(..., min_length=10)
    role: Optional[Literal["teacher", "student"]] = None
    name: Optional[str] = Field(default=None, max_length=255)
    teacher_unique_id: Optional[str] = Field(default=None, max_length=64)
    remember_me: bool = Field(default=True)

    @field_validator("name")
    @classmethod
    def clean_optional_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or None

    @field_validator("teacher_unique_id")
    @classmethod
    def normalize_teacher_id_exchange(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip().upper()
        return cleaned or None


class SupabaseAuthExchangeResponse(BaseModel):
    needs_onboarding: bool = False
    access_token: Optional[str] = None
    token_type: str = "bearer"
    user: Optional[UserResponse] = None
    email: Optional[str] = None
    suggested_name: Optional[str] = None


class TeacherAccessCodeCreateRequest(BaseModel):
    code: Optional[str] = Field(default=None, min_length=4, max_length=64)
    label: Optional[str] = Field(default=None, max_length=255)

    @field_validator("code")
    @classmethod
    def normalize_code(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip().upper()
        if not cleaned:
            return None
        if len(cleaned) < 4:
            raise ValueError("Teacher Unique ID must be at least 4 characters.")
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("Teacher Unique ID cannot contain spaces.")
        return cleaned

    @field_validator("label")
    @classmethod
    def clean_label(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or None


class TeacherAccessCodeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    code: str
    label: Optional[str] = None
    is_used: bool
    created_by: Optional[int] = None
    used_by: Optional[int] = None
    created_at: Optional[datetime] = None
    used_at: Optional[datetime] = None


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
    has_question_paper: bool = False
    has_marking_scheme_answer_key: bool = False
    has_additional_notes: bool = False
    question_paper_status: str = "pending"
    question_paper_error: Optional[str] = None
    question_paper_url: Optional[str] = None
    rubric_url: Optional[str] = None
    question_paper_structure: Optional[Dict[str, Any]] = None
    release_status: Literal["draft", "ready_to_release", "released"] = "draft"
    ready_to_release_count: int = 0
    published_sheet_count: int = 0
    incomplete_sheet_count: int = 0
    unlinked_sheet_count: int = 0


class ReferenceDocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    basket_id: int
    doc_type: str
    file_name: str
    file_path: str
    file_url: Optional[str] = None
    processing_status: str = "processed"
    structured_data: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    uploaded_at: Optional[datetime] = None
    chunks_indexed: Optional[int] = None


class QuestionPaperSubQuestion(BaseModel):
    sub_question: str = Field(..., description="Lowercase subpart identifier e.g. 'a', 'b', 'i'")
    label: str = Field(..., description="Normalized full label e.g. '1(a)'")
    question_text: str = Field(default="", description="Question prompt/subpart text")
    max_marks: float = Field(..., ge=0.0, description="Marks allotted exclusively to this subpart")
    choice_group_id: Optional[str] = Field(default=None, description="Choice group ID if OR/any-N applies within parent")


class QuestionPaperQuestion(BaseModel):
    question_number: str = Field(..., description="Canonical main question number string e.g. '1', '2'")
    label: str = Field(..., description="Display label e.g. 'Q1'")
    question_text: str = Field(default="", description="Main question stem")
    max_marks: float = Field(..., ge=0.0, description="Authoritative total maximum marks for this question")
    is_compulsory: bool = Field(default=True, description="False if part of an optional OR/Any-N choice group")
    choice_group_id: Optional[str] = Field(default=None, description="Choice group ID if optional")
    sub_questions: List[QuestionPaperSubQuestion] = Field(default_factory=list)

    @field_validator("max_marks")
    @classmethod
    def _validate_positive_max_marks(cls, v: float) -> float:
        if v <= 0.0:
            raise ValueError("max_marks must be greater than 0")
        return v


class InternalChoiceGroup(BaseModel):
    group_id: str = Field(..., description="Unique group ID e.g. 'choice_part_b'")
    description: str = Field(default="", description="Rule description e.g. 'Answer Q5(a) OR Q5(b)'")
    question_labels: List[str] = Field(default_factory=list, description="Included labels e.g. ['5(a)', '5(b)']")
    required_count: int = Field(default=1, ge=1)
    max_group_marks: float = Field(..., ge=0.0)

    @field_validator("max_group_marks")
    @classmethod
    def _validate_positive_group_marks(cls, v: float) -> float:
        if v <= 0.0:
            raise ValueError("max_group_marks must be greater than 0")
        return v


class QuestionPaperStructure(BaseModel):
    exam_title: Optional[str] = Field(default=None)
    total_max_marks: float = Field(..., ge=0.0, description="Authoritative maximum total marks of the exam")
    instructions: List[str] = Field(default_factory=list)
    internal_choice_groups: List[InternalChoiceGroup] = Field(default_factory=list)
    questions: List[QuestionPaperQuestion] = Field(default_factory=list)

    @field_validator("total_max_marks")
    @classmethod
    def _validate_positive_total_marks(cls, v: float) -> float:
        if v <= 0.0:
            raise ValueError("total_max_marks must be greater than 0")
        return v


class BasketBulkReleaseResponse(BaseModel):
    basket_id: int
    action: Literal["released", "unpublished"]
    release_status: Literal["draft", "ready_to_release", "released"]
    released_count: int = 0
    already_released_count: int = 0
    unpublished_count: int = 0
    skipped_incomplete_count: int = 0
    skipped_unlinked_count: int = 0
    message: str


# ------------------------------------------------------------------------------
# Answer Sheet Similarity, Side-by-Side Comparison & AI Investigation Schemas
# ------------------------------------------------------------------------------

class SimilarityCompareRequest(BaseModel):
    force_recompute: bool = False


class SimilarityReviewUpdateRequest(BaseModel):
    review_status: Literal["unreviewed", "under_review", "cleared", "flagged_confirmed"]
    review_notes: Optional[str] = Field(default=None, max_length=4000)


class SimilarityInvestigateRequest(BaseModel):
    include_visual_verification: bool = False
    force_reanalyze: bool = False


class SimilarityQuestionMatchResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: Optional[int] = None
    question_number: str
    sub_question: Optional[str] = None
    question_label: str = ""
    question_score: float
    ngram_score: float
    jaccard_score: float
    rare_phrase_score: float
    shared_mistake_score: float
    matching_phrases: List[Dict[str, Any]] = Field(default_factory=list)
    shared_mistakes: List[Dict[str, Any]] = Field(default_factory=list)
    a_page_numbers: List[int] = Field(default_factory=list)
    b_page_numbers: List[int] = Field(default_factory=list)


class SimilarityPairSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    basket_id: int
    sheet_a_id: int
    sheet_b_id: int
    student_a_name: Optional[str] = None
    student_a_roll: Optional[str] = None
    student_b_name: Optional[str] = None
    student_b_roll: Optional[str] = None
    overall_score: float
    risk_level: Literal["low", "moderate", "high"]
    matching_question_count: int
    matching_phrase_count: int
    shared_mistake_count: int
    review_status: Literal["unreviewed", "under_review", "cleared", "flagged_confirmed"] = "unreviewed"
    review_notes: Optional[str] = None
    reviewed_at: Optional[datetime] = None
    has_ai_report: bool = False


class SimilarityRunSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    basket_id: int
    status: str
    eligible_sheet_count: int
    ineligible_sheet_count: int
    total_pairs: int
    flagged_pair_count: int
    cached: bool = False
    ineligible_details: List[Dict[str, Any]] = Field(default_factory=list)
    config_snapshot: Optional[Dict[str, Any]] = None
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class SimilarityRunDetailResponse(SimilarityRunSummaryResponse):
    pairs: List[SimilarityPairSummaryResponse] = Field(default_factory=list)


class AISimilarityQuestionFinding(BaseModel):
    question_label: str
    assessment: str
    identical_passages: List[str] = Field(default_factory=list)
    shared_unusual_mistakes: List[str] = Field(default_factory=list)
    independent_differences: List[str] = Field(default_factory=list)
    common_terminology_note: str = ""


class AISimilarityReportOutput(BaseModel):
    """Structured output generated independently by the LLM from ONLY Sheet A & Sheet B digitized answers."""
    classification: Literal["likely_similar_source", "inconclusive", "no_strong_evidence"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    executive_summary: str
    question_wise_findings: List[AISimilarityQuestionFinding] = Field(default_factory=list)
    exact_matching_passages: List[str] = Field(default_factory=list)
    shared_mistakes: List[str] = Field(default_factory=list)
    differences: List[str] = Field(default_factory=list)
    common_technical_content_note: str = ""
    potential_copying_indicators: List[str] = Field(default_factory=list)
    final_conclusion: str = ""
    recommendation_for_teacher: str = ""


class SimilarityAIReportResponse(BaseModel):
    id: int
    comparison_id: int
    classification: Literal["likely_similar_source", "inconclusive", "no_strong_evidence"]
    confidence: float
    report_data: Dict[str, Any]
    model_audit: Optional[Dict[str, Any]] = None
    disclaimer: str = "Investigative AI assessment for teacher review only — not proof of academic misconduct."
    created_at: Optional[datetime] = None


class SimilarityComparisonDetailResponse(SimilarityPairSummaryResponse):
    question_matches: List[SimilarityQuestionMatchResponse] = Field(default_factory=list)
    ai_report: Optional[SimilarityAIReportResponse] = None


class SideBySideSheetPayload(BaseModel):
    sheet_id: int
    student_name: Optional[str] = None
    roll_number: Optional[str] = None
    total_pages: int = 1
    answers: List[Dict[str, Any]] = Field(default_factory=list)


class SideBySidePapersResponse(BaseModel):
    comparison_id: int
    basket_id: int
    sheet_a: SideBySideSheetPayload
    sheet_b: SideBySideSheetPayload
    question_matches: List[SimilarityQuestionMatchResponse] = Field(default_factory=list)
    review_status: str
    review_notes: Optional[str] = None


# ------------------------------------------------------------------------------
# Answer Sheet & Evaluation Schemas (Step 4)
# ------------------------------------------------------------------------------

class StepMarkItem(BaseModel):
    criterion: str = Field(..., description="Short rubric criterion or point checked")
    max_marks: float = Field(..., ge=0.0)
    awarded_marks: float = Field(..., ge=0.0)
    comment: str = Field(default="", description="Brief note on how marks were awarded or deducted")


class ScoringUnitEval(BaseModel):
    """One independently markable scoring unit mapped from the official rubric to the student's answer."""
    scoring_unit_id: str = Field(..., description="Stable unique ID within this question, e.g. 'q1_fod_1', 'q2_a_def'")
    expected_concept: str = Field(..., description="Expected concept, point, or criterion from the marking scheme")
    student_evidence: str = Field(default="", description="Exact point or quote from the student's answer, or '' if omitted")
    is_correct: bool = Field(default=False, description="True if valid/satisfied, False if missing or incorrect")
    marks_available: float = Field(default=0.0, ge=0.0, description="Official marks available for this single scoring unit")
    marks_awarded: float = Field(default=0.0, ge=0.0, description="Marks awarded (0 to marks_available; supports partial credit)")
    reason: str = Field(default="", description="Brief note if partial/deducted, else 'Valid'")
    missing_or_incorrect: str = Field(default="", description="Specific missing or wrong concept if marks_awarded < marks_available")

    @field_validator("student_evidence", "reason", "missing_or_incorrect", mode="before")
    @classmethod
    def _coerce_null_str(cls, v: Any) -> str:
        return "" if v is None else str(v)


class RubricCategoryEval(BaseModel):
    """One independent rubric category / subcriterion containing its independently scored units."""
    criterion_id: str = Field(..., description="Stable category identifier from the rubric, e.g. 'q1_cat_1', 'q2_part_a'")
    criterion_description: str = Field(..., description="Category or subcriterion name from the official scheme")
    category_max_marks: float = Field(default=0.0, ge=0.0, description="Official maximum marks for this category")
    scoring_units: List[ScoringUnitEval] = Field(
        default_factory=list,
        description="Individually evaluated scoring units belonging exclusively to this category"
    )


class QuestionEvaluationOutput(BaseModel):
    """Concise, structured rubric-aware grading output for one question."""
    max_marks: float = Field(..., ge=0.0)
    awarded_marks: float = Field(..., ge=0.0)

    @field_validator("max_marks")
    @classmethod
    def _validate_positive_eval_max_marks(cls, v: float) -> float:
        if v <= 0.0:
            raise ValueError("max_marks must be greater than 0")
        return v
    categories: List[RubricCategoryEval] = Field(
        default_factory=list,
        description="Structured rubric categories containing independently evaluated scoring units. Required whenever rubric points exist."
    )
    step_breakdown: List[StepMarkItem] = Field(
        default_factory=list,
        description="Flat summary breakdown (auto-derived from categories when categories are provided)."
    )
    missing_points: List[str] = Field(
        default_factory=list,
        description="Empty [] if full marks; otherwise concise missing concepts from the rubric",
    )
    incorrect_points: List[str] = Field(
        default_factory=list,
        description="Empty [] if none; otherwise concise technically inaccurate points in student's answer",
    )
    deduction_reasons: List[str] = Field(
        default_factory=list,
        description="Empty [] if full marks awarded; otherwise brief bullet reasons why marks were deducted",
    )
    improvement_feedback: str = Field(
        default="",
        description="Concise 1-2 line feedback when marks are deducted; empty '' or 'Full marks awarded.' when full marks.",
    )
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)

    @field_validator("improvement_feedback", mode="before")
    @classmethod
    def _coerce_null_fb(cls, v: Any) -> str:
        return "" if v is None else str(v)

    @field_validator(
        "categories",
        "step_breakdown",
        mode="before",
    )
    @classmethod
    def _coerce_null_list(cls, v: Any) -> Any:
        return [] if v is None else v

    @field_validator(
        "missing_points",
        "incorrect_points",
        "deduction_reasons",
        mode="before",
    )
    @classmethod
    def _coerce_str_or_null_list(cls, v: Any) -> Any:
        if v is None:
            return []
        if isinstance(v, str):
            cleaned = v.strip()
            return [cleaned] if cleaned else []
        return v


class SingleQuestionBatchEval(QuestionEvaluationOutput):
    """Evaluation result for one question inside a batched multi-question LLM call."""
    question_label: str = Field(..., description="Exact question label provided in the prompt, e.g. '1', '2', '6'")


class BatchEvaluationOutput(BaseModel):
    """Batched evaluation output grading multiple questions in a single LLM request."""
    evaluations: List[SingleQuestionBatchEval] = Field(default_factory=list)


class TeacherOverrideSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    evaluation_id: int
    teacher_id: int
    original_marks: float
    overridden_marks: float
    reason: Optional[str] = None
    teacher_feedback: Optional[str] = None
    created_at: Optional[datetime] = None


class TeacherOverrideRequest(BaseModel):
    overridden_marks: float = Field(..., ge=0.0)
    reason: Optional[str] = Field(default=None, max_length=2000)
    teacher_feedback: Optional[str] = Field(default=None, max_length=4000)


class AssignStudentRequest(BaseModel):
    student_id: Optional[int] = None
    student_email: Optional[str] = None


class EvaluationItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    answer_sheet_id: int
    question_number: str
    sub_question: Optional[str] = None
    max_marks: float
    awarded_marks: float
    effective_awarded_marks: Optional[float] = None
    is_overridden: bool = False
    latest_override: Optional[TeacherOverrideSummary] = None
    step_breakdown: Optional[List[Dict[str, Any]]] = None
    feedback: Optional[str] = None
    evidence: Optional[Dict[str, Any]] = None
    confidence: Optional[float] = None
    created_at: Optional[datetime] = None


class AnswerSheetSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    basket_id: int
    student_id: Optional[int] = None
    student_name: Optional[str] = None
    roll_number: Optional[str] = None
    pdf_path: str
    pdf_url: Optional[str] = None
    status: str
    is_published: bool = False
    published_at: Optional[datetime] = None
    has_teacher_overrides: bool = False
    created_at: Optional[datetime] = None
    total_awarded_marks: float = 0.0
    total_max_marks: float = 0.0
    evaluated_questions: int = 0
    official_total_marks: Optional[float] = None
    rubric_warnings: List[str] = Field(default_factory=list)


class AnswerSheetDetailResponse(AnswerSheetSummaryResponse):
    extracted_data: Optional[Dict[str, Any]] = None
    evaluations: List[EvaluationItemResponse] = Field(default_factory=list)


# ------------------------------------------------------------------------------
# Student Portal & Exam-Specific RAG AI Tutor Schemas
# ------------------------------------------------------------------------------

class StudentExamItem(BaseModel):
    sheet_id: int
    basket_id: int
    exam_name: str
    subject: Optional[str] = None
    class_name: Optional[str] = None
    exam_date: Optional[datetime] = None
    published_at: Optional[datetime] = None
    roll_number: Optional[str] = None
    pdf_url: Optional[str] = None
    is_published: bool = False
    result_status: Literal["released", "awaiting_release", "pending_evaluation"]
    marks_obtained: Optional[float] = None
    max_marks: Optional[float] = None
    official_total_marks: Optional[float] = None
    percentage: Optional[float] = None
    evaluated_questions: Optional[int] = None
    has_teacher_overrides: bool = False


class StudentDashboardSummary(BaseModel):
    total_assigned_exams: int = 0
    released_exams_count: int = 0
    pending_exams_count: int = 0
    average_percentage: Optional[float] = None
    best_percentage: Optional[float] = None
    total_marks_obtained: float = 0.0
    total_max_marks: float = 0.0


class StudentDashboardResponse(BaseModel):
    student: UserResponse
    summary: StudentDashboardSummary
    exams: List[StudentExamItem] = Field(default_factory=list)


class StudentOverrideInfo(BaseModel):
    original_marks: float
    overridden_marks: float
    reason: Optional[str] = None
    teacher_feedback: Optional[str] = None
    updated_at: Optional[datetime] = None


class StudentQuestionEvaluationItem(BaseModel):
    evaluation_id: int
    question_number: str
    sub_question: Optional[str] = None
    question_label: str
    question_text: Optional[str] = None
    digitized_answer: Optional[Dict[str, Any]] = None
    max_marks: float
    ai_awarded_marks: float
    awarded_marks: float
    marks_deducted: float
    is_overridden: bool = False
    override_info: Optional[StudentOverrideInfo] = None
    evaluation_status: str
    categories: List[Dict[str, Any]] = Field(default_factory=list)
    step_breakdown: List[Dict[str, Any]] = Field(default_factory=list)
    correct_points: List[str] = Field(default_factory=list)
    incorrect_points: List[str] = Field(default_factory=list)
    missing_concepts: List[str] = Field(default_factory=list)
    deduction_reasons: List[str] = Field(default_factory=list)
    areas_to_improve: List[str] = Field(default_factory=list)
    improvement_feedback: Optional[str] = None
    ai_feedback: Optional[str] = None


class StudentExamDetailResponse(BaseModel):
    sheet_id: int
    basket_id: int
    exam_name: str
    subject: Optional[str] = None
    class_name: Optional[str] = None
    exam_date: Optional[datetime] = None
    published_at: Optional[datetime] = None
    student_name: Optional[str] = None
    roll_number: Optional[str] = None
    pdf_url: Optional[str] = None
    total_marks_obtained: float
    max_marks: float
    official_total_marks: Optional[float] = None
    percentage: float
    questions_evaluated: int
    has_teacher_overrides: bool = False
    overall_strengths: List[str] = Field(default_factory=list)
    overall_improvements: List[str] = Field(default_factory=list)
    questions: List[StudentQuestionEvaluationItem] = Field(default_factory=list)


class TutorSourceCitation(BaseModel):
    source_type: str  # "student_answer" | "evaluation" | "teacher_override" | "marking_scheme" | "answer_key" | "lecture_notes"
    label: str
    question_label: Optional[str] = None
    excerpt: Optional[str] = None


class TutorChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    question_label: Optional[str] = Field(default=None, max_length=50)

    @field_validator("message")
    @classmethod
    def strip_message(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty.")
        return cleaned


class TutorChatMessageResponse(BaseModel):
    id: int
    sender: Literal["student", "assistant"]
    message: str
    sources: List[TutorSourceCitation] = Field(default_factory=list)
    created_at: Optional[datetime] = None


class TutorChatReplyResponse(BaseModel):
    sheet_id: int
    user_message: TutorChatMessageResponse
    assistant_message: TutorChatMessageResponse
    in_scope: bool = True
    model_used: Optional[str] = None


class TutorChatHistoryResponse(BaseModel):
    sheet_id: int
    exam_name: str
    messages: List[TutorChatMessageResponse] = Field(default_factory=list)
