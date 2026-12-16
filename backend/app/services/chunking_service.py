from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple
import pymupdf


SUPPORTED_REFERENCE_EXTENSIONS = {".pdf", ".txt", ".md"}
PRIMARY_DOC_TYPES = {"question_paper", "marking_scheme_answer_key", "additional_notes"}
LEGACY_DOC_TYPE_ALIASES = {"answer_key", "marking_scheme", "lecture_notes"}
VALID_DOC_TYPES = PRIMARY_DOC_TYPES | LEGACY_DOC_TYPE_ALIASES


def is_scheme_or_key_doc(doc_type: Optional[str]) -> bool:
    return (doc_type or "") in ("marking_scheme_answer_key", "marking_scheme", "answer_key")


def is_notes_doc(doc_type: Optional[str]) -> bool:
    return (doc_type or "") in ("additional_notes", "lecture_notes")


def is_question_paper_doc(doc_type: Optional[str]) -> bool:
    return (doc_type or "") == "question_paper"


@dataclass
class DocumentChunk:
    """Represents one indexed segment of a reference document."""
    text: str
    metadata: Dict[str, Any]


# Explicit question prefixes: "Question 1", "Question 1(a)", "Q1", "Q. 2a", "Ans 3(b)"
_EXPLICIT_Q_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:Question|Ques\.?|Ans(?:wer)?\.?|Q\.?)[ \t]*(\d+)"
    r"(?:[ \t]*\(\s*([a-zA-Z0-9]{1,4})\s*\)|\.([a-zA-Z])|([a-zA-Z])(?=[ \t\):.\-]|$))?"
    r"[ \t]*[:.\-\)]?"
)

# Bare numbered questions (used only when explicit Q/Question headers are absent): "1(a) ...", "1. ..."
_BARE_Q_PATTERN = re.compile(
    r"(?m)^[ \t]*(?:(\d+)[ \t]*\(\s*([a-zA-Z0-9]{1,4})\s*\)[ \t]*[:.\-\)]?|(\d+)\.[ \t]+(?=[A-Za-z]))"
)

_MARKS_PATTERN = re.compile(
    r"(?i)(?:max(?:imum)?\s*marks?\s*[:\-]?\s*(\d+(?:\.\d+)?)|[\[\(]\s*(\d+(?:\.\d+)?)\s*marks?\s*[\]\)])"
)
_STANDALONE_MARKS_LINE = re.compile(
    r"(?im)^[ \t]*[\[\(]?\s*(\d+(?:\.\d+)?)\s*marks?\s*[\]\)]?[.\s]*$"
)
_TRAILING_DASH_MARKS = re.compile(
    r"(?i)[–\-]\s*(\d+(?:\.\d+)?)\s*marks?\b"
)

_EXAM_TOTAL_PATTERN = re.compile(
    r"(?im)(?:max(?:imum)?\.?\s*marks?|total\s*marks?)\s*[:\-=]\s*(\d+(?:\.\d+)?)"
)

_TABLE_QNO_CELL = re.compile(
    r"(?i)^(?:Question|Ques\.?|Q\.?)?\s*(\d+)\s*(?:\(\s*([a-z0-9]{1,4})\s*\)|\.([a-z0-9]{1,4})|([a-z]))?[.\):]?$"
)
_NUMBER_ONLY = re.compile(r"^\d+(?:\.\d+)?$")


@dataclass
class RubricCategorySpec:
    criterion_id: str
    description: str
    max_marks: float
    expected_units: Optional[int] = None
    marks_per_unit: Optional[float] = None


@dataclass
class RubricQuestionSpec:
    question_no: str
    sub_question: str
    max_marks: float
    categories: List[RubricCategorySpec] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def parse_question_label(raw_label: str) -> Tuple[str, str]:
    """
    Normalize a question label such as 'Q1(a)', 'Question 2b', '3.', or '1(a)'
    into (question_no, sub_question), e.g. ('1', 'a') or ('3', '').
    """
    cleaned = (raw_label or "").strip()
    if not cleaned:
        return ("unknown", "")

    m = re.match(
        r"(?i)^(?:Question|Ques\.?|Ans(?:wer)?\.?|Q\.?)?\s*(\d+)\s*"
        r"(?:\(\s*([a-zA-Z0-9]{1,4})\s*\)|\.([a-zA-Z0-9]{1,4})|([a-zA-Z]))?",
        cleaned,
    )
    if m:
        q_no = m.group(1)
        sub_q = (m.group(2) or m.group(3) or m.group(4) or "").lower()
        return (q_no, sub_q)

    return (cleaned.lower(), "")


def _format_pdf_page_with_tables(page: pymupdf.Page) -> str:
    """
    Extract readable text from a PDF page while converting structured marking-scheme
    or answer-key tables (e.g., Q. No. | Value Points | Marks) into explicit Question blocks
    so structural chunking detects question numbers and official marks accurately.
    """
    raw_text = (page.get_text("text") or "").strip()
    try:
        finder = page.find_tables()
        tables = list(finder.tables) if finder else []
    except Exception:
        tables = []

    if not tables:
        return raw_text

    # Only reconstruct tabular rubric blocks when table columns match Q.No + Content (+ Marks)
    reconstructed_blocks: List[str] = []
    min_table_top = min(t.bbox[1] for t in tables)

    # Extract any page header/preamble sitting visually above the first table
    header_lines: List[str] = []
    for block in page.get_text("blocks"):
        # block tuple: (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) >= 5 and block[6] == 0 and block[3] <= min_table_top + 4:
            b_txt = (block[4] or "").strip()
            if b_txt:
                header_lines.append(b_txt)

    if header_lines:
        reconstructed_blocks.append("\n".join(header_lines))

    used_table_rows = False
    for tbl in tables:
        extracted_rows = tbl.extract() or []
        if not extracted_rows or len(extracted_rows[0]) < 2:
            continue

        # Detect header row & column indices
        first_row = [str(c or "").strip() for c in extracted_rows[0]]
        first_lower = [c.lower() for c in first_row]
        has_header = any(
            k in h for h in first_lower for k in ("q. no", "q.no", "q no", "question", "marks", "value points", "answer key")
        )
        start_idx = 1 if has_header else 0

        q_col = 0
        marks_col = len(first_row) - 1 if len(first_row) >= 3 else -1
        for idx, h in enumerate(first_lower):
            if any(k in h for k in ("q. no", "q.no", "q no", "question")):
                q_col = idx
            if "mark" in h:
                marks_col = idx

        current_q: Optional[str] = None
        current_marks: str = ""
        current_body: List[str] = []

        def _flush():
            if current_q:
                hdr = f"Question {current_q}"
                if current_marks:
                    hdr += f" [Max Marks: {current_marks}]"
                body = "\n".join(p for p in current_body if p)
                reconstructed_blocks.append(f"{hdr}\n{body}".strip())

        for row in extracted_rows[start_idx:]:
            cells = [str(c or "").strip() for c in row]
            if not any(cells):
                continue

            q_raw = cells[q_col] if q_col < len(cells) else ""
            q_match = _TABLE_QNO_CELL.match(q_raw)
            m_raw = cells[marks_col] if (0 <= marks_col < len(cells) and marks_col != q_col) else ""
            m_clean = m_raw if _NUMBER_ONLY.match(m_raw) else ""

            body_parts = [
                cells[i]
                for i in range(len(cells))
                if i != q_col and i != marks_col and cells[i]
            ]

            if q_match:
                _flush()
                used_table_rows = True
                q_num = q_match.group(1)
                sub_q = (q_match.group(2) or q_match.group(3) or q_match.group(4) or "").lower()
                current_q = f"{q_num}({sub_q})" if sub_q else q_num
                current_marks = m_clean
                current_body = body_parts
            elif current_q is not None:
                # Continuation row spanning across a page/sub-row
                current_body.extend(body_parts)
                if m_clean and not current_marks:
                    current_marks = m_clean

        _flush()

    if not used_table_rows:
        return raw_text

    return "\n\n".join(b for b in reconstructed_blocks if b).strip()


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """
    Extract structured text from .pdf, .txt, or .md reference materials.
    Detects tabular PDF marking schemes/answer keys automatically using PyMuPDF
    so question numbers and official marks are preserved cleanly.
    Raises ValueError for unsupported extensions, empty files, or scanned image-only PDFs.
    """
    if not content:
        raise ValueError("Uploaded file is empty (0 bytes).")

    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_REFERENCE_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}'. Allowed formats: {', '.join(sorted(SUPPORTED_REFERENCE_EXTENSIONS))}."
        )

    if ext == ".pdf":
        try:
            doc = pymupdf.open(stream=content, filetype="pdf")
            pages_text = []
            for page in doc:
                txt = _format_pdf_page_with_tables(page)
                if txt and txt.strip():
                    pages_text.append(txt.strip())
            doc.close()
            full_text = "\n\n".join(pages_text).strip()
        except Exception as e:
            raise ValueError(f"Failed to read PDF '{filename}': {e}")

        if not full_text:
            raise ValueError(
                f"No selectable text found in PDF '{filename}'. "
                "Please upload a text-based PDF, .txt, or .md file for reference materials."
            )
        return full_text

    # Plain text or Markdown
    try:
        text = content.decode("utf-8").strip()
    except UnicodeDecodeError:
        text = content.decode("latin-1").strip()

    if not text:
        raise ValueError(f"Uploaded file '{filename}' contains no text.")
    return text


def _extract_max_marks(segment_text: str) -> float:
    """Parse marks allocation from header/opening or standalone marks line in a question segment."""
    head = "\n".join(segment_text.splitlines()[:3])
    match = _MARKS_PATTERN.search(head)
    if match:
        val = match.group(1) or match.group(2)
        try:
            return float(val)
        except (TypeError, ValueError):
            pass

    standalone = _STANDALONE_MARKS_LINE.search(segment_text)
    if standalone:
        try:
            return float(standalone.group(1))
        except (TypeError, ValueError):
            pass

    dash_match = _TRAILING_DASH_MARKS.search(head)
    if dash_match:
        try:
            return float(dash_match.group(1))
        except (TypeError, ValueError):
            pass
    return 0.0


def _split_long_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Split long text along paragraph or sentence boundaries with overlap."""
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", clean) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        # If a single paragraph is larger than chunk_size, slice with word boundaries
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            while start < len(para):
                end = min(start + chunk_size, len(para))
                if end < len(para):
                    space_idx = para.rfind(" ", start, end)
                    if space_idx > start + (chunk_size // 2):
                        end = space_idx
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(para):
                    break
                start = max(end - overlap, start + 1)
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
                # Keep tail overlap from previous chunk if small
                tail = current[-overlap:].strip()
                current = f"{tail}\n\n{para}".strip() if tail and len(para) + len(tail) + 2 <= chunk_size else para
            else:
                current = para

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _parse_question_sections(text: str) -> List[Tuple[str, str, str]]:
    """
    Split answer keys or marking schemes into (question_no, sub_question, section_text).
    Uses explicit Q/Question/Ans headers when present so internal numbered steps (1., 2.)
    inside a question are kept intact.
    """
    explicit_matches = list(_EXPLICIT_Q_PATTERN.finditer(text))
    use_explicit = len(explicit_matches) > 0
    matches = explicit_matches if use_explicit else list(_BARE_Q_PATTERN.finditer(text))

    if not matches:
        return []

    sections: List[Tuple[str, str, str]] = []

    # Preserve any exam header/preamble before the first question
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("general", "", preamble))

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        if not section_text:
            continue

        if use_explicit:
            q_no = m.group(1)
            sub_q = (m.group(2) or m.group(3) or m.group(4) or "").lower()
        else:
            q_no = m.group(1) or m.group(3)
            sub_q = (m.group(2) or "").lower()

        sections.append((q_no, sub_q, section_text))

    return sections


def extract_exam_total_marks(text: str) -> Optional[float]:
    """Extract the official exam maximum marks declared in a marking scheme header/preamble."""
    if not text:
        return None
    # Check the header portion before the first detailed question body to avoid picking up question weights
    m_first_q = _EXPLICIT_Q_PATTERN.search(text)
    header_slice = text[: m_first_q.start()] if m_first_q else text[:800]
    match = _EXAM_TOTAL_PATTERN.search(header_slice)
    if not match:
        match = _EXAM_TOTAL_PATTERN.search(text[:1200])
    if not match:
        return None
    try:
        val = float(match.group(1))
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


_PAIR_CATEGORY_PATTERN = re.compile(
    r"(?i)(\d+)\s+(?:valid\s+)?points?\s+(?:on|for)\s+([^;\n]+?)\s+and\s+(\d+)\s+(?:valid\s+)?points?\s+(?:on|for)\s+([^\n(]+)"
)
_PER_POINT_MARKS_PATTERN = re.compile(
    r"(?i)(\d+(?:\.\d+)?)\s*marks?\s+each"
)
_SUBITEM_LINE_PATTERN = re.compile(
    r"(?m)^[ \t]*([a-zA-Z])\)\s*([^\n–\-:]+?)\s*(?:–|-|:)\s*(\d+(?:\.\d+)?)\s*marks?"
)


def parse_rubric_structure(
    question_no: str,
    sub_question: str,
    rubric_text: str,
    max_marks: float,
) -> RubricQuestionSpec:
    """
    Deterministically inspect a question's marking scheme text to identify independent
    rubric categories, expected scoring-unit counts, and marks per unit—without hardcoding
    any specific exam or subject.
    """
    spec = RubricQuestionSpec(
        question_no=question_no,
        sub_question=sub_question,
        max_marks=max_marks,
    )
    txt = (rubric_text or "").strip()
    if not txt:
        return spec

    q_prefix = f"q{question_no}{sub_question}"

    # Pattern A: Dual/multi-category point count: e.g. "7 valid points on X and 7 valid points on Y (0.5 marks each...)"
    pair_match = _PAIR_CATEGORY_PATTERN.search(txt)
    if pair_match:
        n1 = int(pair_match.group(1))
        name1 = pair_match.group(2).strip(" .,:;")
        n2 = int(pair_match.group(3))
        name2 = pair_match.group(4).strip(" .,:;")
        per_m_match = _PER_POINT_MARKS_PATTERN.search(txt)
        per_unit = float(per_m_match.group(1)) if per_m_match else (
            round(max_marks / (n1 + n2), 4) if max_marks > 0 and (n1 + n2) > 0 else 0.5
        )
        spec.categories = [
            RubricCategorySpec(
                criterion_id=f"{q_prefix}_cat_1",
                description=f"{name1} ({n1} valid points × {per_unit} marks each)",
                max_marks=round(n1 * per_unit, 2),
                expected_units=n1,
                marks_per_unit=per_unit,
            ),
            RubricCategorySpec(
                criterion_id=f"{q_prefix}_cat_2",
                description=f"{name2} ({n2} valid points × {per_unit} marks each)",
                max_marks=round(n2 * per_unit, 2),
                expected_units=n2,
                marks_per_unit=per_unit,
            ),
        ]
        spec.notes.append(
            f"Two independent scoring categories ({n1} + {n2} = {n1 + n2} individual scoring units at {per_unit} marks each; "
            f"never combine paired column items into 1 unit)."
        )
        return spec

    # Pattern B: Lettered sub-items: e.g. "a) Class – 1 mark", "b) Object – 1 mark", or "a) JIT Compiler – 5 marks"
    sub_matches = list(_SUBITEM_LINE_PATTERN.finditer(txt))
    if len(sub_matches) >= 2:
        for idx, sm in enumerate(sub_matches, 1):
            letter = sm.group(1).lower()
            title = sm.group(2).strip()
            wt = float(sm.group(3))
            spec.categories.append(
                RubricCategorySpec(
                    criterion_id=f"{q_prefix}_part_{letter}",
                    description=f"{letter}) {title}",
                    max_marks=wt,
                )
            )
        return spec

    # Pattern C: "(Any) N features – M mark each" or "(Any 4 features — ... 0.5 mark each; ... 1 mark each)"
    any_header = re.search(
        r"(?i)(any\s+)?(\d+)\s+(?:distinct\s+|valid\s+)?([a-z0-9/\-\s]{3,45}?)\s*(?:—|–|-|:)",
        txt,
    )
    if any_header:
        has_any = bool(any_header.group(1))
        preceding = txt[max(0, any_header.start() - 3) : any_header.start()]
        if "(" in preceding:
            close_idx = txt.find(")", any_header.end())
            clause_end = close_idx if close_idx != -1 else min(len(txt), any_header.end() + 200)
        else:
            nl_idx = txt.find("\n", any_header.end())
            clause_end = nl_idx if nl_idx != -1 else len(txt)
        clause = txt[any_header.end() : clause_end]
        per_unit_vals = [float(x) for x in _PER_POINT_MARKS_PATTERN.findall(clause)]
        if per_unit_vals:
            count = int(any_header.group(2))
            topic = any_header.group(3).strip()
            per_unit = max(per_unit_vals)
            partial_unit = min(per_unit_vals)
            total_matched = round(count * per_unit, 2)
            # Without explicit 'any', require count * per_unit to match official question max_marks
            if count > 0 and per_unit > 0 and (has_any or max_marks <= 0 or abs(total_matched - max_marks) <= 0.01):
                prefix_word = "Any " if has_any else ""
                if partial_unit < per_unit:
                    desc = (
                        f"{prefix_word}{count} {topic} ({partial_unit} heading/name only; "
                        f"{per_unit} with definition/explanation; max {count} items)"
                    )
                    tier_note = (
                        f"TIERED WEIGHTS: Award full {per_unit} marks when the item includes even a brief valid definition/purpose "
                        f"(e.g. 'r | Read', 'def - defines function'); award {partial_unit} marks ONLY when the student gives a bare name/heading/example with no definition. "
                    )
                else:
                    desc = f"{prefix_word}{count} {topic} ({per_unit} marks each; max {count} items)"
                    tier_note = ""

                crit_slug = f"{q_prefix}_any_{count}" if has_any else f"{q_prefix}_items_{count}"
                spec.categories.append(
                    RubricCategorySpec(
                        criterion_id=crit_slug,
                        description=desc,
                        max_marks=total_matched,
                        expected_units=count,
                        marks_per_unit=per_unit,
                    )
                )
                spec.notes.append(
                    f"{tier_note}Cap total awarded points for this category at {count} items ({total_matched} marks max)."
                )
                return spec

    # Pattern D: Top-level section lines "Diagram – 4 marks", "Explanation – 7 marks" or itemized lines ending in "– N marks?"
    section_lines = re.findall(
        r"(?m)^[ \t]*([A-Za-z][A-Za-z0-9\s/,&:()]{2,55}?)\s*(?:–|-)\s*(\d+(?:\.\d+)?)\s*marks?\s*$",
        txt,
    )
    if section_lines:
        parsed_cats: List[RubricCategorySpec] = []
        for idx, (label, wt_str) in enumerate(section_lines, 1):
            wt = float(wt_str)
            slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:24] or f"sec_{idx}"
            parsed_cats.append(
                RubricCategorySpec(
                    criterion_id=f"{q_prefix}_{slug}",
                    description=label.strip(),
                    max_marks=wt,
                )
            )
        cat_sum = sum(c.max_marks for c in parsed_cats)
        # Keep top-level sections when they sum cleanly to max_marks (or check explicit major sections like Diagram/Explanation)
        if max_marks > 0 and abs(cat_sum - max_marks) <= 0.01:
            spec.categories = parsed_cats
            return spec
        # If minor lines also appeared, filter down to lines whose sum equals max_marks
        major = [c for c in parsed_cats if any(k in c.description.lower() for k in ("diagram", "explanation", "part"))]
        if major and abs(sum(c.max_marks for c in major) - max_marks) <= 0.01:
            spec.categories = major
            return spec

    return spec


def validate_exam_rubric_totals(
    question_max_map: Dict[str, float],
    official_exam_total: Optional[float],
) -> Optional[str]:
    """
    Validate that the sum of official question maxima matches the official examination total.
    Returns a discrepancy warning string if they differ, else None.
    """
    if not official_exam_total or official_exam_total <= 0 or not question_max_map:
        return None
    computed_sum = round(sum(question_max_map.values()), 2)
    if abs(computed_sum - official_exam_total) > 0.01:
        return (
            f"Rubric total discrepancy: sum of extracted question maxima is {computed_sum}, "
            f"whereas the uploaded marking scheme declares Max. Marks = {official_exam_total}."
        )
    return None


def chunk_reference_document(
    text: str,
    basket_id: int,
    doc_id: str,
    doc_type: str,
    file_name: str,
) -> List[DocumentChunk]:
    """
    Chunk a reference document appropriately for its type:
    - 'answer_key' & 'marking_scheme': structural question-by-question chunking
      preserving question_no, sub_question, max_marks, and exam_total_marks metadata.
    - 'lecture_notes': overlapping sliding-window semantic chunks.
    """
    if doc_type not in VALID_DOC_TYPES:
        raise ValueError(f"Invalid doc_type '{doc_type}'. Must be one of: {', '.join(sorted(VALID_DOC_TYPES))}.")

    chunks: List[DocumentChunk] = []
    chunk_idx = 0

    if is_scheme_or_key_doc(doc_type):
        exam_total = extract_exam_total_marks(text) or 0.0
        sections = _parse_question_sections(text)
        if sections:
            for q_no, sub_q, sec_text in sections:
                max_marks = _extract_max_marks(sec_text) if q_no != "general" else 0.0
                sub_pieces = _split_long_text(sec_text, chunk_size=1200, overlap=150)
                for piece in sub_pieces:
                    chunks.append(
                        DocumentChunk(
                            text=piece,
                            metadata={
                                "basket_id": basket_id,
                                "doc_id": doc_id,
                                "doc_type": doc_type,
                                "type": doc_type,
                                "file_name": file_name,
                                "question_no": q_no,
                                "sub_question": sub_q,
                                "max_marks": max_marks,
                                "exam_total_marks": exam_total,
                                "chunk_index": chunk_idx,
                            },
                        )
                    )
                    chunk_idx += 1
            return chunks

    # Fallback for unnumbered keys/schemes or standard lecture_notes
    for piece in _split_long_text(text, chunk_size=900, overlap=150):
        chunks.append(
            DocumentChunk(
                text=piece,
                metadata={
                    "basket_id": basket_id,
                    "doc_id": doc_id,
                    "doc_type": doc_type,
                    "type": doc_type,
                    "file_name": file_name,
                    "question_no": "general",
                    "sub_question": "",
                    "max_marks": 0.0,
                    "exam_total_marks": 0.0,
                    "chunk_index": chunk_idx,
                },
            )
        )
        chunk_idx += 1

    return chunks
