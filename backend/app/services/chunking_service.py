from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional, Tuple
import pymupdf


SUPPORTED_REFERENCE_EXTENSIONS = {".pdf", ".txt", ".md"}
VALID_DOC_TYPES = {"answer_key", "marking_scheme", "lecture_notes"}


@dataclass
class DocumentChunk:
    """Represents one indexed segment of a reference document."""
    text: str
    metadata: Dict[str, Any]


# Explicit question prefixes: "Question 1", "Question 1(a)", "Q1", "Q. 2a", "Ans 3(b)"
_EXPLICIT_Q_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:Question|Ques\.?|Ans(?:wer)?\.?|Q\.?)\s*(\d+)"
    r"(?:\s*\(\s*([a-zA-Z0-9]{1,4})\s*\)|\.([a-zA-Z])|([a-zA-Z])(?=[\s\):.\-]|$))?"
    r"[ \t]*[:.\-\)]?"
)

# Bare numbered questions (used only when explicit Q/Question headers are absent): "1(a) ...", "1. ..."
_BARE_Q_PATTERN = re.compile(
    r"(?m)^[ \t]*(?:(\d+)\s*\(\s*([a-zA-Z0-9]{1,4})\s*\)[ \t]*[:.\-\)]?|(\d+)\.[ \t]+(?=[A-Za-z]))"
)

_MARKS_PATTERN = re.compile(
    r"(?i)(?:max(?:imum)?\s*marks?\s*[:\-]?\s*(\d+(?:\.\d+)?)|[\[\(]\s*(\d+(?:\.\d+)?)\s*marks?\s*[\]\)])"
)


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """
    Extract plain text from .pdf, .txt, or .md reference materials.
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
                txt = page.get_text("text")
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
    """Parse optional marks allocation from the header/opening of a question segment."""
    head = "\n".join(segment_text.splitlines()[:3])
    match = _MARKS_PATTERN.search(head)
    if not match:
        return 0.0
    val = match.group(1) or match.group(2)
    try:
        return float(val)
    except (TypeError, ValueError):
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
      preserving question_no, sub_question, and max_marks metadata.
    - 'lecture_notes': overlapping sliding-window semantic chunks.
    """
    if doc_type not in VALID_DOC_TYPES:
        raise ValueError(f"Invalid doc_type '{doc_type}'. Must be one of: {', '.join(sorted(VALID_DOC_TYPES))}.")

    chunks: List[DocumentChunk] = []
    chunk_idx = 0

    if doc_type in ("answer_key", "marking_scheme"):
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
                    "chunk_index": chunk_idx,
                },
            )
        )
        chunk_idx += 1

    return chunks
