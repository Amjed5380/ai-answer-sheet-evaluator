from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import math
import queue
import re
import threading
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.config import settings
from app.models import AnswerSheet, Basket, Evaluation, ReferenceDocument, User
from app.schemas import BatchEvaluationOutput, QuestionEvaluationOutput
from app.services.chunking_service import (
    RubricQuestionSpec,
    chunk_reference_document,
    extract_exam_total_marks,
    extract_text_from_bytes,
    is_notes_doc,
    is_question_paper_doc,
    is_scheme_or_key_doc,
    parse_question_label,
    parse_rubric_structure,
    validate_exam_rubric_totals,
)
from app.services.extraction_service import ExtractionService
from app.services.llm_provider import LLMExecutionMetadata, LLMProvider
from app.services.pdf_service import PDFService
from app.services.question_paper_service import (
    build_authoritative_question_map,
    canonicalize_question_key,
    format_question_paper_context,
)
from app.services.storage_service import StorageProvider, get_storage_provider, upload_pdf_to_supabase
from app.services.vector_store import VectorStore
from app.utils.logging_config import logger


def _sanitize_filename(filename: str) -> str:
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return re.sub(r"[^a-zA-Z0-9._-]", "_", name) or "answer_sheet.pdf"


def _format_cell_markdown(cell: Dict[str, Any]) -> str:
    """Format one StructuredTable cell into clean single-line Markdown preserving segments & line breaks."""
    segments = cell.get("segments") or []
    lines = cell.get("lines") or []
    raw_text = (cell.get("text") or "").strip()

    if segments:
        seg_parts: List[str] = []
        for seg in segments:
            s_txt = (seg.get("text") or "").strip()
            if not s_txt:
                continue
            if seg.get("segment_type") == "heading":
                seg_parts.append(f"**{s_txt}**")
            else:
                seg_parts.append(s_txt)
        rendered = "<br>".join(seg_parts)
    elif lines:
        rendered = "<br>".join(str(ln).strip() for ln in lines if str(ln).strip())
    else:
        rendered = raw_text.replace("\n", "<br>")

    if not rendered:
        rendered = "(empty)"
    elif cell.get("uncertain"):
        rendered = f"{rendered} [uncertain]"

    r_span = cell.get("row_span", 1) or 1
    c_span = cell.get("col_span", 1) or 1
    if r_span > 1 or c_span > 1:
        rendered = f"{rendered} [span {r_span}x{c_span}]"
    return rendered


def _format_structured_diagram(sd: Dict[str, Any], fallback_desc: str = "") -> str:
    """Format a StructuredDiagram into explicit component, container, and arrow-connection structure."""
    v_type = sd.get("visual_type") or "diagram"
    desc = (sd.get("visual_description") or fallback_desc or "").strip()
    components = sd.get("components") or []
    connections = sd.get("connections") or []
    labels = sd.get("labels") or []
    uncertain = sd.get("uncertain_elements") or []

    comp_map = {c.get("id"): c.get("label") for c in components if c.get("id")}
    lines: List[str] = [
        f"[Visual ({v_type} — components={len(components)}, connections={len(connections)}):]"
    ]
    if desc:
        lines.append(f"Visual Description: {desc}")
    if components:
        comp_strs = []
        for c in components:
            pos = f" [{c['position']}]" if c.get("position") else ""
            cont = f" (inside {comp_map.get(c['container_id'], c['container_id'])})" if c.get("container_id") else ""
            comp_strs.append(f"{c.get('id', '?')}='{c.get('label', '')}'{pos}{cont}")
        lines.append("Diagram Components: " + "; ".join(comp_strs))
    if connections:
        arrow_map = {"bidirectional": "<->", "one_way": "->", "undirected": "--"}
        conn_strs = []
        for cn in connections:
            src = comp_map.get(cn.get("source"), cn.get("source", "?"))
            tgt = comp_map.get(cn.get("target"), cn.get("target", "?"))
            sym = arrow_map.get(cn.get("direction"), "->")
            orient = f", {cn['orientation']}" if cn.get("orientation") else ""
            lbl = f", label='{cn['label']}'" if cn.get("label") else ""
            unc = ", uncertain" if cn.get("uncertain") else ""
            conn_strs.append(f"{src} {sym} {tgt} ({cn.get('direction', 'one_way')}{orient}{lbl}{unc})")
        lines.append("Diagram Connections: " + "; ".join(conn_strs))
    if labels:
        lines.append("Additional Diagram Labels: " + ", ".join(str(x) for x in labels))
    if uncertain:
        lines.append("Uncertain Elements: " + ", ".join(str(x) for x in uncertain))
    return "\n".join(lines)


def format_answer_content(answer_dict: Dict[str, Any]) -> str:
    """
    Render ordered Phase 1 content_blocks (text + structured tables + structured diagrams)
    into unambiguous, evaluation-ready text preserving logical points, column headers, and diagram arrows.
    """
    blocks = answer_dict.get("content_blocks") or []
    parts: List[str] = []

    for block in blocks:
        b_type = block.get("type")
        if b_type == "text":
            txt = (block.get("text") or "").strip()
            if txt:
                parts.append(txt)
        elif b_type == "visual":
            v_type = block.get("visual_type") or "diagram"
            labels = block.get("exact_labels_written") or []
            desc = (block.get("detailed_description") or "").strip()
            st = block.get("structured_table")
            sd = block.get("structured_diagram")
            headers = block.get("table_headers") or []
            rows = block.get("table_rows") or []

            if sd and (sd.get("components") or sd.get("connections") or sd.get("visual_description")):
                parts.append(_format_structured_diagram(sd, fallback_desc=desc))
            elif st and (st.get("columns") or st.get("logical_points") or st.get("rows")):
                cols = st.get("columns") or []
                hdrs = [str(c.get("header", "")) for c in cols] if cols else [str(h) for h in headers]
                col_by_id = {c.get("column_id"): c.get("header", "") for c in cols if c.get("column_id")}
                table_lines: List[str] = []
                if hdrs:
                    table_lines.append("| " + " | ".join(hdrs) + " |")
                    table_lines.append("| " + " | ".join("---" for _ in hdrs) + " |")

                logical_pts = st.get("logical_points") or []
                phys_rows = st.get("rows") or []
                if logical_pts:
                    for pt in logical_pts:
                        cells = pt.get("cells") or []
                        table_lines.append(
                            "| " + " | ".join(_format_cell_markdown(c) for c in cells) + " |"
                        )
                    point_lines = []
                    for pt in logical_pts:
                        cell_pairs = []
                        for idx, c in enumerate(pt.get("cells") or []):
                            col_hdr = col_by_id.get(c.get("column_id")) or (hdrs[idx] if idx < len(hdrs) else f"Col {idx+1}")
                            cell_pairs.append(f"{col_hdr}: {_format_cell_markdown(c)}")
                        point_lines.append(f"- Point {pt.get('point_id', '?')}: " + " | ".join(cell_pairs))
                    points_summary = "\nLogical Comparison Points:\n" + "\n".join(point_lines)
                else:
                    for row in phys_rows:
                        cells = row.get("cells") or []
                        if cells:
                            table_lines.append(
                                "| " + " | ".join(_format_cell_markdown(c) for c in cells) + " |"
                            )
                    points_summary = ""

                title_note = f"Title: {st['table_title']} | " if st.get("table_title") else ""
                geom_note = f" (logical_points={len(logical_pts)}, physical_rows={len(phys_rows)})" if logical_pts else ""
                table_md = "\n".join(table_lines)
                parts.append(
                    f"[Visual ({v_type} — structured table {st.get('table_id', '')}, "
                    f"{title_note}{st.get('column_count', len(hdrs))} cols x {st.get('row_count', len(phys_rows))} rows{geom_note}):\n"
                    f"{table_md}{points_summary}\n"
                    + (f"Description: {desc}]" if desc else "]")
                )
            elif headers or rows:
                table_lines = []
                if headers:
                    table_lines.append("| " + " | ".join(str(h) for h in headers) + " |")
                    table_lines.append("| " + " | ".join("---" for _ in headers) + " |")
                for row in rows:
                    cells = row.get("cells") if isinstance(row, dict) else row
                    if isinstance(cells, list):
                        table_lines.append("| " + " | ".join(str(c) for c in cells) + " |")
                table_md = "\n".join(table_lines)
                parts.append(
                    f"[Visual ({v_type} — structured table):\n{table_md}\nDescription: {desc}]"
                )
            else:
                label_str = f"Labels written: {', '.join(labels)}. " if labels else ""
                parts.append(f"[Visual ({v_type}): {label_str}Description: {desc}]")

    # Backward compatibility for legacy extraction objects
    if not parts and answer_dict.get("verbatim_text"):
        parts.append(str(answer_dict["verbatim_text"]).strip())

    return "\n\n".join(parts).strip()


def _format_label(q_no: str, sub_q: str) -> str:
    return f"{q_no}({sub_q})" if sub_q else q_no


_RUBRIC_HEADER_MARKS_RE = re.compile(
    r"(?i)(?:Question\s+\d+\s*)?\[\s*Max(?:imum)?\s*Marks?\s*[:\-]?\s*\d+(?:\.\d+)?\s*\]"
)


def _scope_parent_rubric_for_subquestion(
    parent_text: str,
    q_no: str,
    sub_q: str,
    sub_prompt: str,
    sibling_prompts: List[str],
    leaf_max: float,
) -> str:
    """
    Narrow a combined parent marking-scheme chunk (e.g. 'Question 10 [Max Marks: 4]')
    down to a specific leaf sub-question ('10(a)', leaf_max=2.0) and rewrite its header
    so parent total marks never leak into leaf rubric parsing or LLM grading.
    """
    cleaned = (parent_text or "").strip()
    if not cleaned:
        return ""
    header_tag = f"Question {_format_label(q_no, sub_q)} [Subpart Max Marks: {leaf_max}]"
    if _RUBRIC_HEADER_MARKS_RE.search(cleaned):
        cleaned = _RUBRIC_HEADER_MARKS_RE.sub(header_tag, cleaned, count=1)
    else:
        cleaned = f"{header_tag}\n{cleaned}"

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return cleaned

    sub_marker = re.compile(rf"(?i)^(?:\(\s*{re.escape(sub_q)}\s*\)|{re.escape(sub_q)}[)\.])(?:\s|$)")
    any_sub_marker = re.compile(r"(?i)^(?:\(\s*[a-z]\s*\)|[a-z][)\.])(?:\s|$)")
    matched_block: List[str] = []
    in_target = False
    found_explicit = False
    for ln in lines[1:]:
        if sub_marker.match(ln):
            in_target = True
            found_explicit = True
            matched_block.append(ln)
        elif any_sub_marker.match(ln):
            in_target = False
        elif in_target:
            matched_block.append(ln)
    if found_explicit and matched_block:
        return "\n".join([lines[0], *matched_block])

    stop = {
        "explain", "define", "what", "when", "where", "which", "following",
        "with", "suitable", "examples", "example", "python", "concepts", "concept",
    }

    def _kw(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]{4,}", (text or "").lower()) if w not in stop}

    target_kw = _kw(sub_prompt)
    sibling_kw = set().union(*(_kw(sp) for sp in sibling_prompts)) - target_kw
    if target_kw and sibling_kw:
        kept: List[str] = [lines[0]]
        for ln in lines[1:]:
            ln_kw = _kw(ln)
            has_t = bool(ln_kw & target_kw)
            has_s = bool(ln_kw & sibling_kw)
            if has_t and not has_s:
                kept.append(ln)
            elif not has_s and not has_t:
                kept.append(ln)
        if len(kept) > 1 and any(_kw(k) & target_kw for k in kept[1:]):
            return "\n".join(kept)

    return cleaned


def _split_parent_answer_into_subparts(
    answer_text: str,
    valid_subs: List[str],
) -> List[Tuple[str, str]]:
    """
    If an unsplit parent answer (e.g. '10') clearly contains subpart headers like '(a) ... (b) ...'
    matching authoritative sub_questions, split them deterministically into leaf entries.
    """
    if not answer_text or not valid_subs:
        return []
    valid_set = {s.lower() for s in valid_subs}
    alt = "|".join(re.escape(s) for s in sorted(valid_set, key=len, reverse=True))
    marker_re = re.compile(
        rf"(?im)^[ \t]*(?:\(\s*({alt})\s*\)|({alt})\))[ \t:]*(.*)$"
    )
    matches = list(marker_re.finditer(answer_text))
    if not matches:
        return []
    results: List[Tuple[str, str]] = []
    for idx, m in enumerate(matches):
        code = (m.group(1) or m.group(2) or "").lower()
        tail_first_line = (m.group(3) or "").strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(answer_text)
        body = answer_text[start:end].strip()
        full_body = f"{tail_first_line}\n{body}".strip() if tail_first_line and body else (tail_first_line or body)
        results.append((code, full_body))
    return results


@dataclass
class _QuestionEvalBundle:
    """Prepared evaluation bundle pairing one exam question with its RAG context & student answer."""
    q_no: str
    sub_q: str
    label: str
    max_marks: float
    student_answer: str
    marking_schemes: List[str]
    answer_keys: List[str]
    lecture_notes: List[str]
    rubric_spec: Optional[RubricQuestionSpec] = None
    official_exam_total: Optional[float] = None
    rubric_discrepancy: Optional[str] = None
    choice_group_id: Optional[str] = None
    choice_group_choose_count: int = 1
    choice_group_max_marks: Optional[float] = None
    unmapped_answers: Optional[List[Dict[str, Any]]] = None


class EvaluationService:
    """
    Handles answer sheet upload, Phase 1 Gemini digitization, RAG context retrieval,
    chunked batch question evaluation via LLMProvider, and persistence in PostgreSQL.
    """

    def __init__(
        self,
        storage: Optional[StorageProvider] = None,
        extraction_service: Optional[ExtractionService] = None,
        llm_provider: Optional[LLMProvider] = None,
        vector_store: Optional[VectorStore] = None,
        batch_size: int = 6,
        max_workers: int = 3,
    ):
        self.storage = storage or get_storage_provider()
        self._extraction_service = extraction_service
        self._llm_provider = llm_provider
        self._vector_store = vector_store
        self.batch_size = max(1, batch_size)
        self.max_workers = max(1, max_workers)
        self._locks_guard = threading.Lock()
        self._sheet_locks: Dict[int, threading.RLock] = {}

    def _get_sheet_lock(self, sheet_id: int) -> threading.RLock:
        """Return a reentrant per-sheet lock so nested digitization/evaluation on one thread never deadlocks while concurrent requests serialize safely."""
        with self._locks_guard:
            lock = self._sheet_locks.get(sheet_id)
            if lock is None:
                lock = threading.RLock()
                self._sheet_locks[sheet_id] = lock
            return lock

    @staticmethod
    def _split_balanced_batches(
        items: List[_QuestionEvalBundle],
        batch_size: int,
    ) -> List[List[_QuestionEvalBundle]]:
        """Split items into balanced batches of at most `batch_size` items."""
        if not items:
            return []
        n = len(items)
        if n <= batch_size:
            return [items]
        num_batches = math.ceil(n / batch_size)
        q, r = divmod(n, num_batches)
        batches: List[List[_QuestionEvalBundle]] = []
        idx = 0
        for b_idx in range(num_batches):
            size = q + (1 if b_idx < r else 0)
            batches.append(items[idx : idx + size])
            idx += size
        return batches

    @property
    def extraction_service(self) -> ExtractionService:
        if self._extraction_service is None:
            self._extraction_service = ExtractionService()
        return self._extraction_service

    @property
    def llm_provider(self) -> LLMProvider:
        if self._llm_provider is None:
            self._llm_provider = LLMProvider()
        return self._llm_provider

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore()
        return self._vector_store

    def upload_answer_sheet(
        self,
        db: Session,
        basket_id: int,
        filename: str,
        pdf_bytes: bytes,
        student_id: Optional[int] = None,
        student_email: Optional[str] = None,
        student_name: Optional[str] = None,
        roll_number: Optional[str] = None,
        pdf_url: Optional[str] = None,
    ) -> AnswerSheet:
        """
        Validate a student's PDF answer sheet, link it to a student account if provided,
        save the PDF via StorageProvider, and store an AnswerSheet record (plus optional
        Supabase public pdf_url) in PostgreSQL.
        """
        PDFService.validate_pdf_bytes(pdf_bytes, filename=filename)
        clean_pdf_url = PDFService.validate_remote_pdf_url(pdf_url)

        resolved_student: Optional[User] = None
        if student_id is not None:
            resolved_student = (
                db.query(User).filter(User.id == student_id, User.role == "student").first()
            )
            if resolved_student is None:
                raise ValueError(f"Student account with id={student_id} not found.")
        elif student_email and student_email.strip():
            norm_email = student_email.strip().lower()
            resolved_student = (
                db.query(User).filter(User.email == norm_email, User.role == "student").first()
            )
            if resolved_student is None:
                raise ValueError(f"No registered student account found with email '{norm_email}'.")

        if not clean_pdf_url and isinstance(self.storage, StorageProvider) and type(self.storage).__name__ != "LocalStorageProvider":
            clean_pdf_url = upload_pdf_to_supabase(
                content=pdf_bytes,
                filename=filename,
                category="answer-sheets",
                exam_id=basket_id,
                student_id=resolved_student.id if resolved_student else "unassigned",
            )

        final_name = (student_name or "").strip() or (resolved_student.name if resolved_student else None)
        final_roll = (roll_number or "").strip() or None

        safe_name = _sanitize_filename(filename)
        storage_key = f"baskets/{basket_id}/sheets/{uuid.uuid4().hex}_{safe_name}"
        saved_path = self.storage.save_file(storage_key, pdf_bytes)

        sheet = AnswerSheet(
            basket_id=basket_id,
            student_id=resolved_student.id if resolved_student else None,
            student_name=final_name,
            roll_number=final_roll,
            pdf_path=saved_path,
            pdf_url=clean_pdf_url,
            pdf_data=pdf_bytes,
            status="uploaded",
        )
        db.add(sheet)
        try:
            db.commit()
            db.refresh(sheet)
        except Exception:
            db.rollback()
            self.storage.delete_file(saved_path)
            raise

        logger.info(
            f"Uploaded answer sheet id={sheet.id} into basket={basket_id} "
            f"(student_id={sheet.student_id})."
        )
        return sheet

    def _prepare_digitization_context(
        self, db: Optional[Session], sheet: AnswerSheet
    ) -> Tuple[bytes, str, Optional[Dict[str, Any]], Optional[str]]:
        pdf_bytes = PDFService.read_sheet_pdf(self.storage, sheet)
        filename = sheet.pdf_path.rsplit("/", 1)[-1] if sheet.pdf_path else f"sheet_{sheet.id}.pdf"

        qp_structure = None
        if db is not None:
            basket = db.query(Basket).filter(Basket.id == sheet.basket_id).first()
            qp_structure = getattr(basket, "question_paper_structure", None) if basket else None

        qp_context = None
        if qp_structure:
            scheme_chunks: List[Dict[str, Any]] = []
            try:
                scheme_chunks = self.vector_store.get_by_filter(
                    VectorStore.COLLECTION_REFERENCE_CHUNKS,
                    where={"basket_id": sheet.basket_id},
                )
            except Exception:
                scheme_chunks = []
            qp_context = format_question_paper_context(qp_structure, scheme_chunks=scheme_chunks)

        return pdf_bytes, filename, qp_structure, qp_context

    @staticmethod
    def _tag_unmapped_answer(
        ans_dict: Dict[str, Any], auth_map: Optional[Dict[Tuple[str, str], Dict[str, Any]]]
    ) -> Dict[str, Any]:
        if not auth_map:
            return ans_dict
        parent_nos = {k[0] for k in auth_map.keys()}
        q_no, sub_q = canonicalize_question_key(str(ans_dict.get("question_number") or ""))
        mapped = (
            (q_no, sub_q) in auth_map
            or (sub_q == "" and q_no in parent_nos)
            or (sub_q != "" and (q_no, "") in auth_map)
        )
        if not mapped:
            ans_dict["unmapped_to_question_paper"] = True
        return ans_dict

    def _finalize_digitization(
        self,
        db: Session,
        sheet: AnswerSheet,
        extraction_resp,
        qp_structure: Optional[Dict[str, Any]],
    ) -> AnswerSheet:
        extraction_dict = extraction_resp.extraction.model_dump()
        if qp_structure:
            auth_map, _, _ = build_authoritative_question_map(qp_structure)
            if auth_map:
                for ans in extraction_dict.get("answers") or []:
                    self._tag_unmapped_answer(ans, auth_map)

        sheet.extracted_data = extraction_dict
        meta = extraction_resp.extraction.student_metadata
        if not sheet.student_name and meta.name:
            sheet.student_name = meta.name
        if not sheet.roll_number and meta.roll_number:
            sheet.roll_number = meta.roll_number
        sheet.status = "extracted"

        db.commit()
        db.refresh(sheet)
        logger.info(
            f"Digitized answer sheet id={sheet.id}: "
            f"{len(extraction_dict.get('answers', []))} answers extracted."
        )
        return sheet

    def digitize_answer_sheet(self, db: Session, sheet: AnswerSheet) -> AnswerSheet:
        """
        Run Phase 1 Gemini single-pass VLM digitization on the stored answer sheet PDF
        and persist the structured extracted JSON into PostgreSQL.
        """
        pdf_bytes, filename, qp_structure, qp_context = self._prepare_digitization_context(db, sheet)
        if qp_context:
            extraction_resp = self.extraction_service.process_pdf(
                pdf_bytes=pdf_bytes,
                filename=filename,
                question_paper_context=qp_context,
            )
        else:
            extraction_resp = self.extraction_service.process_pdf(
                pdf_bytes=pdf_bytes,
                filename=filename,
            )
        return self._finalize_digitization(db, sheet, extraction_resp, qp_structure)

    def digitize_answer_sheet_stream(
        self, db: Session, sheet: AnswerSheet
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream digitization progress and extracted question blocks incrementally over SSE
        until the full sheet is persisted as 'extracted' and a final 'done' event is emitted.
        """
        with self._get_sheet_lock(sheet.id):
            yield {
                "event": "digitization_started",
                "sheet_id": sheet.id,
                "status": "processing",
                "message": "Connecting to Gemini Vision to extract answers...",
            }
            pdf_bytes, filename, qp_structure, qp_context = self._prepare_digitization_context(db, sheet)
            auth_map = build_authoritative_question_map(qp_structure)[0] if qp_structure else None

            use_real_stream = (
                isinstance(self.extraction_service, ExtractionService)
                and self.extraction_service.gemini_service.is_configured()
            )
            final_resp = None

            if use_real_stream:
                stream_kwargs: Dict[str, Any] = {"pdf_bytes": pdf_bytes, "filename": filename}
                if qp_context:
                    stream_kwargs["question_paper_context"] = qp_context
                for ev in self.extraction_service.stream_process_pdf(**stream_kwargs):
                    if ev.get("event") == "digitized_question":
                        ans_obj = ev["answer"]
                        ans_dict = ans_obj.model_dump() if hasattr(ans_obj, "model_dump") else dict(ans_obj)
                        self._tag_unmapped_answer(ans_dict, auth_map)
                        q_lbl = str(ans_dict.get("question_number") or ev.get("index", ""))
                        yield {
                            "event": "digitized_question",
                            "sheet_id": sheet.id,
                            "index": ev.get("index", 1),
                            "repaired": bool(ev.get("repaired")),
                            "question_number": q_lbl,
                            "page_numbers": ans_dict.get("page_numbers") or [],
                            "answer_text": format_answer_content(ans_dict),
                            "content_blocks": ans_dict.get("content_blocks") or [],
                            "answer": ans_dict,
                            "message": f"Digitized Question {q_lbl}...",
                        }
                    elif ev.get("event") == "extraction_response":
                        final_resp = ev["response"]
            else:
                if qp_context:
                    final_resp = self.extraction_service.process_pdf(
                        pdf_bytes=pdf_bytes,
                        filename=filename,
                        question_paper_context=qp_context,
                    )
                else:
                    final_resp = self.extraction_service.process_pdf(
                        pdf_bytes=pdf_bytes,
                        filename=filename,
                    )
                for idx, ans_obj in enumerate(final_resp.extraction.answers, start=1):
                    ans_dict = ans_obj.model_dump()
                    self._tag_unmapped_answer(ans_dict, auth_map)
                    q_lbl = str(ans_dict.get("question_number") or idx)
                    yield {
                        "event": "digitized_question",
                        "sheet_id": sheet.id,
                        "index": idx,
                        "repaired": False,
                        "question_number": q_lbl,
                        "page_numbers": ans_dict.get("page_numbers") or [],
                        "answer_text": format_answer_content(ans_dict),
                        "content_blocks": ans_dict.get("content_blocks") or [],
                        "answer": ans_dict,
                        "message": f"Digitized Question {q_lbl}...",
                    }

            if final_resp is None:
                raise RuntimeError("Digitization stream completed without returning extracted data.")

            updated = self._finalize_digitization(db, sheet, final_resp, qp_structure)
            yield {
                "event": "digitization_completed",
                "sheet_id": updated.id,
                "status": updated.status,
                "total_questions": len((updated.extracted_data or {}).get("answers") or []),
                "message": "Digitization complete.",
                "sheet": updated,
            }

    def _heal_stale_reference_chunks(
        self,
        db: Optional[Session],
        basket_id: int,
        all_ref_chunks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        If an uploaded marking_scheme/answer_key was previously indexed as legacy 'general' chunks
        with max_marks=0.0 (e.g., tabular PDF before table-aware chunking), re-chunk it from storage
        deterministically so per-question maxima and rubrics are available to RAG.
        """
        if db is None:
            return all_ref_chunks

        try:
            refs = (
                db.query(ReferenceDocument)
                .filter(ReferenceDocument.basket_id == basket_id)
                .all()
            )
        except Exception:
            return all_ref_chunks

        if not refs:
            return all_ref_chunks

        healed_any = False
        for ref in refs:
            if not is_scheme_or_key_doc(ref.doc_type):
                continue
            chroma_doc_id = f"ref_{ref.id}"
            doc_chunks = [
                c for c in all_ref_chunks
                if (c.get("metadata") or {}).get("doc_id") == chroma_doc_id
            ]
            has_structured = any(
                (c.get("metadata") or {}).get("question_no") not in (None, "", "general")
                and float((c.get("metadata") or {}).get("max_marks") or 0.0) > 0.0
                for c in doc_chunks
            )
            if has_structured:
                continue

            try:
                raw_bytes = PDFService.read_reference_bytes(self.storage, ref)
                extracted_txt = extract_text_from_bytes(ref.file_name, raw_bytes)
                new_chunks = chunk_reference_document(
                    text=extracted_txt,
                    basket_id=basket_id,
                    doc_id=chroma_doc_id,
                    doc_type=ref.doc_type,
                    file_name=ref.file_name,
                )
                has_new_q = any(
                    c.metadata.get("question_no") != "general" and float(c.metadata.get("max_marks") or 0.0) > 0.0
                    for c in new_chunks
                )
                if has_new_q:
                    try:
                        self.vector_store.delete_by_doc_id(
                            VectorStore.COLLECTION_REFERENCE_CHUNKS, doc_id=chroma_doc_id
                        )
                    except Exception:
                        pass
                    chunk_ids = [f"{basket_id}_{chroma_doc_id}_{i}" for i in range(len(new_chunks))]
                    self.vector_store.add_chunks(
                        collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
                        chunks=[c.text for c in new_chunks],
                        metadatas=[c.metadata for c in new_chunks],
                        ids=chunk_ids,
                    )
                    healed_any = True
                    logger.info(
                        f"Re-indexed tabular {ref.doc_type} '{ref.file_name}' (ref_id={ref.id}) "
                        f"into {len(new_chunks)} question-aware Chroma chunks."
                    )
            except Exception as heal_err:
                logger.warning(f"Could not re-index reference ref_id={ref.id}: {heal_err}")

        if healed_any:
            return self.vector_store.get_by_filter(
                VectorStore.COLLECTION_REFERENCE_CHUNKS,
                where={"basket_id": basket_id},
            )
        return all_ref_chunks

    def _collect_exam_context(
        self,
        basket_id: int,
        answers: List[Dict[str, Any]],
        default_max_marks: float,
        db: Optional[Session] = None,
    ) -> Tuple[List[_QuestionEvalBundle], List[str]]:
        """
        Build the complete ordered list of exam questions (union of official reference
        questions + student answers), validate official question & exam maxima,
        and pre-fetch RAG context per question with zero LLM calls.
        Unattempted/skipped questions are detected automatically.
        """
        all_ref_chunks = self.vector_store.get_by_filter(
            VectorStore.COLLECTION_REFERENCE_CHUNKS,
            where={"basket_id": basket_id},
        )
        all_ref_chunks = self._heal_stale_reference_chunks(db, basket_id, all_ref_chunks)

        qp_structure: Optional[Dict[str, Any]] = None
        if db is not None:
            try:
                basket_obj = db.query(Basket).filter(Basket.id == basket_id).first()
                qp_structure = getattr(basket_obj, "question_paper_structure", None) if basket_obj else None
            except Exception:
                qp_structure = None

        auth_map, qp_total, qp_choice_groups = build_authoritative_question_map(qp_structure)
        choice_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        choice_parent_lookup: Dict[str, Dict[str, Any]] = {}
        for grp in qp_choice_groups:
            grp_qnos = grp.get("question_labels") or grp.get("question_numbers") or []
            for raw_ql in grp_qnos:
                cq, cs = canonicalize_question_key(str(raw_ql))
                choice_lookup[(cq, cs)] = grp
                if cq and not cs:
                    choice_parent_lookup[cq] = grp
                elif cq and cq not in choice_parent_lookup:
                    choice_parent_lookup[cq] = grp

        general_rubrics: List[str] = []
        notes_pool: List[str] = []
        ref_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        official_exam_total: Optional[float] = float(qp_total) if (qp_total and qp_total > 0) else None

        for item in all_ref_chunks:
            meta = item.get("metadata") or {}
            doc_type = meta.get("doc_type") or meta.get("type")
            text = (item.get("text") or "").strip()
            if not text:
                continue

            if is_notes_doc(doc_type):
                notes_pool.append(text)
                continue

            if is_question_paper_doc(doc_type):
                decl_total = float(meta.get("exam_total_marks") or 0.0)
                if decl_total > 0 and (official_exam_total is None or decl_total > official_exam_total):
                    official_exam_total = decl_total
                continue

            if not is_scheme_or_key_doc(doc_type):
                continue

            decl_total = float(meta.get("exam_total_marks") or 0.0)
            if decl_total > 0 and official_exam_total is None:
                official_exam_total = decl_total

            q_no = str(meta.get("question_no") or "general")
            sub_q = str(meta.get("sub_question") or "").lower()

            if q_no == "general":
                general_rubrics.append(text)
                if official_exam_total is None:
                    official_exam_total = extract_exam_total_marks(text)
                continue

            key = (q_no, sub_q)
            entry = ref_map.setdefault(
                key, {"schemes": [], "keys": [], "max_marks": 0.0}
            )
            if doc_type in ("marking_scheme", "marking_scheme_answer_key"):
                entry["schemes"].append(text)
            else:
                entry["keys"].append(text)

            m = float(meta.get("max_marks") or 0.0)
            if m > entry["max_marks"]:
                entry["max_marks"] = m

        # If Question Paper structure is present, it is authoritative for question keys & max_marks
        if auth_map:
            for a_key, a_val in auth_map.items():
                entry = ref_map.setdefault(a_key, {"schemes": [], "keys": [], "max_marks": 0.0})
                entry["max_marks"] = float(a_val["max_marks"])
                q_prompt = (a_val.get("question_text") or "").strip()
                if q_prompt:
                    prompt_line = f"Official Question ({_format_label(a_key[0], a_key[1])}, {a_val['max_marks']} marks): {q_prompt}"
                    if prompt_line not in entry["schemes"] and not any(q_prompt in s for s in entry["schemes"]):
                        entry["schemes"].insert(0, prompt_line)
                notes_line = (a_val.get("marking_notes") or "").strip()
                if notes_line and notes_line not in general_rubrics:
                    general_rubrics.append(f"{_format_label(a_key[0], a_key[1])} Rule: {notes_line}")

            # Clamp any scheme-parsed question outside auth_map only if its parent isn't in auth_map
            auth_parent_nos = {k[0] for k in auth_map.keys()}
            for r_key in list(ref_map.keys()):
                if r_key in auth_map:
                    continue
                if (r_key[0], "") in auth_map or (r_key[1] == "" and r_key[0] in auth_parent_nos):
                    continue
                # Non-QP reference entry ignored for authoritative grading
                del ref_map[r_key]

        # Validate official question totals vs declared exam total (unique leaf nodes + choice groups)
        question_max_map: Dict[str, float] = {}
        seen_choice_groups: set[str] = set()
        if auth_map:
            for k, v in auth_map.items():
                grp = choice_lookup.get(k) or choice_parent_lookup.get(k[0])
                if grp:
                    gid = str(grp.get("group_id") or "")
                    if gid and gid in seen_choice_groups:
                        continue
                    if gid:
                        seen_choice_groups.add(gid)
                    question_max_map[gid or _format_label(k[0], k[1])] = float(
                        grp.get("max_group_marks") or grp.get("max_marks") or v["max_marks"]
                    )
                elif float(v["max_marks"]) > 0.0:
                    question_max_map[_format_label(k[0], k[1])] = float(v["max_marks"])
        else:
            ref_parents_with_subs = {k[0] for k in ref_map.keys() if k[1]}
            for k, v in ref_map.items():
                if not k[1] and k[0] in ref_parents_with_subs:
                    continue
                grp = choice_lookup.get(k) or (choice_parent_lookup.get(k[0]) if not k[1] else None)
                if grp:
                    gid = str(grp.get("group_id") or "")
                    if gid and gid in seen_choice_groups:
                        continue
                    if gid:
                        seen_choice_groups.add(gid)
                    question_max_map[gid or _format_label(k[0], k[1])] = float(
                        grp.get("max_group_marks") or grp.get("max_marks") or v["max_marks"]
                    )
                elif float(v["max_marks"]) > 0.0:
                    question_max_map[_format_label(k[0], k[1])] = float(v["max_marks"])

        rubric_discrepancy = validate_exam_rubric_totals(question_max_map, official_exam_total)
        if rubric_discrepancy:
            logger.warning(f"Basket {basket_id}: {rubric_discrepancy}")

        # Collect student answers keyed by normalized (q_no, sub_q), healing sequential OCR duplicate labels
        parsed_answers: List[Tuple[str, str, str]] = []
        label_counts: Dict[Tuple[str, str], int] = {}
        raw_present_nos: set[str] = set()
        for ans in answers:
            raw_label = str(ans.get("question_number") or "unknown")
            q_no, sub_q = parse_question_label(raw_label)
            formatted = format_answer_content(ans)
            parsed_answers.append((q_no, sub_q, formatted))
            label_counts[(q_no, sub_q)] = label_counts.get((q_no, sub_q), 0) + 1
            if q_no.isdigit():
                raw_present_nos.add(q_no)

        repaired_answers: List[Tuple[str, str, str]] = []
        for idx, (q_no, sub_q, formatted) in enumerate(parsed_answers):
            if (
                sub_q == ""
                and q_no.isdigit()
                and label_counts.get((q_no, ""), 0) > 1
                and formatted.strip()
            ):
                q_int = int(q_no)
                prev_q = parsed_answers[idx - 1][0] if idx > 0 else ""
                next_q = parsed_answers[idx + 1][0] if idx + 1 < len(parsed_answers) else ""
                cand_minus = str(q_int - 1)
                cand_plus = str(q_int + 1)
                if (
                    next_q == q_no
                    and (q_int - 1) >= 1
                    and cand_minus not in raw_present_nos
                    and (cand_minus, "") in ref_map
                    and (not prev_q.isdigit() or int(prev_q) < q_int - 1)
                ):
                    logger.info(f"Healed sequential duplicate answer label Q{q_no} -> Q{cand_minus} (before next Q{next_q}).")
                    q_no = cand_minus
                    raw_present_nos.add(cand_minus)
                elif (
                    prev_q == q_no
                    and cand_plus not in raw_present_nos
                    and (cand_plus, "") in ref_map
                    and (not next_q.isdigit() or int(next_q) > q_int + 1)
                ):
                    logger.info(f"Healed sequential duplicate answer label Q{q_no} -> Q{cand_plus} (after prev Q{prev_q}).")
                    q_no = cand_plus
                    raw_present_nos.add(cand_plus)
            repaired_answers.append((q_no, sub_q, formatted))

        student_map: Dict[Tuple[str, str], str] = {}
        ordered_keys: List[Tuple[str, str]] = []
        unmapped_answers: List[Dict[str, Any]] = []

        for q_no, sub_q, formatted in repaired_answers:
            target_key = (q_no, sub_q)
            text_to_store = formatted
            if auth_map:
                auth_parent_nos = {k[0] for k in auth_map.keys()}
                if target_key in auth_map:
                    pass
                elif sub_q != "" and (q_no, "") in auth_map:
                    # Parent question is atomic in official QP; merge subpart text under parent so max_marks isn't multiplied
                    target_key = (q_no, "")
                    if text_to_store:
                        text_to_store = f"[Subpart {sub_q}] {text_to_store}"
                elif sub_q == "" and q_no in auth_parent_nos:
                    valid_subs = [ak[1] for ak in auth_map.keys() if ak[0] == q_no and ak[1]]
                    split_parts = _split_parent_answer_into_subparts(formatted, valid_subs)
                    if split_parts:
                        for s_code, s_body in split_parts:
                            sk = (q_no, s_code)
                            if sk not in student_map:
                                student_map[sk] = s_body
                                ordered_keys.append(sk)
                            elif s_body:
                                student_map[sk] = f"{student_map[sk]}\n\n{s_body}".strip()
                        continue
                else:
                    # Student answer does not match any official question in the Question Paper
                    if formatted.strip():
                        unmapped_answers.append(
                            {
                                "question_label": _format_label(q_no, sub_q),
                                "excerpt": formatted[:240],
                                "reason": "Question number not present in the official Question Paper.",
                            }
                        )
                        logger.warning(
                            f"Basket {basket_id}: Flagging unmapped student answer '{_format_label(q_no, sub_q)}' "
                            "for teacher review (excluded from extra marks generation)."
                        )
                    continue

            if target_key not in student_map:
                student_map[target_key] = text_to_store
                ordered_keys.append(target_key)
            elif text_to_store:
                student_map[target_key] = f"{student_map[target_key]}\n\n{text_to_store}".strip()

        if unmapped_answers:
            unmapped_labels = ", ".join(u["question_label"] for u in unmapped_answers)
            unmapped_note = f"Unmapped student answer(s) flagged for review: {unmapped_labels}."
            rubric_discrepancy = f"{rubric_discrepancy} | {unmapped_note}" if rubric_discrepancy else unmapped_note

        # Add any exam questions from Authoritative QP (or Reference Map) that the student skipped!
        student_parent_nos = {k[0] for k in student_map.keys()}
        extra_ref_keys: List[Tuple[str, str]] = []
        source_keys = auth_map.keys() if auth_map else ref_map.keys()
        ref_parents_with_subs = {k[0] for k in source_keys if k[1]}
        for ref_key in source_keys:
            if ref_key in student_map:
                continue
            # If student answered parent question '6' (covering 6a & 6b in one combined block),
            # don't add duplicate unattempted '6(a)' rows — unless a specific leaf was already split out.
            if ref_key[1] and (ref_key[0], "") in student_map and not any(
                sk[0] == ref_key[0] and sk[1] for sk in student_map.keys()
            ):
                continue
            if not ref_key[1] and ref_key[0] in student_parent_nos:
                continue
            if not ref_key[1] and ref_key[0] in ref_parents_with_subs:
                continue
            extra_ref_keys.append(ref_key)

        def _sort_key(k: Tuple[str, str]):
            return (0, int(k[0]), k[1]) if k[0].isdigit() else (1, k[0], k[1])

        raw_all_keys = sorted(dict.fromkeys(ordered_keys + extra_ref_keys), key=_sort_key)
        # Strict invariant: never evaluate both a bare parent (q_no, '') and its leaf sub-questions (q_no, sub)
        keys_with_subs = {k[0] for k in raw_all_keys if k[1]}
        all_keys = [k for k in raw_all_keys if k[1] or k[0] not in keys_with_subs]

        # Build RAG bundle for each unique leaf question node
        bundles: List[_QuestionEvalBundle] = []
        for q_no, sub_q in all_keys:
            student_text = student_map.get((q_no, sub_q), "")

            schemes: List[str] = []
            keys: List[str] = []
            exact_max = 0.0
            auth_leaf_max = 0.0
            if auth_map:
                if (q_no, sub_q) in auth_map:
                    auth_leaf_max = float(auth_map[(q_no, sub_q)]["max_marks"])
                elif sub_q == "" and any(ak[0] == q_no for ak in auth_map):
                    auth_leaf_max = round(
                        sum(float(av["max_marks"]) for ak, av in auth_map.items() if ak[0] == q_no),
                        2,
                    )

            sub_prompt = (auth_map.get((q_no, sub_q), {}) or {}).get("question_text", "") if auth_map else ""
            sibling_prompts = [
                (av.get("question_text") or "").strip()
                for ak, av in (auth_map or {}).items()
                if ak[0] == q_no and ak[1] and ak[1] != sub_q
            ]

            # Gather exact leaf chunks first, then supplement with parent rubric (NEVER inheriting parent max_marks)
            for r_key, r_val in ref_map.items():
                exact = r_key == (q_no, sub_q)
                parent_covers_sub = (sub_q == "" and r_key[0] == q_no)
                sub_falls_back_to_parent = (sub_q != "" and r_key == (q_no, ""))
                if exact:
                    schemes.extend(r_val["schemes"])
                    keys.extend(r_val["keys"])
                    if r_val["max_marks"] > exact_max:
                        exact_max = r_val["max_marks"]
                elif parent_covers_sub:
                    schemes.extend(r_val["schemes"])
                    keys.extend(r_val["keys"])
                    if not r_key[1] and r_val["max_marks"] > exact_max:
                        exact_max = r_val["max_marks"]
                elif sub_falls_back_to_parent:
                    resolved_leaf_max = auth_leaf_max or exact_max
                    for sch in r_val["schemes"]:
                        schemes.append(
                            _scope_parent_rubric_for_subquestion(
                                sch, q_no, sub_q, sub_prompt, sibling_prompts, resolved_leaf_max
                            )
                        )
                    for ky in r_val["keys"]:
                        keys.append(
                            _scope_parent_rubric_for_subquestion(
                                ky, q_no, sub_q, sub_prompt, sibling_prompts, resolved_leaf_max
                            )
                        )

            # Strictly prefer authoritative leaf max_marks; only fall back to parent max_marks when atomic
            if auth_leaf_max > 0.0:
                target_max = auth_leaf_max
            elif exact_max > 0.0:
                target_max = exact_max
            elif sub_q != "" and (q_no, "") in ref_map and ref_map[(q_no, "")]["max_marks"] > 0.0:
                target_max = float(ref_map[(q_no, "")]["max_marks"])
            else:
                target_max = float(default_max_marks)
            # Parse rubric structure deterministically for prompt & backend validation
            dedup_schemes = list(dict.fromkeys(schemes))
            dedup_keys = list(dict.fromkeys(keys))
            rubric_text_for_parse = "\n".join(dedup_schemes or dedup_keys)
            rubric_spec = parse_rubric_structure(
                question_no=q_no,
                sub_question=sub_q,
                rubric_text=rubric_text_for_parse,
                max_marks=target_max,
            )

            grp_info = choice_lookup.get((q_no, sub_q)) or (choice_parent_lookup.get(q_no) if not sub_q else None)
            bundles.append(
                _QuestionEvalBundle(
                    q_no=q_no,
                    sub_q=sub_q,
                    label=_format_label(q_no, sub_q),
                    max_marks=target_max,
                    student_answer=student_text,
                    marking_schemes=dedup_schemes,
                    answer_keys=dedup_keys,
                    lecture_notes=list(notes_pool) if (student_text.strip() and notes_pool and len(notes_pool) <= 2) else [],
                    rubric_spec=rubric_spec,
                    official_exam_total=official_exam_total,
                    rubric_discrepancy=rubric_discrepancy,
                    choice_group_id=grp_info.get("group_id") if grp_info else None,
                    choice_group_choose_count=int(grp_info.get("required_count") or grp_info.get("choose_count") or 1) if grp_info else 1,
                    choice_group_max_marks=float(grp_info.get("max_group_marks") or grp_info.get("max_marks")) if (grp_info and (grp_info.get("max_group_marks") is not None or grp_info.get("max_marks") is not None)) else None,
                    unmapped_answers=unmapped_answers if unmapped_answers else None,
                )
            )

        # Prefetch additional-notes / lecture-notes RAG similarity cleanly without filtering out additional_notes
        if notes_pool and len(notes_pool) > 2:
            need_notes = [b for b in bundles if b.student_answer.strip()]
            if need_notes:
                query_texts = [b.student_answer[:700] for b in need_notes]
                try:
                    if hasattr(self.vector_store, "query_similar_batch"):
                        batch_sims = self.vector_store.query_similar_batch(
                            VectorStore.COLLECTION_REFERENCE_CHUNKS,
                            query_texts=query_texts,
                            n_results=6,
                            where={"basket_id": basket_id},
                        )
                    else:
                        batch_sims = [
                            self.vector_store.query_similar(
                                VectorStore.COLLECTION_REFERENCE_CHUNKS,
                                query_text=qt,
                                n_results=6,
                                where={"basket_id": basket_id},
                            )
                            for qt in query_texts
                        ]
                    for b_item, sim in zip(need_notes, batch_sims):
                        filtered_notes = [
                            r["text"]
                            for r in sim
                            if is_notes_doc((r.get("metadata") or {}).get("doc_type"))
                        ]
                        b_item.lecture_notes = list(dict.fromkeys(filtered_notes))[:2]
                except Exception as e:
                    logger.warning(f"Lecture notes similarity fallback triggered: {e}")
                    fallback_notes = list(notes_pool[:2])
                    for b_item in need_notes:
                        b_item.lecture_notes = fallback_notes

        return bundles, general_rubrics

    def _index_student_answers_in_chroma(
        self,
        sheet: AnswerSheet,
        answers: List[Dict[str, Any]],
    ) -> None:
        """Index digitized student answers into Chroma 'student_answers' for chat & copy detection."""
        doc_key = f"sheet_{sheet.id}"
        try:
            self.vector_store.delete_by_doc_id(
                VectorStore.COLLECTION_STUDENT_ANSWERS, doc_id=doc_key
            )
        except Exception:
            pass

        chunks: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        ids: List[str] = []

        for idx, ans in enumerate(answers):
            raw_label = str(ans.get("question_number") or "")
            q_no, sub_q = parse_question_label(raw_label)
            formatted = format_answer_content(ans)
            if not formatted:
                continue
            chunks.append(formatted)
            metadatas.append(
                {
                    "basket_id": sheet.basket_id,
                    "doc_id": doc_key,
                    "sheet_id": sheet.id,
                    "student_id": sheet.student_id or 0,
                    "question_no": q_no,
                    "sub_question": sub_q,
                    "type": "student_answer",
                }
            )
            ids.append(f"{sheet.basket_id}_{doc_key}_{idx}")

        if chunks:
            self.vector_store.add_chunks(
                collection_name=VectorStore.COLLECTION_STUDENT_ANSWERS,
                chunks=chunks,
                metadatas=metadatas,
                ids=ids,
            )

    def _build_batch_prompts(
        self,
        batch: List[_QuestionEvalBundle],
        general_rubrics: List[str],
    ) -> Tuple[str, str]:
        """
        Build a single structured prompt containing all questions in the batch,
        paired with each question's retrieved rubric, parsed categories/scoring units,
        answer key, lecture notes, and student's structured answer.
        """
        system_prompt = (
            "You are a rigorous academic examiner grading digitized answers strictly against the official Marking Scheme.\n"
            "RULES:\n"
            "1. Output ONLY valid JSON `{\"evaluations\":[...]}` matching the schema. Include one entry for EVERY `question_label` in the prompt; preserve exact `question_label` and `max_marks`.\n"
            "2. Grade via `categories` (`criterion_id`, `criterion_description`, `category_max_marks`, `scoring_units`). Omit `step_breakdown` (leave `[]`).\n"
            "   - EVERY category MUST include at least one `scoring_unit` (NEVER leave `scoring_units: []` on an evaluated category).\n"
            "   - Keep `sum(marks_available)` across a category's units equal to `category_max_marks` so missing parts deduct proportionally (never over-pack units above `category_max_marks`).\n"
            "   - Keep unit strings concise: `expected_concept` (<=5 words), `student_evidence` (<=6 words, '' if missing), `reason` ('Valid' or <=5 words), `missing_or_incorrect` ('' if awarded==available).\n"
            "   - Never leave `marks_available`/`marks_awarded` as 0.0 on valid items.\n"
            "3. Diagrams, Flowcharts & System Architecture (`[Visual (...):]`):\n"
            "   - Grade BOTH visual structure and text explanation per the marking scheme.\n"
            "   - Check `Diagram Components:` (required blocks & hierarchical `(inside ...)` containment) AND `Diagram Connections:` (directed arrows `->`, `<->`, `--` and labels). Deduct if key components, hierarchy containers, or flow connections are missing or wrong.\n"
            "   - Do NOT ignore `[Visual (...)]` blocks, and do NOT award full explanation/example marks when only diagram labels exist without required descriptions/examples (or vice versa).\n"
            "4. Comparison tables & partial credit:\n"
            "   - Tables: separate category per column, independent unit per point; deduct if wrong column or factually false.\n"
            "   - Read every written item (including comma lists); never mark written items 'Missing'. Respect 'Any N' caps.\n"
            "   - When a rubric splits heading=0.5 vs heading+definition=1.0 (or asks to Explain/Define): award 1.0 for valid brief meaning/purpose ('def - defines function', 'r | Read'), and 0.5 when ONLY bare names/keywords appear without explanation.\n"
            "5. Handwriting & OCR spelling tolerance: ignore minor OCR/handwriting typos (e.g., 'inheritane', 'enisting', 'membeis', 'repesent', 'retuen', 'architectural neural' for 'architecture neutral') whenever the intended technical term is clear. Deduct ONLY for genuine conceptual, structural, or syntax errors.\n"
            "6. Full marks (`awarded_marks==max_marks`): leave `missing_points`, `incorrect_points`, `deduction_reasons` as `[]` and `improvement_feedback` as `''`. Partial/zero: concise lists + 1 short technical feedback sentence (ignore `[struck: ...]`; never guess `[illegible]`)."
        )

        sections: List[str] = []
        needs_full_context = any(not b.marking_schemes for b in batch)

        exam_totals = {b.official_exam_total for b in batch if b.official_exam_total}
        if exam_totals:
            total_val = max(exam_totals)
            sections.append(f"## Official Examination Total Marks: {total_val}")

        if general_rubrics:
            limit = 2400 if needs_full_context else 600
            combined_general = "\n---\n".join(general_rubrics)[:limit]
            sections.append(f"## General Exam Valuation Scheme & Reference Key\n{combined_general}")

        dedup_notes: List[str] = []
        seen_notes = set()
        for b in batch:
            for note in b.lecture_notes:
                if note not in seen_notes:
                    seen_notes.add(note)
                    dedup_notes.append(note)

        if dedup_notes:
            notes_limit = 1500 if needs_full_context else 900
            notes_block = "\n---\n".join(dedup_notes)[:notes_limit]
            sections.append(f"## Supporting Lecture Notes (RAG Excerpts)\n{notes_block}")

        sections.append("## Questions & Student Answers to Evaluate")
        for b in batch:
            scheme_txt = "\n".join(b.marking_schemes) if b.marking_schemes else "See General Exam Valuation Scheme above."
            key_txt = "\n".join(b.answer_keys) if b.answer_keys else ""
            cat_block = ""
            if b.rubric_spec and b.rubric_spec.categories:
                cat_lines = []
                for cat in b.rubric_spec.categories:
                    unit_hint = (
                        f" | Expected Units: {cat.expected_units} × {cat.marks_per_unit} marks"
                        if cat.expected_units and cat.marks_per_unit
                        else ""
                    )
                    cat_lines.append(
                        f"- `{cat.criterion_id}`: {cat.description} | Max Marks: {cat.max_marks}{unit_hint}"
                    )
                if b.rubric_spec.notes:
                    cat_lines.append("Rubric Parsing Notes: " + " ".join(b.rubric_spec.notes))
                cat_block = "\n**Structured Scoring Categories (Use exact `criterion_id` values):**\n" + "\n".join(cat_lines)

            key_part = f"\n\n**Specific Answer Key:**\n{key_txt}" if key_txt else ""
            sections.append(
                f"### Question Label: `{b.label}` | Official Max Marks: {b.max_marks}\n"
                f"**Official Question Marking Scheme:**\n{scheme_txt}"
                f"{cat_block}"
                f"{key_part}\n\n"
                f"**Student's Digitized Answer:**\n{b.student_answer}"
            )

        user_prompt = "\n\n".join(sections)
        return system_prompt, user_prompt

    def _build_single_prompts(
        self,
        b: _QuestionEvalBundle,
        general_rubrics: List[str],
    ) -> Tuple[str, str]:
        """Fallback single-question prompt if a question was omitted from a batch response."""
        sys_p, batch_user = self._build_batch_prompts([b], general_rubrics)
        return sys_p, batch_user

    def _normalize_and_score_question(
        self,
        bundle: _QuestionEvalBundle,
        result: QuestionEvaluationOutput,
    ) -> Tuple[float, List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
        """
        Deterministically validate scoring units, prevent duplicate scoring_unit_ids,
        enforce official category/question maxima, and recompute question totals in Python.
        Returns: (awarded_total, normalized_categories, flat_step_breakdown, deduction_reasons)
        """
        official_q_max = float(bundle.max_marks)
        spec_by_id = (
            {c.criterion_id: c for c in bundle.rubric_spec.categories}
            if bundle.rubric_spec and bundle.rubric_spec.categories
            else {}
        )

        norm_categories: List[Dict[str, Any]] = []
        flat_steps: List[Dict[str, Any]] = []
        derived_deductions: List[str] = list(result.deduction_reasons or [])

        if result.categories:
            seen_unit_ids = set()
            total_awarded_sum = 0.0
            total_raw_units = max(1, sum(len(c.scoring_units) for c in result.categories))
            valid_zero_entries: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], float, float]] = []

            for c_idx, cat in enumerate(result.categories, 1):
                cid = (cat.criterion_id or f"cat_{c_idx}").strip()
                spec_match = spec_by_id.get(cid)
                cat_max = float(spec_match.max_marks) if spec_match else max(0.0, float(cat.category_max_marks))
                if cat_max <= 0.0 and official_q_max > 0:
                    cat_max = round(official_q_max / len(result.categories), 2)
                unit_cap = spec_match.expected_units if spec_match else None

                unit_dicts: List[Dict[str, Any]] = []
                step_dicts_for_cat: List[Dict[str, Any]] = []
                cat_unit_sum = 0.0
                kept_units = 0

                for u_idx, unit in enumerate(cat.scoring_units, 1):
                    uid = (unit.scoring_unit_id or f"{cid}_u{u_idx}").strip()
                    if uid in seen_unit_ids:
                        continue  # Prevent double counting identical scoring_unit_id
                    seen_unit_ids.add(uid)

                    if unit_cap is not None and kept_units >= unit_cap:
                        continue  # Enforce 'Any N' or max-units rubric cap deterministically
                    kept_units += 1

                    avail = max(0.0, float(unit.marks_available))
                    if avail <= 0.0:
                        if spec_match and spec_match.marks_per_unit:
                            avail = float(spec_match.marks_per_unit)
                        elif cat_max > 0 and len(cat.scoring_units) > 0:
                            denom = max(len(cat.scoring_units), unit_cap or 1)
                            avail = round(cat_max / denom, 2)
                        elif official_q_max > 0:
                            avail = round(official_q_max / total_raw_units, 2)
                    if spec_match and spec_match.marks_per_unit and avail > spec_match.marks_per_unit + 0.001:
                        avail = float(spec_match.marks_per_unit)

                    awarded_u = round(max(0.0, min(float(unit.marks_awarded), avail)), 2)
                    cat_unit_sum += awarded_u

                    u_dict = {
                        "scoring_unit_id": uid,
                        "expected_concept": unit.expected_concept,
                        "student_evidence": unit.student_evidence,
                        "is_correct": bool(unit.is_correct and awarded_u > 0),
                        "marks_available": round(avail, 2),
                        "marks_awarded": awarded_u,
                        "reason": unit.reason,
                        "missing_or_incorrect": unit.missing_or_incorrect,
                    }
                    step_dict = {
                        "criterion": f"{cat.criterion_description}: {unit.expected_concept}",
                        "max_marks": round(avail, 2),
                        "awarded_marks": awarded_u,
                        "comment": unit.reason or unit.missing_or_incorrect or "",
                    }
                    unit_dicts.append(u_dict)
                    step_dicts_for_cat.append(step_dict)
                    flat_steps.append(step_dict)

                    looks_valid_zero = (
                        awarded_u <= 0.0
                        and avail > 0.0
                        and (
                            bool(unit.is_correct)
                            or (
                                (unit.reason or "").strip().lower().startswith("valid")
                                and not (unit.missing_or_incorrect or "").strip()
                                and bool((unit.student_evidence or "").strip())
                            )
                        )
                    )
                    if looks_valid_zero:
                        valid_zero_entries.append((u_dict, step_dict, {"cat_idx": len(norm_categories)}, cat_max, avail))

                    if awarded_u < avail and unit.missing_or_incorrect:
                        if unit.missing_or_incorrect not in derived_deductions:
                            derived_deductions.append(unit.missing_or_incorrect)

                subtotal = round(min(cat_max, cat_unit_sum), 2) if unit_dicts else 0.0
                if not unit_dicts and cat_max > 0.0:
                    raw_sub = float(getattr(cat, "subtotal_awarded", 0.0) or 0.0)
                    if raw_sub > 0.0:
                        subtotal = round(min(cat_max, raw_sub), 2)
                total_awarded_sum += subtotal
                norm_cat = {
                    "criterion_id": cid,
                    "criterion_description": cat.criterion_description,
                    "category_max_marks": round(cat_max, 2),
                    "subtotal_awarded": subtotal,
                    "scoring_units": unit_dicts,
                }
                for entry in valid_zero_entries:
                    if entry[2].get("cat_idx") == len(norm_categories):
                        entry[2]["cat_ref"] = norm_cat
                norm_categories.append(norm_cat)

            # Recover valid scoring units only if the LLM left marks_available/marks_awarded at 0.0 on 'Valid' units
            # despite reporting a higher total in result.awarded_marks.
            llm_target = min(official_q_max, float(result.awarded_marks))
            gap = round(llm_target - total_awarded_sum, 2)
            if valid_zero_entries and gap > 0.0:
                total_possible = sum(
                    min(avail, max(0.0, cmax - holder["cat_ref"]["subtotal_awarded"]))
                    for _, _, holder, cmax, avail in valid_zero_entries
                    if "cat_ref" in holder
                )
                use_partial_half = (
                    gap < total_possible
                    and gap <= len(valid_zero_entries) * 0.5 + 0.001
                    and abs(gap * 2 - round(gap * 2)) < 0.01
                )
                for u_dict, step_dict, holder, cmax, avail in valid_zero_entries:
                    if gap <= 0.0 or "cat_ref" not in holder:
                        break
                    cat_ref = holder["cat_ref"]
                    cat_room = round(max(0.0, cmax - cat_ref["subtotal_awarded"]), 2)
                    cap_for_unit = min(avail, cat_room, gap)
                    if use_partial_half:
                        cap_for_unit = min(cap_for_unit, 0.5)
                    add_val = round(cap_for_unit, 2)
                    if add_val <= 0.0:
                        continue
                    u_dict["marks_awarded"] = add_val
                    u_dict["is_correct"] = True
                    step_dict["awarded_marks"] = add_val
                    cat_ref["subtotal_awarded"] = round(cat_ref["subtotal_awarded"] + add_val, 2)
                    total_awarded_sum = round(total_awarded_sum + add_val, 2)
                    gap = round(gap - add_val, 2)

            # Synthesize scoring unit when an LLM omitted scoring_units on a category despite awarding marks
            empty_cats = [c for c in norm_categories if not c["scoring_units"] and c["category_max_marks"] > 0.0]
            if empty_cats:
                gap = round(llm_target - total_awarded_sum, 2)
                for c_ref in empty_cats:
                    add_cat = round(min(c_ref["category_max_marks"] - c_ref["subtotal_awarded"], max(0.0, gap)), 2) if gap > 0 else 0.0
                    c_awarded = round(c_ref["subtotal_awarded"] + add_cat, 2)
                    if c_awarded > 0.0:
                        c_ref["subtotal_awarded"] = c_awarded
                        total_awarded_sum = round(total_awarded_sum + add_cat, 2)
                        gap = round(gap - add_cat, 2)
                        synth_unit = {
                            "scoring_unit_id": f"{c_ref['criterion_id']}_summary",
                            "expected_concept": c_ref["criterion_description"][:60],
                            "student_evidence": "Evaluated against criterion",
                            "is_correct": True,
                            "marks_available": c_ref["category_max_marks"],
                            "marks_awarded": c_awarded,
                            "reason": "Partial credit" if c_awarded < c_ref["category_max_marks"] else "Valid",
                            "missing_or_incorrect": "",
                        }
                        c_ref["scoring_units"].append(synth_unit)
                        flat_steps.append(
                            {
                                "criterion": c_ref["criterion_description"],
                                "max_marks": c_ref["category_max_marks"],
                                "awarded_marks": c_awarded,
                                "comment": synth_unit["reason"],
                            }
                        )

            clamped_awarded = round(max(0.0, min(total_awarded_sum, official_q_max)), 2)
        elif result.step_breakdown:
            step_sum = 0.0
            for s in result.step_breakdown:
                s_max = max(0.0, float(s.max_marks))
                s_awd = round(max(0.0, min(float(s.awarded_marks), s_max)), 2)
                step_sum += s_awd
                flat_steps.append(
                    {
                        "criterion": s.criterion,
                        "max_marks": s_max,
                        "awarded_marks": s_awd,
                        "comment": s.comment,
                    }
                )
            clamped_awarded = round(max(0.0, min(step_sum, official_q_max)), 2)
        else:
            clamped_awarded = round(max(0.0, min(float(result.awarded_marks), official_q_max)), 2)

        deductions = [] if clamped_awarded >= official_q_max else derived_deductions[:12]
        return clamped_awarded, norm_categories, flat_steps, deductions

    @staticmethod
    def _summarize_question_feedback(
        result: QuestionEvaluationOutput,
        awarded: float,
        max_marks: float,
        norm_categories: List[Dict[str, Any]],
        deductions: List[str],
    ) -> Tuple[str, str, List[str], List[str]]:
        """Derive concise status ('Full Marks'|'Partial Marks'|'Zero Marks'), short feedback, missing & incorrect lists."""
        if awarded >= max_marks and max_marks > 0:
            return "Full Marks", "", [], []

        missing_pts: List[str] = [
            str(x).strip() for x in (getattr(result, "missing_points", None) or []) if str(x).strip()
        ]
        incorrect_pts: List[str] = [
            str(x).strip() for x in (getattr(result, "incorrect_points", None) or []) if str(x).strip()
        ]
        for cat in norm_categories:
            for u in cat.get("scoring_units") or []:
                note = (u.get("missing_or_incorrect") or "").strip()
                if not note:
                    continue
                if u.get("marks_awarded", 0) <= 0:
                    if note not in missing_pts:
                        missing_pts.append(note)
                elif u.get("marks_awarded", 0) < u.get("marks_available", 0):
                    if note not in incorrect_pts and note not in missing_pts:
                        incorrect_pts.append(note)

        missing_pts = list(dict.fromkeys(missing_pts))[:8]
        incorrect_pts = list(dict.fromkeys(incorrect_pts))[:8]

        raw_fb = (result.improvement_feedback or "").strip()
        if "full marks" in raw_fb.lower():
            raw_fb = ""
        if awarded <= 0.0:
            eval_status = "Zero Marks"
            short_fb = raw_fb or (
                missing_pts[0] if missing_pts else "Answer does not address the required marking scheme points."
            )
        else:
            eval_status = "Partial Marks"
            if raw_fb:
                short_fb = raw_fb
            else:
                parts = []
                if missing_pts:
                    parts.append("Missing: " + "; ".join(missing_pts[:3]))
                if incorrect_pts:
                    parts.append("Incorrect: " + "; ".join(incorrect_pts[:2]))
                if not parts and deductions:
                    parts.append(deductions[0])
                short_fb = " ".join(parts)

        return eval_status, short_fb, missing_pts, incorrect_pts

    def _make_evaluation_record(
        self,
        sheet_id: int,
        bundle: _QuestionEvalBundle,
        result: QuestionEvaluationOutput,
        meta: LLMExecutionMetadata,
        batch_count: int,
    ) -> Evaluation:
        clamped_awarded, norm_categories, flat_steps, deductions = self._normalize_and_score_question(
            bundle, result
        )
        eval_status, short_fb, missing_pts, incorrect_pts = self._summarize_question_feedback(
            result, clamped_awarded, float(bundle.max_marks), norm_categories, deductions
        )
        return Evaluation(
            answer_sheet_id=sheet_id,
            question_number=bundle.q_no,
            sub_question=bundle.sub_q or None,
            max_marks=bundle.max_marks,
            awarded_marks=clamped_awarded,
            step_breakdown=flat_steps,
            feedback=short_fb,
            evidence={
                "evaluation_status": eval_status,
                "short_feedback": short_fb,
                "missing_points": missing_pts,
                "incorrect_points": incorrect_pts,
                "deduction_reasons": [] if eval_status == "Full Marks" else deductions,
                "categories": norm_categories,
                "attempted": True,
                "marking_scheme_matched": len(bundle.marking_schemes) > 0,
                "answer_key_matched": len(bundle.answer_keys) > 0,
                "lecture_notes_used": len(bundle.lecture_notes),
                "rubric_verification": {
                    "official_question_max_marks": bundle.max_marks,
                    "official_exam_total_marks": bundle.official_exam_total,
                    "llm_reported_max_marks": float(result.max_marks),
                    "llm_reported_awarded_marks": float(result.awarded_marks),
                    "backend_recalculated_marks": clamped_awarded,
                    "discrepancy_warning": bundle.rubric_discrepancy,
                    "choice_group_id": bundle.choice_group_id,
                    "unmapped_answers": bundle.unmapped_answers or [],
                },
                "model_audit": {
                    "primary_model": meta.primary_model,
                    "fallback_model": meta.fallback_model,
                    "fallback_enabled": getattr(meta, "fallback_enabled", True),
                    "model_used": meta.model_used,
                    "fallback_activated": meta.fallback_activated,
                    "fallback_reason": meta.fallback_reason,
                    "attempts": getattr(meta, "attempts", 1),
                    "structured_output_mode": getattr(meta, "structured_output_mode", "json_object"),
                    "duration_seconds": meta.duration_seconds,
                    "status": meta.status,
                    "batch_questions_count": batch_count,
                },
            },
            confidence=round(float(result.confidence), 3),
        )

    def _prepare_evaluation_context(
        self,
        db: Session,
        sheet: AnswerSheet,
        default_max_marks: float,
    ) -> Tuple[List[_QuestionEvalBundle], List[str], List[_QuestionEvalBundle], Dict[str, Evaluation]]:
        """Collect RAG bundles and deterministically score unattempted questions without blocking on writes."""
        answers = (sheet.extracted_data or {}).get("answers") or []
        if not answers:
            raise ValueError("Cannot evaluate answer sheet: no extracted answers were found.")

        bundles, general_rubrics = self._collect_exam_context(
            basket_id=sheet.basket_id,
            answers=answers,
            default_max_marks=default_max_marks,
            db=db,
        )

        attempted_bundles: List[_QuestionEvalBundle] = []
        eval_by_label: Dict[str, Evaluation] = {}

        for b in bundles:
            if not b.student_answer.strip():
                eval_by_label[b.label] = Evaluation(
                    answer_sheet_id=sheet.id,
                    question_number=b.q_no,
                    sub_question=b.sub_q or None,
                    max_marks=b.max_marks,
                    awarded_marks=0.0,
                    step_breakdown=[],
                    feedback="Not attempted. Address the required marking scheme points.",
                    evidence={
                        "evaluation_status": "Zero Marks",
                        "short_feedback": "Not attempted. No answer written.",
                        "missing_points": ["Question was not attempted (no answer written)."],
                        "incorrect_points": [],
                        "deduction_reasons": ["Question was not attempted (no answer written)."],
                        "categories": [],
                        "attempted": False,
                        "marking_scheme_matched": len(b.marking_schemes) > 0,
                        "answer_key_matched": len(b.answer_keys) > 0,
                        "rubric_verification": {
                            "official_question_max_marks": b.max_marks,
                            "official_exam_total_marks": b.official_exam_total,
                            "backend_recalculated_marks": 0.0,
                            "discrepancy_warning": b.rubric_discrepancy,
                            "choice_group_id": b.choice_group_id,
                            "unmapped_answers": b.unmapped_answers or [],
                        },
                        "model_audit": {
                            "model_used": "deterministic_unattempted_check",
                            "fallback_activated": False,
                        },
                    },
                    confidence=1.0,
                )
            else:
                attempted_bundles.append(b)

        return bundles, general_rubrics, attempted_bundles, eval_by_label

    def _map_batch_results(
        self,
        sheet_id: int,
        batch: List[_QuestionEvalBundle],
        batch_output: BatchEvaluationOutput,
        meta: LLMExecutionMetadata,
        general_rubrics: List[str],
        eval_by_label: Dict[str, Evaluation],
    ) -> None:
        """Map a batch LLM output to question Evaluation rows, healing any omitted question."""
        returned_map: Dict[Tuple[str, str], Any] = {}
        for item in batch_output.evaluations:
            nq, nsub = parse_question_label(item.question_label)
            returned_map[(nq, nsub)] = item

        for b in batch:
            matched_item = returned_map.get((b.q_no, b.sub_q))
            if matched_item is None and b.sub_q:
                matched_item = returned_map.get((b.q_no, ""))

            if matched_item is not None:
                eval_by_label[b.label] = self._make_evaluation_record(
                    sheet_id=sheet_id,
                    bundle=b,
                    result=matched_item,
                    meta=meta,
                    batch_count=len(batch),
                )
            else:
                logger.warning(
                    f"Question '{b.label}' was omitted from batch response; running single-question recovery."
                )
                s_sys, s_usr = self._build_single_prompts(b, general_rubrics)
                single_res, single_meta = self.llm_provider.generate_json_with_metadata(
                    prompt=s_usr,
                    schema=QuestionEvaluationOutput,
                    system_prompt=s_sys,
                )
                eval_by_label[b.label] = self._make_evaluation_record(
                    sheet_id=sheet_id,
                    bundle=b,
                    result=single_res,
                    meta=single_meta,
                    batch_count=1,
                )

    @staticmethod
    def _enforce_strict_marks_and_choices(
        bundles: List[_QuestionEvalBundle],
        eval_by_label: Dict[str, Evaluation],
    ) -> None:
        """
        Backend authoritative enforcement:
        1. Clamp each question's awarded_marks to [0.0, max_marks].
        2. Enforce internal choice groups (keep top `choose_count` attempted options, exclude extra OR answers from total).
        3. Guarantee total awarded marks never exceeds official_exam_total.
        """
        # 1. Per-question max bound
        for b in bundles:
            ev = eval_by_label.get(b.label)
            if ev is None:
                continue
            q_max = float(b.max_marks or ev.max_marks or 0.0)
            ev.max_marks = q_max
            clamped = round(max(0.0, min(float(ev.awarded_marks or 0.0), q_max)), 2)
            if clamped != ev.awarded_marks:
                ev.awarded_marks = clamped

        # 2. Internal choice groups
        grouped: Dict[str, List[Tuple[_QuestionEvalBundle, Evaluation]]] = {}
        for b in bundles:
            if not b.choice_group_id:
                continue
            ev = eval_by_label.get(b.label)
            if ev is not None:
                grouped.setdefault(b.choice_group_id, []).append((b, ev))

        for gid, items in grouped.items():
            choose_n = max(1, items[0][0].choice_group_choose_count or 1)
            attempted_items = [
                (b, ev)
                for b, ev in items
                if float(ev.awarded_marks or 0.0) > 0.0 or (b.student_answer or "").strip()
            ]
            if len(attempted_items) <= choose_n:
                continue
            # Sort highest marks first, keep top `choose_n`
            ranked = sorted(
                attempted_items,
                key=lambda pair: float(pair[1].awarded_marks or 0.0),
                reverse=True,
            )
            for b_ex, ev_ex in ranked[choose_n:]:
                raw_score = float(ev_ex.awarded_marks or 0.0)
                ev_data = dict(ev_ex.evidence or {})
                ev_data["choice_excluded"] = True
                ev_data["raw_evaluated_marks"] = raw_score
                ev_data["choice_note"] = (
                    f"Excluded from exam total under internal choice group '{gid}' "
                    f"(best {choose_n} option(s) counted)."
                )
                if "rubric_verification" in ev_data and isinstance(ev_data["rubric_verification"], dict):
                    ev_data["rubric_verification"] = {
                        **ev_data["rubric_verification"],
                        "backend_recalculated_marks": 0.0,
                        "choice_excluded": True,
                    }
                ev_ex.evidence = ev_data
                ev_ex.awarded_marks = 0.0

        # 3. Overall exam total cap
        official_total = next((float(b.official_exam_total) for b in bundles if b.official_exam_total), None)
        if official_total and official_total > 0.0:
            running_sum = sum(float(eval_by_label[b.label].awarded_marks or 0.0) for b in bundles if b.label in eval_by_label)
            if running_sum > official_total + 1e-6:
                overflow = round(running_sum - official_total, 2)
                for b in reversed(bundles):
                    if overflow <= 0:
                        break
                    ev = eval_by_label.get(b.label)
                    if not ev or float(ev.awarded_marks or 0.0) <= 0.0:
                        continue
                    cur = float(ev.awarded_marks)
                    deduct = min(cur, overflow)
                    ev.awarded_marks = round(max(0.0, cur - deduct), 2)
                    overflow = round(overflow - deduct, 2)
                    ev_data = dict(ev.evidence or {})
                    ev_data["exam_total_capped"] = True
                    ev_ex_warn = ev_data.get("rubric_verification") or {}
                    ev_ex_warn["backend_recalculated_marks"] = ev.awarded_marks
                    ev_data["rubric_verification"] = ev_ex_warn
                    ev.evidence = ev_data

    @staticmethod
    def _upsert_evaluation_rows(
        db: Session,
        sheet_id: int,
        new_rows: List[Evaluation],
    ) -> None:
        """Idempotently upsert Evaluation rows keyed by normalized (question_number, sub_question)."""
        existing = db.query(Evaluation).filter(Evaluation.answer_sheet_id == sheet_id).all()
        existing_by_key: Dict[Tuple[str, str], Evaluation] = {}
        duplicates: List[Evaluation] = []
        for row in existing:
            k = (str(row.question_number or ""), str(row.sub_question or "").lower())
            if k in existing_by_key:
                duplicates.append(row)
            else:
                existing_by_key[k] = row
        for dup in duplicates:
            db.delete(dup)

        for ev in new_rows:
            k = (str(ev.question_number or ""), str(ev.sub_question or "").lower())
            cur = existing_by_key.get(k)
            if cur is not None:
                cur.max_marks = ev.max_marks
                cur.awarded_marks = ev.awarded_marks
                cur.step_breakdown = ev.step_breakdown
                cur.feedback = ev.feedback
                cur.evidence = ev.evidence
                cur.confidence = ev.confidence
            else:
                db.add(ev)
                existing_by_key[k] = ev

    def _persist_partial_batch(
        self,
        db: Session,
        sheet: AnswerSheet,
        batch_evals: List[Evaluation],
    ) -> None:
        """Persist completed batch questions safely during an incomplete run without marking the sheet evaluated."""
        if not batch_evals or sheet.status in ("evaluated", "reviewed"):
            return
        self._upsert_evaluation_rows(db, sheet.id, batch_evals)
        sheet.is_published = False
        db.commit()

    def _filter_remaining_attempted_bundles(
        self,
        db: Session,
        sheet: AnswerSheet,
        attempted_bundles: List[_QuestionEvalBundle],
        eval_by_label: Dict[str, Evaluation],
    ) -> List[_QuestionEvalBundle]:
        """
        When retrying an incomplete sheet (status != evaluated/reviewed), reuse valid
        already-completed question evaluations from PostgreSQL instead of re-grading them.
        """
        if sheet.status in ("evaluated", "reviewed"):
            return list(attempted_bundles)

        existing = db.query(Evaluation).filter(Evaluation.answer_sheet_id == sheet.id).all()
        if not existing:
            return list(attempted_bundles)

        by_key: Dict[Tuple[str, str], Evaluation] = {
            (str(r.question_number or ""), str(r.sub_question or "").lower()): r
            for r in existing
        }
        remaining: List[_QuestionEvalBundle] = []
        reused = 0
        for b in attempted_bundles:
            row = by_key.get((b.q_no, b.sub_q.lower()))
            audit = (row.evidence or {}).get("model_audit") if row else None
            audit_status = (audit or {}).get("status") if isinstance(audit, dict) else None
            if (
                row is not None
                and abs(float(row.max_marks or 0.0) - float(b.max_marks)) <= 0.01
                and audit_status in ("success", "fallback_success")
            ):
                eval_by_label[b.label] = row
                reused += 1
            else:
                remaining.append(b)
        if reused:
            logger.info(
                f"Sheet id={sheet.id}: Reusing {reused} previously completed question evaluation(s); "
                f"{len(remaining)} remaining."
            )
        return remaining

    def _finalize_evaluations(
        self,
        db: Session,
        sheet: AnswerSheet,
        bundles: List[_QuestionEvalBundle],
        attempted_bundles: List[_QuestionEvalBundle],
        eval_by_label: Dict[str, Evaluation],
    ) -> AnswerSheet:
        """Enforce strict limits/choices, atomically upsert unique Evaluation rows, and index student answers non-fatally."""
        missing = [b.label for b in bundles if b.label not in eval_by_label]
        if missing:
            raise RuntimeError(
                f"Incomplete evaluation for sheet id={sheet.id}: missing question(s) {', '.join(missing)}."
            )

        self._enforce_strict_marks_and_choices(bundles, eval_by_label)
        target_keys = {(b.q_no, b.sub_q.lower()) for b in bundles}
        existing_evals = db.query(Evaluation).filter(Evaluation.answer_sheet_id == sheet.id).all()
        for old_ev in existing_evals:
            if (str(old_ev.question_number or ""), str(old_ev.sub_question or "").lower()) not in target_keys:
                db.delete(old_ev)

        self._upsert_evaluation_rows(db, sheet.id, [eval_by_label[b.label] for b in bundles])

        sheet.status = "evaluated"
        db.commit()
        db.refresh(sheet)

        try:
            answers = (sheet.extracted_data or {}).get("answers") or []
            if answers:
                self._index_student_answers_in_chroma(sheet, answers)
        except Exception as e:
            logger.warning(f"Non-fatal error indexing student answers for sheet {sheet.id}: {e}")

        logger.info(
            f"Completed evaluation for answer sheet id={sheet.id}: "
            f"{len(bundles)} total questions ({len(attempted_bundles)} graded by LLM, "
            f"{len(bundles) - len(attempted_bundles)} unattempted)."
        )
        return sheet

    def evaluate_answer_sheet(
        self,
        db: Session,
        sheet: AnswerSheet,
        default_max_marks: float = 10.0,
    ) -> AnswerSheet:
        """
        Evaluate an answer sheet using Chunked Batch RAG Evaluation:
        1. Auto-digitizes first if extracted_data is missing.
        2. Collects ALL exam questions (reference questions + student answers) and pre-fetches RAG context.
        3. Scores unattempted/blank questions at 0.0 deterministically (0 LLM tokens).
        4. Sends remaining attempted questions in batches; preserves partial batches on incomplete sheets.
        5. Finalizes atomically (no duplicate rows, accurate status).
        """
        with self._get_sheet_lock(sheet.id):
            if not sheet.extracted_data:
                sheet = self.digitize_answer_sheet(db, sheet)

            bundles, general_rubrics, attempted_bundles, eval_by_label = self._prepare_evaluation_context(
                db, sheet, default_max_marks
            )
            pending_attempted = self._filter_remaining_attempted_bundles(
                db, sheet, attempted_bundles, eval_by_label
            )

            batches = self._split_balanced_batches(pending_attempted, self.batch_size)
            if len(batches) == 1:
                batch = batches[0]
                sys_prompt, usr_prompt = self._build_batch_prompts(batch, general_rubrics)
                batch_output, meta = self.llm_provider.generate_json_with_metadata(
                    prompt=usr_prompt,
                    schema=BatchEvaluationOutput,
                    system_prompt=sys_prompt,
                )
                self._map_batch_results(
                    sheet.id, batch, batch_output, meta, general_rubrics, eval_by_label
                )
            elif len(batches) > 1:
                def _run_batch(batch_items: List[_QuestionEvalBundle]):
                    sys_prompt, usr_prompt = self._build_batch_prompts(batch_items, general_rubrics)
                    out, meta_res = self.llm_provider.generate_json_with_metadata(
                        prompt=usr_prompt,
                        schema=BatchEvaluationOutput,
                        system_prompt=sys_prompt,
                    )
                    return batch_items, out, meta_res

                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(batches))) as pool:
                    futures = [pool.submit(_run_batch, b) for b in batches]
                    for fut in as_completed(futures):
                        batch_items, batch_output, meta = fut.result()
                        self._map_batch_results(
                            sheet.id, batch_items, batch_output, meta, general_rubrics, eval_by_label
                        )
                        self._persist_partial_batch(
                            db, sheet, [eval_by_label[b.label] for b in batch_items]
                        )

            return self._finalize_evaluations(db, sheet, bundles, attempted_bundles, eval_by_label)

    @staticmethod
    def _serialize_question_event_payload(
        bundle: _QuestionEvalBundle,
        ev: Evaluation,
        completed_count: int,
        total_questions: int,
    ) -> Dict[str, Any]:
        """Build structured, validated question evaluation payload for real-time UI streaming."""
        evidence = ev.evidence or {}
        audit = evidence.get("model_audit") or {}
        eval_status = evidence.get("evaluation_status") or (
            "Full Marks" if ev.awarded_marks >= ev.max_marks else ("Zero Marks" if ev.awarded_marks <= 0 else "Partial Marks")
        )
        return {
            "question_id": bundle.label,
            "question_label": bundle.label,
            "question_number": ev.question_number,
            "sub_question": ev.sub_question,
            "max_marks": float(ev.max_marks),
            "awarded_marks": float(ev.awarded_marks),
            "status": eval_status,
            "evaluation_status": eval_status,
            "short_feedback": evidence.get("short_feedback") or (ev.feedback or ""),
            "feedback": ev.feedback or "",
            "missing_points": evidence.get("missing_points") or [],
            "incorrect_points": evidence.get("incorrect_points") or [],
            "deduction_reasons": evidence.get("deduction_reasons") or [],
            "categories": evidence.get("categories") or [],
            "step_breakdown": ev.step_breakdown or [],
            "evidence": evidence,
            "confidence": ev.confidence,
            "marking_scheme_matched": bool(evidence.get("marking_scheme_matched")),
            "model_used": audit.get("model_used"),
            "fallback_activated": bool(audit.get("fallback_activated")),
            "duration_seconds": audit.get("duration_seconds"),
            "completed_count": completed_count,
            "total_questions": total_questions,
        }

    def _iter_question_events(
        self,
        bundle: _QuestionEvalBundle,
        ev_row: Evaluation,
        index: int,
        completed_count: int,
        total_q: int,
        attempted: bool,
        model_name: str,
        start_message: str,
    ) -> Iterator[Dict[str, Any]]:
        """Yield normalized question_started -> question_completed -> question_feedback events."""
        yield {
            "event": "question_started",
            "question_id": bundle.label,
            "question_label": bundle.label,
            "question_number": bundle.q_no,
            "sub_question": bundle.sub_q or None,
            "max_marks": float(bundle.max_marks),
            "index": index,
            "total_questions": total_q,
            "attempted": attempted,
            "model": model_name,
            "message": start_message,
        }
        q_payload = self._serialize_question_event_payload(
            bundle=bundle,
            ev=ev_row,
            completed_count=completed_count,
            total_questions=total_q,
        )
        yield {"event": "question_completed", **q_payload}
        yield {
            "event": "question_feedback",
            "question_id": bundle.label,
            "question_label": bundle.label,
            "question_number": ev_row.question_number,
            "status": q_payload["status"],
            "short_feedback": q_payload["short_feedback"],
            "missing_points": q_payload["missing_points"],
            "incorrect_points": q_payload["incorrect_points"],
        }

    def evaluate_answer_sheet_stream(
        self,
        db: Session,
        sheet: AnswerSheet,
        default_max_marks: float = 10.0,
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream progressive question-by-question validated evaluation events over SSE
        (no raw JSON fragments sent to teacher UI).
        Events: status -> evaluation_started -> (question_started -> [fallback] -> question_completed -> question_feedback)* -> evaluation_completed | evaluation_failed.
        """
        use_gemini_fast = bool(getattr(self.llm_provider, "prefer_gemini_eval", False))
        primary_model = (
            getattr(self.llm_provider, "gemini_model", settings.GEMINI_MODEL)
            if use_gemini_fast
            else (settings.LLM_MODEL.strip().strip("\"'") or "configured-primary")
        )
        fallback_model = (
            (settings.LLM_MODEL.strip().strip("\"'") or settings.get_llm_fallback_model())
            if use_gemini_fast
            else settings.get_llm_fallback_model()
        )

        try:
          with self._get_sheet_lock(sheet.id):
            if not sheet.extracted_data:
                yield {
                    "event": "status",
                    "stage": "digitizing",
                    "message": "Digitizing handwritten PDF before evaluation...",
                }
                for dig_ev in self.digitize_answer_sheet_stream(db, sheet):
                    d_type = dig_ev.get("event")
                    if d_type == "digitization_completed":
                        sheet = dig_ev["sheet"]
                        yield {
                            "event": "digitization_completed",
                            "sheet_id": sheet.id,
                            "status": sheet.status,
                            "total_questions": dig_ev.get("total_questions", 0),
                            "message": dig_ev.get("message"),
                        }
                    else:
                        yield dig_ev

            yield {
                "event": "status",
                "stage": "retrieving_rubric",
                "message": "Retrieving marking scheme and rubric context from RAG...",
            }
            bundles, general_rubrics, attempted_bundles, eval_by_label = self._prepare_evaluation_context(
                db, sheet, default_max_marks
            )
            pending_attempted = self._filter_remaining_attempted_bundles(
                db, sheet, attempted_bundles, eval_by_label
            )

            official_total = next((b.official_exam_total for b in bundles if b.official_exam_total), None)
            discrepancy = next((b.rubric_discrepancy for b in bundles if b.rubric_discrepancy), None)
            unmapped_list = next((b.unmapped_answers for b in bundles if b.unmapped_answers), None) or []
            seen_cg: set[str] = set()
            effective_max_items: List[float] = []
            for b in bundles:
                if b.choice_group_id:
                    if b.choice_group_id in seen_cg:
                        continue
                    seen_cg.add(b.choice_group_id)
                    effective_max_items.append(float(b.choice_group_max_marks or b.max_marks))
                else:
                    effective_max_items.append(float(b.max_marks))
            computed_max_sum = round(sum(effective_max_items), 2)

            yield {
                "event": "evaluation_started",
                "sheet_id": sheet.id,
                "total_questions": len(bundles),
                "attempted_questions": len(attempted_bundles),
                "unattempted_questions": len(bundles) - len(attempted_bundles),
                "official_exam_total": official_total,
                "computed_max_sum": computed_max_sum,
                "rubric_warning": discrepancy,
                "unmapped_answers": unmapped_list,
                "primary_model": primary_model,
                "fallback_model": fallback_model,
                "question_labels": [b.label for b in bundles],
                "message": (
                    f"Prepared {len(bundles)} question(s) against official scheme "
                    f"({official_total or computed_max_sum} marks)."
                ),
            }

            total_q = len(bundles)
            bundle_index_map = {b.label: idx for idx, b in enumerate(bundles, start=1)}
            completed_count = 0

            # 1. Deterministically emit unattempted & reused completed questions first
            for b in bundles:
                if b.label not in eval_by_label:
                    continue
                idx = bundle_index_map[b.label]
                completed_count += 1
                is_att = bool(b.student_answer.strip())
                yield from self._iter_question_events(
                    bundle=b,
                    ev_row=eval_by_label[b.label],
                    index=idx,
                    completed_count=completed_count,
                    total_q=total_q,
                    attempted=is_att,
                    model_name="reused_partial_eval" if is_att else "deterministic_unattempted_check",
                    start_message=(
                        f"Reusing completed Question {b.label} ({idx}/{total_q})..."
                        if is_att
                        else f"Question {b.label} not attempted ({idx}/{total_q})..."
                    ),
                )

            # 2. Evaluate remaining attempted questions in a single step, or in parallel balanced micro-batches
            batches = self._split_balanced_batches(pending_attempted, self.batch_size)
            total_batches = len(batches)
            if total_batches == 1:
                batch = batches[0]
                yield {
                    "event": "status",
                    "stage": "evaluating",
                    "model": primary_model,
                    "message": f"Evaluating {len(batch)} attempted question(s) in a single pass...",
                }
                sys_prompt, usr_prompt = self._build_batch_prompts(batch, general_rubrics)
                batch_output = None
                meta = None
                for llm_ev in self.llm_provider.stream_json_with_metadata(
                    prompt=usr_prompt,
                    schema=BatchEvaluationOutput,
                    system_prompt=sys_prompt,
                    emit_raw_deltas=False,
                ):
                    ev_name = llm_ev.get("event")
                    if ev_name == "result":
                        batch_output = llm_ev["result"]
                        meta = llm_ev["metadata"]
                    elif ev_name in ("model_started", "status", "fallback"):
                        yield llm_ev

                if batch_output is None or meta is None:
                    raise RuntimeError("LLM stream finished without returning structured batch evaluation.")

                self._map_batch_results(
                    sheet.id, batch, batch_output, meta, general_rubrics, eval_by_label
                )
                for b in batch:
                    idx = bundle_index_map[b.label]
                    completed_count += 1
                    yield from self._iter_question_events(
                        bundle=b,
                        ev_row=eval_by_label[b.label],
                        index=idx,
                        completed_count=completed_count,
                        total_q=total_q,
                        attempted=True,
                        model_name=meta.model_used or primary_model,
                        start_message=f"Processed Question {b.label} ({idx}/{total_q})...",
                    )
            elif total_batches > 1:
                yield {
                    "event": "status",
                    "stage": "evaluating",
                    "model": primary_model,
                    "message": (
                        f"Evaluating {len(pending_attempted)} attempted questions across "
                        f"{total_batches} parallel batches..."
                    ),
                }
                ev_queue: queue.Queue = queue.Queue()

                def _stream_batch_worker(batch_idx: int, batch_items: List[_QuestionEvalBundle]) -> None:
                    try:
                        sys_prompt, usr_prompt = self._build_batch_prompts(batch_items, general_rubrics)
                        b_out = None
                        b_meta = None
                        for llm_ev in self.llm_provider.stream_json_with_metadata(
                            prompt=usr_prompt,
                            schema=BatchEvaluationOutput,
                            system_prompt=sys_prompt,
                            emit_raw_deltas=False,
                        ):
                            ev_name = llm_ev.get("event")
                            if ev_name == "result":
                                b_out = llm_ev["result"]
                                b_meta = llm_ev["metadata"]
                            elif ev_name in ("model_started", "status", "fallback"):
                                ev_queue.put(("llm", batch_idx, llm_ev))
                        if b_out is None or b_meta is None:
                            raise RuntimeError(
                                f"Batch {batch_idx}/{total_batches} finished without returning evaluation."
                            )
                        ev_queue.put(("batch_done", batch_idx, (batch_items, b_out, b_meta)))
                    except Exception as worker_err:
                        ev_queue.put(("error", batch_idx, worker_err))

                max_workers = min(self.max_workers, total_batches)
                seen_status_keys = set()
                completed_batches = 0
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    for b_idx, batch_items in enumerate(batches, start=1):
                        pool.submit(_stream_batch_worker, b_idx, batch_items)

                    while completed_batches < total_batches:
                        kind, b_idx, payload = ev_queue.get()
                        if kind == "error":
                            raise payload
                        if kind == "llm":
                            ev_name = payload.get("event")
                            dedup_key = (ev_name, payload.get("stage"), payload.get("model"))
                            if ev_name == "fallback" or dedup_key not in seen_status_keys:
                                seen_status_keys.add(dedup_key)
                                yield payload
                        elif kind == "batch_done":
                            completed_batches += 1
                            batch_items, batch_output, meta = payload
                            self._map_batch_results(
                                sheet.id, batch_items, batch_output, meta, general_rubrics, eval_by_label
                            )
                            self._persist_partial_batch(
                                db, sheet, [eval_by_label[b.label] for b in batch_items]
                            )
                            for b in batch_items:
                                idx = bundle_index_map[b.label]
                                completed_count += 1
                                yield from self._iter_question_events(
                                    bundle=b,
                                    ev_row=eval_by_label[b.label],
                                    index=idx,
                                    completed_count=completed_count,
                                    total_q=total_q,
                                    attempted=True,
                                    model_name=meta.model_used or primary_model,
                                    start_message=f"Processed Question {b.label} ({idx}/{total_q})...",
                                )

            yield {
                "event": "status",
                "stage": "saving",
                "message": "Calculating final totals and saving evaluation results...",
            }
            updated = self._finalize_evaluations(db, sheet, bundles, attempted_bundles, eval_by_label)

            total_awarded = round(sum(float(eval_by_label[b.label].awarded_marks) for b in bundles), 2)
            official_max = official_total or computed_max_sum
            pct = round((total_awarded / official_max) * 100, 2) if official_max > 0 else 0.0
            q_summary = [
                {
                    "question_id": b.label,
                    "question_number": b.q_no,
                    "sub_question": b.sub_q or None,
                    "awarded_marks": float(eval_by_label[b.label].awarded_marks),
                    "max_marks": float(eval_by_label[b.label].max_marks),
                    "status": (eval_by_label[b.label].evidence or {}).get("evaluation_status", "Evaluated"),
                }
                for b in bundles
            ]

            yield {
                "event": "evaluation_completed",
                "total_awarded_marks": total_awarded,
                "official_max_marks": official_max,
                "total_max_marks": computed_max_sum,
                "percentage": pct,
                "status": "completed",
                "unmapped_answers": unmapped_list,
                "question_summary": q_summary,
                "sheet": updated,
            }

        except Exception as exc:
            try:
                db.rollback()
            except Exception:
                pass
            last_meta = getattr(self.llm_provider, "last_metadata", None)
            yield {
                "event": "evaluation_failed",
                "error": str(exc),
                "message": str(exc),
                "primary_model": getattr(last_meta, "primary_model", primary_model) if last_meta else primary_model,
                "fallback_model": getattr(last_meta, "fallback_model", fallback_model) if last_meta else fallback_model,
                "fallback_activated": getattr(last_meta, "fallback_activated", False) if last_meta else False,
                "fallback_reason": getattr(last_meta, "fallback_reason", None) if last_meta else None,
                "error_category": getattr(last_meta, "error_category", None) if last_meta else None,
                "preserved_sheet": True,
            }

    def delete_answer_sheet(self, db: Session, sheet: AnswerSheet) -> None:
        """Delete an answer sheet from ChromaDB, storage, and PostgreSQL."""
        try:
            self.vector_store.delete_by_doc_id(
                VectorStore.COLLECTION_STUDENT_ANSWERS, doc_id=f"sheet_{sheet.id}"
            )
        except Exception as e:
            logger.warning(f"Failed Chroma cleanup for sheet={sheet.id}: {e}")

        self.storage.delete_file(sheet.pdf_path)
        db.delete(sheet)
        db.commit()
