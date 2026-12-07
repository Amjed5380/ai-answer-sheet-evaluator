from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import re
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.config import settings
from app.models import AnswerSheet, Evaluation, ReferenceDocument, User
from app.schemas import BatchEvaluationOutput, QuestionEvaluationOutput
from app.services.chunking_service import (
    RubricQuestionSpec,
    chunk_reference_document,
    extract_exam_total_marks,
    extract_text_from_bytes,
    parse_question_label,
    parse_rubric_structure,
    validate_exam_rubric_totals,
)
from app.services.extraction_service import ExtractionService
from app.services.llm_provider import LLMExecutionMetadata, LLMProvider
from app.services.pdf_service import PDFService
from app.services.storage_service import StorageProvider, get_storage_provider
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
    lines: List[str] = [f"[Visual ({v_type}):]"]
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
        batch_size: int = 8,
    ):
        self.storage = storage or get_storage_provider()
        self._extraction_service = extraction_service
        self._llm_provider = llm_provider
        self._vector_store = vector_store
        self.batch_size = max(1, batch_size)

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
    ) -> AnswerSheet:
        """
        Validate a student's PDF answer sheet, link it to a student account if provided,
        save the PDF via StorageProvider, and store an AnswerSheet record in PostgreSQL.
        """
        PDFService.validate_pdf_bytes(pdf_bytes, filename=filename)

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

    def digitize_answer_sheet(self, db: Session, sheet: AnswerSheet) -> AnswerSheet:
        """
        Run Phase 1 Gemini single-pass VLM digitization on the stored answer sheet PDF
        and persist the structured extracted JSON into PostgreSQL.
        """
        pdf_bytes = self.storage.read_file(sheet.pdf_path)
        filename = sheet.pdf_path.rsplit("/", 1)[-1]

        extraction_resp = self.extraction_service.process_pdf(pdf_bytes=pdf_bytes, filename=filename)
        extraction_dict = extraction_resp.extraction.model_dump()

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
            if ref.doc_type not in ("marking_scheme", "answer_key"):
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
                raw_bytes = self.storage.read_file(ref.file_path)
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

        general_rubrics: List[str] = []
        notes_pool: List[str] = []
        ref_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        official_exam_total: Optional[float] = None

        for item in all_ref_chunks:
            meta = item.get("metadata") or {}
            doc_type = meta.get("doc_type") or meta.get("type")
            text = (item.get("text") or "").strip()
            if not text:
                continue

            if doc_type == "lecture_notes":
                notes_pool.append(text)
                continue

            if doc_type not in ("marking_scheme", "answer_key"):
                continue

            decl_total = float(meta.get("exam_total_marks") or 0.0)
            if decl_total > 0 and (official_exam_total is None or decl_total > official_exam_total):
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
            if doc_type == "marking_scheme":
                entry["schemes"].append(text)
            else:
                entry["keys"].append(text)

            m = float(meta.get("max_marks") or 0.0)
            if m > entry["max_marks"]:
                entry["max_marks"] = m

        # Validate official question totals vs declared exam total
        question_max_map = {
            _format_label(k[0], k[1]): float(v["max_marks"])
            for k, v in ref_map.items()
            if float(v["max_marks"]) > 0.0
        }
        rubric_discrepancy = validate_exam_rubric_totals(question_max_map, official_exam_total)
        if rubric_discrepancy:
            logger.warning(f"Basket {basket_id}: {rubric_discrepancy}")

        # Collect student answers keyed by normalized (q_no, sub_q)
        student_map: Dict[Tuple[str, str], str] = {}
        ordered_keys: List[Tuple[str, str]] = []

        for ans in answers:
            raw_label = str(ans.get("question_number") or "unknown")
            q_no, sub_q = parse_question_label(raw_label)
            key = (q_no, sub_q)
            formatted = format_answer_content(ans)
            if key not in student_map:
                student_map[key] = formatted
                ordered_keys.append(key)
            elif formatted:
                student_map[key] = f"{student_map[key]}\n\n{formatted}".strip()

        # Add any exam questions from Marking Scheme / Answer Key that the student skipped!
        student_parent_nos = {k[0] for k in student_map.keys()}
        extra_ref_keys: List[Tuple[str, str]] = []
        for ref_key in ref_map.keys():
            if ref_key in student_map:
                continue
            # If student answered parent question '6' (which covers 6a & 6b inside text),
            # don't add a duplicate unattempted '6(a)' row — merge its reference into ('6', '') instead.
            if ref_key[1] and (ref_key[0], "") in student_map:
                continue
            if not ref_key[1] and ref_key[0] in student_parent_nos:
                continue
            extra_ref_keys.append(ref_key)

        def _sort_key(k: Tuple[str, str]):
            return (0, int(k[0]), k[1]) if k[0].isdigit() else (1, k[0], k[1])

        all_keys = ordered_keys + sorted(extra_ref_keys, key=_sort_key)

        # Build RAG bundle for each question
        bundles: List[_QuestionEvalBundle] = []
        for q_no, sub_q in all_keys:
            student_text = student_map.get((q_no, sub_q), "")

            schemes: List[str] = []
            keys: List[str] = []
            max_marks = 0.0

            # Merge exact match plus sub-question/parent chunks belonging to the same question
            for r_key, r_val in ref_map.items():
                exact = r_key == (q_no, sub_q)
                parent_covers_sub = (sub_q == "" and r_key[0] == q_no)
                sub_falls_back_to_parent = (sub_q != "" and r_key == (q_no, ""))
                if exact or parent_covers_sub or sub_falls_back_to_parent:
                    schemes.extend(r_val["schemes"])
                    keys.extend(r_val["keys"])
                    if r_val["max_marks"] > max_marks:
                        max_marks = r_val["max_marks"]

            target_max = max_marks if max_marks > 0.0 else float(default_max_marks)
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
                )
            )

        # Prefetch lecture-notes RAG similarity in parallel across attempted questions when notes_pool > 2
        if notes_pool and len(notes_pool) > 2:
            need_notes = [b for b in bundles if b.student_answer.strip()]
            if need_notes:
                def _fetch_notes(bundle: _QuestionEvalBundle) -> List[str]:
                    try:
                        sim = self.vector_store.query_similar(
                            VectorStore.COLLECTION_REFERENCE_CHUNKS,
                            query_text=bundle.student_answer[:900],
                            n_results=2,
                            where={"basket_id": basket_id, "doc_type": "lecture_notes"},
                        )
                        return list(dict.fromkeys(r["text"] for r in sim))
                    except Exception as e:
                        logger.warning(f"Lecture notes similarity fallback triggered: {e}")
                        return list(notes_pool[:2])

                if len(need_notes) == 1:
                    need_notes[0].lecture_notes = _fetch_notes(need_notes[0])
                else:
                    with ThreadPoolExecutor(max_workers=min(4, len(need_notes))) as pool:
                        for b_item, notes_res in zip(need_notes, pool.map(_fetch_notes, need_notes)):
                            b_item.lecture_notes = notes_res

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
            "You are a fair, rigorous academic examiner grading a student's digitized answer sheet strictly "
            "against the official Marking Scheme provided.\n\n"
            "CONCISE RUBRIC-AWARE GRADING RULES:\n"
            "1. Output ONLY valid JSON matching the schema—zero introductory prose.\n"
            "2. Preserve the EXACT `question_label` (if batched) and official `max_marks`. Never invent criteria absent from the rubric.\n"
            "3. Populate `categories` (`criterion_id`, `criterion_description`, `category_max_marks`, `scoring_units`) for every question:\n"
            "   - Break the rubric into independent `scoring_units` (`scoring_unit_id` unique per question, never double-count).\n"
            "   - Keep unit `reason` ultra-concise (e.g. 'Valid' or brief deduction note).\n"
            "4. COMPARISON TABLES & MULTI-COLUMN ANSWERS:\n"
            "   - Grade each column as its OWN separate category and each point inside each column as an independent `scoring_unit` (e.g. valid Column 1 point = 0.5 + valid Column 2 point = 0.5 -> 1.0 total per row). Deduct if placed under the wrong header.\n"
            "5. LISTS, DEFINITIONS, SUBCRITERIA & DIAGRAMS:\n"
            "   - Score each list item, subcriterion, diagram components, and directional connections (`Diagram Components` & `Diagram Connections`) independently per official weights and 'Any N' caps.\n"
            "   - Accept semantically equivalent phrasing; give proportional partial credit where incomplete.\n"
            "6. SHORT STRUCTURED FEEDBACK POLICY:\n"
            "   - FULL MARKS (`awarded_marks == max_marks`): set `missing_points: []`, `incorrect_points: []`, `deduction_reasons: []`, `improvement_feedback: ''`.\n"
            "   - PARTIAL / ZERO MARKS: list specific concise items in `missing_points` and `incorrect_points`, brief `deduction_reasons`, and 1-2 short actionable sentences in `improvement_feedback`.\n"
            "7. Ignore crossed-out text `[struck: ...]`; never guess `[illegible]` or `[uncertain]`."
        )

        sections: List[str] = []

        exam_totals = {b.official_exam_total for b in batch if b.official_exam_total}
        if exam_totals:
            total_val = max(exam_totals)
            sections.append(f"## Official Examination Total Marks: {total_val}")

        if general_rubrics:
            needs_full = any(not b.marking_schemes for b in batch)
            limit = 3500 if needs_full else 1200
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
            notes_block = "\n---\n".join(dedup_notes)[:2200]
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

            for c_idx, cat in enumerate(result.categories, 1):
                cid = (cat.criterion_id or f"cat_{c_idx}").strip()
                spec_match = spec_by_id.get(cid)
                cat_max = float(spec_match.max_marks) if spec_match else max(0.0, float(cat.category_max_marks))
                unit_cap = spec_match.expected_units if spec_match else None

                unit_dicts: List[Dict[str, Any]] = []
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
                    if avail <= 0.0 and spec_match:
                        if spec_match.marks_per_unit:
                            avail = float(spec_match.marks_per_unit)
                        elif cat_max > 0 and len(cat.scoring_units) > 0:
                            denom = max(len(cat.scoring_units), unit_cap or 1)
                            avail = round(cat_max / denom, 2)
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
                    unit_dicts.append(u_dict)
                    flat_steps.append(
                        {
                            "criterion": f"{cat.criterion_description}: {unit.expected_concept}",
                            "max_marks": round(avail, 2),
                            "awarded_marks": awarded_u,
                            "comment": unit.reason or unit.missing_or_incorrect or "",
                        }
                    )
                    if awarded_u < avail and unit.missing_or_incorrect:
                        if unit.missing_or_incorrect not in derived_deductions:
                            derived_deductions.append(unit.missing_or_incorrect)

                subtotal = round(min(cat_max, cat_unit_sum), 2) if unit_dicts else 0.0
                total_awarded_sum += subtotal
                norm_categories.append(
                    {
                        "criterion_id": cid,
                        "criterion_description": cat.criterion_description,
                        "category_max_marks": round(cat_max, 2),
                        "subtotal_awarded": subtotal,
                        "scoring_units": unit_dicts,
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

    def _finalize_evaluations(
        self,
        db: Session,
        sheet: AnswerSheet,
        bundles: List[_QuestionEvalBundle],
        attempted_bundles: List[_QuestionEvalBundle],
        eval_by_label: Dict[str, Evaluation],
    ) -> AnswerSheet:
        """Atomically replace prior Evaluation rows, mark sheet evaluated, and index student answers non-fatally."""
        existing_evals = (
            db.query(Evaluation).filter(Evaluation.answer_sheet_id == sheet.id).all()
        )
        for old_ev in existing_evals:
            db.delete(old_ev)
        db.flush()

        for b in bundles:
            db.add(eval_by_label[b.label])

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
        4. Sends attempted questions in batches of up to `batch_size` (default 8) in a SINGLE LLM call per batch,
           avoiding OpenRouter 20 req/min limits even on 20+ question exams.
        5. Heals any question omitted by a batch via single-question fallback.
        """
        if not sheet.extracted_data:
            sheet = self.digitize_answer_sheet(db, sheet)

        bundles, general_rubrics, attempted_bundles, eval_by_label = self._prepare_evaluation_context(
            db, sheet, default_max_marks
        )

        for start in range(0, len(attempted_bundles), self.batch_size):
            batch = attempted_bundles[start : start + self.batch_size]
            sys_prompt, usr_prompt = self._build_batch_prompts(batch, general_rubrics)

            batch_output, meta = self.llm_provider.generate_json_with_metadata(
                prompt=usr_prompt,
                schema=BatchEvaluationOutput,
                system_prompt=sys_prompt,
            )
            self._map_batch_results(
                sheet.id, batch, batch_output, meta, general_rubrics, eval_by_label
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
        primary_model = settings.LLM_MODEL.strip().strip("\"'") or "configured-primary"
        fallback_model = settings.get_llm_fallback_model()

        try:
            if not sheet.extracted_data:
                yield {
                    "event": "status",
                    "stage": "digitizing",
                    "message": "Digitizing handwritten PDF before evaluation...",
                }
                sheet = self.digitize_answer_sheet(db, sheet)

            yield {
                "event": "status",
                "stage": "retrieving_rubric",
                "message": "Retrieving marking scheme and rubric context from RAG...",
            }
            bundles, general_rubrics, attempted_bundles, eval_by_label = self._prepare_evaluation_context(
                db, sheet, default_max_marks
            )

            official_total = next((b.official_exam_total for b in bundles if b.official_exam_total), None)
            discrepancy = next((b.rubric_discrepancy for b in bundles if b.rubric_discrepancy), None)
            computed_max_sum = round(sum(b.max_marks for b in bundles), 2)

            yield {
                "event": "evaluation_started",
                "sheet_id": sheet.id,
                "total_questions": len(bundles),
                "attempted_questions": len(attempted_bundles),
                "unattempted_questions": len(bundles) - len(attempted_bundles),
                "official_exam_total": official_total,
                "computed_max_sum": computed_max_sum,
                "rubric_warning": discrepancy,
                "primary_model": primary_model,
                "fallback_model": fallback_model,
                "question_labels": [b.label for b in bundles],
                "message": (
                    f"Prepared {len(bundles)} question(s) against official scheme "
                    f"({official_total or computed_max_sum} marks)."
                ),
            }

            total_q = len(bundles)
            for idx, b in enumerate(bundles, start=1):
                is_attempted = bool(b.student_answer.strip())
                yield {
                    "event": "question_started",
                    "question_id": b.label,
                    "question_label": b.label,
                    "question_number": b.q_no,
                    "sub_question": b.sub_q or None,
                    "max_marks": float(b.max_marks),
                    "index": idx,
                    "total_questions": total_q,
                    "attempted": is_attempted,
                    "model": primary_model if is_attempted else "deterministic_unattempted_check",
                    "message": (
                        f"Evaluating Question {b.label} ({idx}/{total_q})..."
                        if is_attempted
                        else f"Question {b.label} not attempted ({idx}/{total_q})..."
                    ),
                }

                if is_attempted:
                    sys_prompt, usr_prompt = self._build_single_prompts(b, general_rubrics)
                    q_output = None
                    meta = None

                    for llm_ev in self.llm_provider.stream_json_with_metadata(
                        prompt=usr_prompt,
                        schema=QuestionEvaluationOutput,
                        system_prompt=sys_prompt,
                        emit_raw_deltas=False,
                    ):
                        ev_name = llm_ev.get("event")
                        if ev_name == "result":
                            q_output = llm_ev["result"]
                            meta = llm_ev["metadata"]
                        elif ev_name in ("model_started", "status", "fallback"):
                            yield {
                                **llm_ev,
                                "question_id": b.label,
                                "question_label": b.label,
                                "question_number": b.q_no,
                                "index": idx,
                                "total_questions": total_q,
                            }

                    if q_output is None or meta is None:
                        raise RuntimeError(f"LLM stream finished without returning structured grade for Question {b.label}.")

                    eval_by_label[b.label] = self._make_evaluation_record(
                        sheet_id=sheet.id,
                        bundle=b,
                        result=q_output,
                        meta=meta,
                        batch_count=1,
                    )

                ev_row = eval_by_label[b.label]
                q_payload = self._serialize_question_event_payload(
                    bundle=b,
                    ev=ev_row,
                    completed_count=idx,
                    total_questions=total_q,
                )
                yield {"event": "question_completed", **q_payload}
                yield {
                    "event": "question_feedback",
                    "question_id": b.label,
                    "question_label": b.label,
                    "question_number": ev_row.question_number,
                    "status": q_payload["status"],
                    "short_feedback": q_payload["short_feedback"],
                    "missing_points": q_payload["missing_points"],
                    "incorrect_points": q_payload["incorrect_points"],
                }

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
