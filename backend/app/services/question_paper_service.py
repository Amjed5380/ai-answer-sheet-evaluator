import re
from typing import Any, Dict, List, Optional, Tuple

from app.schemas import (
    InternalChoiceGroup,
    QuestionPaperQuestion,
    QuestionPaperStructure,
    QuestionPaperSubQuestion,
)
from app.services.chunking_service import (
    DocumentChunk,
    _extract_max_marks,
    _parse_question_sections,
    extract_exam_total_marks,
    extract_text_from_bytes,
    parse_question_label,
)
from app.utils.logging_config import logger


_SUBPART_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:sub[-\s]*question\s*)?(?:\(\s*([a-z]|[ivx]{1,4})\s*\)|([a-z])\)|([a-z])\.)"
    r"[ \t\xa0]+(.+?)(?:[\[\(]\s*(\d+(?:\.\d+)?)\s*marks?\s*[\]\)]|[–\-]\s*(\d+(?:\.\d+)?)\s*marks?)?$"
)
_INLINE_SUBPART_SPLIT_RE = re.compile(
    r"[ \t\xa0]{2,}(?=(?:sub[-\s]*question\s*)?(?:\(\s*(?:[a-z]|[ivx]{1,4})\s*\)|[a-z]\))[ \t\xa0]+)",
    re.IGNORECASE,
)
_OR_CHOICE_RE = re.compile(r"(?im)^\s*(?:OR|Either)\s*$")
_ANY_CHOICE_RE = re.compile(
    r"(?i)\banswer\s+any\s+(\d+)\s+(?:out\s+of\s+\d+\s+)?(?:questions?\s+)?(?:from\s+)?(?:q(?:uestion)?s?\.?\s*)?([\d,\sandor()a-zA-Z]+)"
)


def canonicalize_question_key(raw_label: str) -> Tuple[str, str]:
    """Normalize any question label (e.g., 'Q1(a)', '1a', 'Question 2.') into ('1', 'a') or ('2', '')."""
    return parse_question_label(raw_label)


def format_q_label(q_no: str, sub_q: str = "") -> str:
    return f"{q_no}({sub_q})" if sub_q else str(q_no)


def normalize_question_paper_structure(qp: QuestionPaperStructure) -> QuestionPaperStructure:
    """
    Ensure deterministic numbering, valid non-duplicated parent/sub-question marks,
    and consistent total_max_marks honoring internal choice groups.
    """
    normalized_questions: List[QuestionPaperQuestion] = []
    seen_q_nums = set()

    for idx, q in enumerate(qp.questions, start=1):
        q_no, _ = canonicalize_question_key(q.question_number or str(idx))
        if not q_no or q_no == "unknown":
            q_no = str(idx)
        if q_no in seen_q_nums:
            # Merge duplicate parent question fragments if Gemini split one parent
            existing = next((x for x in normalized_questions if x.question_number == q_no), None)
            if existing is not None:
                for sub in q.sub_questions:
                    sub_norm = (sub.sub_question or "").strip().lower() or canonicalize_question_key(sub.label)[1]
                    if sub_norm and all(s.sub_question != sub_norm for s in existing.sub_questions):
                        existing.sub_questions.append(
                            QuestionPaperSubQuestion(
                                sub_question=sub_norm,
                                label=format_q_label(q_no, sub_norm),
                                question_text=(sub.question_text or "").strip(),
                                max_marks=round(max(0.0, float(sub.max_marks)), 2),
                                choice_group_id=sub.choice_group_id,
                            )
                        )
                if existing.sub_questions:
                    sub_sum = round(sum(s.max_marks for s in existing.sub_questions), 2)
                    if sub_sum > 0:
                        existing.max_marks = sub_sum
            continue
        seen_q_nums.add(q_no)

        norm_subs: List[QuestionPaperSubQuestion] = []
        seen_subs = set()
        for sub in q.sub_questions:
            sub_code = (sub.sub_question or "").strip().lower()
            if not sub_code and sub.label:
                _, sub_code = canonicalize_question_key(sub.label)
            sub_code = re.sub(r"[^a-z0-9]", "", sub_code)[:4]
            if not sub_code or sub_code in seen_subs:
                continue
            seen_subs.add(sub_code)
            norm_subs.append(
                QuestionPaperSubQuestion(
                    sub_question=sub_code,
                    label=format_q_label(q_no, sub_code),
                    question_text=(sub.question_text or "").strip(),
                    max_marks=round(max(0.0, float(sub.max_marks)), 2),
                    choice_group_id=sub.choice_group_id,
                )
            )

        q_max = round(max(0.0, float(q.max_marks)), 2)
        if norm_subs:
            sub_choice_groups = {s.choice_group_id for s in norm_subs if s.choice_group_id}
            sub_sum = round(sum(s.max_marks for s in norm_subs), 2)
            # Only set parent total = sum(subparts) when subparts are not mutually exclusive OR choices
            if not sub_choice_groups and sub_sum > 0 and (q_max <= 0 or abs(q_max - sub_sum) > 0.01):
                q_max = sub_sum
        if q_max <= 0:
            q_max = 1.0

        normalized_questions.append(
            QuestionPaperQuestion(
                question_number=q_no,
                label=f"Q{q_no}",
                question_text=(q.question_text or "").strip(),
                max_marks=q_max,
                is_compulsory=bool(q.is_compulsory),
                choice_group_id=q.choice_group_id,
                sub_questions=norm_subs,
            )
        )

    def _q_sort_key(item: QuestionPaperQuestion):
        return (0, int(item.question_number)) if item.question_number.isdigit() else (1, item.question_number)

    normalized_questions.sort(key=_q_sort_key)

    # Compute authoritative exam total respecting internal choice groups if not explicitly positive
    choice_map = {g.group_id: g for g in (qp.internal_choice_groups or [])}
    computed_total = 0.0
    counted_groups = set()
    for q in normalized_questions:
        if q.choice_group_id and q.choice_group_id in choice_map:
            if q.choice_group_id not in counted_groups:
                counted_groups.add(q.choice_group_id)
                computed_total += float(choice_map[q.choice_group_id].max_group_marks)
        else:
            computed_total += float(q.max_marks)

    total_marks = round(float(qp.total_max_marks or 0.0), 2)
    if total_marks <= 0.0:
        total_marks = round(computed_total, 2) if computed_total > 0 else 10.0

    return QuestionPaperStructure(
        exam_title=(qp.exam_title or "").strip() or None,
        total_max_marks=total_marks,
        instructions=[str(i).strip() for i in (qp.instructions or []) if str(i).strip()],
        internal_choice_groups=list(qp.internal_choice_groups or []),
        questions=normalized_questions,
    )


def parse_question_paper_text_fallback(text: str, filename: str = "question_paper.txt") -> QuestionPaperStructure:
    """
    Deterministic parser for plain-text/Markdown question papers or fallback when
    structured VLM parsing is unavailable (e.g., offline tests).
    """
    clean_text = (text or "").strip()
    exam_total = extract_exam_total_marks(clean_text) or 0.0
    sections = _parse_question_sections(clean_text)

    instructions: List[str] = []
    questions: List[QuestionPaperQuestion] = []
    choice_groups: List[InternalChoiceGroup] = []

    by_parent: Dict[str, QuestionPaperQuestion] = {}

    for q_no, sub_q, sec_text in sections:
        if q_no == "general":
            for ln in sec_text.splitlines():
                stripped = ln.strip()
                if stripped and len(stripped) > 4:
                    instructions.append(stripped)
            continue

        sec_marks = _extract_max_marks(sec_text)
        body_lines = sec_text.splitlines()
        stem = "\n".join(body_lines[1:]).strip() if len(body_lines) > 1 else sec_text.strip()

        if sub_q:
            parent = by_parent.get(q_no)
            if parent is None:
                parent = QuestionPaperQuestion(
                    question_number=q_no,
                    label=f"Q{q_no}",
                    question_text="",
                    max_marks=sec_marks if sec_marks > 0 else 1.0,
                    sub_questions=[],
                )
                by_parent[q_no] = parent
                questions.append(parent)
            parent.sub_questions.append(
                QuestionPaperSubQuestion(
                    sub_question=sub_q,
                    label=format_q_label(q_no, sub_q),
                    question_text=stem,
                    max_marks=sec_marks if sec_marks > 0 else 0.0,
                )
            )
        else:
            # Inspect body lines for nested subparts like "(a) Define class [2 marks]" or "(a) A   (b) B"
            nested_subs: List[QuestionPaperSubQuestion] = []
            for ln in body_lines[1:]:
                if not _SUBPART_LINE_RE.match(ln):
                    continue
                parts = [p.strip() for p in _INLINE_SUBPART_SPLIT_RE.split(ln) if p.strip()]
                for part in parts:
                    m = _SUBPART_LINE_RE.match(part)
                    if m:
                        s_code = (m.group(1) or m.group(2) or m.group(3) or "").lower()
                        s_txt = (m.group(4) or "").strip()
                        s_marks_str = m.group(5) or m.group(6)
                        s_marks = float(s_marks_str) if s_marks_str else 0.0
                        if s_code and not any(ns.sub_question == s_code for ns in nested_subs):
                            nested_subs.append(
                                QuestionPaperSubQuestion(
                                    sub_question=s_code,
                                    label=format_q_label(q_no, s_code),
                                    question_text=s_txt,
                                    max_marks=s_marks,
                                )
                            )
            if nested_subs and sec_marks > 0 and all(ns.max_marks == 0.0 for ns in nested_subs):
                if (round(sec_marks * 2) % len(nested_subs)) == 0:
                    even_marks = round(sec_marks / len(nested_subs), 2)
                    for ns in nested_subs:
                        ns.max_marks = even_marks
            q_obj = QuestionPaperQuestion(
                question_number=q_no,
                label=f"Q{q_no}",
                question_text=stem,
                max_marks=sec_marks if sec_marks > 0 else (sum(s.max_marks for s in nested_subs) or 10.0),
                sub_questions=nested_subs,
            )
            by_parent[q_no] = q_obj
            questions.append(q_obj)

    if not questions and clean_text:
        questions.append(
            QuestionPaperQuestion(
                question_number="1",
                label="Q1",
                question_text=clean_text[:1000],
                max_marks=exam_total if exam_total > 0 else 10.0,
            )
        )

    raw_qp = QuestionPaperStructure(
        exam_title=filename.rsplit(".", 1)[0],
        total_max_marks=exam_total if exam_total > 0 else (sum(q.max_marks for q in questions) or 10.0),
        instructions=instructions[:10],
        internal_choice_groups=choice_groups,
        questions=questions,
    )
    return normalize_question_paper_structure(raw_qp)


def extract_question_paper(
    file_bytes: bytes,
    filename: str,
    gemini_service: Optional[Any] = None,
) -> Tuple[QuestionPaperStructure, str]:
    """
    Step 1 of Question-Paper-First pipeline:
    - Uses Gemini VLM first for PDF question papers when configured.
    - Falls back to deterministic parsing for .txt/.md or when offline/mocked.
    Returns (QuestionPaperStructure, plain_text_representation).
    """
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext == ".pdf" and gemini_service is not None and gemini_service.is_configured():
        try:
            qp_raw, _, _, _ = gemini_service.extract_question_paper_from_pdf(
                pdf_bytes=file_bytes,
                filename=filename,
            )
            qp = normalize_question_paper_structure(qp_raw)
            if qp.questions:
                return qp, render_question_paper_text(qp)
        except Exception as err:
            logger.warning(f"Gemini Question Paper extraction failed for '{filename}', attempting text fallback: {err}")

    raw_text = extract_text_from_bytes(filename, file_bytes)
    qp = parse_question_paper_text_fallback(raw_text, filename=filename)
    return qp, raw_text


def render_question_paper_text(qp: QuestionPaperStructure) -> str:
    """Render structured QuestionPaperStructure into canonical text for RAG indexing & prompts."""
    lines: List[str] = []
    if qp.exam_title:
        lines.append(qp.exam_title)
    lines.append(f"Max. Marks: {qp.total_max_marks}")
    if qp.instructions:
        lines.append("Instructions: " + " | ".join(qp.instructions))
    for g in qp.internal_choice_groups:
        lines.append(f"Choice Rule ({g.group_id}): {g.description} [{', '.join(g.question_labels)} = {g.max_group_marks} marks]")

    for q in qp.questions:
        lines.append(f"\nQuestion {q.question_number} [Max Marks: {q.max_marks}]")
        if q.question_text:
            lines.append(q.question_text)
        for sub in q.sub_questions:
            lines.append(f"  Question {sub.label} [Max Marks: {sub.max_marks}] {sub.question_text}".strip())
    return "\n".join(lines).strip()


def format_question_paper_context(
    qp_dict: Optional[Dict[str, Any]],
    scheme_chunks: Optional[List[Dict[str, Any]]] = None,
) -> Optional[str]:
    """
    Build the authoritative Question Paper (& optional Marking Scheme) context block injected into
    Gemini student answer sheet digitization so Gemini maps answers strictly to canonical leaf
    question IDs (`Q1`..`Q9`, `10(a)`, `10(b)`) and never emits parent IDs over leaf sub-questions.
    """
    if not qp_dict or not isinstance(qp_dict, dict):
        return None
    questions = qp_dict.get("questions") or []
    if not questions:
        return None

    # Optional index of marking scheme excerpts keyed by canonical (question_no, sub_question)
    scheme_by_key: Dict[Tuple[str, str], Tuple[float, str]] = {}
    for ch in scheme_chunks or []:
        meta = ch.get("metadata") or {}
        if str(meta.get("doc_type") or meta.get("type") or "") not in (
            "marking_scheme_answer_key",
            "marking_scheme",
            "answer_key",
        ):
            continue
        q_no = str(meta.get("question_no") or "").strip()
        sub_q = str(meta.get("sub_question") or "").strip().lower()
        if not q_no or q_no == "general":
            continue
        snippet = (ch.get("text") or "").strip().replace("\n", " ")[:140]
        m_val = float(meta.get("max_marks") or 0.0)
        if (q_no, sub_q) not in scheme_by_key:
            scheme_by_key[(q_no, sub_q)] = (m_val, snippet)

    canonical_leaf_labels: List[str] = []
    for q in questions:
        q_no = str(q.get("question_number") or "").strip()
        if not q_no:
            continue
        subs = q.get("sub_questions") or []
        if subs:
            for sub in subs:
                s_code = str(sub.get("sub_question") or "").strip().lower()
                s_lbl = sub.get("label") or format_q_label(q_no, s_code)
                canonical_leaf_labels.append(s_lbl)
        else:
            canonical_leaf_labels.append(q_no)

    total = qp_dict.get("total_max_marks")
    lines: List[str] = [
        "AUTHORITATIVE OFFICIAL QUESTION PAPER STRUCTURE & MARKING SCHEME HIERARCHY (USE STRICTLY FOR LEAF MAPPING):",
        f"Exam Maximum Marks: {total}",
        f"CANONICAL LEAF QUESTION IDs: {', '.join(canonical_leaf_labels)}",
        "MANDATORY MAPPING RULES:",
        "- Map every student answer STRICTLY to one of the CANONICAL LEAF QUESTION IDs listed above.",
        "- When a question has Sub-questions (e.g. `10(a)`, `10(b)`), emit separate answer entries using ONLY those exact leaf sub-question IDs (`10(a)`, `10(b)`). NEVER output parent `10` alongside or instead of its leaf sub-questions.",
        "- When a main question has NO Sub-questions listed underneath it, keep all parts of that answer under that single parent question ID (do NOT split into independent extra questions).",
        "- NEVER invent question numbers not present in this Question Paper.",
        "- If a student writes answers out of order, map each answer back to its true canonical leaf ID.",
        "- If a student's written text does not clearly correspond to any canonical ID below, set `question_number` to `'unmapped'` and note the ambiguity in `legibility_notes`.",
        "",
        "VALID QUESTIONS, SUB-QUESTIONS & INDIVIDUAL MAX MARKS:",
    ]
    for q in questions:
        q_no = str(q.get("question_number") or "")
        q_marks = q.get("max_marks")
        q_text = (q.get("question_text") or "").strip().replace("\n", " ")[:180]
        choice_tag = f" [Choice Group: {q['choice_group_id']}]" if q.get("choice_group_id") else ""
        subs = q.get("sub_questions") or []
        if subs:
            lines.append(f"- Parent Question `{q_no}` (Total {q_marks} marks across leaf sub-questions; emit leaf IDs below){choice_tag}: {q_text}")
            for sub in subs:
                s_code = str(sub.get("sub_question") or "").strip().lower()
                s_lbl = sub.get("label") or format_q_label(q_no, s_code)
                s_marks = sub.get("max_marks")
                s_text = (sub.get("question_text") or "").strip().replace("\n", " ")[:150]
                sch_hint = ""
                if (q_no, s_code) in scheme_by_key and scheme_by_key[(q_no, s_code)][1]:
                    sch_hint = f" | Scheme: {scheme_by_key[(q_no, s_code)][1]}"
                elif (q_no, "") in scheme_by_key and scheme_by_key[(q_no, "")][1]:
                    sch_hint = f" | Parent Scheme Context: {scheme_by_key[(q_no, '')][1]}"
                lines.append(f"  - Leaf ID `{s_lbl}` (Max Marks: {s_marks}): {s_text}{sch_hint}")
        else:
            sch_hint = ""
            if (q_no, "") in scheme_by_key and scheme_by_key[(q_no, "")][1]:
                sch_hint = f" | Scheme: {scheme_by_key[(q_no, '')][1]}"
            lines.append(f"- Leaf ID `{q_no}` (Max Marks: {q_marks}){choice_tag}: {q_text}{sch_hint}")

    for grp in qp_dict.get("internal_choice_groups") or []:
        lines.append(
            f"- Choice Group `{grp.get('group_id')}`: {grp.get('description')} "
            f"(Labels: {', '.join(grp.get('question_labels') or [])}; Max Group Marks: {grp.get('max_group_marks')})"
        )

    return "\n".join(lines)


def build_authoritative_question_map(
    qp_dict: Optional[Dict[str, Any]],
) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Optional[float], List[Dict[str, Any]]]:
    """
    Build lookup dictionary keyed by canonical (question_no, sub_question) from
    Basket.question_paper_structure, returning (auth_map, official_total, choice_groups).
    """
    if not qp_dict or not isinstance(qp_dict, dict):
        return {}, None, []
    questions = qp_dict.get("questions") or []
    if not questions:
        return {}, None, []

    auth_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for q in questions:
        q_no, _ = canonicalize_question_key(str(q.get("question_number") or ""))
        if not q_no or q_no == "unknown":
            continue
        subs = q.get("sub_questions") or []
        q_max = float(q.get("max_marks") or 0.0)
        q_text = (q.get("question_text") or "").strip()
        choice_gid = q.get("choice_group_id")

        if subs:
            parsed_subs: List[Tuple[str, Dict[str, Any], float]] = []
            pos_sum = 0.0
            zero_count = 0
            for sub in subs:
                s_code = str(sub.get("sub_question") or "").strip().lower()
                if not s_code and sub.get("label"):
                    _, s_code = canonicalize_question_key(str(sub["label"]))
                if not s_code:
                    continue
                s_max = float(sub.get("max_marks") or 0.0)
                if s_max > 0.0:
                    pos_sum += s_max
                else:
                    zero_count += 1
                parsed_subs.append((s_code, sub, s_max))

            even_fallback = (
                round(max(0.0, q_max - pos_sum) / zero_count, 2)
                if zero_count > 0 and q_max > pos_sum
                else (round(q_max / max(1, len(parsed_subs)), 2) if q_max > 0 else 0.0)
            )
            for s_code, sub, s_max in parsed_subs:
                leaf_max = s_max if s_max > 0.0 else even_fallback
                auth_map[(q_no, s_code)] = {
                    "max_marks": leaf_max,
                    "question_text": (sub.get("question_text") or q_text).strip(),
                    "parent_question_text": q_text,
                    "choice_group_id": sub.get("choice_group_id") or choice_gid,
                    "is_compulsory": bool(q.get("is_compulsory", True)),
                    "parent_max_marks": q_max,
                }
        else:
            auth_map[(q_no, "")] = {
                "max_marks": q_max,
                "question_text": q_text,
                "parent_question_text": q_text,
                "choice_group_id": choice_gid,
                "is_compulsory": bool(q.get("is_compulsory", True)),
                "parent_max_marks": q_max,
            }

    official_total = float(qp_dict["total_max_marks"]) if qp_dict.get("total_max_marks") else None
    choice_groups = list(qp_dict.get("internal_choice_groups") or [])
    return auth_map, official_total, choice_groups


def chunk_question_paper(
    qp: QuestionPaperStructure,
    basket_id: int,
    doc_id: str,
    file_name: str,
) -> List[DocumentChunk]:
    """Produce Chroma-ready DocumentChunks for each question in the extracted QuestionPaperStructure."""
    chunks: List[DocumentChunk] = []
    idx = 0
    for q in qp.questions:
        if q.sub_questions:
            for sub in q.sub_questions:
                txt = (
                    f"Question {sub.label} [Max Marks: {sub.max_marks}]\n"
                    f"{q.question_text}\n{sub.question_text}"
                ).strip()
                chunks.append(
                    DocumentChunk(
                        text=txt,
                        metadata={
                            "basket_id": basket_id,
                            "doc_id": doc_id,
                            "doc_type": "question_paper",
                            "type": "question_paper",
                            "file_name": file_name,
                            "question_no": q.question_number,
                            "sub_question": sub.sub_question,
                            "max_marks": sub.max_marks,
                            "exam_total_marks": qp.total_max_marks,
                            "chunk_index": idx,
                        },
                    )
                )
                idx += 1
        else:
            txt = f"Question {q.question_number} [Max Marks: {q.max_marks}]\n{q.question_text}".strip()
            chunks.append(
                DocumentChunk(
                    text=txt,
                    metadata={
                        "basket_id": basket_id,
                        "doc_id": doc_id,
                        "doc_type": "question_paper",
                        "type": "question_paper",
                        "file_name": file_name,
                        "question_no": q.question_number,
                        "sub_question": "",
                        "max_marks": q.max_marks,
                        "exam_total_marks": qp.total_max_marks,
                        "chunk_index": idx,
                    },
                )
            )
            idx += 1

    if not chunks:
        chunks.append(
            DocumentChunk(
                text=render_question_paper_text(qp),
                metadata={
                    "basket_id": basket_id,
                    "doc_id": doc_id,
                    "doc_type": "question_paper",
                    "type": "question_paper",
                    "file_name": file_name,
                    "question_no": "general",
                    "sub_question": "",
                    "max_marks": 0.0,
                    "exam_total_marks": qp.total_max_marks,
                    "chunk_index": 0,
                },
            )
        )
    return chunks


def map_marking_scheme_to_question_paper(
    scheme_chunks: List[DocumentChunk],
    qp_dict: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Step 2 helper: Align parsed marking_scheme_answer_key chunks against authoritative
    Question Paper structure, enforcing official max_marks & reporting unmapped/mismatched items.
    """
    auth_map, official_total, _ = build_authoritative_question_map(qp_dict)
    if not auth_map:
        return {"aligned": False, "mapped_questions": [], "warnings": []}

    mapped: List[str] = []
    warnings: List[str] = []

    for ch in scheme_chunks:
        q_no = str(ch.metadata.get("question_no") or "general")
        sub_q = str(ch.metadata.get("sub_question") or "").lower()
        if q_no == "general":
            continue

        matched_key = None
        if (q_no, sub_q) in auth_map:
            matched_key = (q_no, sub_q)
        elif sub_q == "" and any(k[0] == q_no for k in auth_map):
            # Parent scheme covers subparts of q_no
            parent_total = sum(v["max_marks"] for k, v in auth_map.items() if k[0] == q_no)
            ch_marks = float(ch.metadata.get("max_marks") or 0.0)
            if ch_marks > 0 and abs(ch_marks - parent_total) > 0.01:
                warnings.append(
                    f"Q{q_no} marking scheme marks ({ch_marks}) adjusted to match Question Paper ({parent_total})."
                )
            ch.metadata["max_marks"] = parent_total
            ch.metadata["exam_total_marks"] = official_total or ch.metadata.get("exam_total_marks", 0.0)
            lbl = format_q_label(q_no, sub_q)
            if lbl not in mapped:
                mapped.append(lbl)
            continue
        elif sub_q != "" and (q_no, "") in auth_map:
            matched_key = (q_no, "")

        if matched_key is not None:
            auth_marks = auth_map[matched_key]["max_marks"]
            ch_marks = float(ch.metadata.get("max_marks") or 0.0)
            if ch_marks > 0 and abs(ch_marks - auth_marks) > 0.01:
                warnings.append(
                    f"Q{format_q_label(*matched_key)} scheme marks ({ch_marks}) overridden by Question Paper ({auth_marks})."
                )
            ch.metadata["max_marks"] = auth_marks
            ch.metadata["exam_total_marks"] = official_total or ch.metadata.get("exam_total_marks", 0.0)
            lbl = format_q_label(*matched_key)
            if lbl not in mapped:
                mapped.append(lbl)
        else:
            warnings.append(
                f"Marking scheme entry Q{format_q_label(q_no, sub_q)} is not in the uploaded Question Paper."
            )

    missing_from_scheme = [
        format_q_label(k[0], k[1])
        for k in auth_map
        if format_q_label(k[0], k[1]) not in mapped and k[0] not in mapped
    ]
    if missing_from_scheme:
        warnings.append(
            f"Question(s) {', '.join(missing_from_scheme)} from Question Paper had no dedicated header in the Marking Scheme."
        )

    return {
        "aligned": True,
        "official_exam_total": official_total,
        "mapped_questions": mapped,
        "warnings": warnings,
    }
