from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple
import pymupdf

from app.schemas import (
    Answer,
    ContentBlock,
    ExtractionResult,
    LogicalPointRow,
    LogicalTableCell,
    StructuredDiagram,
    StructuredTable,
    StructuredTableRow,
    TableCell,
    TableCellSegment,
    TableColumn,
    TableRow,
)


VALID_DIRECTIONS = {"one_way", "bidirectional", "undirected"}


@dataclass
class BlockValidationIssue:
    answer_index: int
    block_index: int
    question_number: str
    page_number: int
    kind: str  # "table" or "diagram"
    reasons: List[str] = field(default_factory=list)
    needs_reextract: bool = False


@dataclass
class ExtractionValidationReport:
    warnings: List[str] = field(default_factory=list)
    block_issues: List[BlockValidationIssue] = field(default_factory=list)
    text_issues: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.warnings and not self.block_issues and not self.text_issues


def _normalize_direction(raw: str) -> str:
    val = (raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if val in VALID_DIRECTIONS:
        return val
    if val in {"two_way", "double", "double_headed", "both", "bi_directional", "mutual"}:
        return "bidirectional"
    if val in {"undirected", "plain", "line", "connector", "none", "no_arrow"}:
        return "undirected"
    if val in {"one_way", "directed", "single", "forward", "arrow"}:
        return "one_way"
    return val or "one_way"


def _expand_aligned_logical_points(st: StructuredTable) -> List[LogicalPointRow]:
    """
    Build/expand logical_points from physical rows, splitting any physical row whose columns
    each contain the exact same number (K >= 2) of double-newline separated paragraphs
    (or distinct non-description logical segments) into K aligned comparison points.
    """
    expanded: List[LogicalPointRow] = []

    source_items = (
        [(pt.physical_row_index if pt.physical_row_index is not None else idx, pt.cells)
         for idx, pt in enumerate(st.logical_points)]
        if st.logical_points
        else [(r.row_index, r.cells) for r in st.rows]
    )

    for phys_idx, cells in source_items:
        para_lists: List[List[str]] = []
        for c in cells:
            paras = [p.strip() for p in (c.text or "").split("\n\n") if p.strip()]
            para_lists.append(paras)

        counts = {len(p) for p in para_lists if p}
        can_split_paragraphs = len(para_lists) >= 2 and len(counts) == 1 and next(iter(counts)) >= 2

        if can_split_paragraphs:
            k = next(iter(counts))
            for sub_i in range(k):
                sub_cells: List[LogicalTableCell] = []
                for col_pos, c in enumerate(cells):
                    col_id = c.column_id or (
                        st.columns[col_pos].column_id if col_pos < len(st.columns) else f"col_{col_pos + 1}"
                    )
                    seg_txt = para_lists[col_pos][sub_i] if sub_i < len(para_lists[col_pos]) else ""
                    sub_cells.append(
                        LogicalTableCell(
                            column_index=c.column_index if hasattr(c, "column_index") else col_pos,
                            column_id=col_id,
                            text=seg_txt,
                            lines=[ln for ln in seg_txt.splitlines() if ln.strip()],
                            segment_type="empty" if not seg_txt else "point",
                            uncertain=getattr(c, "uncertain", False),
                        )
                    )
                expanded.append(
                    LogicalPointRow(
                        point_id=len(expanded) + 1,
                        physical_row_index=phys_idx,
                        cells=sub_cells,
                    )
                )
        else:
            row_cells: List[LogicalTableCell] = []
            for col_pos, c in enumerate(cells):
                col_id = c.column_id or (
                    st.columns[col_pos].column_id if col_pos < len(st.columns) else f"col_{col_pos + 1}"
                )
                txt = (c.text or "").strip()
                row_cells.append(
                    LogicalTableCell(
                        column_index=c.column_index if hasattr(c, "column_index") else col_pos,
                        column_id=col_id,
                        text=c.text or "",
                        lines=list(getattr(c, "lines", []) or txt.splitlines()),
                        segment_type="empty" if not txt else getattr(c, "segment_type", "point"),
                        uncertain=getattr(c, "uncertain", False),
                    )
                )
            expanded.append(
                LogicalPointRow(
                    point_id=len(expanded) + 1,
                    physical_row_index=phys_idx,
                    cells=row_cells,
                )
            )

    return expanded


def build_structured_table_from_rows(
    headers: List[str],
    rows: List[TableRow],
    table_id: str = "table_1",
    page_number: int = 1,
    table_title: Optional[str] = None,
) -> StructuredTable:
    """Deterministically build a full StructuredTable (cells, lines, segments, logical_points) from lean headers + rows."""
    max_row_cols = max((len(r.cells) for r in rows), default=0)
    col_count = max(1, len(headers), max_row_cols)

    columns = [
        TableColumn(
            column_index=idx,
            column_id=f"col_{idx + 1}",
            header=(headers[idx] if idx < len(headers) else "").strip(),
        )
        for idx in range(col_count)
    ]

    phys_rows: List[StructuredTableRow] = []
    for r_idx, row in enumerate(rows):
        row_cells: List[TableCell] = []
        raw_cells = row.cells if isinstance(row, TableRow) else getattr(row, "cells", [])
        for c_idx in range(col_count):
            cell_txt = raw_cells[c_idx] if c_idx < len(raw_cells) else ""
            lines = [ln for ln in (cell_txt or "").splitlines() if ln.strip()]
            paras = [p.strip() for p in (cell_txt or "").split("\n\n") if p.strip()]
            segments = [TableCellSegment(segment_type="text", text=p) for p in paras]
            row_cells.append(
                TableCell(
                    column_index=c_idx,
                    column_id=columns[c_idx].column_id,
                    row_span=1,
                    col_span=1,
                    text=cell_txt or "",
                    lines=lines,
                    segments=segments,
                    bounding_box=None,
                    uncertain="[illegible]" in (cell_txt or "").lower(),
                    ocr_confidence=None,
                )
            )
        phys_rows.append(StructuredTableRow(row_index=r_idx, cells=row_cells))

    st = StructuredTable(
        table_id=table_id,
        page_number=max(1, page_number),
        table_title=table_title,
        visual_type="comparison_table" if col_count == 2 else "table",
        column_count=col_count,
        row_count=len(phys_rows),
        columns=columns,
        rows=phys_rows,
    )
    st.logical_points = _expand_aligned_logical_points(st)
    return st


def _sync_content_block(
    block: ContentBlock,
    default_page: int = 1,
    table_id: str = "table_1",
) -> None:
    """Keep legacy summary visual fields synchronized with structured_table and structured_diagram."""
    if (
        block.structured_table is None
        and block.type == "visual"
        and (block.table_headers or block.table_rows)
    ):
        block.structured_table = build_structured_table_from_rows(
            headers=block.table_headers,
            rows=block.table_rows,
            table_id=table_id,
            page_number=default_page,
        )

    if block.structured_table is not None:
        st = block.structured_table
        st.column_count = max(1, len(st.columns) or st.column_count)
        for idx, col in enumerate(st.columns):
            col.column_index = idx
            if not col.column_id:
                col.column_id = f"col_{idx + 1}"

        for r_idx, row in enumerate(st.rows):
            row.row_index = r_idx
            for c_idx, cell in enumerate(row.cells):
                if c_idx < len(st.columns) and not cell.column_id:
                    cell.column_id = st.columns[c_idx].column_id
                if cell.text == "" and cell.lines:
                    cell.text = "\n".join(cell.lines)

        st.row_count = len(st.rows)

        # Deterministically build/expand aligned logical_points (preserving physical rows separately)
        if st.rows or st.logical_points:
            st.logical_points = _expand_aligned_logical_points(st)

        if st.columns:
            block.table_headers = [col.header for col in st.columns]
        if st.logical_points:
            block.table_rows = [
                TableRow(cells=[c.text for c in pt.cells])
                for pt in st.logical_points
            ]
        elif st.rows:
            block.table_rows = [
                TableRow(cells=[c.text for c in row.cells])
                for row in st.rows
            ]

    if block.structured_diagram is not None:
        sd = block.structured_diagram
        for conn in sd.connections:
            conn.direction = _normalize_direction(conn.direction)
        if sd.visual_description and not block.detailed_description:
            block.detailed_description = sd.visual_description
        if not block.exact_labels_written:
            labels: List[str] = []
            for comp in sd.components:
                if comp.label and comp.label not in labels:
                    labels.append(comp.label)
            for lbl in sd.labels:
                if lbl and lbl not in labels:
                    labels.append(lbl)
            block.exact_labels_written = labels


def normalize_extraction_result(extraction: ExtractionResult) -> ExtractionResult:
    """Deterministically normalize table indices, logical points, diagram directions, and summary fields."""
    table_seq = 0
    for ans in extraction.answers:
        default_page = ans.page_numbers[0] if ans.page_numbers else 1
        q_slug = "".join(ch for ch in (ans.question_number or "q") if ch.isalnum()).lower() or "q"
        for block in ans.content_blocks:
            if block.type == "visual" and (
                block.structured_table is not None or block.table_headers or block.table_rows
            ):
                table_seq += 1
                _sync_content_block(
                    block,
                    default_page=default_page,
                    table_id=f"q{q_slug}_table_{table_seq}",
                )
            else:
                _sync_content_block(block, default_page=default_page)
    return extraction


def validate_table(st: StructuredTable, verify_multiline: bool = True) -> Tuple[List[str], bool]:  # type: ignore[name-defined]
    reasons: List[str] = []
    needs_reextract = False

    if st.column_count <= 0 or (st.columns and len(st.columns) != st.column_count):
        reasons.append(f"Column count mismatch (column_count={st.column_count}, columns={len(st.columns)}).")

    if st.columns and all(not (c.header or "").strip() for c in st.columns) and (st.rows or st.logical_points):
        reasons.append("All table column headers are empty despite table content being present.")
        needs_reextract = True

    col_ids = [c.column_id for c in st.columns]
    if len(col_ids) != len(set(col_ids)):
        reasons.append("Duplicate column_id detected in table columns.")

    valid_col_set = set(col_ids)

    row_indices = [r.row_index for r in st.rows]
    if st.rows and row_indices != list(range(len(st.rows))):
        reasons.append(f"Non-contiguous row_index values: {row_indices}.")

    # Check cell mappings & line ordering per physical row
    multiline_aligned_rows = 0
    seen_row_signatures: Set[tuple] = set()
    for r in st.rows:
        seen_cols: Set[int] = set()
        aligned_multiline_cols = 0
        row_sig = tuple((c.text or "").strip() for c in r.cells)
        if any(row_sig) and row_sig in seen_row_signatures:
            reasons.append(f"Duplicate identical row content detected at row_index={r.row_index}.")
        seen_row_signatures.add(row_sig)

        total_span = sum(max(1, c.col_span) for c in r.cells)
        if st.columns and total_span < len(st.columns):
            reasons.append(f"Row {r.row_index} has fewer cells/spans ({total_span}) than columns ({len(st.columns)}).")
            needs_reextract = True

        for cell in r.cells:
            if cell.column_index in seen_cols:
                reasons.append(f"Duplicate column_index={cell.column_index} in row {r.row_index}.")
            seen_cols.add(cell.column_index)
            if valid_col_set and cell.column_id not in valid_col_set:
                reasons.append(f"Unknown column_id '{cell.column_id}' in row {r.row_index}.")
            if cell.lines and cell.text:
                joined_norm = " ".join(ln.strip() for ln in cell.lines if ln.strip())
                text_norm = " ".join(cell.text.splitlines()).strip()
                if joined_norm and text_norm and joined_norm[:20] not in text_norm and text_norm[:20] not in joined_norm:
                    reasons.append(f"Line array diverges from cell text in row {r.row_index}, col {cell.column_index}.")
            non_empty_lines = [ln for ln in (cell.lines or cell.text.splitlines()) if ln.strip()]
            if len(non_empty_lines) >= 2:
                aligned_multiline_cols += 1

        if aligned_multiline_cols >= 2:
            multiline_aligned_rows += 1

    # Check logical_points integrity
    if st.rows and not st.logical_points:
        reasons.append("Missing logical_points for table.")
        needs_reextract = True
    elif st.logical_points:
        pt_ids = [p.point_id for p in st.logical_points]
        if pt_ids != list(range(1, len(st.logical_points) + 1)):
            reasons.append(f"Non-contiguous logical point_id sequence: {pt_ids}.")
        for pt in st.logical_points:
            if valid_col_set:
                for lc in pt.cells:
                    if lc.column_id not in valid_col_set:
                        reasons.append(f"Unknown column_id '{lc.column_id}' in logical point {pt.point_id}.")

    # Crucial regression heuristic: if multiple physical rows contain multi-line points across columns
    # AND logical_points count wasn't expanded beyond rows, trigger 280 DPI verification on Pass 1
    if verify_multiline and multiline_aligned_rows >= 2 and len(st.logical_points) <= len(st.rows):
        reasons.append(
            "Multiple rows contain multi-line cells across multiple columns without expanded logical_points; "
            "distinct comparison points may have been merged."
        )
        needs_reextract = True

    return reasons, needs_reextract


def validate_diagram(sd: StructuredDiagram) -> Tuple[List[str], bool]:  # type: ignore[name-defined]
    reasons: List[str] = []
    needs_reextract = False

    comp_ids = [c.id for c in sd.components]
    if len(comp_ids) != len(set(comp_ids)):
        reasons.append("Duplicate component id detected in diagram.")
    if any(not cid.strip() for cid in comp_ids):
        reasons.append("Empty component id detected in diagram.")

    comp_set = set(comp_ids)
    for comp in sd.components:
        if comp.container_id and comp.container_id not in comp_set:
            reasons.append(f"Component '{comp.id}' references unknown container_id '{comp.container_id}'.")

    for idx, conn in enumerate(sd.connections):
        if conn.direction not in VALID_DIRECTIONS:
            reasons.append(f"Connection {idx} has invalid direction '{conn.direction}'.")
        if comp_set and conn.source not in comp_set and not conn.uncertain:
            reasons.append(f"Connection {idx} references unknown source component '{conn.source}'.")
            needs_reextract = True
        if comp_set and conn.target not in comp_set and not conn.uncertain:
            reasons.append(f"Connection {idx} references unknown target component '{conn.target}'.")
            needs_reextract = True

    diagram_kind = (sd.visual_type or "").lower()
    expects_arrows = any(k in diagram_kind for k in ("block", "flow", "uml", "circuit", "architecture", "process"))
    if expects_arrows and len(sd.components) >= 2 and not sd.connections:
        reasons.append(f"Diagram ({sd.visual_type}) lists {len(sd.components)} components but 0 connections.")
        needs_reextract = True

    if not (sd.visual_description or "").strip() or (len(sd.components) >= 2 and len(sd.visual_description.strip()) < 20):
        reasons.append("Diagram visual_description is missing or too brief.")
        needs_reextract = True

    return reasons, needs_reextract


def validate_extraction_result(
    extraction: ExtractionResult,
    verify_multiline_tables: bool = True,
) -> ExtractionValidationReport:
    """Run deterministic structural quality checks across all tables, diagrams, and text answers."""
    report = ExtractionValidationReport()
    total_pages = max(1, extraction.student_metadata.total_pages_processed or 1)
    seen_q_numbers: Set[str] = set()

    for a_idx, ans in enumerate(extraction.answers):
        q_lbl = (ans.question_number or "").strip()
        if not q_lbl:
            report.text_issues.append(f"Answer at index {a_idx} is missing question_number.")
        elif q_lbl in seen_q_numbers:
            msg = f"Duplicate answer block for question '{q_lbl}' detected; check question boundary continuity."
            report.text_issues.append(msg)
            report.warnings.append(msg)
        seen_q_numbers.add(q_lbl)

        if not ans.page_numbers:
            msg = f"Question '{q_lbl or a_idx}' has empty page_numbers."
            report.text_issues.append(msg)
            report.warnings.append(msg)
        else:
            for pno in ans.page_numbers:
                if pno < 1 or pno > total_pages:
                    msg = f"Question '{q_lbl}' references invalid page number {pno} (total pages={total_pages})."
                    report.text_issues.append(msg)
                    report.warnings.append(msg)

        default_page = ans.page_numbers[0] if ans.page_numbers else 1
        for b_idx, block in enumerate(ans.content_blocks):
            if block.type != "visual":
                continue
            v_kind = (block.visual_type or "").lower()
            if block.structured_table is not None:
                reasons, needs_reextract = validate_table(
                    block.structured_table,
                    verify_multiline=verify_multiline_tables,
                )
                if reasons:
                    report.block_issues.append(
                        BlockValidationIssue(
                            answer_index=a_idx,
                            block_index=b_idx,
                            question_number=q_lbl,
                            page_number=block.structured_table.page_number or default_page,
                            kind="table",
                            reasons=reasons,
                            needs_reextract=needs_reextract,
                        )
                    )
                    report.warnings.extend([f"Q{q_lbl} Table: {r}" for r in reasons])
            elif "table" in v_kind and not block.table_rows:
                reason = "Visual block marked as table has no extracted table structure."
                report.block_issues.append(
                    BlockValidationIssue(
                        answer_index=a_idx,
                        block_index=b_idx,
                        question_number=q_lbl,
                        page_number=default_page,
                        kind="table",
                        reasons=[reason],
                        needs_reextract=True,
                    )
                )
                report.warnings.append(f"Q{q_lbl} Table: {reason}")

            if block.structured_diagram is not None:
                reasons, needs_reextract = validate_diagram(block.structured_diagram)
                if reasons:
                    report.block_issues.append(
                        BlockValidationIssue(
                            answer_index=a_idx,
                            block_index=b_idx,
                            question_number=q_lbl,
                            page_number=default_page,
                            kind="diagram",
                            reasons=reasons,
                            needs_reextract=needs_reextract,
                        )
                    )
                    report.warnings.extend([f"Q{q_lbl} Diagram: {r}" for r in reasons])
            elif v_kind and "table" not in v_kind and not block.exact_labels_written and not block.detailed_description:
                reason = f"Visual block ({block.visual_type}) has neither structured_diagram nor description."
                report.block_issues.append(
                    BlockValidationIssue(
                        answer_index=a_idx,
                        block_index=b_idx,
                        question_number=q_lbl,
                        page_number=default_page,
                        kind="diagram",
                        reasons=[reason],
                        needs_reextract=True,
                    )
                )
                report.warnings.append(f"Q{q_lbl} Diagram: {reason}")

    return report
