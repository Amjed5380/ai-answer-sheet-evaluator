import io
from unittest.mock import MagicMock
import pymupdf

from app.schemas import (
    Answer,
    ContentBlock,
    DiagramComponent,
    DiagramConnection,
    ExtractionResult,
    LogicalPointRow,
    LogicalTableCell,
    StructuredDiagram,
    StructuredTable,
    StructuredTableRow,
    StudentMetadata,
    TableCell,
    TableColumn,
    TokenUsage,
)
from app.services.extraction_service import ExtractionService
from app.services.extraction_validator import (
    normalize_extraction_result,
    validate_extraction_result,
)
from app.services.gemini_service import GeminiService
from app.services.pdf_service import PDFService


def _make_pdf_bytes(num_pages: int = 3) -> bytes:
    doc = pymupdf.open()
    for idx in range(num_pages):
        page = doc.new_page()
        page.insert_text((50, 50), f"Sample Handwritten Page {idx + 1}")
    data = doc.tobytes()
    doc.close()
    return data


def test_validator_flags_merged_java_q1_table_and_targeted_repair_fixes_it(tmp_path, monkeypatch):
    """
    Regression test reproducing the exact Java Q1 bug:
    - Initial extraction returned blank column headers and 4 merged rows instead of 6 comparison points.
    - ExtractionValidator flags `needs_reextract=True`.
    - ExtractionService renders ONLY Page 1 and repairs the table into 2 headers + 6 logical_points.
    """
    broken_table = StructuredTable(
        table_id="q1_table_1",
        page_number=1,
        column_count=2,
        row_count=4,
        columns=[
            TableColumn(column_index=0, column_id="col_1", header=""),
            TableColumn(column_index=1, column_id="col_2", header=""),
        ],
        rows=[
            StructuredTableRow(
                row_index=0,
                cells=[
                    TableCell(
                        column_index=0,
                        column_id="col_1",
                        text="Function oriented design\nSystem is designed from a functional viewpoint",
                        lines=["Function oriented design", "System is designed from a functional viewpoint"],
                    ),
                    TableCell(
                        column_index=1,
                        column_id="col_2",
                        text="Object oriented design\nSystem is viewed as a collection of objects (ie, entities)",
                        lines=["Object oriented design", "System is viewed as a collection of objects (ie, entities)"],
                    ),
                ],
            ),
            StructuredTableRow(
                row_index=1,
                cells=[
                    TableCell(
                        column_index=0,
                        column_id="col_1",
                        text="Top-down decomposition\nThe system state is centralized and shared among different functions",
                        lines=["Top-down decomposition", "The system state is centralized and shared among different functions"],
                    ),
                    TableCell(
                        column_index=1,
                        column_id="col_2",
                        text="Bottom-up approach\nThe state is decentralized among the objects and each object manages its own state information",
                        lines=["Bottom-up approach", "The state is decentralized among the objects and each object manages its own state information"],
                    ),
                ],
            ),
        ],
    )

    repaired_table = StructuredTable(
        table_id="q1_table_1",
        page_number=1,
        column_count=2,
        row_count=6,
        columns=[
            TableColumn(column_index=0, column_id="col_1", header="Function oriented design"),
            TableColumn(column_index=1, column_id="col_2", header="Object oriented design"),
        ],
        rows=[
            StructuredTableRow(
                row_index=i,
                cells=[
                    TableCell(column_index=0, column_id="col_1", text=left, lines=[left]),
                    TableCell(column_index=1, column_id="col_2", text=right, lines=[right]),
                ],
            )
            for i, (left, right) in enumerate([
                ("System is designed from a functional viewpoint", "System is viewed as a collection of objects (ie, entities)"),
                ("Top-down decomposition", "Bottom-up approach"),
                ("The system state is centralized and shared among different functions", "The state is decentralized among the objects and each object manages its own state information"),
                ("DFD is used", "UML is used"),
                ("Begins by considering the use case diagrams & the scenarios", "Begins by identifying objects & classes"),
                ("decompose in function / procedure level", "decompose in class level"),
            ])
        ],
        logical_points=[
            LogicalPointRow(
                point_id=i + 1,
                physical_row_index=i,
                cells=[
                    LogicalTableCell(column_index=0, column_id="col_1", text=left),
                    LogicalTableCell(column_index=1, column_id="col_2", text=right),
                ],
            )
            for i, (left, right) in enumerate([
                ("System is designed from a functional viewpoint", "System is viewed as a collection of objects (ie, entities)"),
                ("Top-down decomposition", "Bottom-up approach"),
                ("The system state is centralized and shared among different functions", "The state is decentralized among the objects and each object manages its own state information"),
                ("DFD is used", "UML is used"),
                ("Begins by considering the use case diagrams & the scenarios", "Begins by identifying objects & classes"),
                ("decompose in function / procedure level", "decompose in class level"),
            ])
        ],
    )

    initial_extraction = ExtractionResult(
        student_metadata=StudentMetadata(name=None, roll_number=None, total_pages_processed=3),
        answers=[
            Answer(
                question_number="1",
                page_numbers=[1],
                content_blocks=[ContentBlock(type="visual", visual_type="table", structured_table=broken_table)],
            ),
            Answer(
                question_number="2",
                page_numbers=[1, 2, 3],
                content_blocks=[ContentBlock(type="text", text="1. Simple paragraph\n2. Numbered list item")],
            ),
        ],
    )

    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.model_name = "gemini-3.5-flash-lite"
    mock_gemini.is_configured.return_value = True
    usage = TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150)
    mock_gemini.extract_from_pdf_bytes.return_value = (initial_extraction, usage, 1.0, 0)
    mock_gemini.extract_structured_from_image.return_value = (repaired_table, usage, 0.5, 0)

    from app.config import settings
    monkeypatch.setattr(settings, "OUTPUT_DIR", tmp_path)

    svc = ExtractionService(gemini_service=mock_gemini)
    resp = svc.process_pdf(_make_pdf_bytes(3), "java_assignment.pdf")

    # Targeted single-page repair called ONCE for Q1 table
    assert mock_gemini.extract_structured_from_image.call_count == 1
    q1_block = resp.extraction.answers[0].content_blocks[0]
    assert q1_block.table_headers == ["Function oriented design", "Object oriented design"]
    assert len(q1_block.structured_table.logical_points) == 6
    assert q1_block.table_rows[3].cells == ["DFD is used", "UML is used"]
    assert resp.warnings == []


def test_jvm_diagram_validation_and_normalization():
    """Verify diagram validation checks component IDs, container nesting, and arrow directions."""
    valid_jvm = ExtractionResult(
        student_metadata=StudentMetadata(name="Student", roll_number="1", total_pages_processed=4),
        answers=[
            Answer(
                question_number="3",
                page_numbers=[3, 4],
                content_blocks=[
                    ContentBlock(
                        type="visual",
                        visual_type="block_diagram",
                        structured_diagram=StructuredDiagram(
                            visual_type="block_diagram",
                            visual_description=(
                                "JVM architecture diagram: 'class loader' at top connected via vertical bidirectional arrow "
                                "to enclosing 'memory area' containing 'class area', 'Heap', 'Stack', 'pc register', "
                                "'Native medium stack'. Below sits 'execution engine' connected vertically to 'memory area' "
                                "and horizontally via bidirectional arrow to 'Native method interface'."
                            ),
                            components=[
                                DiagramComponent(id="c1", label="class loader", position="top"),
                                DiagramComponent(id="c2", label="memory area", position="middle"),
                                DiagramComponent(id="c3", label="Native medium stack", position="inside", container_id="c2"),
                                DiagramComponent(id="c4", label="execution engine", position="bottom_left"),
                                DiagramComponent(id="c5", label="Native method interface", position="bottom_right"),
                            ],
                            connections=[
                                DiagramConnection(source="c1", target="c2", direction="two-way", orientation="vertical"),
                                DiagramConnection(source="c2", target="c4", direction="bidirectional", orientation="vertical"),
                                DiagramConnection(source="c4", target="c5", direction="bidirectional", orientation="horizontal"),
                            ],
                        ),
                    )
                ],
            )
        ],
    )
    normalize_extraction_result(valid_jvm)
    report = validate_extraction_result(valid_jvm)
    assert report.is_valid
    assert valid_jvm.answers[0].content_blocks[0].structured_diagram.connections[0].direction == "bidirectional"

    # Now test broken diagram (missing connections + unknown reference) triggers validation issue
    broken_diagram = ExtractionResult(
        student_metadata=StudentMetadata(name="Student", roll_number="1", total_pages_processed=1),
        answers=[
            Answer(
                question_number="3",
                page_numbers=[1],
                content_blocks=[
                    ContentBlock(
                        type="visual",
                        visual_type="flowchart",
                        structured_diagram=StructuredDiagram(
                            visual_type="flowchart",
                            visual_description="Two boxes",
                            components=[
                                DiagramComponent(id="c1", label="Start"),
                                DiagramComponent(id="c2", label="End"),
                            ],
                            connections=[],
                        ),
                    )
                ],
            )
        ],
    )
    broken_report = validate_extraction_result(broken_diagram)
    assert not broken_report.is_valid
    assert len(broken_report.block_issues) == 1
    assert broken_report.block_issues[0].needs_reextract is True


def test_threecol_multiline_table_and_pdf_page_renderer():
    """Verify 3-column multi-line table validation and single-page PyMuPDF PNG rendering."""
    res = ExtractionResult(
        student_metadata=StudentMetadata(name=None, roll_number=None, total_pages_processed=2),
        answers=[
            Answer(
                question_number="5",
                page_numbers=[1, 2],
                content_blocks=[
                    ContentBlock(
                        type="visual",
                        visual_type="table",
                        structured_table=StructuredTable(
                            table_id="q5_table_1",
                            page_number=2,
                            column_count=3,
                            row_count=2,
                            columns=[
                                TableColumn(column_index=0, column_id="col_1", header="Separators"),
                                TableColumn(column_index=1, column_id="col_2", header="comments"),
                                TableColumn(column_index=2, column_id="col_3", header="usage"),
                            ],
                            rows=[
                                StructuredTableRow(
                                    row_index=0,
                                    cells=[
                                        TableCell(column_index=0, column_id="col_1", text="()", lines=["()"]),
                                        TableCell(
                                            column_index=1,
                                            column_id="col_2",
                                            text="method declaration and\nargument passing",
                                            lines=["method declaration and", "argument passing"],
                                        ),
                                        TableCell(column_index=2, column_id="col_3", text="main(string[] args)", lines=["main(string[] args)"]),
                                    ],
                                ),
                                StructuredTableRow(
                                    row_index=1,
                                    cells=[
                                        TableCell(column_index=0, column_id="col_1", text="[]", lines=["[]"]),
                                        TableCell(column_index=1, column_id="col_2", text="defining array", lines=["defining array"]),
                                        TableCell(column_index=2, column_id="col_3", text="int[] a", lines=["int[] a"]),
                                    ],
                                ),
                            ],
                        ),
                    )
                ],
            )
        ],
    )
    normalize_extraction_result(res)
    report = validate_extraction_result(res)
    assert report.is_valid
    assert len(res.answers[0].content_blocks[0].structured_table.logical_points) == 2

    pdf_bytes = _make_pdf_bytes(2)
    png_bytes = PDFService.render_page_image(pdf_bytes, page_number=2, dpi=150)
    assert png_bytes.startswith(b"\x89PNG")


def test_deterministic_split_of_aligned_double_newline_logical_points():
    """Verify physical rows containing 2 aligned paragraph blocks expand into separate logical_points."""
    st = StructuredTable(
        table_id="q1_table_1",
        page_number=1,
        column_count=2,
        row_count=2,
        columns=[
            TableColumn(column_index=0, column_id="col_1", header="Function oriented design"),
            TableColumn(column_index=1, column_id="col_2", header="Object oriented design"),
        ],
        rows=[
            StructuredTableRow(
                row_index=0,
                cells=[
                    TableCell(column_index=0, column_id="col_1", text="Top-down decomposition"),
                    TableCell(column_index=1, column_id="col_2", text="Bottom-up approach"),
                ],
            ),
            StructuredTableRow(
                row_index=1,
                cells=[
                    TableCell(
                        column_index=0,
                        column_id="col_1",
                        text="Begins by considering use case diagrams\n\ndecompose in function / procedure level",
                    ),
                    TableCell(
                        column_index=1,
                        column_id="col_2",
                        text="Begins by identifying objects & classes\n\ndecompose in class level",
                    ),
                ],
            ),
        ],
    )
    res = ExtractionResult(
        student_metadata=StudentMetadata(name=None, roll_number=None, total_pages_processed=1),
        answers=[
            Answer(
                question_number="1",
                page_numbers=[1],
                content_blocks=[ContentBlock(type="visual", visual_type="table", structured_table=st)],
            )
        ],
    )
    normalize_extraction_result(res)
    tbl = res.answers[0].content_blocks[0].structured_table
    assert len(tbl.rows) == 2  # Physical rows preserved
    assert len(tbl.logical_points) == 3  # Expanded into 3 logical comparison points
    assert tbl.logical_points[1].cells[0].text == "Begins by considering use case diagrams"
    assert tbl.logical_points[2].cells[1].text == "decompose in class level"


def test_compact_gemini_schemas_compile_and_repair_cleanly(tmp_path, monkeypatch):
    """Verify lean CompactExtractionResult and CompactTableRepair compile with Gemini SDK and repair Q1 cleanly."""
    from google.genai import _transformers
    from app.schemas import CompactAnswer, CompactContentBlock, CompactExtractionResult, CompactTableRepair, TableRow

    assert _transformers.t_schema(None, CompactExtractionResult) is not None
    assert _transformers.t_schema(None, CompactTableRepair) is not None

    compact = CompactExtractionResult(
        student_metadata=StudentMetadata(name=None, roll_number=None, total_pages_processed=1),
        answers=[
            CompactAnswer(
                question_number="1",
                page_numbers=[1],
                content_blocks=[
                    CompactContentBlock(
                        type="visual",
                        visual_type="table",
                        table_headers=["", ""],
                        table_rows=[
                            TableRow(cells=["Function oriented design\nPoint 1", "Object oriented design\nPoint 1"]),
                            TableRow(cells=["Top-down\nCentralized", "Bottom-up\nDecentralized"]),
                        ],
                    )
                ],
            )
        ],
    )
    canon = compact.to_canonical()

    repaired = CompactTableRepair(
        headers=["Function oriented design", "Object oriented design"],
        rows=[
            TableRow(cells=["System is designed from a functional viewpoint", "System is viewed as a collection of objects"]),
            TableRow(cells=["Top-down decomposition", "Bottom-up approach"]),
            TableRow(cells=["Centralized state", "Decentralized state"]),
            TableRow(cells=["DFD is used", "UML is used"]),
            TableRow(cells=["Begins by considering use case diagrams", "Begins by identifying objects"]),
            TableRow(cells=["decompose in function / procedure level", "decompose in class level"]),
        ],
    )

    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.model_name = "gemini-3.5-flash-lite"
    mock_gemini.is_configured.return_value = True
    usage = TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150)
    mock_gemini.extract_from_pdf_bytes.return_value = (canon, usage, 1.0, 0)
    mock_gemini.extract_structured_from_image.return_value = (repaired, usage, 0.5, 0)

    from app.config import settings
    monkeypatch.setattr(settings, "OUTPUT_DIR", tmp_path)

    svc = ExtractionService(gemini_service=mock_gemini)
    resp = svc.process_pdf(_make_pdf_bytes(1), "compact_test.pdf")
    q1 = resp.extraction.answers[0].content_blocks[0]
    assert q1.table_headers == ["Function oriented design", "Object oriented design"]
    assert len(q1.structured_table.logical_points) == 6
    assert resp.warnings == []
