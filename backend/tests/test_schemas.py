import pytest
from app.schemas import StudentMetadata, VisualDescription, ContentBlock, Answer, ExtractionResult

def test_student_metadata_valid():
    meta = StudentMetadata(name="Alice Smith", roll_number="CS2026-042", total_pages_processed=3)
    assert meta.name == "Alice Smith"
    assert meta.roll_number == "CS2026-042"
    assert meta.total_pages_processed == 3

def test_student_metadata_nullable_fields():
    meta = StudentMetadata(name=None, roll_number=None, total_pages_processed=1)
    assert meta.name is None
    assert meta.roll_number is None
    assert meta.total_pages_processed == 1

def test_content_block_text():
    block = ContentBlock(
        type="text",
        text="This is verbatim student text with spelling eror and [struck: bad word]."
    )
    assert block.type == "text"
    assert "[struck: bad word]" in block.text
    assert block.visual_type is None

def test_content_block_visual():
    block = ContentBlock(
        type="visual",
        visual_type="flowchart",
        exact_labels_written=["Start", "Process X", "Stop"],
        detailed_description="Oval start connected to rectangular process box with downward arrow."
    )
    assert block.type == "visual"
    assert block.visual_type == "flowchart"
    assert len(block.exact_labels_written) == 3
    assert "Oval start" in block.detailed_description

def test_answer_with_ordered_content_blocks():
    """
    Verifies that an answer preserves the exact chronological reading order:
    Text -> Visual -> Text (e.g. 4 lines of text, a figure, then 10 lines of text).
    """
    block1 = ContentBlock(type="text", text="The student introduces the circuit parameters:\n$R = 10k\\Omega$, $C = 1\\mu F$.")
    block2 = ContentBlock(
        type="visual",
        visual_type="circuit",
        exact_labels_written=["Vin", "R", "C", "Vout", "GND"],
        detailed_description="First-order passive RC low pass filter schematic."
    )
    block3 = ContentBlock(type="text", text="Below the circuit, the student continues:\n$$f_c = \\frac{1}{2\\pi RC} = 159.15\\text{ Hz}$$.")

    ans = Answer(
        question_number="2(a)",
        page_numbers=[1, 2],
        content_blocks=[block1, block2, block3],
        legibility_notes=None
    )

    assert len(ans.content_blocks) == 3
    assert ans.content_blocks[0].type == "text"
    assert ans.content_blocks[1].type == "visual"
    assert ans.content_blocks[2].type == "text"
    assert ans.has_visuals is True
    assert "circuit parameters" in ans.verbatim_text
    assert "159.15" in ans.verbatim_text

def test_incomplete_answer_and_verbatim_errors():
    """
    Verifies handling of answers that stop mid-sentence, contain fragments,
    or have repeated words and spelling mistakes.
    """
    incomplete_text = "The time complexity of this algorithm is because the the inner loop runs for and"
    ans = Answer(
        question_number="3",
        page_numbers=[2],
        content_blocks=[
            ContentBlock(type="text", text=incomplete_text)
        ],
        legibility_notes="Student ran out of time; sentence ends abruptly at 'and'"
    )

    assert len(ans.content_blocks) == 1
    assert ans.content_blocks[0].text.endswith("and")
    assert "the the" in ans.content_blocks[0].text
    assert ans.legibility_notes is not None

def test_empty_answer():
    """
    Verifies that an empty or unattempted response is represented gracefully.
    """
    ans = Answer(
        question_number="4",
        page_numbers=[3],
        content_blocks=[],
        legibility_notes="Question left completely blank by student"
    )
    assert len(ans.content_blocks) == 0
    assert ans.verbatim_text == ""
    assert ans.has_visuals is False

def test_legacy_format_backward_compatibility():
    """
    Tests that old JSON payloads with verbatim_text and visual_descriptions
    are seamlessly converted to ordered content_blocks.
    """
    vis = VisualDescription(
        visual_type="graph",
        exact_labels_written=["X-axis", "Y-axis"],
        detailed_description="Linear graph passing through origin."
    )
    ans = Answer(
        question_number="Q1",
        page_numbers=[1],
        verbatim_text="Legacy verbatim text with LaTeX $y = mx + c$",
        visual_descriptions=[vis],
        legibility_notes=None
    )

    assert len(ans.content_blocks) == 2
    assert ans.content_blocks[0].type == "text"
    assert "Legacy verbatim text" in ans.content_blocks[0].text
    assert ans.content_blocks[1].type == "visual"
    assert ans.content_blocks[1].visual_type == "graph"
    assert ans.has_visuals is True

def test_extraction_result_full_structure():
    data = {
        "student_metadata": {
            "name": "John Doe",
            "roll_number": "EE-101",
            "total_pages_processed": 2
        },
        "answers": [
            {
                "question_number": "1",
                "page_numbers": [1],
                "content_blocks": [
                    {
                        "type": "text",
                        "text": "Ohm's Law: $V = I \\times R$. Resistence is constant."
                    }
                ],
                "legibility_notes": None
            },
            {
                "question_number": "2(b)",
                "page_numbers": [1, 2],
                "content_blocks": [
                    {
                        "type": "text",
                        "text": "Explanation before diagram:"
                    },
                    {
                        "type": "visual",
                        "visual_type": "block diagram",
                        "exact_labels_written": ["Input", "Amp", "Output"],
                        "detailed_description": "Three rectangular blocks with right-pointing arrows."
                    },
                    {
                        "type": "text",
                        "text": "Explanation continuing after diagram: Output voltage is magnified."
                    }
                ],
                "legibility_notes": None
            }
        ]
    }
    result = ExtractionResult.model_validate(data)
    assert result.student_metadata.name == "John Doe"
    assert len(result.answers) == 2
    assert len(result.answers[1].content_blocks) == 3
    assert result.answers[1].content_blocks[1].type == "visual"
    assert result.answers[1].has_visuals is True
    assert result.answers[1].page_numbers == [1, 2]


def test_content_block_structured_table():
    from app.schemas import ContentBlock, TableRow
    from google.genai import _transformers

    block = ContentBlock(
        type="visual",
        visual_type="table",
        table_headers=["Function oriented design", "Object oriented design"],
        table_rows=[
            TableRow(cells=["Top-down decomposition", "Bottom-up approach"]),
            TableRow(cells=["DFD is used", "UML is used"]),
        ],
        detailed_description="2-column, 2-row comparison table.",
    )
    assert block.table_headers == ["Function oriented design", "Object oriented design"]
    assert len(block.table_rows) == 2
    assert block.table_rows[0].cells[1] == "Bottom-up approach"

    # Ensure Gemini SDK can still compile ExtractionResult schema cleanly
    compiled = _transformers.t_schema(None, ExtractionResult)
    assert compiled is not None


def test_content_block_strict_structured_table_and_backfill():
    from app.schemas import (
        ContentBlock,
        StructuredTable,
        StructuredTableRow,
        TableCell,
        TableCellSegment,
        TableColumn,
    )
    from google.genai import _transformers

    st = StructuredTable(
        table_id="table_1",
        page_number=1,
        table_title="Comparison of Design Approaches",
        column_count=3,
        row_count=2,
        columns=[
            TableColumn(column_index=0, column_id="col_0", header="Aspect"),
            TableColumn(column_index=1, column_id="col_1", header="Function Oriented"),
            TableColumn(column_index=2, column_id="col_2", header="Object Oriented"),
        ],
        rows=[
            StructuredTableRow(
                row_index=0,
                cells=[
                    TableCell(
                        column_index=0,
                        column_id="col_0",
                        text="State Management",
                        lines=["State", "Management"],
                        segments=[TableCellSegment(segment_type="heading", text="State Management")],
                    ),
                    TableCell(
                        column_index=1,
                        column_id="col_1",
                        text="Centralized\nShared among functions",
                        lines=["Centralized", "Shared among functions"],
                        segments=[
                            TableCellSegment(segment_type="heading", text="Centralized"),
                            TableCellSegment(segment_type="description", text="Shared among functions"),
                        ],
                        bounding_box=[120, 200, 190, 450],
                        ocr_confidence=0.94,
                    ),
                    TableCell(
                        column_index=2,
                        column_id="col_2",
                        text="",
                        lines=[],
                        uncertain=False,
                    ),
                ],
            ),
            StructuredTableRow(
                row_index=1,
                cells=[
                    TableCell(column_index=0, column_id="col_0", text="Tools"),
                    TableCell(column_index=1, column_id="col_1", text="DFD is [illegible]", uncertain=True),
                    TableCell(column_index=2, column_id="col_2", text="UML", col_span=1),
                ],
            ),
        ],
    )

    block = ContentBlock(
        type="visual",
        visual_type="table",
        structured_table=st,
        detailed_description="3-column, 2-row comparison table.",
    )
    # Validator automatically backfills table_headers and table_rows
    assert block.table_headers == ["Aspect", "Function Oriented", "Object Oriented"]
    assert len(block.table_rows) == 2
    assert block.table_rows[0].cells == ["State Management", "Centralized\nShared among functions", ""]
    assert block.structured_table.rows[1].cells[1].uncertain is True

    # Verify Gemini structured output schema compiles with nested StructuredTable
    compiled = _transformers.t_schema(None, ExtractionResult)
    assert compiled is not None


def test_content_block_structured_diagram_and_logical_points():
    from app.schemas import (
        ContentBlock,
        DiagramComponent,
        DiagramConnection,
        LogicalPointRow,
        LogicalTableCell,
        StructuredDiagram,
        StructuredTable,
        TableColumn,
    )
    from google.genai import _transformers

    st = StructuredTable(
        table_id="q1_table_1",
        page_number=1,
        table_title="Comparison",
        visual_type="comparison_table",
        column_count=2,
        row_count=4,
        columns=[
            TableColumn(column_index=0, column_id="col_1", header="Function oriented design"),
            TableColumn(column_index=1, column_id="col_2", header="Object oriented design"),
        ],
        logical_points=[
            LogicalPointRow(
                point_id=1,
                cells=[
                    LogicalTableCell(column_index=0, column_id="col_1", text="Top-down decomposition"),
                    LogicalTableCell(column_index=1, column_id="col_2", text="Bottom-up approach"),
                ],
            ),
            LogicalPointRow(
                point_id=2,
                cells=[
                    LogicalTableCell(column_index=0, column_id="col_1", text="DFD is used"),
                    LogicalTableCell(column_index=1, column_id="col_2", text="UML is used"),
                ],
            ),
        ],
    )
    tbl_block = ContentBlock(type="visual", visual_type="table", structured_table=st)
    # logical_points take priority when backfilling table_rows
    assert len(tbl_block.table_rows) == 2
    assert tbl_block.table_rows[1].cells == ["DFD is used", "UML is used"]

    sd = StructuredDiagram(
        visual_type="block_diagram",
        visual_description="JVM architecture with Class Loader above Memory Area and Execution Engine below.",
        components=[
            DiagramComponent(id="c1", label="class loader", position="top"),
            DiagramComponent(id="c2", label="memory area", position="middle"),
            DiagramComponent(id="c3", label="Native medium stack", position="inside", container_id="c2"),
        ],
        connections=[
            DiagramConnection(source="c1", target="c2", direction="bidirectional", orientation="vertical"),
        ],
        uncertain_elements=[],
    )
    diag_block = ContentBlock(type="visual", visual_type="block_diagram", structured_diagram=sd)
    assert diag_block.exact_labels_written == ["class loader", "memory area", "Native medium stack"]
    assert "JVM architecture" in diag_block.detailed_description

    compiled = _transformers.t_schema(None, ExtractionResult)
    assert compiled is not None
