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
