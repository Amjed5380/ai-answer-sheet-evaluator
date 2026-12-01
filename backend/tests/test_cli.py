import io
import sys
import json
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path
from app.cli import run_extraction_cli
from app.schemas import ExtractionResponse, ExtractionResult, StudentMetadata, Answer, VisualDescription, ContentBlock, TokenUsage

def test_cli_execution_success(tmp_path, monkeypatch, capsys):
    # Create dummy PDF
    import pypdf
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=100, height=100)
    pdf_path = tmp_path / "student_exam.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    # Mock ExtractionService
    dummy_extraction = ExtractionResult(
        student_metadata=StudentMetadata(name="Charlie", roll_number="CS-007", total_pages_processed=1),
        answers=[
            Answer(
                question_number="1(a)",
                page_numbers=[1],
                content_blocks=[
                    ContentBlock(type="text", text="Sample text answer $E=mc^2$"),
                    ContentBlock(
                        type="visual",
                        visual_type="flowchart",
                        exact_labels_written=["Start", "End"],
                        detailed_description="Two oval nodes with an arrow"
                    )
                ],
                legibility_notes=None
            )
        ]
    )
    dummy_response = ExtractionResponse(
        success=True,
        model="gemini-test",
        processing_time_seconds=1.23,
        usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
        extraction=dummy_extraction,
        saved_file="20261124_student_exam.json"
    )

    with patch("app.cli.ExtractionService") as mock_service_class:
        mock_instance = MagicMock()
        mock_instance.process_pdf.return_value = dummy_response
        mock_service_class.return_value = mock_instance

        run_extraction_cli(str(pdf_path))

    captured = capsys.readouterr().out
    assert "EXTRACTION COMPLETE" in captured
    assert "gemini-test" in captured
    assert "1.23 seconds" in captured
    assert "Input: 100" in captured
    assert "Charlie" in captured
    assert "Question 1(a)" in captured
    assert "STRUCTURED EXTRACTION JSON" in captured
