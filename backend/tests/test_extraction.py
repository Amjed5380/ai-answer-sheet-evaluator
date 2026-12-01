import io
import pytest
import pypdf
from unittest.mock import MagicMock
from app.schemas import ExtractionResult, StudentMetadata, Answer, VisualDescription, TokenUsage
from app.services.pdf_service import PDFService, PDFValidationError
from app.services.extraction_service import ExtractionService
from app.services.gemini_service import GeminiService
from app.services.langchain_service import LangChainExtractionPipeline
from app.utils.retry import is_retryable_exception, execute_with_retry

def create_dummy_pdf(num_pages: int = 1) -> bytes:
    """Helper to generate a valid minimal in-memory PDF using pypdf."""
    writer = pypdf.PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    stream = io.BytesIO()
    writer.write(stream)
    return stream.getvalue()

def test_pdf_service_valid():
    pdf_bytes = create_dummy_pdf(2)
    meta = PDFService.validate_pdf_bytes(pdf_bytes, filename="test_answersheet.pdf")
    assert meta["filename"] == "test_answersheet.pdf"
    assert meta["page_count"] == 2
    assert meta["size_bytes"] > 0

def test_pdf_service_empty_bytes():
    with pytest.raises(PDFValidationError, match="empty"):
        PDFService.validate_pdf_bytes(b"", "empty.pdf")

def test_pdf_service_invalid_header():
    with pytest.raises(PDFValidationError, match="valid PDF header"):
        PDFService.validate_pdf_bytes(b"NOT_A_PDF_FILE_HEADER", "bad.pdf")

def test_retry_transient_error_detection():
    assert is_retryable_exception(Exception("429 RESOURCE_EXHAUSTED: quota exceeded")) is True
    assert is_retryable_exception(Exception("503 Service Unavailable")) is True
    assert is_retryable_exception(Exception("Connection timed out")) is True
    assert is_retryable_exception(Exception("Invalid API Key")) is False
    assert is_retryable_exception(ValueError("Invalid schema")) is False

def test_execute_with_retry_succeeds_on_second_attempt():
    calls = 0
    def flaky_func():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise Exception("429 Resource Exhausted temporarily")
        return "success"
    
    result, retries = execute_with_retry(flaky_func, "Test Flaky")
    assert result == "success"
    assert retries == 1
    assert calls == 2

def test_langchain_pipeline_prompt_and_parser():
    pipeline = LangChainExtractionPipeline()
    prompt_str = pipeline.compose_full_prompt("exam_sheet.pdf")
    assert "exam_sheet.pdf" in prompt_str
    assert "STRICT RULES" in prompt_str
    assert "question_number" in pipeline.get_format_instructions()

    # Test parser with valid JSON
    sample_json = """
    {
      "student_metadata": {
        "name": "Jane Doe",
        "roll_number": "CS-99",
        "total_pages_processed": 1
      },
      "answers": [
        {
          "question_number": "1(a)",
          "page_numbers": [1],
          "verbatim_text": "Definition of momentum: $p = m \\\\times v$.",
          "has_visuals": false,
          "visual_descriptions": [],
          "legibility_notes": null
        }
      ]
    }
    """
    parsed = pipeline.parse_with_langchain(sample_json)
    assert isinstance(parsed, ExtractionResult)
    assert parsed.student_metadata.name == "Jane Doe"
    assert len(parsed.answers) == 1
    assert parsed.answers[0].question_number == "1(a)"

def test_extraction_service_with_mocked_gemini(tmp_path, monkeypatch):
    # Setup mock Gemini service
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.model_name = "gemini-test-model"
    mock_gemini.is_configured.return_value = True

    dummy_result = ExtractionResult(
        student_metadata=StudentMetadata(name="Student A", roll_number="101", total_pages_processed=1),
        answers=[
            Answer(
                question_number="1",
                page_numbers=[1],
                verbatim_text="Sample text answer",
                has_visuals=False,
                visual_descriptions=[],
                legibility_notes=None
            )
        ]
    )
    mock_usage = TokenUsage(input_tokens=150, output_tokens=80, total_tokens=230)
    mock_gemini.extract_from_pdf_bytes.return_value = (dummy_result, mock_usage, 1.45, 0)

    # Patch settings OUTPUT_DIR to temp directory
    from app.config import settings
    monkeypatch.setattr(settings, "OUTPUT_DIR", tmp_path)

    service = ExtractionService(gemini_service=mock_gemini)
    pdf_bytes = create_dummy_pdf(1)
    response = service.process_pdf(pdf_bytes=pdf_bytes, filename="mock_answer.pdf")

    assert response.success is True
    assert response.model == "gemini-test-model"
    assert response.usage.total_tokens == 230
    assert len(response.extraction.answers) == 1
    assert response.saved_file is not None

    # Check file was saved in tmp_path
    saved_file = tmp_path / response.saved_file
    assert saved_file.exists()
