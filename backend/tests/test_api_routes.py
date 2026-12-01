import io
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock
from app.main import app
from app.services.extraction_service import ExtractionService
from app.schemas import ExtractionResponse, ExtractionResult, StudentMetadata, Answer, TokenUsage

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model" in data
    assert "gemini_configured" in data
    assert "max_pdf_size_mb" in data

def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "docs" in data

def test_extract_rejects_non_pdf():
    files = {"file": ("test.txt", b"plain text content", "text/plain")}
    response = client.post("/api/extract", files=files)
    assert response.status_code == 400
    assert "not a PDF" in response.json()["detail"]

def test_extract_endpoint_success(monkeypatch):
    # Mock ExtractionService
    dummy_extraction = ExtractionResult(
        student_metadata=StudentMetadata(name="Bob", roll_number="123", total_pages_processed=1),
        answers=[
            Answer(
                question_number="1",
                page_numbers=[1],
                verbatim_text="Test answer",
                has_visuals=False,
                visual_descriptions=[],
                legibility_notes=None
            )
        ]
    )
    mock_resp = ExtractionResponse(
        success=True,
        model="gemini-mock",
        processing_time_seconds=0.5,
        usage=TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30),
        extraction=dummy_extraction,
        saved_file="mock_result.json"
    )

    monkeypatch.setattr(
        "app.api.extraction_routes.extraction_service.process_pdf",
        lambda pdf_bytes, filename: mock_resp
    )

    # Valid dummy PDF
    import pypdf
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=100, height=100)
    stream = io.BytesIO()
    writer.write(stream)
    pdf_bytes = stream.getvalue()

    files = {"file": ("student_answers.pdf", pdf_bytes, "application/pdf")}
    response = client.post("/api/extract", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["model"] == "gemini-mock"
    assert len(data["extraction"]["answers"]) == 1
    assert data["extraction"]["answers"][0]["question_number"] == "1"

def test_list_and_download_saved_results(tmp_path, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "OUTPUT_DIR", tmp_path)

    # Create dummy result file in tmp_path
    sample_file = tmp_path / "20261124_test_result.json"
    sample_file.write_text('{"status": "ok"}', encoding="utf-8")

    list_resp = client.get("/api/results")
    assert list_resp.status_code == 200
    files = list_resp.json()
    assert len(files) == 1
    assert files[0]["filename"] == "20261124_test_result.json"

    # Download it
    dl_resp = client.get(f"/api/results/{sample_file.name}")
    assert dl_resp.status_code == 200
    assert dl_resp.json() == {"status": "ok"}
