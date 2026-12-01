import sys
import os
import json
import argparse
from pathlib import Path

# Add backend directory to path if running directly
backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.config import settings
from app.services.extraction_service import ExtractionService
from app.services.pdf_service import PDFService, PDFValidationError
from app.utils.retry import GeminiExtractionError
from app.utils.logging_config import logger

def format_tokens(usage) -> str:
    if not usage:
        return "N/A"
    in_tok = usage.input_tokens if usage.input_tokens is not None else "N/A"
    out_tok = usage.output_tokens if usage.output_tokens is not None else "N/A"
    tot_tok = usage.total_tokens if usage.total_tokens is not None else "N/A"
    return f"Input: {in_tok} | Output: {out_tok} | Total: {tot_tok}"

def run_extraction_cli(pdf_path_str: str):
    """
    CLI command to extract answers from a PDF file using the shared ExtractionService.
    """
    pdf_path = Path(pdf_path_str)
    print("\n" + "=" * 65)
    print("  AI Answer Sheet Evaluator — Forensic Digitization CLI")
    print("=" * 65)
    print(f"Target PDF:       {pdf_path.resolve()}")
    print(f"Configured Model: {settings.GEMINI_MODEL}")
    print(f"Max PDF Limit:    {settings.MAX_PDF_SIZE_MB} MB")
    print("-" * 65)

    if not pdf_path.is_file():
        print(f"\n[ERROR] File not found: {pdf_path}")
        sys.exit(1)

    # Read PDF file
    try:
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
    except Exception as e:
        print(f"\n[ERROR] Could not read PDF file: {e}")
        sys.exit(1)

    service = ExtractionService()

    print("\n[INFO] Validating PDF and sending entire document to Gemini in a single pass...")
    try:
        response = service.process_pdf(pdf_bytes=pdf_bytes, filename=pdf_path.name)
        
        print("\n" + "=" * 65)
        print("  EXTRACTION COMPLETE (Single-Pass Gemini Response)")
        print("=" * 65)
        print(f"Status:          {'SUCCESS' if response.success else 'FAILED'}")
        print(f"Model Used:      {response.model}")
        print(f"Processing Time: {response.processing_time_seconds:.2f} seconds")
        print(f"Token Usage:     {format_tokens(response.usage)}")
        if response.saved_file:
            print(f"Saved Output:    {settings.OUTPUT_DIR / response.saved_file}")
        print("-" * 65)

        # Print structured JSON output
        json_output = json.dumps(response.extraction.model_dump(), indent=2, ensure_ascii=False)
        print("\n--- STRUCTURED EXTRACTION JSON ---")
        print(json_output)
        print("-" * 65)

        # Print brief question breakdown
        student_meta = response.extraction.student_metadata
        answers = response.extraction.answers
        print(f"\nExtracted {len(answers)} Question(s) | Student Name: {student_meta.name or 'N/A'} | Roll: {student_meta.roll_number or 'N/A'} | Pages: {student_meta.total_pages_processed}")
        for ans in answers:
            visual_blocks = [b for b in ans.content_blocks if b.type == "visual"]
            text_blocks = [b for b in ans.content_blocks if b.type == "text"]
            word_count = sum(len((b.text or "").split()) for b in text_blocks)
            visuals_info = f"({len(visual_blocks)} visual(s))" if visual_blocks else "(No visuals)"
            block_seq = " -> ".join(b.type for b in ans.content_blocks) if ans.content_blocks else "empty"
            print(f"  • Question {ans.question_number} [Pages: {', '.join(map(str, ans.page_numbers))}]: {len(ans.content_blocks)} block(s) [{block_seq}] | {word_count} words {visuals_info}")

        print("\n[SUCCESS] Extraction completed and saved successfully.\n")

    except PDFValidationError as e:
        print(f"\n[VALIDATION ERROR] {e}")
        sys.exit(1)
    except GeminiExtractionError as e:
        print(f"\n[GEMINI ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[UNEXPECTED ERROR] {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="AI Answer Sheet Evaluator — Phase 1 CLI: Single-pass forensic answer digitization."
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    extract_parser = subparsers.add_parser("extract", help="Extract answers from a PDF file")
    extract_parser.add_argument("pdf_path", type=str, help="Path to the scanned student answer sheet PDF")

    args = parser.parse_args()

    if args.command == "extract":
        run_extraction_cli(args.pdf_path)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
