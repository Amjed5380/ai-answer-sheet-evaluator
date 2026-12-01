# AI Answer Sheet Evaluator — Phase 1: Verbatim Answer Sheet Digitization

A complete, functional, modular web application and CLI system designed to digitize scanned student answer-sheet PDFs using Google Gemini API in a **single model pass**.

Phase 1 is strictly a **forensic transcription and digitization engine**, not an academic grading system. It captures everything the student wrote or drew word-for-word and shape-for-shape into structured, schema-validated JSON without grading, awarding marks, correcting mistakes, or rewriting answers.

---

## Architecture Overview

```text
ai-answer-sheet-evaluator/
│
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI application & lifespan
│   │   ├── schemas.py                 # Strict Pydantic models (ExtractionResult, Answer, etc.)
│   │   ├── config.py                  # Dotenv settings & directory config
│   │   ├── cli.py                     # CLI tool for single-pass PDF extraction
│   │   │
│   │   ├── api/
│   │   │   └── extraction_routes.py   # POST /api/extract, GET /api/health, GET /api/results
│   │   │
│   │   ├── services/
│   │   │   ├── gemini_service.py      # Official Google GenAI SDK single-pass engine
│   │   │   ├── extraction_service.py  # Validation, extraction orchestration, local JSON storage
│   │   │   ├── langchain_service.py   # LangChain prompt composition & parser pipeline
│   │   │   └── pdf_service.py         # PDF byte validation, header check, page counting
│   │   │
│   │   ├── prompts/
│   │   │   └── extraction_prompt.py   # Verbatim forensic system instruction & rules
│   │   │
│   │   └── utils/
│   │       ├── retry.py               # Exponential backoff retry for 429 & transient errors
│   │       └── logging_config.py      # Sanitized metrics logger (no sensitive answers/keys)
│   │
│   ├── tests/
│   │   ├── test_schemas.py            # Pydantic schema validation tests
│   │   ├── test_extraction.py         # PDF validation, retry logic, LangChain parser tests
│   │   ├── test_api_routes.py         # FastAPI endpoints integration tests
│   │   ├── test_cli.py                # CLI output and error tests
│   │   └── run_tests.py               # Standalone test runner
│   │
│   ├── .env.example
│   ├── requirements.txt
│   └── README.md
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── PDFUploader.jsx        # Drag-and-drop & click PDF uploader with size check
│   │   │   ├── PDFViewer.jsx          # Interactive PDF preview with zoom & fullscreen
│   │   │   ├── ExtractionResults.jsx  # Question cards list & filter toolbar
│   │   │   ├── QuestionCard.jsx       # Card displaying verbatim text, KaTeX math, visuals
│   │   │   ├── JSONViewer.jsx         # Formatted JSON viewer with Copy & Download
│   │   │   ├── ProcessingStatus.jsx   # Academic spinner & single-pass status indicator
│   │   │   └── TokenUsage.jsx         # Model, time, and token metrics bar
│   │   │
│   │   ├── pages/
│   │   │   └── Home.jsx               # Side-by-side review workspace (PDF & Results)
│   │   │
│   │   ├── services/
│   │   │   └── extractionApi.js       # Frontend API client
│   │   │
│   │   ├── styles/
│   │   │   └── main.css               # Academic theme (white background, burgundy accents)
│   │   │
│   │   ├── App.jsx
│   │   └── main.jsx
│   │
│   ├── package.json
│   ├── vite.config.js
│   └── index.html
│
├── extracted_results/                 # Saved extraction JSON files with timestamp names
├── scripts/
│   └── create_sample_answersheet.py   # Realistic 3-page test PDF generator
├── sample_answersheet.pdf             # Generated sample student answer sheet
├── .env.example
├── .gitignore
└── README.md
```

---

## Key Capabilities & Constraints

### 1. Single-Pass PDF Processing
- The user uploads one scanned student answer-sheet PDF.
- The entire multi-page PDF is submitted to Gemini in **one single model request**.
- **Strictly avoided**:
  - No splitting the PDF into individual pages.
  - No local conversion of PDF pages into images.
  - No local OCR.
  - No local figure cropping.
  - No separate per-page Gemini calls.

### 2. Dual Upload Strategy
- **PDFs < 20 MB**: Inline PDF bytes via `google.genai.types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")`.
- **PDFs ≥ 20 MB**: Uploaded via `client.files.upload()`, referenced in the model call, and automatically deleted in a `finally` block to prevent unnecessary cloud retention of student answer sheets.

### 3. Forensic Verbatim Transcription
Gemini acts strictly as a forensic exam-sheet transcriber:
- Copies handwriting word-for-word and character-for-character.
- Preserves spelling mistakes, grammar mistakes, and math errors.
- Transcribes math equations in standard LaTeX notation (`$...$` and `$$...$$`).
- Transcribes readable crossed-out words as `[struck: ...]`.
- Transcribes unreadable handwriting as `[illegible]`.
- Identifies continuation answers across multiple pages.
- **Strictly prohibits**: Grading, assigning marks, scoring, or correcting answers.

### 4. Objective Visual Extraction & Ordered Content Blocks
Answers preserve the exact top-to-bottom reading order on the page using sequential **`content_blocks`**:
- If a student writes preliminary text, draws a diagram/figure, and continues with more explanation below it, the extraction represents this as 3 ordered blocks: `text` -> `visual` -> `text`.
- For visual blocks:
  - `type`: `"visual"`
  - `visual_type`: e.g., "flowchart", "circuit", "table", "block diagram", "graph", "sketch"
  - `exact_labels_written`: Every label, variable, pin, value, or unit written by the student.
  - `detailed_description`: Objective description of shapes, arrows, directions, axes, connections, and layout.
- For text blocks:
  - `type`: `"text"`
  - `text`: Verbatim text with errors, LaTeX math, `[struck: ...]`, and `[illegible]`. Incomplete sentences and fragments are preserved exactly as written without completing or interpreting them.

### 5. Pydantic Output Schema
- `StudentMetadata`: `name`, `roll_number`, `total_pages_processed`
- `ContentBlock`: `type` ("text" | "visual"), `text`, `visual_type`, `exact_labels_written`, `detailed_description`
- `Answer`: `question_number`, `page_numbers`, `content_blocks`, `legibility_notes`
- `ExtractionResult`: `student_metadata`, `answers`

---

## Quickstart Guide

### 1. Database Setup

The backend supports PostgreSQL and comes with an automatic SQLite fallback for rapid local testing without external dependencies.

#### Option A: SQLite Fallback (Zero Setup — Recommended for immediate testing)
No database installation or Docker is required. The default `.env` uses:
```env
DATABASE_URL=sqlite:///./app.db
```
The database file `app.db` and all tables are created automatically on startup.

#### Option B: Docker PostgreSQL (Single container)
If Docker Desktop is installed, start the PostgreSQL container:
```bash
docker compose up -d
```
Update your `.env` to:
```env
DATABASE_URL=postgresql+psycopg2://postgres:postgres@localhost:5432/answer_evaluator
```

#### Option C: Locally Installed PostgreSQL
If you have PostgreSQL installed locally on your computer:
1. Open `psql` or pgAdmin and create the database:
   ```sql
   CREATE DATABASE answer_evaluator;
   ```
2. Update `.env` with your username and password:
   ```env
   DATABASE_URL=postgresql+psycopg2://<username>:<password>@localhost:5432/answer_evaluator
   ```

#### Verify Database Setup
You can verify table creation, JSON column serialization, and model relationships at any time:
```bash
python backend/scripts/test_db.py
```

---

### 2. Configure Backend Environment

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Set your API keys and configuration in `.env`:

```env
# Phase 1: Gemini OCR & Digitization
GEMINI_API_KEY=AIzaSy...your_gemini_api_key...
GEMINI_MODEL=gemini-3.5-flash-lite

# Phase 2: OpenRouter Models
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b:free
EMBEDDING_DIM=2048

# Evaluator and Chat LLM IDs (choose your preferred models from OpenRouter)
LLM_MODEL=
CHAT_MODEL=

# Database & Storage
DATABASE_URL=sqlite:///./app.db
STORAGE_DIR=./storage
CHROMA_DIR=./chroma_data
```

> **Note**: `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`. If this model is not available for your API account tier, set `GEMINI_MODEL=gemini-2.5-flash` or `gemini-2.0-flash` or `gemini-1.5-flash`.

---

### 3. Start the Backend

```bash
cd backend
python -m uvicorn app.main:app --reload --port 8000
```

The backend starts at `http://localhost:8000`.
- API Health: `http://localhost:8000/api/health`
- Interactive Swagger Docs: `http://localhost:8000/docs`

---

### 3. Start the Frontend

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

### 4. CLI Usage

Extract any answer sheet directly from the command line:

```bash
# From repository root
python backend/app/cli.py extract "sample_answersheet.pdf"

# Or from backend directory
cd backend
python -m app.cli extract "../sample_answersheet.pdf"
```

The CLI prints:
- Document validation and single-pass transmission status
- Model used and execution time
- Token usage (input, output, total tokens)
- Full structured JSON output
- Question summary (question numbers, pages, word counts, visuals)
- Path to the saved JSON file in `extracted_results/`

---

### 5. Generate Test Answer Sheet PDF

A realistic 3-page test PDF with handwriting-style math, spelling errors, struck text, a binary search tree, a flowchart, an RC filter circuit, and an operation complexity table is included (`sample_answersheet.pdf`). You can re-generate it at any time:

```bash
python scripts/create_sample_answersheet.py
```

---

### 6. Run Unit & Integration Tests

```bash
cd backend
python -m pytest tests/ -v
```

All 22 tests verify:
- Strict Pydantic schema validation & extra-field rejection
- PDF header magic bytes and page count validation
- Transient error backoff retry logic
- LangChain prompt formatting and parser pipelines
- FastAPI endpoints (`/api/health`, `/api/extract`, `/api/results`)
- CLI extraction execution and summary reporting

---

## Frontend Workspace Features

- **Side-by-Side Review Workspace**:
  - **Left Panel**: Original student answer sheet PDF preview with zoom in/out/fit and fullscreen view.
  - **Right Panel**: Extracted question cards with LaTeX math typesetting (KaTeX), struck text tags (`[struck: ...]`), illegibility warnings (`[illegible]`), and visual description sections.
- **Structured JSON Tab**:
  - Live preview of validated JSON.
  - One-click **Copy JSON** to clipboard.
  - One-click **Download JSON** file for Phase 2 evaluation.
- **Search & Filter**:
  - Filter extracted questions by number or keyword.
- **Token & Performance Strip**:
  - Displays processing duration, model name, input/output/total tokens, and detected student metadata.
