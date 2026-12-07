# AI Answer Sheet Evaluator — Complete Team Study Guide & Implementation Reference

This document explains everything currently implemented in the **AI Answer Sheet Evaluator** repository: the problem it solves, system architecture, technologies used, how each backend and frontend module works, recent optimizations, API endpoints, database schema, and what remains planned next.

---

## 1. High-Level Overview & Current Project Status

The platform automates grading handwritten student answer sheets against teacher-uploaded marking schemes, answer keys, and lecture notes.

### What Is Implemented & Working Today
- **Phase 1 — Forensic Handwriting Digitization:** Single-pass PDF digitization via Google Gemini (`gemini-3.5-flash-lite`) preserving exact reading order, multi-column comparison tables, logical points, headings inside cells, and structured diagrams (components, containers, directional connections), with automatic targeted high-DPI page crop repair when validation detects broken tables or diagrams.
- **Authentication & RBAC:** Email/password registration and login using `bcrypt` hashing and signed JWT bearer tokens, enforcing teacher-only ownership guards on exam baskets, references, and answer sheets.
- **RAG Reference Ingestion & Tabular Rubric Parsing:** Teacher-uploaded marking schemes, answer keys, and lecture notes (`.pdf`, `.txt`, `.md`) are extracted (using PyMuPDF `find_tables()` for PDFs), structurally chunked per question, validated against declared exam totals (`Max. Marks`), embedded via OpenRouter embeddings with disk caching, and stored in ChromaDB (`reference_chunks`). Legacy unparsed scheme chunks are automatically re-indexed on evaluation.
- **Progressive Question-by-Question AI Evaluation:** Uses **NVIDIA Nemotron (`nvidia/nemotron-3.5-lightning:free`)** as the primary LLM and **Google Gemma (`google/gemma-4-31b-it:free`)** as the controlled fallback over OpenRouter. Streams structured question-wise lifecycle events over **Server-Sent Events (SSE)** directly into the Teacher Portal without exposing raw JSON fragments.
- **Deterministic Backend Scoring:** The LLM evaluates answer correctness per independent rubric category and `scoring_unit`, while Python deterministically deduplicates unit IDs, enforces `Any N` caps and official category/question maxima, computes final totals, and summarizes concise teacher-friendly feedback (`Full Marks`, `Partial Marks`, `Zero Marks`).
- **Teacher Portal UI:** React + Vite workspace featuring persistent background evaluation state across route transitions, live progressive question cards, side-by-side Digitized Text / Scanned PDF / Raw JSON views, category-level rubric tables, and collapsible Technical Diagnostics.

### Prepared in Schema / Config for Future Steps
- SQLAlchemy tables `TeacherOverride`, `SimilarityFlag`, and `ChatMessage` already exist in `backend/app/models.py`, and student answers are indexed into ChromaDB (`student_answers`).
- The Student Portal view in `frontend/src/App.jsx` currently displays an account status screen noting that student-facing grade review, copy-detection UI, and grounded RAG chat APIs are reserved for upcoming milestones.

---

## 2. Technology Stack

### Backend (`backend/requirements.txt`)
| Technology | Purpose in This Project | Where Used |
|---|---|---|
| **Python 3.10+ & FastAPI (`>=0.110.0`)** | Async-ready REST & SSE streaming API framework | `backend/app/main.py`, `backend/app/api/*.py` |
| **Uvicorn (`>=0.28.0`)** | ASGI server for local development & API serving | `python -m uvicorn app.main:app` |
| **Pydantic v2 & `pydantic-settings`** | Typed request/response validation, JSON schemas, `.env` loading | `backend/app/config.py`, `backend/app/schemas.py` |
| **SQLAlchemy 2.0 & `psycopg2-binary`** | ORM & PostgreSQL persistence (Supabase PostgreSQL, `JSONType` / JSONB) | `backend/app/database.py`, `backend/app/models.py` |
| **PyJWT & `bcrypt`** | Stateless JWT auth tokens & salted password hashing | `backend/app/services/auth_service.py` |
| **Google GenAI SDK (`google-genai>=2.18.0`)** | Phase 1 handwritten PDF & image structured extraction (`gemini-3.5-flash-lite`) | `backend/app/services/gemini_service.py` |
| **LangChain (`langchain`, `langchain-core`, `langchain-google-genai`)** | Output parsing / structured pipeline support | `backend/app/services/langchain_service.py` |
| **OpenAI Python SDK (`openai>=1.90.0`)** | OpenRouter-compatible chat completions (streaming/non-streaming) & embeddings | `backend/app/services/llm_provider.py`, `backend/app/services/embedding_provider.py` |
| **ChromaDB (`chromadb>=1.5.0`)** | Persistent local vector store (`chroma_data/`) with metadata `$and` filters | `backend/app/services/vector_store.py` |
| **PyMuPDF (`pymupdf>=1.24.0`) & `pypdf`** | PDF validation, table extraction (`find_tables()`), and 280 DPI region rendering | `backend/app/services/pdf_service.py`, `backend/app/services/chunking_service.py` |
| **Pytest (`>=8.0.0`)** | Automated unit & API integration tests (95 tests) | `backend/tests/*.py` |

### Frontend (`frontend/package.json`)
| Technology | Purpose in This Project | Where Used |
|---|---|---|
| **React 18 (`18.3.1`)** | Component UI & Context state (`EvaluationProvider`) | `frontend/src/App.jsx`, `frontend/src/pages/*.jsx` |
| **Vite 6 (`6.1.0`)** | Fast dev server & production bundler | `frontend/package.json` |
| **Tailwind CSS v4 (`@tailwindcss/vite`)** | Utility-first styling (`#800020` academic maroon theme) | `frontend/src/styles/main.css` |
| **Lucide React (`0.475.0`)** | Crisp UI icons | Components & pages |
| **KaTeX (`0.16.11`)** | Mathematical expression rendering in digitized answers | `frontend/src/components/` |
| **Native Fetch `ReadableStream`** | Incremental SSE frame parser for POST `/evaluate/stream` | `frontend/src/services/api.js` |

### AI Models Configuration (`.env`)
- **Digitization VLM (`GEMINI_MODEL`):** `gemini-3.5-flash-lite`
- **RAG Embedding (`EMBEDDING_MODEL`):** `nvidia/nemotron-3.5-embed-1b:free` (`EMBEDDING_DIM=2048`)
- **Primary Evaluation & Chat LLM (`LLM_MODEL`, `CHAT_MODEL`):** `nvidia/nemotron-3.5-lightning:free`
- **Fallback Evaluation LLM (`LLM_FALLBACK_MODEL`):** `google/gemma-4-31b-it:free`
- **Resilience Controls:** `LLM_FALLBACK_ENABLED=True`, `LLM_TIMEOUT_SECONDS=90.0`, `LLM_MAX_RETRIES=2`

---

## 3. End-to-End System Flow

```mermaid
flowchart TD
    Teacher["Teacher (React UI)"] -->|1. Upload Marking Scheme / Key / Notes| RefAPI["POST /api/baskets/{id}/references"]
    RefAPI --> Chunk["chunking_service.py (PyMuPDF find_tables + Rubric Parser)"]
    Chunk --> Embed["EmbeddingProvider (Nemotron Embed 1B + SHA-256 Cache)"]
    Embed --> Chroma[("ChromaDB: reference_chunks")]

    Teacher -->|2. Upload Student PDF| SheetAPI["POST /api/baskets/{id}/sheets"]
    SheetAPI --> Storage[("Local Storage + PostgreSQL AnswerSheet")]

    Teacher -->|3. Click Evaluate (SSE)| EvalSSE["POST /api/sheets/{id}/evaluate/stream"]
    EvalSSE -->|If not digitized| Phase1["ExtractionService + Gemini VLM + Targeted Crop Repair"]
    Phase1 --> DB1[("Save extracted_data JSON")]

    EvalSSE -->|Retrieve & Auto-Heal Rubric| Chroma
    EvalSSE -->|Question-by-Question Loop| LLM["LLMProvider: Nemotron Primary -> Gemma Fallback"]
    LLM -->|Validated JSON per Question| Calc["Deterministic Backend Scoring & Caps"]
    Calc -->|SSE: question_completed + feedback| Teacher
    Calc -->|Atomic Commit + Index Answers| DB2[("PostgreSQL Evaluation + Chroma student_answers")]
    EvalSSE -->|SSE: evaluation_completed| Teacher
```

---

## 4. Deep Dive Into Each Module

### A. Phase 1 — Handwritten Answer Sheet Digitization
1. **PDF Validation (`backend/app/services/pdf_service.py`):** Verifies `%PDF-` magic header, size limits (`MAX_PDF_SIZE_MB=50`), page readability, and renders specific pages/bounding boxes at `280 DPI` when repair is needed.
2. **Compact Whole-PDF Extraction (`gemini_service.py` + `extraction_prompt.py`):** Sends the PDF once to Gemini requesting `CompactExtractionResult` to avoid schema bloat, preserving verbatim text, `[struck: ...]` crossed-out words, `[illegible]` markers, tables, and diagrams.
3. **Deterministic Normalization & Repair (`extraction_validator.py` & `extraction_service.py`):**
   - Converts `CompactExtractionResult` to canonical `ExtractionResult`, expanding `TableRow` cells into `StructuredTable` rows/columns, splitting multi-line cells into `TableCellSegment` objects, and extracting `logical_points` (e.g., comparison tables where multiple points appear in aligned cells).
   - Normalizes diagram nodes, containers, and directional arrows (`one_way`, `bidirectional`, `undirected`).
   - Flags malformed tables (e.g., blank headers or collapsed multi-point comparison rows) or empty diagrams and runs up to `3` targeted cropped re-extractions (`CompactTableRepair` / `StructuredDiagram`) using high-res page crops instead of re-sending the entire PDF.

### B. RAG Pipeline & Generalized Rubric Parsing
1. **PDF Table-Aware Text Extraction (`chunking_service.py`):**
   - Older PDF extraction read flat lines (`page.get_text("text")`), breaking tabular schemes like `Q. No. | Value Points / Answer Key | Marks`.
   - `_format_pdf_page_with_tables()` uses PyMuPDF `page.find_tables()` to extract structured table rows into normalized `Question N [Max Marks: M]` blocks and extracts declared exam totals via `extract_exam_total_marks()` (e.g., `Max. Marks: 50`).
2. **Document Chunking Strategy:**
   - `marking_scheme` and `answer_key`: Chunked **structurally question-by-question** (`question_no`, `sub_question`, `max_marks`, `exam_total_marks` metadata).
   - `lecture_notes`: Split into **overlapping sliding-window chunks** for semantic similarity lookup.
3. **Generalized Rubric Structure Parser (`parse_rubric_structure`):**
   Deterministically parses rubric text without hardcoding subject names:
   - **Pattern A (Dual-Category Point Counts):** e.g., *"7 valid points on X and 7 valid points on Y (0.5 marks each)"* → produces 2 independent categories (`3.5` marks max each, `7 × 0.5` expected units each) so two-column comparison answers are graded **per side independently**, not merged per row.
   - **Pattern B (Lettered Sub-Items):** e.g., `a) Class – 1 mark`, `b) Object – 1 mark`, or `a) JIT Compiler (5)` → separate category per subpart.
   - **Pattern C (`Any N` Caps):** e.g., *"Any 6 features – 1 mark each"* → sets `expected_units=6`, enforcing the cap in backend Python even if a student writes 8 points.
   - **Pattern D (Section Totals):** e.g., `Diagram – 4 marks`, `Explanation – 7 marks` → separate categories summing to `11.0`.
4. **Vector Storage & Caching (`embedding_provider.py`, `vector_store.py`):**
   - `EmbeddingProvider` batches calls to `nvidia/nemotron-3.5-embed-1b:free`, validates vector length (`2048`), retries `429`/`5xx`, and caches SHA-256 hashes locally in `storage/cache/embeddings_cache.json`.
   - `EvaluationService._heal_stale_reference_chunks()` automatically detects legacy `'general'`-only reference chunks (`max_marks=0.0`) on evaluation and re-chunks the stored file into ChromaDB.
   - `validate_exam_rubric_totals()` compares the sum of extracted question maxima against declared `Max. Marks` and surfaces a warning if they diverge.

### C. LLM Provider, Latency Optimization & Fallback Policy
Located in `backend/app/services/llm_provider.py`:
- **Model Priority:** Configured via `.env` (`LLM_MODEL` → Nemotron primary, `LLM_FALLBACK_MODEL` → Gemma fallback) and kept reusable via a cached `OpenAI` HTTP client (`base_url="https://openrouter.ai/api/v1"`).
- **Hidden Reasoning Disabled for Speed:** Passes `extra_body={"reasoning": {"enabled": False}}`. Direct OpenRouter benchmarks showed switching from `{"effort": "minimal", "exclude": True}` to `{"enabled": False}` cut Nemotron time-to-first-content-token from `5.25s` to `0.61s` on short JSON prompts (and brought real Q1 grading down from `~54–75s` to `~10–12.5s`), because Nemotron no longer runs silent internal reasoning chains before starting JSON output.
- **Compact JSON Schema & Provider Compatibility:** Uses compact `separators=(",", ":")` schema instructions (~40% fewer schema boilerplate tokens). On `BadRequestError`, automatically retries without `extra_body` or degrades `response_format={"type": "json_object"}` into `"prompt_json"` mode.
- **Self-Repair & Controlled Fallback Policy:**
  - **Fail-Fast (No Fallback):** HTTP `401`/`403` authentication/permission errors, `400` bad client input, empty prompts, or missing API keys.
  - **1-Turn Self-Repair:** Invalid JSON triggers one repair prompt on the same model before escalating.
  - **Fallback (`LLM_FALLBACK_ENABLED=True`):** HTTP `429` rate limits, `5xx` server errors, timeouts (`LLM_TIMEOUT_SECONDS=90.0`), connection errors, or repeated JSON validation errors switch automatically to `google/gemma-4-31b-it:free` with the exact same rubric and prompt.
  - **Full Auditability:** Records `primary_model`, `fallback_model`, `fallback_enabled`, `model_used`, `fallback_activated`, `fallback_reason`, `attempts`, `structured_output_mode`, `duration_seconds`, and `status` inside `Evaluation.evidence["model_audit"]`.

### D. Question-Wise Streaming & Deterministic Scoring (`evaluation_service.py`)
1. **Non-Blocking Preprocessing:**
   - Unattempted/blank questions are scored deterministically at `0.0` (zero LLM tokens).
   - When `lecture_notes` exceed `2` chunks, `ThreadPoolExecutor` prefetches question-specific RAG notes in parallel.
   - Prior `Evaluation` rows are preserved untouched during grading and replaced atomically only inside `_finalize_evaluations()` once all questions succeed; student-answer Chroma indexing also happens post-evaluation so Q1 starts immediately.
2. **Question-by-Question Progressive SSE Protocol (`evaluate_answer_sheet_stream`):**
   - `status` (`retrieving_rubric`, `digitizing`, `saving`)
   - `evaluation_started` (`total_questions`, `attempted_questions`, `official_exam_total`, `primary_model`, `fallback_model`, `rubric_warning`)
   - For each question in order:
     - `question_started`
     - `model_started` / `status` / `fallback` (with `emit_raw_deltas=False` so raw JSON fragments are never streamed to the UI)
     - `question_completed` + `question_feedback` (validated question grade, status, missing/incorrect points, and categories emitted immediately!)
   - `evaluation_completed` (with `total_awarded_marks`, `official_max_marks`, `percentage`, `question_summary`, and saved `sheet`)
   - `evaluation_failed` (preserves uploaded/digitized sheet and any prior evaluations on error)
3. **Deterministic Backend Arithmetic (`_normalize_and_score_question` & `_summarize_question_feedback`):**
   - Never trusts LLM totals blindly: deduplicates `scoring_unit_id`, fills missing `marks_available` from parsed rubric `marks_per_unit` / category allocation, enforces `expected_units` (`Any N`) caps, clamps category subtotals and question totals to official maxima, and generates crisp status & feedback:
     - **`Full Marks`:** Clears deductions/missing/incorrect lists so teachers see a clean `Full Marks` badge without noisy text.
     - **`Partial Marks`:** Lists concise `missing_points`, `incorrect_points`, and short actionable feedback (stripping false `"Full marks"` LLM phrases if backend clamped below max).
     - **`Zero Marks`:** Concisely states which rubric concepts were unaddressed or missing.

### E. Frontend Architecture (`frontend/src/`)
- **Global Persistent Evaluation Store (`services/evaluationStore.jsx`):** Wraps the Teacher Portal in `<EvaluationProvider>`, tracking `jobs[sheetId]` (`lifecyclePhase`, `model`, `fallbackActivated`, `completedCount`, `totalQuestions`, `runningAwarded`, `questionResults`, `diagnostics`) across `BasketDetail.jsx` ↔ `SheetResultView.jsx` navigation and preventing duplicate concurrent runs.
- **Progressive SSE Client (`services/api.js`):** Reads streamed `data: {...}\n\n` frames incrementally via `response.body.getReader()`.
- **Basket Workspace (`pages/BasketDetail.jsx`):** Shows `Evaluating` status badges, live `completedCount/totalQuestions` text, and keeps `View Sheet` / `View Results` clickable across all sheet statuses.
- **Evaluation Result View (`pages/SheetResultView.jsx`):**
  - Displays **Official Exam Max**, **Question Summary** bar (`Q1: X/Y`, ...), and side-by-side **Digitized Text** (`QuestionCard.jsx`), **Scanned PDF**, and **JSON** tabs.
  - Replaced the old raw JSON terminal box with a structured **Live AI Evaluation** panel showing lifecycle badges (`Waiting`, `Retrieving Rubric`, `Connecting to Model`, `Evaluating Question`, `Question Completed`, `Fallback Model Activated`, `Evaluation Completed`, `Evaluation Failed`), progress bar, completed question badges appearing one by one, and a collapsed **Technical Diagnostics** log.
  - Saved question cards show concise `Feedback` when marks are deducted and collapsible **Rubric Scoring Breakdown** tables per category/column.

---

## 5. Database Schema & Storage Layout

### PostgreSQL Tables (`backend/app/models.py`)
- `users`: `id`, `email`, `name`, `hashed_password`, `role` (`teacher` | `student`), `created_at`
- `baskets`: `id`, `name`, `subject`, `class_name`, `created_by` (FK → `users.id`)
- `reference_documents`: `id`, `basket_id`, `doc_type` (`answer_key` | `marking_scheme` | `lecture_notes`), `file_name`, `file_path`, `uploaded_at`
- `answer_sheets`: `id`, `basket_id`, `student_id`, `student_name`, `roll_number`, `pdf_path`, `extracted_data` (JSON), `status` (`uploaded` | `extracted` | `evaluated` | `reviewed`)
- `evaluations`: `id`, `answer_sheet_id`, `question_number`, `sub_question`, `max_marks`, `awarded_marks`, `step_breakdown` (JSON), `feedback`, `evidence` (JSON storing `categories`, `missing_points`, `incorrect_points`, `deduction_reasons`, `rubric_verification`, `model_audit`), `confidence`
- `teacher_overrides`, `similarity_flags`, `chat_messages`: Defined in SQLAlchemy schema for upcoming teacher review, copy-detection, and grounded student chat endpoints.

### Local Runtime Directories
- `storage/baskets/{basket_id}/references/...` & `storage/baskets/{basket_id}/sheets/...`: Uploaded PDF/text files
- `storage/cache/embeddings_cache.json`: Cached OpenRouter vector embeddings
- `chroma_data/`: Persistent ChromaDB (`reference_chunks` and `student_answers` collections)

---

## 6. REST & Streaming API Endpoints

| Group | Method & Path | Purpose |
|---|---|---|
| **Health & Quick Extract** | `GET /api/health` | Gemini configuration & health check |
| | `POST /api/extract` | Standalone Phase 1 PDF digitization (`Home.jsx` Quick Extractor) |
| **Auth** | `POST /api/auth/register` | Create `teacher` or `student` account, return JWT |
| | `POST /api/auth/login` | Authenticate & return JWT |
| | `GET /api/auth/me` | Return current user profile |
| | `GET /api/auth/students` | Teacher-only list of registered students |
| **Baskets & References** | `POST/GET/PATCH/DELETE /api/baskets...` | Teacher CRUD for exam baskets |
| | `POST/GET/DELETE /api/baskets/{id}/references...` | Upload, list, or delete marking schemes, answer keys & notes (indexes into ChromaDB) |
| **Sheets & Evaluation** | `POST/GET /api/baskets/{id}/sheets` | Upload & list student PDFs in a basket |
| | `GET /api/sheets/{id}`, `GET /api/sheets/{id}/pdf` | Sheet details + evaluations, raw PDF stream |
| | `POST /api/sheets/{id}/digitize` | Run Phase 1 Gemini extraction only |
| | `POST /api/sheets/{id}/evaluate` | Synchronous batch evaluation |
| | `POST /api/sheets/{id}/evaluate/stream` | **SSE live question-by-question streaming evaluation** |
| | `DELETE /api/sheets/{id}` | Remove sheet from PostgreSQL, storage, and ChromaDB |

---

## 7. Running & Testing Locally

```powershell
# 1. Backend API (from repo root or backend/)
cd backend
python -m uvicorn app.main:app --reload --port 8000

# 2. Frontend Dev Server (in a second terminal)
cd frontend
npm run dev

# 3. Run Backend Automated Test Suite (95 tests across extraction, RAG, auth, LLM & rubric evaluation)
pytest -v

# 4. Build Frontend Production Bundle
cd frontend
npm run build
```

> **Configuration Note:** Keep secrets (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `DATABASE_URL`, `JWT_SECRET`) exclusively in the root `.env` file (never commit `.env` to Git). Model IDs can be changed anytime in `.env` without touching application code.
