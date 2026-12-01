# AI Answer Sheet Evaluator — From-Zero Setup Guide (Windows)

This guide takes you step-by-step from an empty Windows machine to a fully running instance of the **AI Answer Sheet Evaluator**.

---

## 1. Prerequisites & Tool Versions

| Software | Minimum Version | Tested Version | Purpose | Required / Optional |
| :--- | :--- | :--- | :--- | :--- |
| **Windows OS** | Windows 10 | Windows 11 | Host operating system | **Required** |
| **Python** | 3.10 | 3.10.0 | Backend runtime | **Required** |
| **Node.js** | 18.0 | 22.13.0 | Frontend build tool | **Required** (for Web UI) |
| **npm** | 9.0 | 10.9.2 | Node package manager | **Required** (bundled with Node) |
| **Docker Desktop** | 4.x | N/A | Running PostgreSQL in container | **Optional** (SQLite works by default) |
| **PostgreSQL** | 14.x | 16.x | Relational production DB | **Optional** (SQLite works by default) |

---

## 2. Setting Up Python Virtual Environment

It is best practice to install dependencies inside an isolated virtual environment (`.venv`) so they do not conflict with other Python projects on your machine.

### Option A: In Windows PowerShell

```powershell
# Navigate to the project root
cd "E:\DATA\college\project\AI answer-sheet evaluator"

# Create virtual environment named .venv
python -m venv .venv

# If you get an execution policy error in PowerShell, allow local scripts:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1
```

*(You will see `(.venv)` appear in front of your command prompt.)*

### Option B: In Windows Command Prompt (`cmd`)

```cmd
cd /d "E:\DATA\college\project\AI answer-sheet evaluator"
python -m venv .venv
.\.venv\Scripts\activate.bat
```

---

## 3. Installing Dependencies

Run these commands with your virtual environment active:

### 1. Install Backend Python Packages
```bash
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### 2. Install Frontend Node Packages
```bash
cd frontend
npm install
cd ..
```

---

## 4. Environment Configuration (`.env`)

In the project root, copy the template `.env.example` into `.env`:

```bash
# In PowerShell:
Copy-Item .env.example .env

# Or in Command Prompt:
copy .env.example .env
```

Open `.env` in VS Code, Notepad, or your favorite editor. Here is what every variable means:

```env
# ==========================================
# 1. Database Configuration
# ==========================================
# Default: SQLite (creates a single file app.db in your project root)
DATABASE_URL=sqlite:///./app.db

# If using Docker PostgreSQL:
# DATABASE_URL=postgresql+psycopg2://postgres:postgres@localhost:5432/answer_evaluator

# ==========================================
# 2. Phase 1: Gemini OCR & Digitization
# ==========================================
# Get your free key at: https://aistudio.google.com/app/apikey
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
MAX_PDF_SIZE_MB=50
GEMINI_MAX_RETRIES=5
GEMINI_RETRY_BASE_DELAY=2.0
REQUEST_DELAY_SECONDS=0.0
LOG_LEVEL=INFO

# ==========================================
# 3. Phase 2: OpenRouter Models
# ==========================================
# Get your free key at: https://openrouter.ai/keys
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1

# Embeddings: NVIDIA Nemotron 3.5 Embed 1B (free tier on OpenRouter)
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b:free
EMBEDDING_DIM=2048

# Optional task prefixes (keep empty by default)
EMBED_QUERY_PREFIX=
EMBED_PASSAGE_PREFIX=

# Evaluator LLM: Choose a capable free/low-cost model from https://openrouter.ai/models
# Examples:
# LLM_MODEL=meta-llama/llama-3.3-70b-instruct:free
# LLM_MODEL=google/gemini-2.0-flash-exp:free
LLM_MODEL=

# Student Chat LLM: Model used for student Q&A
# CHAT_MODEL=meta-llama/llama-3.3-70b-instruct:free
CHAT_MODEL=

# ==========================================
# 4. Storage & Security
# ==========================================
STORAGE_DIR=./storage
CHROMA_DIR=./chroma_data
JWT_SECRET=demo-secret-key-change-in-production
COPY_FLAG_THRESHOLD=15.0
MIN_ANSWER_WORDS=15
```

---

## 5. Database Options

### Option A: SQLite (Recommended for immediate testing — zero setup!)
- Leave `DATABASE_URL=sqlite:///./app.db`.
- When the backend starts, SQLite creates `app.db` automatically in the root folder.
- You can inspect `app.db` using **DB Browser for SQLite** (free GUI).

### Option B: PostgreSQL via Docker Desktop
If you have Docker Desktop running:
```bash
# Start PostgreSQL 16 container in background
docker compose up -d

# Check status
docker compose ps
```
Update `.env`:
```env
DATABASE_URL=postgresql+psycopg2://postgres:postgres@localhost:5432/answer_evaluator
```

### Option C: PostgreSQL via Local Installation
1. Download and install PostgreSQL from [postgresql.org](https://www.postgresql.org/download/windows/).
2. Open `psql` or **pgAdmin 4** and run:
   ```sql
   CREATE DATABASE answer_evaluator;
   ```
3. Update `.env`:
   ```env
   DATABASE_URL=postgresql+psycopg2://<username>:<password>@localhost:5432/answer_evaluator
   ```

---

## 6. How to Verify Everything Works

Run the verification scripts in order:

### 1. Verify Database & SQLAlchemy Models
```bash
python backend/scripts/test_db.py
```
**Expected Output:**
```text
✅ All 8 tables present in database: ['answer_sheets', 'baskets', ...]
✅ Created Teacher (ID=1) and Student (ID=2)
✅ Created Basket, ReferenceDocument, AnswerSheet, Evaluation, TeacherOverride, SimilarityFlag
✅ JSON extraction blocks accurately stored and deserialized from DB.
🎉 ALL MILESTONE 1 DATABASE VERIFICATIONS PASSED!
```

### 2. Verify OpenRouter Providers & Chroma Vector Store
```bash
python backend/scripts/test_providers.py
```
**Expected Output:**
```text
[PASS] Stored 3 reference chunks into Chroma.
[PASS] Exact filter lookup retrieved matching chunk.
[PASS] Filtered similarity search returned chunk from lecture notes.
[PASS] Chunks for basket 999 successfully deleted.
🎉 MILESTONE 2 PROVIDER & CHROMA VERIFICATION COMPLETED!
```

### 3. Run the Automated Unit Test Suite
```bash
pytest -v
```
**Expected Output:**
```text
======================= 31 passed in ~8s =======================
```

---

## 7. Starting the Full Application

### Terminal 1: Backend Server
```bash
cd backend
python -m uvicorn app.main:app --reload --port 8000
```
- API Docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/health`

### Terminal 2: Frontend Server
```bash
cd frontend
npm run dev
```
- Web Application: `http://localhost:5173`

---

## 8. Common Troubleshooting

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'app'` | Running pytest or scripts without backend in PYTHONPATH | Run `pytest` from project root (uses `pytest.ini`) or run `python backend/scripts/...` |
| `docker is not recognized as an internal or external command` | Docker Desktop is not installed or not in PATH | Use Option A (SQLite: `DATABASE_URL=sqlite:///./app.db`) |
| `ValueError: OPENROUTER_API_KEY is not configured` | Empty key in `.env` | Get key at `openrouter.ai/keys` and paste into `.env` |
| `ValueError: LLM_MODEL is not configured` | Empty model in `.env` | Add model ID like `meta-llama/llama-3.3-70b-instruct:free` to `LLM_MODEL=` |
| `DeprecationWarning: ... EmbeddingFunction name() ...` | Chroma protocol compatibility | Fully addressed in `ChromaEmbeddingFunction.name()` |
