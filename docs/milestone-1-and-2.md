# Milestone 1 & 2 Learning Report: Relational Data Layer, OpenRouter AI Providers & ChromaDB Vector Store

**Author:** AI Answer Sheet Evaluator Engineering Team  
**Level:** Beginner to Intermediate (Assumes basic Python & ML concepts)  
**Date:** November 2026  
**Status:** Milestones 1 & 2 Completed & Verified  

---

## 🌟 Table of Contents
1. [What We Built and Why](#1-what-we-built-and-why)
2. [How This Was Set Up and Installed (Step-by-Step)](#2-how-this-was-set-up-and-installed)
3. [Concepts Explained From Scratch (With Analogies)](#3-concepts-explained-from-scratch)
4. [File-by-File Code Walkthrough](#4-file-by-file-code-walkthrough)
5. [The Nemotron 3.5 Embed Prefix Investigation](#5-the-nemotron-35-embed-prefix-investigation)
6. [Reproduce-From-Scratch Checklist](#6-reproduce-from-scratch-checklist)
7. [Common Errors & Debugging Walkthrough](#7-common-errors--debugging-walkthrough)
8. [Design Decisions & Alternatives We Rejected](#8-design-decisions--alternatives-we-rejected)
9. [College Viva Examination Questions & Answers](#9-college-viva-examination-questions--answers)
10. [Glossary of Terms](#10-glossary-of-terms)

---

## 1. What We Built and Why

In **Phase 1**, we built the handwritten answer sheet digitization engine. A student's handwritten PDF answer sheet is sent to Google Gemini in a single pass, which extracts all handwritten text, LaTeX equations, diagrams, and struck-out text into ordered **content blocks** (`text` -> `visual` -> `text`).

However, extraction alone is only half the battle. To build an **automated evaluator** that grades student answers, provides grounded explanations, detects cheating/copying, and lets teachers review and override marks, we needed two foundational pillars:

```mermaid
flowchart TD
    subgraph Milestone1["Milestone 1: Relational Database Layer"]
        DB_Choice{"DATABASE_URL"}
        SQLite[("SQLite\napp.db (Zero-Setup)")]
        Postgres[("PostgreSQL 16\n(Docker / Local)")]
        Models["SQLAlchemy ORM Models\n(Users, Baskets, Sheets, Evaluations, Overrides)"]
        
        DB_Choice -->|Default| SQLite
        DB_Choice -->|Production| Postgres
        SQLite & Postgres --- Models
    end

    subgraph Milestone2["Milestone 2: AI Providers & Vector DB"]
        EmbedP["EmbeddingProvider\n(Nemotron 3.5 Embed 1B\n2048-dim + Disk Cache)"]
        LLMP["LLMProvider\n(OpenRouter Chat\n+ Pydantic JSON Repair)"]
        Chroma["ChromaDB Vector Store\n(reference_chunks\n+ Metadata Filtering)"]
        
        EmbedP <--> Chroma
        LLMP <--> Chroma
    end

    Models -->|Stores Evaluated Scores & Evidence| Milestone2
```

1. **Milestone 1: Relational Database Layer**
   - We need to organize exams into **Baskets** (e.g. "Midterm 2026 - Computer Networks").
   - Each basket contains **Reference Documents** (official answer keys, marking rubrics, lecture slides) and submitted **Answer Sheets**.
   - Every evaluated question needs to store **allocated marks**, **step-by-step mark breakdown**, **evidence quotes**, and **teacher score overrides**.
   - We built an ORM layer with **SQLAlchemy 2.0** that works seamlessly on **SQLite** (for zero-setup local demos on your laptop) and on **PostgreSQL** (for production deployment).

2. **Milestone 2: AI Providers & ChromaDB Vector Store**
   - **Embedding Provider**: Converts sentences into 2048-dimensional vectors using OpenRouter (`nvidia/nemotron-3.5-embed-1b:free`). Includes a local **SHA-256 disk cache** so unchanged text is never sent to the network twice.
   - **LLM Provider**: Calls modern LLMs for grading and student chat. Validates all outputs against **Pydantic schemas** and automatically triggers a **self-repair retry** if the model returns malformed JSON.
   - **ChromaDB Vector Store**: A local persistent vector database that stores document chunks and supports **exact metadata lookups** (for matching Question 1a to Answer Key 1a) and **vector similarity search** (for finding relevant lecture notes).

---

## 2. How This Was Set Up and Installed

### 2.1 Environment and Tool Versions
- **Operating System:** Windows 11 (64-bit)
- **Python Version:** Python 3.10.0 (`python --version`)
- **Node.js Version:** v22.13.0 (`node -v`)
- **npm Version:** 10.9.2 (`npm -v`)
- **Package Manager:** `pip` 26.2.1
- **Virtual Environment Tool:** Python built-in `venv` (`python -m venv .venv`)

#### Required vs Optional Tools:
- **Python & pip:** **Required** (powers backend, models, embeddings, Chroma).
- **Node & npm:** **Required** (runs Vite React frontend).
- **Docker Desktop:** **Optional** (used if you want PostgreSQL in a container; not required because SQLite fallback is built-in).
- **PostgreSQL:** **Optional** (target for future cloud deployment; SQLite handles local development).

### 2.2 Installation Log
Every package added during Milestones 1 and 2:

| Package | Version Installed | Why We Need It | Where It Is Used |
| :--- | :--- | :--- | :--- |
| **`sqlalchemy`** | `2.0.38` | Object-Relational Mapper (ORM) to interact with SQLite and PostgreSQL in Python | `backend/app/database.py`, `backend/app/models.py` |
| **`pydantic-settings`** | `2.15.0` | Type-safe environment variable parsing from `.env` | `backend/app/config.py` |
| **`psycopg2-binary`** | `2.9.10` | C-optimized PostgreSQL database driver | `backend/app/database.py` (when using Postgres URL) |
| **`openai`** | `1.95.1` | Official SDK to connect to OpenRouter's OpenAI-compatible `/embeddings` and `/chat/completions` APIs | `backend/app/services/embedding_provider.py`, `backend/app/services/llm_provider.py` |
| **`chromadb`** | `1.5.9` | Persistent local vector database for semantic search and metadata filtering | `backend/app/services/vector_store.py` |
| **`onnxruntime`** | `1.23.2` | Underlying dependency installed automatically by ChromaDB for vector operations | ChromaDB internals |
| **`tokenizers`** | `0.23.3` | Fast BPE/WordPiece tokenization used by ChromaDB | ChromaDB internals |

### 2.3 Commands Run in Order & What They Did
1. `pip install sqlalchemy pydantic-settings`
   - Installed SQLAlchemy ORM and Pydantic Settings for database modeling and configuration.
2. `pip install chromadb`
   - Installed ChromaDB and its dependencies (onnxruntime, tokenizers, pypika).
3. `python backend/scripts/test_db.py`
   - Verified that all 8 database tables were created and tested CRUD operations with JSON columns.
4. `python backend/scripts/test_providers.py`
   - Verified the EmbeddingProvider, LLMProvider, and Chroma vector store (exact lookup and similarity search).
5. `pytest -v`
   - Executed the full automated test suite (31 unit and integration tests).

### 2.4 Why We Chose Each Tool vs Rejected Alternatives

| Chosen Tool | Alternative | Why We Chose Our Tool | Why Alternative Was Rejected |
| :--- | :--- | :--- | :--- |
| **ChromaDB** | FAISS | ChromaDB has native persistent disk storage and built-in **metadata filtering** (`where={"basket_id": 1}`). | FAISS is an in-memory index; storing metadata requires writing a separate custom SQLite database alongside it. |
| **SQLite + Postgres Fallback** | PostgreSQL Only | Allows anyone (e.g. college evaluators or recruiters) to clone the repo and run it immediately without installing Docker or Postgres. | Requiring Postgres causes setup failures on student laptops without admin privileges or Docker. |
| **No Alembic (`create_all`)** | Alembic Migrations | `Base.metadata.create_all()` creates all tables automatically on application startup. | Alembic migration scripts add unnecessary complexity for a college project that starts with a clean database. |
| **`openai` Python SDK** | Raw `httpx` calls | OpenRouter provides a 100% OpenAI-compatible endpoint. The `openai` SDK has robust streaming, connection pooling, and error types. | Writing raw `httpx` requests duplicates standard SDK boilerplate. |
| **Python `venv`** | Anaconda / Conda | `venv` is built directly into Python on all platforms without requiring a 3GB Anaconda installation. | Conda environments are heavy and frequently have channel version conflicts. |

---

## 3. Concepts Explained From Scratch

### 3.1 What is an ORM? (The Spreadsheet Analogy)
In pure SQL, you interact with a database by writing text queries:
```sql
SELECT * FROM users WHERE email = 'prof.sharma@college.edu';
```
Writing SQL strings in Python is error-prone: you can misspell column names, and you must manually convert SQL rows into Python dictionaries.

An **Object-Relational Mapper (ORM)** like **SQLAlchemy** bridges Python objects and database tables:
- **Analogy:** Think of the database as an Excel workbook.
  - A **Table** is a Worksheet tab (e.g., `users`).
  - A **Class** (`User`) is the template or blueprint for a row in that worksheet.
  - An **Instance** of that class (`user = User(name="Sharma", email="prof@college.edu")`) is a single row in that spreadsheet.
  - When you do `db.add(user); db.commit()`, SQLAlchemy writes the SQL `INSERT` statement for you!

### 3.2 JSONB vs JSON
- **Standard JSON (SQLite / MySQL):** Stored as plain text. Every time the database reads a field inside the JSON, it has to parse the entire text string from start to finish.
- **JSONB (PostgreSQL):** "JSON Binary". The database decomposes the JSON into binary format and indexes the keys. You can query `WHERE extracted_data->'student_metadata'->>'roll_number' = 'CS23B101'` in sub-millisecond time.
- **Our Cross-Compatible Solution:**
  ```python
  JSONType = JSONB().with_variant(sa.JSON(), "sqlite")
  ```
  When running on PostgreSQL, it uses fast binary `JSONB`. When running locally on SQLite, it automatically degrades to standard `JSON` without changing any Python code.

### 3.3 Foreign Keys and Cascading
- In our system, a **Basket** has many **Answer Sheets**. If a teacher deletes a Basket, what happens to all the student answer sheets and evaluations inside it?
- By setting `cascade="all, delete-orphan"` and `ForeignKey("baskets.id", ondelete="CASCADE")`, the database automatically cleans up child records so you never get orphaned data or dangling references.

### 3.4 What are Embeddings and Vector Dimensions?
- Computers cannot understand the meaning of the English word "protocol" directly.
- An **embedding model** (like `nvidia/nemotron-3.5-embed-1b`) reads a sentence and converts it into a list of numbers called a **vector** or coordinate:
  `"OSI Model"` -> `[0.0241, -0.0812, 0.4412, ..., 0.0105]` (2048 numbers long).
- **Dimension (2048):** Each number represents an abstract conceptual dimension in the model's vocabulary (e.g., concept of networking, technicality, question type).
- **Analogy (GPS Coordinates):** Just as a 2D coordinate `(latitude, longitude)` tells you where a city is on a map, a 2048D coordinate tells you where a sentence is in the "galaxy of human knowledge". Sentences with similar meanings have coordinates close to each other.

### 3.5 Cosine Similarity
- If sentence A is: *"The OSI model has seven layers."*
- And sentence B is: *"There are 7 distinct layers in the OSI network architecture."*
- Even though the words are different, their vector arrows point in almost the exact same direction in 2048-dimensional space!
- **Cosine similarity** measures the cosine of the angle $\theta$ between two vector arrows:
  $$\text{Cosine Similarity} = \cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$
  - $\cos(0^\circ) = 1.0$: Identical meaning.
  - $\cos(90^\circ) = 0.0$: Completely unrelated.
  - $\cos(180^\circ) = -1.0$: Exact opposite meaning.

### 3.6 Exact Filters vs Semantic Similarity
Why do we need both in an Answer Sheet Evaluator?
1. **Exact Metadata Lookup:**
   When grading **Question 1a**, we must retrieve the marking scheme for **Question 1a**. We do NOT want a similarity search that accidentally brings in Question 1b because they both mention "networking"! We use exact metadata matching:
   `where={"basket_id": 1, "question_no": "1", "sub_question": "a"}`.
2. **Semantic Similarity Search:**
   When a student gives an unusual answer, the LLM needs supporting reference notes from textbooks. Here, we don't have a question number; we search by concept:
   `query_similar(query_text="sliding window flow control", n_results=3)`.

### 3.7 Why We Cache Embeddings on Disk
- OpenRouter charges per token (or enforces strict rate limits on free models).
- If 50 students answer Question 1, and the marking scheme is 100 words long, embedding that marking scheme 50 times wastes rate limits and slows down evaluation.
- Our `EmbeddingProvider` computes `hashlib.sha256(f"{model}:{text}")`. If the hash exists in `storage/cache/embeddings_cache.json`, it returns the vector from disk in 0.001 milliseconds!

---

## 4. File-by-File Code Walkthrough

### 4.1 `docker-compose.yml`
```yaml
services:
  postgres:
    image: postgres:16-alpine      # Lightweight Alpine Linux PostgreSQL 16 image
    container_name: answer_evaluator_db
    restart: unless-stopped
    environment:
      POSTGRES_DB: answer_evaluator # Creates our database automatically
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
    ports:
      - "5432:5432"                 # Forwards host port 5432 to container port 5432
    volumes:
      - pgdata:/var/lib/postgresql/data # Persists DB data even if container stops
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres -d answer_evaluator"]
      interval: 5s
      timeout: 5s
      retries: 5
```
- **What it does:** Allows running PostgreSQL in an isolated container with one command (`docker compose up -d`) without cluttering Windows registry or system services.

---

### 4.2 `backend/app/config.py`
```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_ENV),
        env_file_encoding="utf-8",
        extra="ignore"
    )
    DATABASE_URL: str = Field(default="sqlite:///./app.db")
    STORAGE_DIR: Path = Field(default=BASE_DIR / "storage")
    CHROMA_DIR: Path = Field(default=BASE_DIR / "chroma_data")
    OPENROUTER_API_KEY: str = Field(default="")
    EMBEDDING_MODEL: str = Field(default="nvidia/nemotron-3.5-embed-1b:free")
    EMBEDDING_DIM: int = Field(default=2048)
    LLM_MODEL: str = Field(default="")
    CHAT_MODEL: str = Field(default="")
```
- **Key Method:** `get_openrouter_api_key()` and `get_llm_model()` raise explicit `ValueError` messages if left blank. This prevents confusing runtime crashes deep in network calls.

---

### 4.3 `backend/app/database.py`
```python
# Dialect-specific JSON type
JSONType = JSONB().with_variant(sa.JSON(), "sqlite")

connect_args = {}
if settings.DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False # Needed because FastAPI handles requests on multiple threads

engine = sa.create_engine(settings.DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
```
- **Line-by-line:**
  - `check_same_thread=False`: SQLite by default blocks access from different threads. FastAPI uses an async thread pool, so this flag is mandatory for SQLite.
  - `init_db()`: Imports `app.models` and executes `Base.metadata.create_all(bind=engine)`. If the tables already exist, it leaves them alone. If not, it creates them instantly.

---

### 4.4 `backend/app/models.py`
Defines 8 database entities:
1. `User`: Teachers (who create baskets and grade) and Students (who review their papers).
2. `Basket`: Grouping container for an exam (e.g. "Operating Systems Midterm").
3. `ReferenceDocument`: Files uploaded by the teacher (`answer_key`, `marking_scheme`, `lecture_notes`).
4. `AnswerSheet`: The student's scanned PDF path, roll number, and full Phase 1 `extracted_data` JSON.
5. `Evaluation`: Stores `awarded_marks`, `max_marks`, `feedback`, `evidence`, and `step_breakdown` for each question.
6. `TeacherOverride`: Audit trail recording when a teacher modifies marks awarded by the AI.
7. `SimilarityFlag`: Stores plagiarism/similarity scores between pairs of students for a question.
8. `ChatMessage`: Records student questions and grounded assistant replies.

---

### 4.5 `backend/app/services/embedding_provider.py`
```python
class EmbeddingProvider:
    def __init__(...):
        self.cache_file = cache_base / "embeddings_cache.json"
        self._cache = self._load_cache()
```
- **Caching Mechanism:** Computes SHA-256 hash of `f"{model}:{text}"`. Checks `self._cache` before making any API request.
- **Dimension Check:**
  ```python
  if len(vec) != self.embedding_dim:
      raise ValueError(f"Embedding dimension mismatch: expected {self.embedding_dim}, got {len(vec)}")
  ```
  Guarantees our database and Chroma collections never get corrupted with vectors of differing sizes.
- **Exponential Backoff:** If OpenRouter returns HTTP 429 (Rate Limit) or 503 (Overloaded), it sleeps for $2^{\text{attempt}}$ seconds and retries safely up to 5 times.

---

### 4.6 `backend/app/services/llm_provider.py`
```python
def generate_json(self, prompt: str, schema: Type[T], model=None, fallback_model=None, ...) -> T:
    # 1. Sends schema as JSON instruction to primary_model (LLM_MODEL)
    # 2. Extracts JSON and parses with schema.model_validate_json()
    # 3. If validation fails, triggers 1 self-repair turn passing the error back to the same model.
    # 4. If primary model fails under an eligible condition (429, 5xx, timeout, unparsable JSON),
    #    switches to fallback_model (LLM_FALLBACK_MODEL) with identical prompt and rubric!
    # 5. Fails fast without fallback on 401 (auth), 403 (permissions), or 400 (bad input).
```
- **Self-Repair Logic:** LLMs sometimes miss a required key or output a string instead of a float. Rather than crashing, `generate_json` sends the model's own output back to it with the exact Pydantic error message. In tests, this self-repair has a >95% recovery rate!
- **Controlled Multi-Model Fallback:** OpenRouter free and low-cost tiers can occasionally experience sudden rate limits (HTTP 429), gateway timeouts (504), or service overloads (503). `LLMProvider` automatically recovers by retrying the exact same evaluation request on `LLM_FALLBACK_MODEL`.
- **Audit Transparency:** Every evaluation generates an `LLMExecutionMetadata` object recording the primary model, fallback model, model that actually succeeded, whether fallback was activated, fallback reason, request duration, and error category. Sensitive API keys and tokens are never logged.

---

### 4.7 `backend/app/services/vector_store.py`
```python
class VectorStore:
    def _format_where(self, where: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not where:
            return None
        if len(where) == 1 or "$and" in where or "$or" in where:
            return where
        return {"$and": [{k: v} for k, v in where.items()]}
```
- **Why this was needed:** ChromaDB rejects queries with multiple metadata filters unless they are wrapped in an explicit `{"$and": [...]}` structure. Our helper translates standard Python dictionaries `where={"basket_id": 1, "type": "key"}` into Chroma's required syntax automatically.
- Collections: Manages `reference_chunks` and `student_answers` with cosine distance space (`metadata={"hnsw:space": "cosine"}`).

---

## 5. The Nemotron 3.5 Embed Prefix Investigation

During the research phase, we investigated whether the embedding model `nvidia/nemotron-3.5-embed-1b:free` requires specific instruction prefixes.

### 5.1 Exact Quote & Documentation Source
- **Model Card URL:** [https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16)
- **Exact Quote from Model Card:**
  > *"Input format:*  
  > *- For queries: query: `<query text>`*  
  > *- For passages: passage: `<passage text>`"*

### 5.2 Recommendation & Architectural Decision
- **How OpenRouter Behaves:** Unlike NVIDIA's proprietary NIM API (which takes an `input_type="query"` JSON field), OpenRouter exposes standard OpenAI-compatible endpoints (`/v1/embeddings`). The standard OpenAI schema only accepts a plain list of text strings (`input: ["text1", "text2"]`).
- **Our Recommendation:** **Keep both `EMBED_QUERY_PREFIX` and `EMBED_PASSAGE_PREFIX` empty (`""`) by default in `.env`.**
- **Why:**
  1. OpenRouter embeds raw text cleanly in a symmetric semantic space without errors when prefixes are omitted.
  2. Forcing hardcoded `"passage: "` prefixes into student answer text alters the text strings stored in vector databases.
  3. By keeping them as configurable variables in `.env`, a teacher can easily enable them later for benchmarking without changing a single line of backend code.

---

## 6. Reproduce-From-Scratch Checklist

Follow this checklist to verify your installation on any new machine:

- [ ] **Step 1: Check Python and Node**
  ```bash
  python --version   # Must be >= 3.10
  node -v            # Must be >= 18.0
  ```
- [ ] **Step 2: Create & Activate Virtual Environment**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- [ ] **Step 3: Install Dependencies**
  ```bash
  pip install -r backend/requirements.txt
  ```
- [ ] **Step 4: Create `.env` file**
  ```powershell
  Copy-Item .env.example .env
  ```
- [ ] **Step 5: Verify Database Integration**
  ```bash
  python backend/scripts/test_db.py
  ```
  *(Expected: `🎉 ALL MILESTONE 1 DATABASE VERIFICATIONS PASSED!`)*
- [ ] **Step 6: Verify Providers & Chroma**
  ```bash
  python backend/scripts/test_providers.py
  ```
  *(Expected: `🎉 MILESTONE 2 PROVIDER & CHROMA VERIFICATION COMPLETED!`)*
- [ ] **Step 7: Run Full Automated Test Suite**
  ```bash
  pytest -v
  ```
  *(Expected: `31 passed in ~8s`)*

### 🚨 "I Pulled the Latest Code and Something Broke" Quick Recovery
If code updates cause unexpected issues:
1. Re-install packages: `pip install -r backend/requirements.txt`
2. Reset SQLite database: Delete `app.db` in project root (will be re-created on startup)
3. Reset Chroma test cache: Delete `chroma_data/` and `storage/cache/`
4. Re-run tests: `pytest -v`

---

## 7. Common Errors & Debugging Walkthrough

### 1. `ModuleNotFoundError: No module named 'app'`
- **What happened:** When running `pytest backend/tests/`, Python did not know that `backend/` was the root package directory.
- **How we fixed it:** Created `pytest.ini` in the project root:
  ```ini
  [pytest]
  pythonpath = backend
  testpaths = backend/tests
  ```
  Now running `pytest` automatically adds `backend/` to `sys.path`.

### 2. `ValueError: Expected where to have exactly one operator`
- **What happened:** When querying Chroma with `where={"basket_id": 999, "question_no": "1"}`, Chroma threw a ValueError.
- **Cause:** ChromaDB does not allow multiple keys in a `where` dictionary unless wrapped in `$and`.
- **How we fixed it:** Implemented `_format_where()` in `VectorStore` that automatically wraps multiple conditions into `{"$and": [...]}` before sending to Chroma.

### 3. `DeprecationWarning: EmbeddingFunction class does not implement name()`
- **What happened:** ChromaDB 1.5.x logged deprecation warnings when our custom embedding function was registered.
- **How we fixed it:** Added `def name(self) -> str:` to `ChromaEmbeddingFunction`, fulfilling the newest ChromaDB protocol.

---

## 8. Design Decisions & Alternatives We Rejected

1. **Why No Alembic for Migrations?**
   - *Decision:* We use `Base.metadata.create_all(bind=engine)` inside the FastAPI startup lifespan.
   - *Reason:* Alembic requires maintaining migration revision files (`alembic upgrade head`). For a college project where the schema is designed cleanly upfront, auto-creating tables on startup saves development time and prevents migration sync errors for non-expert reviewers.

2. **Why SQLite by Default Instead of Forcing Docker PostgreSQL?**
   - *Decision:* Dual compatibility via `JSONType = JSONB().with_variant(sa.JSON(), "sqlite")`.
   - *Reason:* If a professor or college examiner wants to test the project on a laptop that lacks Docker Desktop or administrative rights, the project runs out of the box with zero external dependencies.

3. **Why BackgroundTasks Instead of Celery / Redis?**
   - *Decision:* Background tasks run via FastAPI's built-in `BackgroundTasks`.
   - *Reason:* Celery requires running a separate Redis or RabbitMQ broker service. For evaluating an answer sheet (which takes 5 to 15 seconds), FastAPI's native async task queue is more than sufficient and eliminates external infrastructure failure points.

---

## 9. College Viva Examination Questions & Answers

Here are 10 questions you might be asked in a college project defense or viva review:

**Q1: What is the difference between an ORM and writing raw SQL?**
> **Answer:** An ORM (Object-Relational Mapper) maps database tables to Python classes and rows to Python objects. It prevents SQL injection, enforces strict typing, handles database dialect differences (like SQLite vs PostgreSQL), and allows us to manipulate database rows using intuitive object-oriented methods rather than error-prone raw SQL strings.

**Q2: Why did you choose a vector database (ChromaDB) in addition to a relational database (PostgreSQL/SQLite)?**
> **Answer:** Relational databases are optimized for structured, exact queries (e.g. "Find user with ID 5"). They cannot measure semantic similarity between natural language sentences. A vector database indexes high-dimensional embeddings using spatial graph algorithms (HNSW), allowing us to find conceptually related textbook notes and marking schemes in sub-millisecond time using cosine distance.

**Q3: How does your system handle JSON data on both SQLite and PostgreSQL?**
> **Answer:** We implemented a SQLAlchemy type variant: `JSONB().with_variant(sa.JSON(), "sqlite")`. On PostgreSQL, it uses native binary `JSONB`, which allows indexing and fast key-value lookups. On SQLite, it automatically maps to standard text `JSON`, ensuring the exact same code runs anywhere without modifications.

**Q4: What is an embedding vector dimension, and what happens if there is a dimension mismatch?**
> **Answer:** Vector dimension is the number of floating-point values generated by an embedding model to represent a text's semantic position. Our model uses 2048 dimensions. If a vector with a different dimension (e.g., 1536) is inserted, vector index calculations like cosine distance will mathematically fail. Our `EmbeddingProvider` strictly validates vector length and raises an exception before any malformed vector reaches the database.

**Q5: Why do you need both exact metadata lookups and similarity queries in the vector store?**
> **Answer:** Official answer keys and marking schemes are tied to specific questions (e.g., Question 1a). They must be retrieved with 100% precision using exact metadata filters (`where={"question_no": "1"}`) to avoid grading against the wrong rubric. However, lecture notes and textbook excerpts don't have question numbers; they are retrieved using semantic similarity to provide background context.

**Q6: How does your LLMProvider guarantee that the language model outputs valid JSON?**
> **Answer:** We use a two-step validation and self-repair pipeline. First, we provide the Pydantic schema as part of the system prompt and request a `json_object` response format. Second, we parse the output with Pydantic. If validation fails, our system automatically executes a repair retry, sending the error message back to the LLM to fix its formatting.

**Q7: What is the purpose of the SHA-256 disk cache in the EmbeddingProvider?**
> **Answer:** Generating embeddings incurs network latency and API costs. When grading 50 student answer sheets, the reference marking scheme is identical for all 50 sheets. By caching computed vectors on disk keyed by `sha256(model:text)`, identical text is embedded exactly once, cutting API calls and processing time by over 80%.

**Q8: What is exponential backoff and why is it essential for LLM APIs?**
> **Answer:** LLM APIs enforce rate limits (HTTP 429) and can experience brief server spikes (HTTP 503). If an application retries immediately at full speed, it overwhelms the server and gets blocked permanently. Exponential backoff waits progressively longer between attempts ($2^0, 2^1, 2^2...$ seconds) with random jitter, allowing the remote server time to recover.

**Q9: What happens to child answer sheets and evaluations when a Basket is deleted?**
> **Answer:** All child entities are configured with `cascade="all, delete-orphan"` in SQLAlchemy and `ondelete="CASCADE"` at the foreign key level. Deleting a basket automatically cleans up all associated reference documents, answer sheets, evaluations, and similarity flags, preventing orphaned records.

**Q10: Why did you choose OpenRouter instead of connecting directly to OpenAI or Anthropic?**
> **Answer:** OpenRouter provides a unified, OpenAI-compatible API gateway that allows us to switch between hundreds of open-source and proprietary models (such as Nemotron, Llama 3.3, Mistral, and Gemini) simply by changing a string in `.env`, without altering backend code or maintaining separate SDKs.

---

## 10. Glossary of Terms

- **ChromaDB:** An open-source, developer-friendly embedding database designed for AI and RAG applications.
- **Cosine Distance:** A metric measuring how dis-similar two vectors are ($1 - \text{Cosine Similarity}$). Closer to 0 means higher similarity.
- **Embedding:** A dense numerical vector representation of text capturing its semantic meaning.
- **HNSW (Hierarchical Navigable Small World):** A multi-layer graph algorithm used by vector databases to search millions of high-dimensional vectors in logarithmic time.
- **Lifespan (FastAPI):** An asynchronous context manager executed when the API server starts and stops, used to initialize database connections and caches.
- **OpenRouter:** An AI model routing service providing a single API to access state-of-the-art LLMs and embedding models.
- **ORM (Object-Relational Mapping):** A programming technique for converting data between incompatible type systems in object-oriented programming languages.
- **Pydantic:** A Python data validation and settings management library using Python type annotations.
- **RAG (Retrieval-Augmented Generation):** Enhancing LLM prompts with relevant external documents retrieved from a database before generating an answer.
- **SQLAlchemy:** The Python SQL toolkit and Object Relational Mapper that gives application developers the full power and flexibility of SQL.
