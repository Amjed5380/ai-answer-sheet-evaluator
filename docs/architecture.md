# AI Answer Sheet Evaluator — System Architecture

This is the living architecture document for the **AI Answer Sheet Evaluator**, showing how components interact across digitization, data storage, vector search, and evaluation.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Client["Frontend (React + Vite)"]
        UI["Teacher / Student Web UI"]
        Viewer["PDF & Content Block Viewer"]
    end

    subgraph Backend["FastAPI Backend Application"]
        API["FastAPI API Router"]
        
        subgraph Phase1["Phase 1: Digitization Engine"]
            VLM["Gemini 3.5 Flash-Lite (Single-Pass VLM)"]
            Parser["LangChain Output Parser"]
        end

        subgraph Milestone1["Milestone 1: Relational Data Layer"]
            DB_Engine["SQLAlchemy 2.0 Engine"]
            DB_Target[("Database (SQLite / PostgreSQL)")]
        end

        subgraph Milestone2["Milestone 2: AI & Vector Services"]
            EmbedProvider["EmbeddingProvider\n(Nemotron 3.5 Embed 1B)"]
            DiskCache[("Disk Embedding Cache\n(SHA-256 JSON)")]
            LLMProvider["LLMProvider\n(OpenRouter Chat / JSON)"]
            ChromaDB[("ChromaDB Persistent Store\n(reference_chunks / student_answers)")]
        end
    end

    UI -->|Upload PDF Answer Sheet| API
    API -->|Single-pass PDF bytes| VLM
    VLM -->|Raw structured JSON| Parser
    Parser -->|Ordered Content Blocks| API
    API -->|Save answer sheet & JSON| DB_Engine
    DB_Engine --> DB_Target

    API -->|Query / Embed Chunks| EmbedProvider
    EmbedProvider <-->|Check / Store Vectors| DiskCache
    EmbedProvider -->|Compute New Vectors| ChromaDB

    API -->|Evaluate Question| LLMProvider
    ChromaDB -->|Exact Key & Relevant Notes| LLMProvider
    LLMProvider -->|Structured Evaluation & Breakdown| DB_Engine
```

---

## 2. Database Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    User ||--o{ Basket : "creates"
    User ||--o{ AnswerSheet : "submits"
    User ||--o{ TeacherOverride : "authorizes"
    User ||--o{ ChatMessage : "sends"

    Basket ||--o{ ReferenceDocument : "contains"
    Basket ||--o{ AnswerSheet : "groups"
    Basket ||--o{ SimilarityFlag : "monitors"

    AnswerSheet ||--o{ Evaluation : "evaluated_into"
    AnswerSheet ||--o{ ChatMessage : "discussed_in"

    Evaluation ||--o{ TeacherOverride : "overridden_by"

    User {
        int id PK
        string email UK
        string name
        string hashed_password
        string role "teacher | student"
        datetime created_at
    }

    Basket {
        int id PK
        string name
        string subject
        string class_name
        int created_by FK
        datetime created_at
    }

    ReferenceDocument {
        int id PK
        int basket_id FK
        string doc_type "answer_key | marking_scheme | lecture_notes"
        string file_name
        string file_path
        datetime uploaded_at
    }

    AnswerSheet {
        int id PK
        int basket_id FK
        int student_id FK
        string student_name
        string roll_number
        string pdf_path
        JSONType extracted_data "Phase 1 ContentBlocks"
        string status "uploaded | extracted | evaluated | reviewed"
        datetime created_at
    }

    Evaluation {
        int id PK
        int answer_sheet_id FK
        string question_number
        string sub_question
        float max_marks
        float awarded_marks
        JSONType step_breakdown
        text feedback
        JSONType evidence
        float confidence
        datetime created_at
    }

    TeacherOverride {
        int id PK
        int evaluation_id FK
        int teacher_id FK
        float original_marks
        float overridden_marks
        text reason
        datetime created_at
    }

    SimilarityFlag {
        int id PK
        int basket_id FK
        int sheet_a_id FK
        int sheet_b_id FK
        string question_number
        float similarity_score
        string flag_type "exact | paraphrase | shared_error"
        JSONType evidence
        datetime created_at
    }

    ChatMessage {
        int id PK
        int answer_sheet_id FK
        int user_id FK
        string sender "student | assistant"
        text message
        JSONType sources
        datetime created_at
    }
```

---

## 3. Vector Storage & RAG Retrieval Architecture

When evaluating student answers, documents in a **Basket** are split into two retrieval pathways:

```mermaid
flowchart LR
    subgraph BasketMaterials["Basket Materials"]
        AK["Answer Key / Marking Scheme"]
        LN["Lecture Notes / Reference Books"]
    end

    subgraph ChromaStore["ChromaDB Vector Store"]
        RefCol["Collection: reference_chunks"]
    end

    subgraph RetrievalEngine["Retrieval Engine"]
        ExactLookup["Exact Metadata Lookup\nwhere={basket_id, question_no, type}"]
        SemanticSearch["Vector Similarity Search\n(Cosine Distance + basket filter)"]
    end

    subgraph LLMEval["LLM Evaluator Prompt"]
        Prompt["Single Question Evaluator Prompt:\n- Student Answer (Verbatim Blocks)\n- Exact Scheme (Mandatory Points)\n- Reference Excerpts (Context)"]
    end

    AK -->|Chunked with question metadata| RefCol
    LN -->|Chunked with topic metadata| RefCol

    RefCol -->|Exact Question Match| ExactLookup
    RefCol -->|Top-k Semantic Neighbors| SemanticSearch

    ExactLookup -->|Definitive Rubric| Prompt
    SemanticSearch -->|Supporting Concepts| Prompt
```
