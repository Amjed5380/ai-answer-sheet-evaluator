# AI Answer Sheet Evaluator — Documentation & Learning Index

Welcome to the internal engineering documentation and beginner-friendly learning guides for the **AI Answer Sheet Evaluator**.

This folder contains step-by-step architectural references, from-scratch setup tutorials, and detailed milestone reports written specifically to help college students and developers understand every concept, design decision, and line of code.

---

## 📚 Table of Contents

| Document | Description |
| :--- | :--- |
| **[architecture.md](architecture.md)** | **Living Architecture Diagram**: High-level overview, system data flow, database entity-relationship (ER) diagram, and RAG/vector retrieval architecture. |
| **[setup.md](setup.md)** | **From-Zero Windows Setup Guide**: Complete guide to setting up Python, Node.js, virtual environments, SQLite, PostgreSQL (Docker & local), and OpenRouter models. |
| **[milestone-1-and-2.md](milestone-1-and-2.md)** | **Milestone 1 & 2 Learning Report**: In-depth beginner guide covering Database Ingestion (PostgreSQL + SQLite fallback, SQLAlchemy models) and OpenRouter Providers + ChromaDB Persistent Vector Store. Includes line-by-line file explanations, beginner concepts from scratch, viva exam questions & answers, installation logs, and debugging logs. |

---

## 🎯 Milestone Overview

- **Phase 1 (Completed)**: Verbatim Handwritten Answer Digitization & OCR via Google Gemini (single-pass, ordered content blocks).
- **Milestone 1 (Completed)**: Relational Database Layer (SQLAlchemy ORM, PostgreSQL + SQLite fallback, `docker-compose.yml`, auto-migrating tables).
- **Milestone 2 (Completed)**: OpenRouter Providers (Nemotron 3.5 Embeddings with disk cache, LLM chat completions with JSON schema repair) + ChromaDB persistent vector database with metadata filtering.
- **Milestone 3 (Upcoming)**: Reference Ingestion & Structural Document Chunking Pipeline (answer keys, marking schemes, lecture notes).
- **Milestone 4 (Upcoming)**: Automated Rubric Evaluation Engine (single-call LLM question grading with strict metadata grounding).
- **Milestone 5 (Upcoming)**: Teacher Dashboard & Single Answer Check Mode.
- **Milestone 6 (Upcoming)**: Student Grounded Chat & Performance Analytics.
- **Milestone 7 (Upcoming)**: Zero-Token Academic Copy & Plagiarism Detection (MinHash/LSH shingles + vector distance + shared error signatures).
- **Milestone 8 (Upcoming)**: End-to-End Polish, Demo Data, and AWS Deployment Prep.
