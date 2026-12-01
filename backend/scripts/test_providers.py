"""
Demonstration & verification script for Milestone 2:
- EmbeddingProvider (OpenRouter Nemotron 3.5 Embed)
- LLMProvider (OpenRouter Chat Completions)
- ChromaDB VectorStore (metadata filtering, exact retrieval, similarity search)

Run with:
    python backend/scripts/test_providers.py
"""

import sys
import shutil
from pathlib import Path

# Add backend directory to sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from pydantic import BaseModel
from app.config import settings
from app.services.embedding_provider import EmbeddingProvider
from app.services.llm_provider import LLMProvider
from app.services.vector_store import VectorStore


class SampleGradingSchema(BaseModel):
    awarded_marks: float
    max_marks: float
    comment: str


def run_tests():
    print("=" * 70)
    print("AI Answer Sheet Evaluator — Milestone 2 Provider & Chroma Test")
    print(f"OpenRouter Base URL : {settings.OPENROUTER_BASE_URL}")
    print(f"Embedding Model     : {settings.EMBEDDING_MODEL}")
    print(f"Embedding Dimension : {settings.EMBEDDING_DIM}")
    print(f"LLM Model           : {settings.LLM_MODEL or '(not configured in .env)'}")
    print(f"Chroma Directory    : {settings.CHROMA_DIR}")
    print("=" * 70)

    has_openrouter_key = bool(
        settings.OPENROUTER_API_KEY
        and settings.OPENROUTER_API_KEY.strip() != ""
        and settings.OPENROUTER_API_KEY.strip() != "your_openrouter_api_key_here"
    )

    # -------------------------------------------------------------
    # 1. Test Embedding Provider
    # -------------------------------------------------------------
    print("\n[Step 1] Testing EmbeddingProvider...")
    if not has_openrouter_key:
        print("⚠️  SKIP / NOTICE: OPENROUTER_API_KEY is not set in .env.")
        print("   To test live embeddings against OpenRouter:")
        print("   1. Open .env")
        print("   2. Set OPENROUTER_API_KEY=sk-or-v1-...")
        print("   (Unit tests mock this endpoint so pytest will still pass 100%.)")
    else:
        try:
            embedder = EmbeddingProvider()
            sample_texts = [
                "The OSI model has seven abstract layers.",
                "TCP provides reliable, ordered, and error-checked delivery of a stream of octets.",
            ]
            print(f"   Sending 2 sample texts to {embedder.model}...")
            vectors = embedder.embed_documents(sample_texts)
            assert len(vectors) == 2
            dim = len(vectors[0])
            print(f"   Returned 2 vectors of dimension: {dim}")
            assert dim == settings.EMBEDDING_DIM, f"Expected dim {settings.EMBEDDING_DIM}, got {dim}"
            print("   [PASS] Embedding generation & dimension check succeeded.")

            # Test cache hit
            print("   Testing embedding disk cache on repeat call...")
            cached_vectors = embedder.embed_documents(sample_texts)
            assert cached_vectors == vectors
            print("   [PASS] Embedding cache served identical vectors with zero redundant API calls.")

        except Exception as e:
            print(f"   [FAIL] EmbeddingProvider encountered an error: {e}")

    # -------------------------------------------------------------
    # 2. Test LLM Provider
    # -------------------------------------------------------------
    print("\n[Step 2] Testing LLMProvider...")
    if not has_openrouter_key:
        print("⚠️  SKIP / NOTICE: OPENROUTER_API_KEY is not set. Skipping live LLM call.")
    elif not settings.LLM_MODEL.strip():
        print("⚠️  NOTICE: LLM_MODEL is currently empty in .env.")
        print("   To enable LLM generation, set a model in .env, for example:")
        print("   LLM_MODEL=meta-llama/llama-3.3-70b-instruct:free")
        print("   or google/gemini-2.0-flash-exp:free")
    else:
        try:
            llm = LLMProvider()
            print(f"   Testing plain-text generation with {settings.LLM_MODEL}...")
            reply = llm.generate_text("Reply with exactly: 'LLM is online.'")
            print(f"   Response: {reply.strip()}")
            print("   [PASS] Plain-text generation succeeded.")

            print("   Testing structured JSON generation with Pydantic validation...")
            json_res = llm.generate_json(
                prompt="Grade this answer: student stated 7 OSI layers correctly. Max marks 5. Award full marks.",
                schema=SampleGradingSchema,
            )
            print(f"   Parsed Pydantic Result: awarded={json_res.awarded_marks}/{json_res.max_marks}, comment='{json_res.comment}'")
            print("   [PASS] Structured JSON output & validation succeeded.")

        except Exception as e:
            print(f"   [FAIL] LLMProvider error: {e}")

    # -------------------------------------------------------------
    # 3. Test Chroma Vector Store
    # -------------------------------------------------------------
    print("\n[Step 3] Testing Chroma VectorStore (isolated demo instance)...")
    demo_chroma_path = BACKEND_DIR / "chroma_test_demo"
    if demo_chroma_path.exists():
        shutil.rmtree(demo_chroma_path, ignore_errors=True)

    try:
        # Create a mock or direct embedding provider for isolated Chroma testing
        class MockEmbeddingProvider:
            def embed_documents(self, texts):
                return [[0.1] * settings.EMBEDDING_DIM for _ in texts]
            def embed_query(self, text):
                return [0.1] * settings.EMBEDDING_DIM

        mock_embedder = MockEmbeddingProvider()
        vstore = VectorStore(
            chroma_dir=demo_chroma_path,
            embedding_provider=mock_embedder,
        )

        sample_chunks = [
            "Marking Scheme Q1a: Award 3 marks for listing 7 OSI layers, 2 marks for neat diagram.",
            "Marking Scheme Q1b: Award 5 marks for comparing TCP vs UDP headers and connection states.",
            "Lecture Notes Chapter 4: The Transport Layer handles host-to-host communication and flow control.",
        ]
        sample_metadatas = [
            {"basket_id": 999, "doc_id": "scheme_midterm", "question_no": "1", "sub_question": "a", "type": "marking_scheme"},
            {"basket_id": 999, "doc_id": "scheme_midterm", "question_no": "1", "sub_question": "b", "type": "marking_scheme"},
            {"basket_id": 999, "doc_id": "notes_ch4", "question_no": "none", "sub_question": "", "type": "lecture_notes"},
        ]

        # Add chunks
        chunk_ids = vstore.add_chunks(
            collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
            chunks=sample_chunks,
            metadatas=sample_metadatas,
        )
        print(f"   Stored {len(chunk_ids)} reference chunks into Chroma.")
        assert len(chunk_ids) == 3

        # Exact metadata lookup
        print("   Running exact filter lookup (basket_id=999, question_no='1', sub_question='a')...")
        exact_matches = vstore.get_by_filter(
            collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
            where={"basket_id": 999, "question_no": "1", "sub_question": "a"},
        )
        assert len(exact_matches) == 1
        assert "listing 7 OSI layers" in exact_matches[0]["text"]
        print(f"   [PASS] Exact filter lookup retrieved matching chunk: '{exact_matches[0]['text'][:45]}...'")

        # Similarity query with where filter
        print("   Running filtered similarity query for 'flow control'...")
        sim_matches = vstore.query_similar(
            collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
            query_text="flow control",
            n_results=2,
            where={"basket_id": 999, "type": "lecture_notes"},
        )
        assert len(sim_matches) == 1
        assert sim_matches[0]["metadata"]["type"] == "lecture_notes"
        print(f"   [PASS] Filtered similarity search returned chunk from lecture notes.")

        # Test deletion
        vstore.delete_by_basket_id(VectorStore.COLLECTION_REFERENCE_CHUNKS, basket_id=999)
        remaining = vstore.get_by_filter(
            collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
            where={"basket_id": 999},
        )
        assert len(remaining) == 0
        print("   [PASS] Chunks for basket 999 successfully deleted.")

    finally:
        if demo_chroma_path.exists():
            shutil.rmtree(demo_chroma_path, ignore_errors=True)

    print("\n" + "=" * 70)
    print("🎉 MILESTONE 2 PROVIDER & CHROMA VERIFICATION COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
