import pytest
import json
from unittest.mock import MagicMock, patch
from pydantic import BaseModel
from openai import RateLimitError, InternalServerError, APIConnectionError, APITimeoutError, AuthenticationError
from app.config import settings
from app.services.embedding_provider import EmbeddingProvider
from app.services.llm_provider import LLMProvider
from app.services.vector_store import VectorStore


class DummyRubric(BaseModel):
    marks: float
    feedback: str


# ------------------------------------------------------------------------------
# 1. Embedding Provider Unit Tests
# ------------------------------------------------------------------------------

def test_embedding_dimension_check(tmp_path):
    """Verify that a vector dimension mismatch raises a clear ValueError."""
    provider = EmbeddingProvider(
        api_key="mock_key",
        embedding_dim=2048,
        cache_dir=tmp_path,
    )

    # Mock client returning 1024 dimensions instead of 2048
    mock_item = MagicMock()
    mock_item.embedding = [0.1] * 1024
    mock_resp = MagicMock()
    mock_resp.data = [mock_item]

    with patch.object(provider.client.embeddings, "create", return_value=mock_resp):
        with pytest.raises(ValueError, match="Embedding dimension mismatch: configured EMBEDDING_DIM is 2048"):
            provider.embed_documents(["Test sentence."])


def test_embedding_caching(tmp_path):
    """Verify that cached embeddings do not trigger additional network calls."""
    provider = EmbeddingProvider(
        api_key="mock_key",
        embedding_dim=4,
        cache_dir=tmp_path,
    )

    mock_item = MagicMock()
    mock_item.embedding = [0.1, 0.2, 0.3, 0.4]
    mock_resp = MagicMock()
    mock_resp.data = [mock_item]

    with patch.object(provider.client.embeddings, "create", return_value=mock_resp) as mock_create:
        # First call: cache miss, triggers API
        res1 = provider.embed_documents(["Unique sentence."])
        assert res1 == [[0.1, 0.2, 0.3, 0.4]]
        assert mock_create.call_count == 1

        # Second call: cache hit, no new API call
        res2 = provider.embed_documents(["Unique sentence."])
        assert res2 == [[0.1, 0.2, 0.3, 0.4]]
        assert mock_create.call_count == 1  # Still 1!


def test_embedding_prefixes(tmp_path):
    """Verify EMBED_PASSAGE_PREFIX and EMBED_QUERY_PREFIX formatting."""
    provider = EmbeddingProvider(
        api_key="mock_key",
        embedding_dim=2,
        passage_prefix="passage: ",
        query_prefix="query: ",
        cache_dir=tmp_path,
    )

    mock_item = MagicMock()
    mock_item.embedding = [0.5, 0.5]
    mock_resp = MagicMock()
    mock_resp.data = [mock_item]

    with patch.object(provider.client.embeddings, "create", return_value=mock_resp) as mock_create:
        provider.embed_documents(["Hello doc"])
        # Verify passage: was prepended
        assert mock_create.call_args[1]["input"] == ["passage: Hello doc"]

    with patch.object(provider.client.embeddings, "create", return_value=mock_resp) as mock_create:
        provider.embed_query("Hello query")
        # Verify query: was prepended
        assert mock_create.call_args[1]["input"] == ["query: Hello query"]


def test_embedding_retry_on_rate_limit(tmp_path):
    """Verify exponential backoff retry when receiving 429 RateLimitError."""
    provider = EmbeddingProvider(
        api_key="mock_key",
        embedding_dim=2,
        max_retries=3,
        base_delay=0.01,  # Fast for tests
        cache_dir=tmp_path,
    )

    mock_resp = MagicMock()
    mock_item = MagicMock()
    mock_item.embedding = [0.9, 0.9]
    mock_resp.data = [mock_item]

    # Mock response object for RateLimitError
    dummy_response = MagicMock()
    dummy_response.status_code = 429
    rate_err = RateLimitError(
        message="Rate limited",
        response=dummy_response,
        body=None
    )

    # First attempt raises 429, second attempt succeeds
    with patch.object(provider.client.embeddings, "create", side_effect=[rate_err, mock_resp]):
        res = provider.embed_documents(["Retry text"])
        assert res == [[0.9, 0.9]]


# ------------------------------------------------------------------------------
# 2. LLM Provider Unit Tests & Fallback Mechanism
# ------------------------------------------------------------------------------

def test_llm_json_validation_with_repair_retry():
    """Verify that malformed JSON triggers 1 retry prompt with repair error."""
    provider = LLMProvider(
        api_key="mock_key",
        max_retries=2,
        base_delay=0.01,
    )

    bad_output = "Here is your grading: {marks: 4.5, feedback: 'good'}"
    good_output = json.dumps({"marks": 4.5, "feedback": "Good answer with valid points."})

    mock_choice1 = MagicMock()
    mock_choice1.message.content = bad_output
    resp1 = MagicMock(choices=[mock_choice1])

    mock_choice2 = MagicMock()
    mock_choice2.message.content = f"```json\n{good_output}\n```"
    resp2 = MagicMock(choices=[mock_choice2])

    with patch.object(provider.client.chat.completions, "create", side_effect=[resp1, resp2]) as mock_call:
        result = provider.generate_json(
            prompt="Evaluate Q1",
            schema=DummyRubric,
            model="meta-llama/test-model",
            fallback_model=None,
        )
        assert mock_call.call_count == 2
        assert result.marks == 4.5
        assert result.feedback == "Good answer with valid points."
        assert provider.last_metadata is not None
        assert provider.last_metadata.fallback_activated is False
        assert provider.last_metadata.status == "success"


def test_llm_guard_when_key_or_model_missing():
    """Verify explicit exception when LLM_MODEL is accessed empty."""
    provider = LLMProvider(api_key="mock_key")
    with patch.object(settings, "LLM_MODEL", ""):
        with pytest.raises(ValueError, match="LLM_MODEL is not configured"):
            provider.generate_text("Hello")


def test_llm_primary_succeeds_fallback_not_called():
    """1. Primary model succeeds on first attempt: fallback model is never invoked."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)
    good_output = json.dumps({"marks": 5.0, "feedback": "Excellent answer."})
    resp = MagicMock(choices=[MagicMock(message=MagicMock(content=good_output))])

    with patch.object(provider.client.chat.completions, "create", return_value=resp) as mock_call:
        result = provider.generate_json(
            prompt="Grade question 1",
            schema=DummyRubric,
            model="primary-model-v1",
            fallback_model="fallback-model-v2",
        )
        assert mock_call.call_count == 1
        assert mock_call.call_args[1]["model"] == "primary-model-v1"
        assert result.marks == 5.0
        assert provider.last_metadata.fallback_activated is False
        assert provider.last_metadata.model_used == "primary-model-v1"
        assert provider.last_metadata.status == "success"


def test_llm_fallback_on_429_rate_limit():
    """2. Primary model returns HTTP 429 RateLimitError: switches to fallback model."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)
    
    dummy_resp = MagicMock(status_code=429)
    rate_err = RateLimitError(message="Rate limit exceeded", response=dummy_resp, body=None)
    good_output = json.dumps({"marks": 4.0, "feedback": "Solid answer from fallback."})
    fallback_resp = MagicMock(choices=[MagicMock(message=MagicMock(content=good_output))])

    with patch.object(provider.client.chat.completions, "create", side_effect=[rate_err, fallback_resp]) as mock_call:
        result = provider.generate_json(
            prompt="Grade question 2",
            schema=DummyRubric,
            model="primary-model-v1",
            fallback_model="fallback-model-v2",
        )
        assert mock_call.call_count == 2
        assert mock_call.call_args_list[0][1]["model"] == "primary-model-v1"
        assert mock_call.call_args_list[1][1]["model"] == "fallback-model-v2"
        assert result.marks == 4.0
        assert provider.last_metadata.fallback_activated is True
        assert provider.last_metadata.model_used == "fallback-model-v2"
        assert provider.last_metadata.status == "fallback_success"


def test_llm_fallback_on_503_service_unavailable():
    """3. Primary model returns HTTP 503 InternalServerError: switches to fallback model."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)
    
    dummy_resp = MagicMock(status_code=503)
    server_err = InternalServerError(message="Service Unavailable", response=dummy_resp, body=None)
    good_output = json.dumps({"marks": 3.5, "feedback": "Graded by fallback after 503."})
    fallback_resp = MagicMock(choices=[MagicMock(message=MagicMock(content=good_output))])

    with patch.object(provider.client.chat.completions, "create", side_effect=[server_err, fallback_resp]) as mock_call:
        result = provider.generate_json(
            prompt="Grade question 3",
            schema=DummyRubric,
            model="primary-model-v1",
            fallback_model="fallback-model-v2",
        )
        assert result.marks == 3.5
        assert provider.last_metadata.fallback_activated is True
        assert provider.last_metadata.model_used == "fallback-model-v2"
        assert "server_error" in provider.last_metadata.fallback_reason


def test_llm_fallback_on_timeout():
    """4. Primary model connection times out (APITimeoutError): switches to fallback model."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)
    timeout_err = APITimeoutError(request=MagicMock())
    good_output = json.dumps({"marks": 4.5, "feedback": "Graded by fallback after timeout."})
    fallback_resp = MagicMock(choices=[MagicMock(message=MagicMock(content=good_output))])

    with patch.object(provider.client.chat.completions, "create", side_effect=[timeout_err, fallback_resp]):
        result = provider.generate_json(
            prompt="Grade question 4",
            schema=DummyRubric,
            model="primary-model-v1",
            fallback_model="fallback-model-v2",
        )
        assert result.marks == 4.5
        assert provider.last_metadata.fallback_activated is True
        assert provider.last_metadata.model_used == "fallback-model-v2"


def test_llm_fallback_on_invalid_json_after_repair_failure():
    """5. Primary model generates invalid JSON and fails self-repair: switches to fallback."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)

    bad_resp1 = MagicMock(choices=[MagicMock(message=MagicMock(content="Malformed text 1"))])
    bad_resp2 = MagicMock(choices=[MagicMock(message=MagicMock(content="Malformed text 2"))])
    good_output = json.dumps({"marks": 3.0, "feedback": "Valid JSON from fallback."})
    fallback_resp = MagicMock(choices=[MagicMock(message=MagicMock(content=good_output))])

    # 1st call: primary initial attempt (bad)
    # 2nd call: primary repair attempt (bad)
    # 3rd call: fallback attempt (good)
    with patch.object(provider.client.chat.completions, "create", side_effect=[bad_resp1, bad_resp2, fallback_resp]) as mock_call:
        result = provider.generate_json(
            prompt="Grade question 5",
            schema=DummyRubric,
            model="primary-model-v1",
            fallback_model="fallback-model-v2",
        )
        assert mock_call.call_count == 3
        assert result.marks == 3.0
        assert provider.last_metadata.fallback_activated is True
        assert provider.last_metadata.model_used == "fallback-model-v2"


def test_llm_fallback_success_returns_valid_pydantic_model():
    """6. Fallback succeeds and returns properly typed Pydantic BaseModel instance."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)

    server_err = InternalServerError(message="Out of memory", response=MagicMock(status_code=500), body=None)
    good_output = json.dumps({"marks": 5.0, "feedback": "Full score."})
    fallback_resp = MagicMock(choices=[MagicMock(message=MagicMock(content=good_output))])

    with patch.object(provider.client.chat.completions, "create", side_effect=[server_err, fallback_resp]):
        result, metadata = provider.generate_json_with_metadata(
            prompt="Grade question 6",
            schema=DummyRubric,
            model="primary-model-v1",
            fallback_model="fallback-model-v2",
        )
        assert isinstance(result, DummyRubric)
        assert result.marks == 5.0
        assert metadata.model_used == "fallback-model-v2"
        assert metadata.status == "fallback_success"


def test_llm_both_primary_and_fallback_fail():
    """7. Primary and fallback models both fail: controlled error is returned with full audit trail."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)

    err1 = InternalServerError(message="Primary model down", response=MagicMock(status_code=503), body=None)
    err2 = InternalServerError(message="Fallback model also down", response=MagicMock(status_code=503), body=None)

    with patch.object(provider.client.chat.completions, "create", side_effect=[err1, err2]):
        with pytest.raises(RuntimeError, match="Evaluation failed across both primary and fallback models"):
            provider.generate_json(
                prompt="Grade question 7",
                schema=DummyRubric,
                model="primary-model-v1",
                fallback_model="fallback-model-v2",
            )
        assert provider.last_metadata.status == "failed"
        assert provider.last_metadata.fallback_activated is True


def test_llm_fail_fast_on_401_authentication_error():
    """8. Invalid API key (HTTP 401 AuthenticationError): fails fast without attempting fallback."""
    provider = LLMProvider(api_key="mock_key", max_retries=2, base_delay=0.01)
    auth_err = AuthenticationError(message="Incorrect API key", response=MagicMock(status_code=401), body=None)

    with patch.object(provider.client.chat.completions, "create", side_effect=auth_err) as mock_call:
        with pytest.raises(AuthenticationError, match="Incorrect API key"):
            provider.generate_json(
                prompt="Grade question 8",
                schema=DummyRubric,
                model="primary-model-v1",
                fallback_model="fallback-model-v2",
            )
        # Verify fallback was NOT called and no retries wasted
        assert mock_call.call_count == 1
        assert provider.last_metadata.status == "failed"
        assert provider.last_metadata.error_category == "authentication_error"
        assert provider.last_metadata.fallback_activated is False


def test_llm_fail_fast_on_invalid_input():
    """9. Invalid or empty input prompt: raises ValueError immediately without calling any model."""
    provider = LLMProvider(api_key="mock_key")
    with patch.object(provider.client.chat.completions, "create") as mock_call:
        with pytest.raises(ValueError, match="Prompt cannot be empty"):
            provider.generate_json(
                prompt="   ",
                schema=DummyRubric,
                model="primary-model-v1",
                fallback_model="fallback-model-v2",
            )
        assert mock_call.call_count == 0


def test_fallback_model_loaded_from_config():
    """10. Verify LLM_FALLBACK_MODEL is loaded from Settings and defaults properly."""
    assert hasattr(settings, "LLM_FALLBACK_MODEL")
    assert hasattr(settings, "get_llm_fallback_model")
    
    with patch.object(settings, "LLM_FALLBACK_MODEL", "google/gemma-4-26b-a4b-it:free"):
        assert settings.get_llm_fallback_model() == "google/gemma-4-26b-a4b-it:free"

    with patch.object(settings, "LLM_FALLBACK_MODEL", ""):
        assert settings.get_llm_fallback_model() is None


def test_correct_model_id_used_during_fallback():
    """11. Verify exact model strings configured in parameters or settings are forwarded to client."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)

    rate_err = RateLimitError(message="429", response=MagicMock(status_code=429), body=None)
    good_resp = MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({"marks": 4.0, "feedback": "ok"})))])

    with patch.object(provider.client.chat.completions, "create", side_effect=[rate_err, good_resp]) as mock_call:
        provider.generate_json(
            prompt="Check model ID",
            schema=DummyRubric,
            model="google/gemma-4-31b-it:free",
            fallback_model="google/gemma-4-26b-a4b-it:free",
        )
        first_call_model = mock_call.call_args_list[0][1]["model"]
        second_call_model = mock_call.call_args_list[1][1]["model"]
        assert first_call_model == "google/gemma-4-31b-it:free"
        assert second_call_model == "google/gemma-4-26b-a4b-it:free"


def test_prompt_rubric_and_schema_preserved_on_fallback():
    """12. Verify evaluation prompt, system prompt, and schema are identically preserved across primary and fallback."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)

    timeout_err = APITimeoutError(request=MagicMock())
    good_resp = MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({"marks": 5.0, "feedback": "Perfect"})))])

    test_prompt = "EVALUATE: Student answered 7 OSI layers. Rubric: Max marks 5. Evidence: Section 2.1"
    test_system = "You are a senior computer science examiner adhering strictly to marking rubrics."

    with patch.object(provider.client.chat.completions, "create", side_effect=[timeout_err, good_resp]) as mock_call:
        provider.generate_json(
            prompt=test_prompt,
            schema=DummyRubric,
            system_prompt=test_system,
            model="model-alpha",
            fallback_model="model-beta",
            temperature=0.2,
        )
        primary_kwargs = mock_call.call_args_list[0][1]
        fallback_kwargs = mock_call.call_args_list[1][1]

        # Model names differ
        assert primary_kwargs["model"] == "model-alpha"
        assert fallback_kwargs["model"] == "model-beta"

        # Messages (prompts & rubrics), schema instructions, and temperature must be IDENTICAL
        assert primary_kwargs["messages"] == fallback_kwargs["messages"]
        assert primary_kwargs["temperature"] == fallback_kwargs["temperature"]
        assert primary_kwargs["response_format"] == fallback_kwargs["response_format"]


# ------------------------------------------------------------------------------
# 3. Chroma VectorStore Unit Tests
# ------------------------------------------------------------------------------

def test_vector_store_crud_and_filters(tmp_path):
    """Test Chroma VectorStore add, exact filter, query_similar with where, and delete."""
    class FakeEmbeddingProvider:
        def embed_documents(self, texts):
            # Deterministic pseudo-embeddings based on text length
            return [[float(len(t))] * 8 for t in texts]

        def embed_query(self, text):
            return [float(len(text))] * 8

    vstore = VectorStore(
        chroma_dir=tmp_path / "chroma",
        embedding_provider=FakeEmbeddingProvider(),
    )

    chunks = [
        "OSI Layer 1 Physical specifications.",
        "OSI Layer 2 Data Link frame formatting.",
        "General TCP flow control notes.",
    ]
    metadatas = [
        {"basket_id": 10, "doc_id": "key_1", "question_no": "1", "sub_question": "a", "type": "answer_key"},
        {"basket_id": 10, "doc_id": "key_1", "question_no": "1", "sub_question": "b", "type": "answer_key"},
        {"basket_id": 10, "doc_id": "notes_1", "question_no": "none", "sub_question": "", "type": "lecture_notes"},
    ]

    ids = vstore.add_chunks(
        collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
        chunks=chunks,
        metadatas=metadatas,
    )
    assert len(ids) == 3

    # Exact filter lookup
    exact = vstore.get_by_filter(
        collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
        where={"basket_id": 10, "question_no": "1", "sub_question": "a"},
    )
    assert len(exact) == 1
    assert "Physical" in exact[0]["text"]

    # Filtered similarity query
    sim = vstore.query_similar(
        collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
        query_text="Physical layer",
        n_results=2,
        where={"type": "answer_key"},
    )
    assert len(sim) == 2
    for item in sim:
        assert item["metadata"]["type"] == "answer_key"

    # Delete by doc_id
    vstore.delete_by_doc_id(VectorStore.COLLECTION_REFERENCE_CHUNKS, doc_id="key_1")
    remaining_keys = vstore.get_by_filter(
        collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
        where={"doc_id": "key_1"},
    )
    assert len(remaining_keys) == 0

    # Lecture notes should still remain
    notes = vstore.get_by_filter(
        collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
        where={"doc_id": "notes_1"},
    )
    assert len(notes) == 1

    # Delete by basket_id
    vstore.delete_by_basket_id(VectorStore.COLLECTION_REFERENCE_CHUNKS, basket_id=10)
    all_docs = vstore.get_by_filter(
        collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
        where={"basket_id": 10},
    )
    assert len(all_docs) == 0


def _make_stream_chunk(content=None, reasoning=None):
    delta = MagicMock()
    delta.content = content
    delta.reasoning = reasoning
    delta.reasoning_content = None
    delta.model_extra = {}
    return MagicMock(choices=[MagicMock(delta=delta)])


def test_llm_stream_json_primary_success():
    """Streaming discards raw reasoning_delta from user output and streams content_delta + result."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)
    chunks = [
        _make_stream_chunk(reasoning="Checking rubric internally... "),
        _make_stream_chunk(content='{"marks": 4.5, '),
        _make_stream_chunk(content='"feedback": "Well structured."}'),
    ]

    with patch.object(provider.client.chat.completions, "create", return_value=iter(chunks)) as mock_create:
        events = list(
            provider.stream_json_with_metadata(
                prompt="Grade Q1",
                schema=DummyRubric,
                model="primary-model-v1",
                fallback_model="fallback-model-v2",
            )
        )

    types = [e["event"] for e in events]
    assert "model_started" in types
    assert "reasoning_delta" not in types  # Internal CoT must not be streamed to user
    assert "content_delta" in types
    assert types[-1] == "result"
    assert mock_create.call_args[1]["extra_body"] == {"reasoning": {"enabled": False}}
    final = events[-1]
    assert final["result"].marks == 4.5
    assert final["metadata"].status == "success"
    assert final["metadata"].model_used == "primary-model-v1"


def test_llm_stream_json_fallback_on_429():
    """Streaming switches to fallback model on 429 and streams fallback tokens cleanly."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)
    rate_err = RateLimitError(message="429 shared pool busy", response=MagicMock(status_code=429), body=None)
    fallback_chunks = [
        _make_stream_chunk(reasoning="Fallback reasoning..."),
        _make_stream_chunk(content='{"marks": 3.0, "feedback": "Fallback graded."}'),
    ]

    with patch.object(
        provider.client.chat.completions,
        "create",
        side_effect=[rate_err, iter(fallback_chunks)],
    ):
        events = list(
            provider.stream_json_with_metadata(
                prompt="Grade Q2",
                schema=DummyRubric,
                model="primary-model-v1",
                fallback_model="fallback-model-v2",
            )
        )

    types = [e["event"] for e in events]
    assert "fallback" in types
    final = events[-1]
    assert final["event"] == "result"
    assert final["result"].marks == 3.0
    assert final["metadata"].fallback_activated is True
    assert final["metadata"].model_used == "fallback-model-v2"


def test_nemotron_primary_and_gemma_fallback_configured():
    """Verify .env configures NVIDIA Nemotron as primary and Google Gemma as fallback."""
    assert settings.get_llm_model() == "nvidia/nemotron-3.5-lightning:free"
    assert settings.get_llm_fallback_model() == "google/gemma-4-31b-it:free"
    assert settings.get_chat_model() == "nvidia/nemotron-3.5-lightning:free"


def test_llm_stream_json_fail_fast_on_401():
    """Streaming aborts immediately on 401 auth errors without calling fallback."""
    provider = LLMProvider(api_key="mock_key", max_retries=2, base_delay=0.01)
    auth_err = AuthenticationError(message="Invalid key", response=MagicMock(status_code=401), body=None)

    with patch.object(provider.client.chat.completions, "create", side_effect=auth_err) as mock_call:
        with pytest.raises(AuthenticationError, match="Invalid key"):
            list(
                provider.stream_json_with_metadata(
                    prompt="Grade Q3",
                    schema=DummyRubric,
                    model="primary-model-v1",
                    fallback_model="fallback-model-v2",
                )
            )
    assert mock_call.call_count == 1
    assert provider.last_metadata.error_category == "authentication_error"
    assert provider.last_metadata.fallback_activated is False


def test_llm_stream_json_hides_raw_deltas_when_disabled():
    """When emit_raw_deltas=False, streaming emits status without raw JSON content_delta fragments."""
    provider = LLMProvider(api_key="mock_key", max_retries=1, base_delay=0.01)
    chunks = [
        _make_stream_chunk(content='{"marks": 4.0, "feedback": "Concise."}'),
    ]
    with patch.object(provider.client.chat.completions, "create", return_value=iter(chunks)):
        events = list(
            provider.stream_json_with_metadata(
                prompt="Grade Q4",
                schema=DummyRubric,
                model="nvidia/nemotron-3.5-lightning:free",
                fallback_model="google/gemma-4-31b-it:free",
                emit_raw_deltas=False,
            )
        )
    types = [e["event"] for e in events]
    assert "content_delta" not in types
    assert "status" in types
    assert types[-1] == "result"
    assert events[-1]["result"].marks == 4.0


def test_llm_generate_json_falls_back_to_gemini_on_daily_quota():
    """OpenRouter free-models-per-day 429 skips retries and OpenRouter fallback, falling back directly to Gemini."""
    provider = LLMProvider(
        api_key="mock_key",
        max_retries=2,
        base_delay=0.01,
        gemini_api_key="mock_gemini_key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_enabled=True,
    )
    daily_429 = RateLimitError(
        message="Rate limit exceeded: free-models-per-day",
        response=MagicMock(status_code=429),
        body=None,
    )
    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.return_value = MagicMock(
        text='{"marks": 4.5, "feedback": "Graded by Gemini fallback"}'
    )
    provider._gemini_client = mock_gemini_client

    with patch.object(provider.client.chat.completions, "create", side_effect=daily_429) as mock_or:
        res = provider.generate_json(
            prompt="Grade answer",
            schema=DummyRubric,
            model="nvidia/nemotron-3.5-lightning:free",
            fallback_model="google/gemma-4-31b-it:free",
        )

    assert mock_or.call_count == 1
    assert mock_gemini_client.models.generate_content.call_count == 1
    assert res.marks == 4.5
    assert res.feedback == "Graded by Gemini fallback"
    assert provider.last_metadata.status == "fallback_success"
    assert provider.last_metadata.fallback_activated is True
    assert provider.last_metadata.model_used == "gemini-3.5-flash-lite"


def test_llm_stream_json_falls_back_to_gemini_after_openrouter_fallback_fails():
    """Streamed evaluation falls back to Gemini if both primary and OpenRouter fallback fail."""
    provider = LLMProvider(
        api_key="mock_key",
        max_retries=0,
        base_delay=0.01,
        gemini_api_key="mock_gemini_key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_enabled=True,
    )
    err_500 = InternalServerError(message="Primary down", response=MagicMock(status_code=500), body=None)
    err_429 = RateLimitError(message="Fallback busy", response=MagicMock(status_code=429), body=None)

    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.return_value = MagicMock(
        text='{"marks": 3.5, "feedback": "Gemini stream fallback"}'
    )
    provider._gemini_client = mock_gemini_client

    with patch.object(provider.client.chat.completions, "create", side_effect=[err_500, err_429]) as mock_or:
        events = list(
            provider.stream_json_with_metadata(
                prompt="Grade Q2",
                schema=DummyRubric,
                model="nvidia/nemotron-3.5-lightning:free",
                fallback_model="google/gemma-4-31b-it:free",
            )
        )

    assert mock_or.call_count == 2
    assert mock_gemini_client.models.generate_content.call_count == 1
    fallback_events = [e for e in events if e["event"] == "fallback"]
    assert len(fallback_events) == 2
    assert fallback_events[-1]["fallback_model"] == "gemini-3.5-flash-lite"
    assert events[-1]["event"] == "result"
    assert events[-1]["result"].marks == 3.5
    assert events[-1]["metadata"].model_used == "gemini-3.5-flash-lite"


def test_llm_generate_text_and_stream_text_fallback_to_gemini():
    """generate_text and stream_text fall back to Gemini on OpenRouter 429 daily limit."""
    provider = LLMProvider(
        api_key="mock_key",
        max_retries=2,
        base_delay=0.01,
        gemini_api_key="mock_gemini_key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_enabled=True,
    )
    daily_429 = RateLimitError(
        message="Rate limit exceeded: free-models-per-day",
        response=MagicMock(status_code=429),
        body=None,
    )
    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.return_value = MagicMock(text="Answer from Gemini.")
    mock_gemini_client.models.generate_content_stream.return_value = iter(
        [MagicMock(text="Streamed "), MagicMock(text="from Gemini.")]
    )
    provider._gemini_client = mock_gemini_client

    with patch.object(provider.client.chat.completions, "create", side_effect=daily_429):
        text = provider.generate_text(
            prompt="Explain marks",
            model="nvidia/nemotron-3.5-lightning:free",
            fallback_model="google/gemma-4-31b-it:free",
        )
    assert text == "Answer from Gemini."
    assert provider.last_metadata.status == "fallback_success"
    assert provider.last_metadata.model_used == "gemini-3.5-flash-lite"

    with patch.object(provider.client.chat.completions, "create", side_effect=daily_429):
        events = list(
            provider.stream_text(
                prompt="Explain marks",
                model="nvidia/nemotron-3.5-lightning:free",
                fallback_model="google/gemma-4-31b-it:free",
            )
        )
    delta_events = [e for e in events if e["event"] == "delta"]
    assert [e["delta"] for e in delta_events] == ["Streamed ", "from Gemini."]
    assert events[-1]["event"] == "result"
    assert events[-1]["text"] == "Streamed from Gemini."
    assert events[-1]["metadata"].model_used == "gemini-3.5-flash-lite"


def test_llm_fail_fast_401_does_not_trigger_gemini_fallback():
    """401 authentication errors abort immediately without calling Gemini fallback."""
    provider = LLMProvider(
        api_key="mock_key",
        max_retries=1,
        base_delay=0.01,
        gemini_api_key="mock_gemini_key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_enabled=True,
    )
    auth_err = AuthenticationError(message="Invalid key", response=MagicMock(status_code=401), body=None)
    mock_gemini_client = MagicMock()
    provider._gemini_client = mock_gemini_client

    with patch.object(provider.client.chat.completions, "create", side_effect=auth_err):
        with pytest.raises(AuthenticationError, match="Invalid key"):
            provider.generate_json(
                prompt="Grade Q5",
                schema=DummyRubric,
                model="nvidia/nemotron-3.5-lightning:free",
                fallback_model="google/gemma-4-31b-it:free",
            )

    assert mock_gemini_client.models.generate_content.call_count == 0


def test_embedding_daily_quota_fails_fast_without_retry(tmp_path):
    """OpenRouter free-models-per-day 429 fails fast on attempt 1 without exponential-backoff sleeps."""
    provider = EmbeddingProvider(
        api_key="mock_key",
        embedding_dim=4,
        cache_dir=tmp_path,
        max_retries=5,
        base_delay=5.0,
    )
    daily_429 = RateLimitError(
        message="Rate limit exceeded: free-models-per-day",
        response=MagicMock(status_code=429),
        body=None,
    )
    with patch.object(provider.client.embeddings, "create", side_effect=daily_429) as mock_embed:
        with pytest.raises(RateLimitError, match="free-models-per-day"):
            provider.embed_query("test query")
    assert mock_embed.call_count == 1


def test_prefer_gemini_eval_fast_path_and_openrouter_fallback():
    """prefer_gemini_eval uses Gemini first for speed and falls back to OpenRouter on Gemini 503."""
    provider = LLMProvider(
        api_key="mock_key",
        max_retries=0,
        base_delay=0.01,
        gemini_api_key="mock_gemini_key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_enabled=True,
        prefer_gemini_eval=True,
    )
    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.return_value = MagicMock(
        text='{"marks": 4.0, "feedback": "Fast Gemini eval"}'
    )
    provider._gemini_client = mock_gemini_client

    with patch.object(provider.client.chat.completions, "create") as mock_or:
        events = list(
            provider.stream_json_with_metadata(
                prompt="Grade Q1",
                schema=DummyRubric,
            )
        )
    assert mock_or.call_count == 0
    assert events[-1]["event"] == "result"
    assert events[-1]["result"].marks == 4.0
    assert events[-1]["metadata"].model_used == "gemini-3.5-flash-lite"

    # Now simulate Gemini 503 UNAVAILABLE -> falls back cleanly to OpenRouter
    err_503 = RuntimeError("503 UNAVAILABLE")
    err_503.code = 503
    mock_gemini_client.models.generate_content.side_effect = err_503
    good_or = MagicMock(choices=[MagicMock(message=MagicMock(content='{"marks": 3.5, "feedback": "OpenRouter fallback"}'))])
    with patch.object(provider.client.chat.completions, "create", return_value=good_or) as mock_or:
        res = provider.generate_json(prompt="Grade Q1", schema=DummyRubric)
    assert mock_or.call_count == 1
    assert res.marks == 3.5
    assert res.feedback == "OpenRouter fallback"


def test_timeout_tries_openrouter_fallback_then_gemini_503_retry_succeeds():
    """Timeout on primary tries OpenRouter fallback first (never skipped), then Gemini retries 503 and succeeds."""
    provider = LLMProvider(
        api_key="mock_key",
        max_retries=2,
        base_delay=0.01,
        gemini_api_key="mock_gemini_key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_enabled=True,
        prefer_gemini_eval=False,
    )
    timeout_err = APITimeoutError(request=MagicMock())
    fb_429 = RateLimitError(message="Fallback rate limited", response=MagicMock(status_code=429), body=None)

    gem_503 = RuntimeError("503 UNAVAILABLE")
    gem_503.code = 503
    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.side_effect = [
        gem_503,
        MagicMock(text='{"marks": 4.0, "feedback": "Recovered after Gemini 503 retry"}'),
    ]
    provider._gemini_client = mock_gemini_client

    # Primary attempts (2 due to max_retries=2) + OpenRouter fallback attempts (2) = 4 OpenRouter calls, then Gemini (2)
    with patch.object(
        provider.client.chat.completions,
        "create",
        side_effect=[timeout_err, timeout_err, fb_429, fb_429],
    ) as mock_or:
        res, meta = provider.generate_json_with_metadata(
            prompt="Grade Q1",
            schema=DummyRubric,
            model="nvidia/nemotron-3.5-lightning:free",
            fallback_model="google/gemma-4-31b-it:free",
        )

    assert mock_or.call_count == 4
    assert mock_gemini_client.models.generate_content.call_count == 2
    assert res.marks == 4.0
    assert meta.status == "fallback_success"
    assert meta.model_used == "gemini-3.5-flash-lite"


def test_both_providers_fail_timeout_and_503_sanitized_message():
    """Both OpenRouter timeout and persistent Gemini 503 fail cleanly with secret-free error."""
    provider = LLMProvider(
        api_key="sk-secret-openrouter-token-123",
        max_retries=1,
        base_delay=0.01,
        gemini_api_key="AQ.secretGeminiKey123",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_enabled=True,
        prefer_gemini_eval=False,
    )
    timeout_err = APITimeoutError(request=MagicMock())
    gem_503 = RuntimeError("503 UNAVAILABLE with key AQ.secretGeminiKey123")
    gem_503.code = 503
    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.side_effect = gem_503
    provider._gemini_client = mock_gemini_client

    with patch.object(provider.client.chat.completions, "create", side_effect=[timeout_err, timeout_err]):
        with pytest.raises(RuntimeError, match="Evaluation failed across both primary and fallback models") as exc_info:
            provider.generate_json(
                prompt="Grade Q1",
                schema=DummyRubric,
                model="nvidia/nemotron-3.5-lightning:free",
                fallback_model="google/gemma-4-31b-it:free",
            )
    err_str = str(exc_info.value)
    assert "sk-secret" not in err_str
    assert "AQ.secretGeminiKey123" not in err_str
    assert provider.last_metadata.status == "failed"
