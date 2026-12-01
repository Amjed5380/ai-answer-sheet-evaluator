import os
import json
import time
import hashlib
import random
from pathlib import Path
from typing import List, Optional
from openai import OpenAI, RateLimitError, InternalServerError, APIConnectionError, APIStatusError
from app.config import settings
from app.utils.logging_config import logger


class EmbeddingProvider:
    """
    OpenRouter OpenAI-compatible Embedding Provider.
    Features:
    - Reads OPENROUTER_API_KEY, OPENROUTER_BASE_URL, EMBEDDING_MODEL, EMBEDDING_DIM
    - Configurable task prefixes: EMBED_QUERY_PREFIX and EMBED_PASSAGE_PREFIX
    - Batching of requests
    - Exponential-backoff retry on 429 and 5xx errors
    - Vector dimension validation against EMBEDDING_DIM
    - Local disk caching to prevent re-embedding identical text
    - Sanitized logging (never logs API keys)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        embedding_dim: Optional[int] = None,
        query_prefix: Optional[str] = None,
        passage_prefix: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        max_retries: int = 5,
        base_delay: float = 2.0,
        batch_size: int = 16,
    ):
        self._api_key = api_key
        self.base_url = base_url or settings.OPENROUTER_BASE_URL
        self.model = model or settings.EMBEDDING_MODEL
        self.embedding_dim = embedding_dim if embedding_dim is not None else settings.EMBEDDING_DIM
        self.query_prefix = query_prefix if query_prefix is not None else settings.EMBED_QUERY_PREFIX
        self.passage_prefix = passage_prefix if passage_prefix is not None else settings.EMBED_PASSAGE_PREFIX
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.batch_size = batch_size

        # Cache setup
        cache_base = cache_dir or (settings.STORAGE_DIR / "cache")
        cache_base.mkdir(parents=True, exist_ok=True)
        self.cache_file = cache_base / "embeddings_cache.json"
        self._cache = self._load_cache()

        self._client: Optional[OpenAI] = None

    def _get_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        return settings.get_openrouter_api_key()

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            key = self._get_api_key()
            self._client = OpenAI(
                api_key=key,
                base_url=self.base_url,
                default_headers={
                    "HTTP-Referer": "http://localhost:8000",
                    "X-Title": "AI Answer Sheet Evaluator",
                },
            )
        return self._client

    def _load_cache(self) -> dict:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load embeddings cache from {self.cache_file}: {e}")
        return {}

    def _save_cache(self):
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self._cache, f)
        except Exception as e:
            logger.warning(f"Failed to save embeddings cache to {self.cache_file}: {e}")

    def _cache_key(self, text: str) -> str:
        content = f"{self.model}:{text}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _call_api_with_retry(self, batch_texts: List[str]) -> List[List[float]]:
        """Call OpenRouter embeddings API with exponential backoff for 429 and 5xx."""
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch_texts,
                )
                embeddings = [item.embedding for item in response.data]
                
                # Dimension check
                for vec in embeddings:
                    if len(vec) != self.embedding_dim:
                        raise ValueError(
                            f"Embedding dimension mismatch: configured EMBEDDING_DIM is {self.embedding_dim}, "
                            f"but model '{self.model}' returned vector of length {len(vec)}."
                        )
                return embeddings

            except (RateLimitError, InternalServerError, APIConnectionError, APIStatusError) as e:
                # Check status code if available
                status_code = getattr(e, "status_code", None)
                is_retryable = (
                    isinstance(e, (RateLimitError, InternalServerError, APIConnectionError))
                    or (status_code and (status_code == 429 or status_code >= 500))
                )
                if is_retryable and attempt < self.max_retries:
                    delay = min(self.base_delay * (2 ** (attempt - 1)) + random.uniform(0.1, 0.5), 30.0)
                    logger.warning(
                        f"Embedding API temporary error (status={status_code}): {e}. "
                        f"Retrying attempt {attempt}/{self.max_retries} in {delay:.2f}s..."
                    )
                    time.sleep(delay)
                else:
                    logger.error(f"Embedding API call failed permanently after attempt {attempt}: {e}")
                    raise

            except ValueError:
                # Re-raise dimension mismatches directly
                raise

            except Exception as e:
                logger.error(f"Unexpected error calling embedding API: {e}")
                raise

        raise RuntimeError(f"Failed to generate embeddings after {self.max_retries} attempts.")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of document passages, using the cache for already-embedded texts
        and prepending EMBED_PASSAGE_PREFIX if configured.
        """
        if not texts:
            return []

        results: List[Optional[List[float]]] = [None] * len(texts)
        missing_indices: List[int] = []
        missing_texts_to_send: List[str] = []

        # 1. Check cache
        for idx, text in enumerate(texts):
            ckey = self._cache_key(text)
            if ckey in self._cache:
                results[idx] = self._cache[ckey]
            else:
                missing_indices.append(idx)
                # Apply passage prefix if configured
                formatted = f"{self.passage_prefix}{text}" if self.passage_prefix else text
                missing_texts_to_send.append(formatted)

        # 2. Embed missing items in batches
        if missing_indices:
            new_embeddings: List[List[float]] = []
            for i in range(0, len(missing_texts_to_send), self.batch_size):
                batch = missing_texts_to_send[i : i + self.batch_size]
                batch_vectors = self._call_api_with_retry(batch)
                new_embeddings.extend(batch_vectors)

            # Store in cache and populate results
            for idx, vec in zip(missing_indices, new_embeddings):
                results[idx] = vec
                ckey = self._cache_key(texts[idx])
                self._cache[ckey] = vec

            self._save_cache()

        return [vec for vec in results if vec is not None]

    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single search query, applying EMBED_QUERY_PREFIX if configured.
        """
        ckey = self._cache_key(text)
        if ckey in self._cache:
            return self._cache[ckey]

        formatted = f"{self.query_prefix}{text}" if self.query_prefix else text
        vectors = self._call_api_with_retry([formatted])
        vector = vectors[0]

        self._cache[ckey] = vector
        self._save_cache()
        return vector
