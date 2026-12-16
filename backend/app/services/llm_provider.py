import json
import time
import random
import re
import threading
from dataclasses import dataclass
from typing import Type, TypeVar, Optional, Any, Tuple, Iterator, Dict
import httpx
from pydantic import BaseModel, ValidationError
from google import genai
from google.genai import types
from openai import (
    OpenAI,
    RateLimitError,
    InternalServerError,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    BadRequestError,
    APIStatusError,
)
from app.config import settings
from app.utils.logging_config import logger

T = TypeVar("T", bound=BaseModel)


def _compact_json_schema(
    node: Any,
    defs: Optional[Dict[str, Any]] = None,
    is_properties_map: bool = False,
    seen_refs: Optional[set] = None,
) -> Any:
    """Inline $defs/$ref and strip verbose Pydantic metadata while preserving JSON Schema types & required fields."""
    if defs is None and isinstance(node, dict):
        defs = node.get("$defs") or {}
    if seen_refs is None:
        seen_refs = set()

    if isinstance(node, dict):
        if not is_properties_map and "$ref" in node and isinstance(node["$ref"], str):
            ref_name = node["$ref"].rsplit("/", 1)[-1]
            if ref_name in defs and ref_name not in seen_refs:
                return _compact_json_schema(
                    defs[ref_name],
                    defs=defs,
                    is_properties_map=False,
                    seen_refs=seen_refs | {ref_name},
                )
        compacted = {}
        for k, v in node.items():
            if not is_properties_map and k in ("title", "description", "default", "$defs"):
                continue
            compacted[k] = _compact_json_schema(
                v,
                defs=defs,
                is_properties_map=(not is_properties_map and k == "properties"),
                seen_refs=seen_refs,
            )
        return compacted
    if isinstance(node, list):
        return [
            _compact_json_schema(item, defs=defs, is_properties_map=False, seen_refs=seen_refs)
            for item in node
        ]
    return node


@dataclass
class LLMExecutionMetadata:
    """
    Audit metadata describing how an evaluation or generation request was executed.
    Enables transparency into which model actually performed the evaluation.
    """
    primary_model: str
    fallback_model: Optional[str]
    model_used: str
    fallback_activated: bool
    fallback_reason: Optional[str]
    attempts: int
    duration_seconds: float
    status: str  # "success", "fallback_success", "failed"
    error_category: Optional[str] = None
    fallback_enabled: bool = True
    structured_output_mode: str = "json_object"


class LLMProvider:
    """
    OpenRouter OpenAI-compatible LLM Provider with Controlled Model Fallback.
    Features:
    - Text and structured JSON generation
    - Pydantic schema validation with automatic 1-retry self-repair
    - Exponential-backoff retry on transient HTTP errors (429, 5xx, timeouts)
    - Controlled multi-model fallback: switches to LLM_FALLBACK_MODEL on eligible failures (when LLM_FALLBACK_ENABLED=True)
    - Fail-fast protection: never attempts fallback on auth (401), permission (403), or bad input (400)
    - Full execution transparency: tracks metadata, duration, attempts, and model used
    - Sanitized logging (never logs API keys or secrets)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: Optional[int] = None,
        base_delay: float = 1.5,
        timeout: Optional[float] = None,
        fallback_enabled: Optional[bool] = None,
        gemini_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
        gemini_fallback_enabled: Optional[bool] = None,
        prefer_gemini_eval: Optional[bool] = None,
    ):
        self._api_key = api_key
        self.base_url = base_url or settings.OPENROUTER_BASE_URL
        self.max_retries = max_retries if max_retries is not None else settings.LLM_MAX_RETRIES
        self.base_delay = base_delay
        self.timeout = timeout if timeout is not None else settings.LLM_TIMEOUT_SECONDS
        self.fallback_enabled = (
            fallback_enabled if fallback_enabled is not None else settings.LLM_FALLBACK_ENABLED
        )
        self._gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model or settings.GEMINI_MODEL
        if gemini_fallback_enabled is not None:
            self.gemini_fallback_enabled = gemini_fallback_enabled
        else:
            # Auto-enable Gemini fallback in production (when using settings OpenRouter key)
            # or when a caller explicitly passes gemini_api_key, keeping OpenRouter-only
            # mock unit tests isolated.
            self.gemini_fallback_enabled = bool(
                settings.GEMINI_FALLBACK_ENABLED
                and (self._api_key is None or self._gemini_api_key is not None)
            )
        self._client: Optional[OpenAI] = None
        self._gemini_client: Optional[genai.Client] = None
        self._lock = threading.Lock()
        self._thread_local = threading.local()
        self._unsupported_gemini_schemas: set[str] = set()
        if prefer_gemini_eval is not None:
            self.prefer_gemini_eval = prefer_gemini_eval
        else:
            self.prefer_gemini_eval = bool(
                settings.GEMINI_FAST_EVAL_ENABLED
                and self._api_key is None
                and self._gemini_api_key is None
                and self._can_use_gemini_fallback()
            )
        self.last_metadata: Optional[LLMExecutionMetadata] = None
        self._last_structured_mode: str = "json_object"

    def _get_structured_mode(self) -> str:
        return getattr(self._thread_local, "structured_mode", self._last_structured_mode)

    def _set_structured_mode(self, mode: str) -> None:
        self._thread_local.structured_mode = mode
        self._last_structured_mode = mode

    def _set_metadata(self, meta: LLMExecutionMetadata) -> LLMExecutionMetadata:
        self._thread_local.last_metadata = meta
        self.last_metadata = meta
        return meta

    def _get_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        return settings.get_openrouter_api_key()

    def _get_gemini_api_key(self) -> Optional[str]:
        if self._gemini_api_key is not None:
            return self._gemini_api_key or None
        return settings.get_gemini_api_key()

    def _can_use_gemini_fallback(self) -> bool:
        return bool(self.gemini_fallback_enabled and self._get_gemini_api_key())

    @property
    def gemini_client(self) -> genai.Client:
        """Lazy-initialized thread-safe Gemini client with explicit HTTP timeout used for fallback."""
        if self._gemini_client is None:
            with self._lock:
                if self._gemini_client is None:
                    api_key = self._get_gemini_api_key()
                    if not api_key:
                        raise ValueError("GEMINI_API_KEY is not configured for fallback.")
                    timeout_ms = int(max(float(self.timeout or 45.0), 15.0) * 1000)
                    try:
                        self._gemini_client = genai.Client(
                            api_key=api_key,
                            http_options=types.HttpOptions(timeout=timeout_ms),
                        )
                    except TypeError:
                        self._gemini_client = genai.Client(api_key=api_key)
        return self._gemini_client

    @staticmethod
    def _is_daily_quota_error(error: Exception) -> bool:
        """Detect OpenRouter daily free-tier pool exhaustion that retries cannot clear."""
        msg = str(error).lower()
        return (
            "free-models-per-day" in msg
            or "daily_limit" in msg
            or "free_daily_limit" in msg
        )

    @staticmethod
    def _extract_http_status(error: Optional[Exception]) -> Optional[int]:
        """Extract HTTP status code cleanly from OpenAI/OpenRouter/Gemini/httpx exceptions."""
        if error is None:
            return None
        for attr in ("status_code", "code"):
            val = getattr(error, attr, None)
            if isinstance(val, int) and 100 <= val < 600:
                return val
        msg = str(error)
        match = re.search(r"\b(400|401|403|404|408|429|500|502|503|504)\b", msg)
        return int(match.group(1)) if match else None

    @staticmethod
    def _sanitize_error_reason(error: Optional[Exception]) -> str:
        """Produce a short, secret-free failure reason string for structured logs."""
        if error is None:
            return "none"
        msg = re.sub(r"sk-[a-zA-Z0-9_-]+|AQ\.[a-zA-Z0-9_.-]+", "[REDACTED]", str(error))
        msg = re.sub(r"\s+", " ", msg).strip()
        return f"{type(error).__name__}: {msg[:160]}" if msg else type(error).__name__

    def _log_llm_attempt(
        self,
        *,
        provider: str,
        model: str,
        duration_seconds: float,
        retry_count: int,
        fallback_status: str,
        error: Optional[Exception] = None,
        level: str = "info",
    ) -> None:
        """Structured, sanitized observability log line (never logs API keys or student text)."""
        status_code = self._extract_http_status(error)
        reason = self._sanitize_error_reason(error) if error is not None else "ok"
        msg = (
            f"[LLM] provider={provider} model={model} duration={duration_seconds:.3f}s "
            f"http_status={status_code if status_code is not None else 'n/a'} "
            f"retries={retry_count} fallback_status={fallback_status} reason={reason}"
        )
        log_fn = getattr(logger, level, logger.info)
        log_fn(msg)

    def _should_skip_openrouter_fallback(self, primary_error: Exception) -> bool:
        """Only bypass secondary OpenRouter models when OpenRouter reports account-wide daily quota exhaustion."""
        return bool(self._can_use_gemini_fallback() and self._is_daily_quota_error(primary_error))

    @property
    def client(self) -> OpenAI:
        with self._lock:
            if self._client is None:
                key = self._get_api_key()
                read_t = max(float(self.timeout or 45.0), 5.0)
                conn_t = min(float(getattr(settings, "LLM_CONNECT_TIMEOUT_SECONDS", 8.0)), read_t)
                self._client = OpenAI(
                    api_key=key,
                    base_url=self.base_url,
                    timeout=httpx.Timeout(
                        read_t,
                        connect=conn_t,
                        write=min(15.0, read_t),
                        pool=min(10.0, read_t),
                    ),
                    max_retries=0,  # Retries controlled explicitly with logging & backoff below
                    default_headers={
                        "HTTP-Referer": "http://localhost:8000",
                        "X-Title": "AI Answer Sheet Evaluator",
                    },
                )
            return self._client

    def _is_eligible_for_fallback(self, error: Exception) -> Tuple[bool, str]:
        """
        Determine whether an error qualifies for secondary model fallback.
        
        Fail-Fast Conditions (Do NOT fallback):
        - Authentication failures (HTTP 401)
        - Permission/access failures (HTTP 403)
        - Bad requests / invalid client input (HTTP 400)
        - Configuration errors (missing API key or model)
        - Empty or invalid input prompts
        
        Eligible Fallback Conditions (DO fallback):
        - Rate limits (HTTP 429)
        - Upstream server errors (HTTP 500, 502, 503, 504)
        - Network connection drops and timeouts
        - Structured JSON schema validation failures after internal model repair
        """
        # 1. Fail-fast conditions
        if isinstance(error, AuthenticationError):
            return False, "authentication_error"
        if isinstance(error, PermissionDeniedError):
            return False, "permission_denied"
        if isinstance(error, BadRequestError):
            return False, "bad_request"
        if isinstance(error, ValueError):
            err_msg = str(error).lower()
            if "api key" in err_msg or "not configured" in err_msg or "cannot be empty" in err_msg:
                return False, "configuration_or_input_error"

        # 2. Eligible recovery conditions
        if isinstance(error, RateLimitError):
            return True, "rate_limit"
        if isinstance(error, InternalServerError):
            return True, "server_error"
        if isinstance(error, (APIConnectionError, APITimeoutError)):
            return True, "connection_or_timeout"
        if isinstance(error, APIStatusError):
            status = getattr(error, "status_code", None)
            if status == 429:
                return True, "rate_limit"
            if status and status >= 500:
                return True, "server_error"
            if status in (401, 403, 400):
                return False, f"http_status_{status}"
            return True, f"api_status_{status}"
        if isinstance(error, (ValidationError, json.JSONDecodeError, ValueError)):
            return True, "schema_validation_error"
        gemini_code = getattr(error, "code", None)
        if isinstance(gemini_code, int):
            if gemini_code == 429:
                return True, "rate_limit"
            if gemini_code >= 500:
                return True, "server_error"
            if gemini_code in (401, 403):
                return False, f"http_status_{gemini_code}"
        if isinstance(error, (TimeoutError, ConnectionError, httpx.TimeoutException)):
            return True, "connection_or_timeout"

        return False, "unexpected_error"

    def _create_completion_with_retry(
        self,
        model: str,
        messages: list,
        temperature: float = 0.0,
        response_format: Optional[dict] = None,
        stream: bool = False,
        suppress_reasoning: bool = True,
    ) -> Any:
        """
        Execute OpenRouter chat.completions.create with exponential backoff on transient errors
        (429, 5xx, timeouts). Fail-fast errors (401, 403, 400) abort immediately.
        """
        use_reasoning_opt = suppress_reasoning
        use_response_format = response_format is not None
        self._set_structured_mode("json_object" if use_response_format else "prompt_json")
        max_attempts = max(1, int(self.max_retries or 1))
        attempt = 1
        config_probes = 0
        self._thread_local.last_retries = 0

        while attempt <= max_attempts:
            t_req = time.time()
            try:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "stream": stream,
                }
                if use_response_format and response_format:
                    kwargs["response_format"] = response_format
                if use_reasoning_opt:
                    kwargs["extra_body"] = {"reasoning": {"enabled": False}}

                res = self.client.chat.completions.create(**kwargs)
                self._thread_local.last_retries = attempt - 1
                return res

            except BadRequestError as e:
                err_low = str(e).lower()
                if config_probes < 2 and use_reasoning_opt and ("reasoning" in err_low or "extra_body" in err_low):
                    logger.warning(f"Model '{model}' rejected reasoning extra_body; retrying without it.")
                    use_reasoning_opt = False
                    config_probes += 1
                    continue
                if config_probes < 2 and use_response_format and ("response_format" in err_low or "json_object" in err_low or "json mode" in err_low):
                    logger.warning(f"Model '{model}' rejected json_object format; switching to prompt JSON.")
                    use_response_format = False
                    self._set_structured_mode("prompt_json")
                    config_probes += 1
                    continue
                self._log_llm_attempt(
                    provider="openrouter",
                    model=model,
                    duration_seconds=time.time() - t_req,
                    retry_count=attempt - 1,
                    fallback_status="fail_fast",
                    error=e,
                    level="error",
                )
                raise

            except (AuthenticationError, PermissionDeniedError) as e:
                self._log_llm_attempt(
                    provider="openrouter",
                    model=model,
                    duration_seconds=time.time() - t_req,
                    retry_count=attempt - 1,
                    fallback_status="fail_fast",
                    error=e,
                    level="error",
                )
                raise

            except (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError, APIStatusError, httpx.TimeoutException) as e:
                status_code = self._extract_http_status(e)
                is_retryable = (
                    isinstance(e, (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError, httpx.TimeoutException))
                    or (status_code is not None and (status_code == 429 or status_code >= 500))
                )
                if is_retryable and attempt < max_attempts and not self._is_daily_quota_error(e):
                    delay = min(self.base_delay * (2 ** (attempt - 1)) + random.uniform(0.1, 0.4), 15.0)
                    self._log_llm_attempt(
                        provider="openrouter",
                        model=model,
                        duration_seconds=time.time() - t_req,
                        retry_count=attempt,
                        fallback_status="retrying",
                        error=e,
                        level="warning",
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                self._thread_local.last_retries = attempt - 1
                self._log_llm_attempt(
                    provider="openrouter",
                    model=model,
                    duration_seconds=time.time() - t_req,
                    retry_count=attempt - 1,
                    fallback_status="exhausted",
                    error=e,
                    level="error",
                )
                raise

            except Exception as e:
                self._log_llm_attempt(
                    provider="openrouter",
                    model=model,
                    duration_seconds=time.time() - t_req,
                    retry_count=attempt - 1,
                    fallback_status="error",
                    error=e,
                    level="error",
                )
                raise

        raise RuntimeError(f"Failed LLM completion on model '{model}' after {max_attempts} attempts.")

    def _call_completions_with_retry(
        self,
        model: str,
        messages: list,
        temperature: float = 0.0,
        response_format: Optional[dict] = None,
    ) -> str:
        """Non-streaming completion helper returning non-empty message text."""
        response = self._create_completion_with_retry(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format=response_format,
            stream=False,
        )
        choices = getattr(response, "choices", None) or []
        content = getattr(getattr(choices[0], "message", None), "content", None) if choices else None
        if not content or not str(content).strip():
            raise ValueError(f"Model '{model}' returned an empty completion payload.")
        return str(content)

    @staticmethod
    def _extract_delta_parts(chunk: Any) -> Tuple[str, str]:
        """Extract (reasoning_delta, content_delta) from an OpenAI/OpenRouter stream chunk."""
        choices = getattr(chunk, "choices", None)
        if not choices:
            return "", ""
        delta = getattr(choices[0], "delta", None)
        if delta is None:
            return "", ""

        content = getattr(delta, "content", None) or ""
        reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
        if not reasoning:
            extra = getattr(delta, "model_extra", None)
            if isinstance(extra, dict):
                reasoning = extra.get("reasoning") or extra.get("reasoning_content")
        return (reasoning or ""), content

    def _stream_completions_with_retry(
        self,
        model: str,
        messages: list,
        temperature: float = 0.0,
        response_format: Optional[dict] = None,
    ) -> Iterator[Tuple[str, str]]:
        """Yield (reasoning_delta, content_delta) tuples from a streamed OpenRouter completion."""
        stream = self._create_completion_with_retry(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format=response_format,
            stream=True,
        )
        deadline = time.monotonic() + max(float(self.timeout or 45.0), 5.0)
        try:
            for chunk in stream:
                if time.monotonic() > deadline:
                    raise APITimeoutError(request=httpx.Request("POST", self.base_url))
                reasoning_delta, content_delta = self._extract_delta_parts(chunk)
                if reasoning_delta or content_delta:
                    yield reasoning_delta, content_delta
        except httpx.TimeoutException as te:
            raise APITimeoutError(request=httpx.Request("POST", self.base_url)) from te

    def _extract_json_text(self, raw_content: str) -> str:
        """Extract JSON from raw content, stripping markdown code fences if present."""
        text = raw_content.strip()
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]
        return text

    def _build_json_messages(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: str = "",
    ) -> Tuple[str, list]:
        """Build system+user message list enforcing compact single-line JSON adherence."""
        compact_schema = _compact_json_schema(schema.model_json_schema())
        schema_json = json.dumps(compact_schema, separators=(",", ":"))
        json_instruction = (
            "\n\nRespond with ONLY valid JSON adhering to this schema "
            "(return a JSON data object, never wrap inside 'properties' or 'items'):\n"
            f"{schema_json}"
        )
        combined_system = (system_prompt + json_instruction).strip()
        messages = [
            {"role": "system", "content": combined_system},
            {"role": "user", "content": prompt},
        ]
        return combined_system, messages

    @staticmethod
    def _build_repair_messages(
        combined_system: str,
        prompt: str,
        raw_output: str,
        error: Exception,
    ) -> list:
        """Build 1-turn JSON self-repair messages after validation failure."""
        return [
            {"role": "system", "content": combined_system},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": raw_output},
            {
                "role": "user",
                "content": (
                    f"Your previous output failed JSON validation with the following error:\n{error}\n\n"
                    f"Please output ONLY corrected, valid JSON conforming exactly to the required schema."
                ),
            },
        ]

    @staticmethod
    def _unwrap_schema_artifacts(obj: Any) -> Any:
        """Unwrap accidental JSON-Schema wrappers ('properties' / 'items') emitted by lightweight models."""
        if isinstance(obj, list):
            return [LLMProvider._unwrap_schema_artifacts(item) for item in obj]
        if isinstance(obj, dict):
            if (
                "properties" in obj
                and isinstance(obj["properties"], dict)
                and set(obj.keys()) <= {"properties", "required", "type", "title", "description"}
            ):
                return LLMProvider._unwrap_schema_artifacts(obj["properties"])
            if (
                "items" in obj
                and isinstance(obj["items"], list)
                and set(obj.keys()) <= {"items", "type", "title", "description"}
            ):
                return LLMProvider._unwrap_schema_artifacts(obj["items"])
            return {k: LLMProvider._unwrap_schema_artifacts(v) for k, v in obj.items()}
        return obj

    def _validate_or_raise_repair_error(
        self,
        model: str,
        schema: Type[T],
        raw_output: str,
        is_repaired: bool = False,
    ) -> T:
        cleaned = self._extract_json_text(raw_output)
        try:
            parsed_obj = json.loads(cleaned)
            if (
                isinstance(parsed_obj, dict)
                and "properties" in parsed_obj
                and isinstance(parsed_obj["properties"], dict)
                and "properties" not in schema.model_fields
            ):
                parsed_obj = parsed_obj["properties"]
            parsed_obj = self._unwrap_schema_artifacts(parsed_obj)
            return schema.model_validate(parsed_obj)
        except (ValidationError, json.JSONDecodeError) as err:
            if is_repaired:
                logger.error(f"Model '{model}' failed schema validation after self-repair attempt: {err}")
                raise ValueError(
                    f"Model '{model}' failed to produce valid {schema.__name__} JSON after repair: {err}"
                )
            raise

    def _execute_single_model_json(
        self,
        model: str,
        prompt: str,
        schema: Type[T],
        system_prompt: str = "",
        temperature: float = 0.0,
    ) -> Tuple[T, int]:
        """
        Execute structured JSON generation on a single model with internal 1-turn repair retry.
        Returns: (parsed_schema_instance, total_attempts_used)
        """
        combined_system, messages = self._build_json_messages(prompt, schema, system_prompt)

        attempts_used = 1
        raw_output = self._call_completions_with_retry(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )

        try:
            return self._validate_or_raise_repair_error(model, schema, raw_output), attempts_used
        except (ValidationError, json.JSONDecodeError) as err1:
            logger.warning(
                f"Model '{model}' produced invalid JSON for schema {schema.__name__}: {err1}. "
                f"Attempting 1 self-repair turn on '{model}'..."
            )
            attempts_used += 1
            repair_messages = self._build_repair_messages(combined_system, prompt, raw_output, err1)
            repaired_output = self._call_completions_with_retry(
                model=model,
                messages=repair_messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            return self._validate_or_raise_repair_error(model, schema, repaired_output, is_repaired=True), attempts_used

    @staticmethod
    def _build_gemini_contents(messages: list) -> Tuple[Optional[str], list]:
        """Convert OpenAI-style chat messages into Gemini (system_instruction, contents)."""
        system_parts: list[str] = []
        contents: list[types.Content] = []
        for msg in messages:
            role = (msg.get("role") or "user").lower()
            text = str(msg.get("content") or "")
            if role == "system":
                if text:
                    system_parts.append(text)
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=gemini_role,
                        parts=[types.Part.from_text(text=text)],
                    )
                )
        system_instruction = "\n\n".join(system_parts) if system_parts else None
        if not contents:
            contents = [types.Content(role="user", parts=[types.Part.from_text(text="")])]
        return system_instruction, contents

    def _gemini_generate_json(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: str = "",
        temperature: float = 0.0,
    ) -> Tuple[T, int]:
        """Execute structured JSON generation using Gemini as fallback, with 1 self-repair turn."""
        combined_system, messages = self._build_json_messages(prompt, schema, system_prompt)
        user_text = str(messages[-1]["content"])
        schema_cache_key = f"{self.gemini_model}:{schema.__name__}"

        def _invoke(contents: Any, sys_inst: Optional[str]) -> str:
            skip_schema = (
                schema_cache_key in self._unsupported_gemini_schemas
                or "exclusiveMinimum" in str(messages[0].get("content", ""))
            )
            max_gemini_attempts = max(1, min(3, int(self.max_retries or 1)))
            for g_try in range(max_gemini_attempts):
                t_gem = time.time()
                try:
                    if skip_schema:
                        self._set_structured_mode("gemini_json_object")
                        resp = self.gemini_client.models.generate_content(
                            model=self.gemini_model,
                            contents=contents,
                            config=types.GenerateContentConfig(
                                temperature=temperature,
                                response_mime_type="application/json",
                                system_instruction=sys_inst or None,
                            ),
                        )
                        txt = resp.text or ""
                        if not txt.strip():
                            raise ValueError(f"Gemini '{self.gemini_model}' returned an empty response.")
                        return txt
                    try:
                        self._set_structured_mode("gemini_json_schema")
                        resp = self.gemini_client.models.generate_content(
                            model=self.gemini_model,
                            contents=contents,
                            config=types.GenerateContentConfig(
                                temperature=temperature,
                                response_mime_type="application/json",
                                response_schema=schema,
                                system_instruction=sys_inst or None,
                            ),
                        )
                        txt = resp.text or ""
                        if not txt.strip():
                            raise ValueError(f"Gemini '{self.gemini_model}' returned an empty response.")
                        return txt
                    except Exception as schema_err:
                        err_low = str(schema_err).lower()
                        if "invalid_argument" in err_low or "response_schema" in err_low or "schema" in err_low or "400" in err_low or "extra_forbidden" in err_low:
                            with self._lock:
                                self._unsupported_gemini_schemas.add(schema_cache_key)
                            logger.warning(
                                f"Gemini '{self.gemini_model}' rejected response_schema; "
                                f"switching to response_mime_type='application/json'..."
                            )
                            skip_schema = True
                            self._set_structured_mode("gemini_json_object")
                            resp = self.gemini_client.models.generate_content(
                                model=self.gemini_model,
                                contents=contents,
                                config=types.GenerateContentConfig(
                                    temperature=temperature,
                                    response_mime_type="application/json",
                                    system_instruction=sys_inst or None,
                                ),
                            )
                            txt = resp.text or ""
                            if not txt.strip():
                                raise ValueError(f"Gemini '{self.gemini_model}' returned an empty response.")
                            return txt
                        raise
                except Exception as transient_err:
                    code = self._extract_http_status(transient_err)
                    msg_low = str(transient_err).lower()
                    is_transient = (
                        (code is not None and (code == 429 or code >= 500))
                        or "503" in msg_low
                        or "unavailable" in msg_low
                        or "timeout" in msg_low
                        or isinstance(transient_err, (TimeoutError, ConnectionError, httpx.TimeoutException))
                    )
                    if is_transient and g_try + 1 < max_gemini_attempts:
                        delay = min(self.base_delay * (2 ** g_try) + random.uniform(0.1, 0.3), 10.0)
                        self._log_llm_attempt(
                            provider="gemini",
                            model=self.gemini_model,
                            duration_seconds=time.time() - t_gem,
                            retry_count=g_try + 1,
                            fallback_status="retrying",
                            error=transient_err,
                            level="warning",
                        )
                        time.sleep(delay)
                        continue
                    self._log_llm_attempt(
                        provider="gemini",
                        model=self.gemini_model,
                        duration_seconds=time.time() - t_gem,
                        retry_count=g_try,
                        fallback_status="failed",
                        error=transient_err,
                        level="error",
                    )
                    raise
            raise RuntimeError("Gemini invocation exhausted retries.")

        attempts_used = 1
        raw_output = _invoke(user_text, combined_system)
        try:
            return self._validate_or_raise_repair_error(self.gemini_model, schema, raw_output), attempts_used
        except (ValidationError, json.JSONDecodeError) as err1:
            logger.warning(
                f"Gemini fallback '{self.gemini_model}' produced invalid JSON for {schema.__name__}: {err1}. "
                f"Attempting 1 self-repair turn..."
            )
            attempts_used += 1
            repair_messages = self._build_repair_messages(combined_system, prompt, raw_output, err1)
            sys_inst, contents = self._build_gemini_contents(repair_messages)
            repaired_output = _invoke(contents, sys_inst)
            return (
                self._validate_or_raise_repair_error(
                    self.gemini_model, schema, repaired_output, is_repaired=True
                ),
                attempts_used,
            )

    def _gemini_generate_text(self, messages: list, temperature: float = 0.0) -> str:
        """Generate plain text using Gemini as fallback."""
        sys_inst, contents = self._build_gemini_contents(messages)
        resp = self.gemini_client.models.generate_content(
            model=self.gemini_model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=sys_inst,
            ),
        )
        return resp.text or ""

    def _gemini_stream_text(self, messages: list, temperature: float = 0.0) -> Iterator[str]:
        """Stream plain text chunks using Gemini as fallback."""
        sys_inst, contents = self._build_gemini_contents(messages)
        stream = self.gemini_client.models.generate_content_stream(
            model=self.gemini_model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=sys_inst,
            ),
        )
        for chunk in stream:
            text = getattr(chunk, "text", None) or ""
            if text:
                yield text

    def _stream_single_model_json(
        self,
        model: str,
        prompt: str,
        schema: Type[T],
        system_prompt: str = "",
        temperature: float = 0.0,
        emit_raw_deltas: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        """Stream token events from a single model and validate/repair its JSON output."""
        combined_system, messages = self._build_json_messages(prompt, schema, system_prompt)
        yield {
            "event": "model_started",
            "model": model,
            "message": f"Connecting to {model}...",
        }

        attempts_used = 1
        content_chunks: list[str] = []
        notified_analyzing = False
        for reasoning_delta, content_delta in self._stream_completions_with_retry(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        ):
            # Discard raw reasoning_delta from user-facing output (do not stream/accumulate internal CoT)
            if (reasoning_delta or content_delta) and not notified_analyzing:
                notified_analyzing = True
                yield {
                    "event": "status",
                    "stage": "generating_evaluation",
                    "model": model,
                    "message": f"Evaluating answer with {model}...",
                }
            if content_delta:
                content_chunks.append(content_delta)
                if emit_raw_deltas:
                    yield {"event": "content_delta", "model": model, "delta": content_delta}

        raw_output = "".join(content_chunks)
        try:
            parsed = self._validate_or_raise_repair_error(model, schema, raw_output)
            yield {"event": "_model_result", "result": parsed, "attempts": attempts_used}
            return
        except (ValidationError, json.JSONDecodeError) as err1:
            logger.warning(
                f"Streamed model '{model}' produced invalid JSON for schema {schema.__name__}: {err1}. "
                f"Attempting 1 self-repair turn on '{model}'..."
            )
            yield {
                "event": "status",
                "stage": "repairing_json",
                "model": model,
                "message": f"Validating structured response from {model}...",
            }
            attempts_used += 1
            repair_messages = self._build_repair_messages(combined_system, prompt, raw_output, err1)
            repaired_chunks: list[str] = []
            for _reasoning_delta, content_delta in self._stream_completions_with_retry(
                model=model,
                messages=repair_messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            ):
                if content_delta:
                    repaired_chunks.append(content_delta)
                    if emit_raw_deltas:
                        yield {"event": "content_delta", "model": model, "delta": content_delta}

            repaired_output = "".join(repaired_chunks)
            parsed = self._validate_or_raise_repair_error(
                model, schema, repaired_output, is_repaired=True
            )
            yield {"event": "_model_result", "result": parsed, "attempts": attempts_used}

    def generate_json(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: str = "",
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> T:
        """
        Generate structured JSON validated against a Pydantic schema with automatic fallback.
        
        Execution Flow:
        1. Attempts evaluation on primary_model (defaults to settings.LLM_MODEL).
        2. If primary_model succeeds, returns validated Pydantic model.
        3. If primary_model fails under an eligible condition (429, 5xx, timeout, unparsable JSON)
           and a fallback model is configured, executes the EXACT SAME prompt, rubric, and schema
           on fallback_model (defaults to settings.LLM_FALLBACK_MODEL).
        4. Fails fast without fallback on auth (401), permission (403), or invalid input.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        primary = model or settings.get_llm_model()
        fallback = fallback_model or settings.get_llm_fallback_model()
        start_time = time.time()

        use_gemini_primary = bool(
            model is None and self.prefer_gemini_eval and self._can_use_gemini_fallback()
        )
        if use_gemini_primary:
            try:
                result, attempts = self._gemini_generate_json(
                    prompt=prompt,
                    schema=schema,
                    system_prompt=system_prompt,
                    temperature=temperature,
                )
                duration = round(time.time() - start_time, 3)
                self._set_metadata(
                    LLMExecutionMetadata(
                        primary_model=self.gemini_model,
                        fallback_model=primary,
                        model_used=self.gemini_model,
                        fallback_activated=False,
                        fallback_reason=None,
                        attempts=attempts,
                        duration_seconds=duration,
                        status="success",
                        error_category=None,
                        fallback_enabled=self.fallback_enabled,
                        structured_output_mode=self._get_structured_mode(),
                    )
                )
                logger.info(
                    f"LLM evaluation succeeded on fast Gemini model '{self.gemini_model}' "
                    f"(schema={schema.__name__}, attempts={attempts}, duration={duration}s)"
                )
                return result
            except Exception as gemini_primary_err:
                is_eligible, error_cat = self._is_eligible_for_fallback(gemini_primary_err)
                logger.warning(
                    f"Fast Gemini model '{self.gemini_model}' failed ({error_cat}: {gemini_primary_err}); "
                    f"falling back to OpenRouter '{primary}'..."
                )
                if not is_eligible:
                    raise

        # Step 1: Attempt evaluation using primary model
        try:
            result, attempts = self._execute_single_model_json(
                model=primary,
                prompt=prompt,
                schema=schema,
                system_prompt=system_prompt,
                temperature=temperature,
            )
            duration = round(time.time() - start_time, 3)
            self._set_metadata(
                LLMExecutionMetadata(
                    primary_model=primary,
                    fallback_model=fallback,
                    model_used=primary,
                    fallback_activated=False,
                    fallback_reason=None,
                    attempts=attempts,
                    duration_seconds=duration,
                    status="success",
                    error_category=None,
                    fallback_enabled=self.fallback_enabled,
                    structured_output_mode=self._get_structured_mode(),
                )
            )
            logger.info(
                f"LLM evaluation succeeded on primary model '{primary}' "
                f"(schema={schema.__name__}, attempts={attempts}, duration={duration}s)"
            )
            return result

        except Exception as primary_error:
            is_eligible, error_cat = self._is_eligible_for_fallback(primary_error)
            
            # Fail-fast: Do not attempt fallback if error is not eligible
            if not is_eligible:
                duration = round(time.time() - start_time, 3)
                self._set_metadata(
                    LLMExecutionMetadata(
                        primary_model=primary,
                        fallback_model=fallback,
                        model_used=primary,
                        fallback_activated=False,
                        fallback_reason=None,
                        attempts=1,
                        duration_seconds=duration,
                        status="failed",
                        error_category=error_cat,
                        fallback_enabled=self.fallback_enabled,
                        structured_output_mode=self._get_structured_mode(),
                    )
                )
                logger.error(
                    f"Primary model '{primary}' failed with fail-fast error ({error_cat}). "
                    "Skipping fallback and raising immediately."
                )
                raise primary_error

            # If neither OpenRouter fallback nor Gemini fallback is available, raise cleanly
            can_openrouter = bool(self.fallback_enabled and fallback and fallback != primary)
            can_gemini = self._can_use_gemini_fallback()
            if not can_openrouter and not can_gemini:
                duration = round(time.time() - start_time, 3)
                disabled_msg = (
                    "Fallback disabled via LLM_FALLBACK_ENABLED=false"
                    if not self.fallback_enabled
                    else f"No distinct fallback model configured (fallback={fallback})"
                )
                self._set_metadata(
                    LLMExecutionMetadata(
                        primary_model=primary,
                        fallback_model=fallback,
                        model_used=primary,
                        fallback_activated=False,
                        fallback_reason=disabled_msg,
                        attempts=1,
                        duration_seconds=duration,
                        status="failed",
                        error_category=error_cat,
                        fallback_enabled=self.fallback_enabled,
                        structured_output_mode=self._get_structured_mode(),
                    )
                )
                logger.error(
                    f"Primary model '{primary}' failed ({error_cat}: {self._sanitize_error_reason(primary_error)}); {disabled_msg}."
                )
                raise primary_error

            fallback_reason = f"{error_cat}: {self._sanitize_error_reason(primary_error)}"
            skip_openrouter = self._should_skip_openrouter_fallback(primary_error)
            last_fallback_model = fallback
            last_fallback_error: Optional[Exception] = None

            if can_openrouter and not skip_openrouter:
                logger.warning(
                    f"Primary model '{primary}' failed evaluation ({fallback_reason}). "
                    f"Switching to fallback model '{fallback}'..."
                )
                try:
                    fallback_result, fallback_attempts = self._execute_single_model_json(
                        model=fallback,
                        prompt=prompt,
                        schema=schema,
                        system_prompt=system_prompt,
                        temperature=temperature,
                    )
                    duration = round(time.time() - start_time, 3)
                    self._set_metadata(
                        LLMExecutionMetadata(
                            primary_model=primary,
                            fallback_model=fallback,
                            model_used=fallback,
                            fallback_activated=True,
                            fallback_reason=fallback_reason,
                            attempts=fallback_attempts + 1,
                            duration_seconds=duration,
                            status="fallback_success",
                            error_category=error_cat,
                            fallback_enabled=self.fallback_enabled,
                            structured_output_mode=self._get_structured_mode(),
                        )
                    )
                    self._log_llm_attempt(
                        provider="openrouter",
                        model=fallback,
                        duration_seconds=duration,
                        retry_count=int(getattr(self._thread_local, "last_retries", 0)),
                        fallback_status="fallback_success",
                    )
                    return fallback_result
                except Exception as openrouter_fb_err:
                    last_fallback_error = openrouter_fb_err

            if can_gemini:
                last_fallback_model = self.gemini_model
                logger.warning(
                    f"Switching to Gemini fallback '{self.gemini_model}' for structured evaluation "
                    f"({fallback_reason})..."
                )
                try:
                    gemini_result, gemini_attempts = self._gemini_generate_json(
                        prompt=prompt,
                        schema=schema,
                        system_prompt=system_prompt,
                        temperature=temperature,
                    )
                    duration = round(time.time() - start_time, 3)
                    self._set_metadata(
                        LLMExecutionMetadata(
                            primary_model=primary,
                            fallback_model=self.gemini_model,
                            model_used=self.gemini_model,
                            fallback_activated=True,
                            fallback_reason=fallback_reason,
                            attempts=gemini_attempts + (2 if (can_openrouter and not skip_openrouter) else 1),
                            duration_seconds=duration,
                            status="fallback_success",
                            error_category=error_cat,
                            fallback_enabled=True,
                            structured_output_mode=self._get_structured_mode(),
                        )
                    )
                    self._log_llm_attempt(
                        provider="gemini",
                        model=self.gemini_model,
                        duration_seconds=duration,
                        retry_count=max(0, gemini_attempts - 1),
                        fallback_status="fallback_success",
                    )
                    return gemini_result
                except Exception as gemini_fb_err:
                    last_fallback_error = gemini_fb_err

            duration = round(time.time() - start_time, 3)
            self._set_metadata(
                LLMExecutionMetadata(
                    primary_model=primary,
                    fallback_model=last_fallback_model,
                    model_used=last_fallback_model,
                    fallback_activated=True,
                    fallback_reason=fallback_reason,
                    attempts=2,
                    duration_seconds=duration,
                    status="failed",
                    error_category=f"primary_{error_cat}_fallback_failed",
                    fallback_enabled=self.fallback_enabled,
                    structured_output_mode=self._get_structured_mode(),
                )
            )
            self._log_llm_attempt(
                provider="gemini" if last_fallback_model == self.gemini_model else "openrouter",
                model=last_fallback_model,
                duration_seconds=duration,
                retry_count=int(getattr(self._thread_local, "last_retries", 0)),
                fallback_status="all_failed",
                error=last_fallback_error or primary_error,
                level="error",
            )
            raise RuntimeError(
                f"Evaluation failed across both primary and fallback models. "
                f"Primary ('{primary}'): {self._sanitize_error_reason(primary_error)} | "
                f"Fallback ('{last_fallback_model}'): {self._sanitize_error_reason(last_fallback_error)}"
            ) from last_fallback_error

    def generate_json_with_metadata(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: str = "",
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Tuple[T, LLMExecutionMetadata]:
        """
        Generate structured JSON and explicitly return execution metadata alongside the result.
        """
        result = self.generate_json(
            prompt=prompt,
            schema=schema,
            system_prompt=system_prompt,
            model=model,
            fallback_model=fallback_model,
            temperature=temperature,
        )
        thread_meta = getattr(self._thread_local, "last_metadata", None) or self.last_metadata
        return result, thread_meta  # type: ignore

    def stream_json_with_metadata(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: str = "",
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: float = 0.0,
        emit_raw_deltas: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream structured JSON generation events and emit a final 'result' event
        containing the validated Pydantic object and LLMExecutionMetadata.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        primary = model or settings.get_llm_model()
        fallback = fallback_model or settings.get_llm_fallback_model()
        start_time = time.time()

        use_gemini_primary = bool(
            model is None and self.prefer_gemini_eval and self._can_use_gemini_fallback()
        )
        if use_gemini_primary:
            yield {
                "event": "model_started",
                "model": self.gemini_model,
                "message": f"Connecting to {self.gemini_model}...",
            }
            yield {
                "event": "status",
                "stage": "generating_evaluation",
                "model": self.gemini_model,
                "message": f"Evaluating answer with {self.gemini_model}...",
            }
            try:
                gemini_result, gemini_attempts = self._gemini_generate_json(
                    prompt=prompt,
                    schema=schema,
                    system_prompt=system_prompt,
                    temperature=temperature,
                )
                duration = round(time.time() - start_time, 3)
                meta = self._set_metadata(
                    LLMExecutionMetadata(
                        primary_model=self.gemini_model,
                        fallback_model=primary,
                        model_used=self.gemini_model,
                        fallback_activated=False,
                        fallback_reason=None,
                        attempts=gemini_attempts,
                        duration_seconds=duration,
                        status="success",
                        error_category=None,
                        fallback_enabled=self.fallback_enabled,
                        structured_output_mode=self._get_structured_mode(),
                    )
                )
                yield {"event": "result", "result": gemini_result, "metadata": meta}
                return
            except Exception as gemini_primary_err:
                logger.warning(
                    f"Fast Gemini model '{self.gemini_model}' failed streamed evaluation ({gemini_primary_err}); "
                    f"switching to OpenRouter '{primary}'..."
                )
                yield {
                    "event": "fallback",
                    "primary_model": self.gemini_model,
                    "fallback_model": primary,
                    "error_category": "gemini_unavailable",
                    "message": f"Gemini temporarily busy; switching to '{primary}'...",
                }

        try:
            final_result = None
            attempts = 1
            for ev in self._stream_single_model_json(
                model=primary,
                prompt=prompt,
                schema=schema,
                system_prompt=system_prompt,
                temperature=temperature,
                emit_raw_deltas=emit_raw_deltas,
            ):
                if ev["event"] == "_model_result":
                    final_result = ev["result"]
                    attempts = ev["attempts"]
                else:
                    yield ev

            duration = round(time.time() - start_time, 3)
            meta = self._set_metadata(
                LLMExecutionMetadata(
                    primary_model=primary,
                    fallback_model=fallback,
                    model_used=primary,
                    fallback_activated=False,
                    fallback_reason=None,
                    attempts=attempts,
                    duration_seconds=duration,
                    status="success",
                    error_category=None,
                    fallback_enabled=self.fallback_enabled,
                    structured_output_mode=self._get_structured_mode(),
                )
            )
            yield {"event": "result", "result": final_result, "metadata": meta}
            return

        except Exception as primary_error:
            is_eligible, error_cat = self._is_eligible_for_fallback(primary_error)
            can_openrouter = bool(self.fallback_enabled and fallback and fallback != primary)
            can_gemini = self._can_use_gemini_fallback()
            if not is_eligible or (not can_openrouter and not can_gemini):
                duration = round(time.time() - start_time, 3)
                reason_note = (
                    None
                    if not is_eligible
                    else (
                        "Fallback disabled via LLM_FALLBACK_ENABLED=false"
                        if not self.fallback_enabled
                        else f"No distinct fallback model configured (fallback={fallback})"
                    )
                )
                self._set_metadata(
                    LLMExecutionMetadata(
                        primary_model=primary,
                        fallback_model=fallback,
                        model_used=primary,
                        fallback_activated=False,
                        fallback_reason=reason_note,
                        attempts=1,
                        duration_seconds=duration,
                        status="failed",
                        error_category=error_cat,
                        fallback_enabled=self.fallback_enabled,
                        structured_output_mode=self._get_structured_mode(),
                    )
                )
                logger.error(
                    f"Primary model '{primary}' failed streamed evaluation ({error_cat}: {self._sanitize_error_reason(primary_error)}). "
                    f"{reason_note or 'Fail-fast abort.'}"
                )
                raise primary_error

            fallback_reason = f"{error_cat}: {self._sanitize_error_reason(primary_error)}"
            skip_openrouter = self._should_skip_openrouter_fallback(primary_error)
            last_fallback_model = fallback
            last_fallback_error: Optional[Exception] = None

            if can_openrouter and not skip_openrouter:
                logger.warning(
                    f"⚠️ Primary model '{primary}' failed streamed evaluation ({fallback_reason}). "
                    f"Activating fallback model '{fallback}'..."
                )
                yield {
                    "event": "fallback",
                    "primary_model": primary,
                    "fallback_model": fallback,
                    "error_category": error_cat,
                    "message": f"Primary model '{primary}' unavailable ({error_cat}). Switching to fallback '{fallback}'...",
                }

                try:
                    fallback_result = None
                    fallback_attempts = 1
                    for ev in self._stream_single_model_json(
                        model=fallback,
                        prompt=prompt,
                        schema=schema,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        emit_raw_deltas=emit_raw_deltas,
                    ):
                        if ev["event"] == "_model_result":
                            fallback_result = ev["result"]
                            fallback_attempts = ev["attempts"]
                        else:
                            yield ev

                    duration = round(time.time() - start_time, 3)
                    meta = self._set_metadata(
                        LLMExecutionMetadata(
                            primary_model=primary,
                            fallback_model=fallback,
                            model_used=fallback,
                            fallback_activated=True,
                            fallback_reason=fallback_reason,
                            attempts=fallback_attempts + 1,
                            duration_seconds=duration,
                            status="fallback_success",
                            error_category=error_cat,
                            fallback_enabled=self.fallback_enabled,
                            structured_output_mode=self._get_structured_mode(),
                        )
                    )
                    yield {"event": "result", "result": fallback_result, "metadata": meta}
                    return
                except Exception as openrouter_fb_err:
                    last_fallback_error = openrouter_fb_err

            if can_gemini:
                last_fallback_model = self.gemini_model
                logger.warning(
                    f"⚠️ Activating Gemini fallback '{self.gemini_model}' for streamed evaluation "
                    f"({fallback_reason})..."
                )
                yield {
                    "event": "fallback",
                    "primary_model": primary,
                    "fallback_model": self.gemini_model,
                    "error_category": error_cat,
                    "message": f"Primary AI unavailable ({error_cat}). Switching to Gemini fallback '{self.gemini_model}'...",
                }
                yield {
                    "event": "model_started",
                    "model": self.gemini_model,
                    "message": f"Connecting to {self.gemini_model}...",
                }
                yield {
                    "event": "status",
                    "stage": "generating_evaluation",
                    "model": self.gemini_model,
                    "message": f"Evaluating answer with {self.gemini_model}...",
                }
                try:
                    gemini_result, gemini_attempts = self._gemini_generate_json(
                        prompt=prompt,
                        schema=schema,
                        system_prompt=system_prompt,
                        temperature=temperature,
                    )
                    duration = round(time.time() - start_time, 3)
                    meta = self._set_metadata(
                        LLMExecutionMetadata(
                            primary_model=primary,
                            fallback_model=self.gemini_model,
                            model_used=self.gemini_model,
                            fallback_activated=True,
                            fallback_reason=fallback_reason,
                            attempts=gemini_attempts + (2 if (can_openrouter and not skip_openrouter) else 1),
                            duration_seconds=duration,
                            status="fallback_success",
                            error_category=error_cat,
                            fallback_enabled=True,
                            structured_output_mode=self._get_structured_mode(),
                        )
                    )
                    yield {"event": "result", "result": gemini_result, "metadata": meta}
                    return
                except Exception as gemini_fb_err:
                    last_fallback_error = gemini_fb_err

            duration = round(time.time() - start_time, 3)
            self._set_metadata(
                LLMExecutionMetadata(
                    primary_model=primary,
                    fallback_model=last_fallback_model,
                    model_used=last_fallback_model,
                    fallback_activated=True,
                    fallback_reason=fallback_reason,
                    attempts=2,
                    duration_seconds=duration,
                    status="failed",
                    error_category=f"primary_{error_cat}_fallback_failed",
                    fallback_enabled=self.fallback_enabled,
                    structured_output_mode=self._get_structured_mode(),
                )
            )
            raise RuntimeError(
                f"Evaluation failed across both primary and fallback models. "
                f"Primary ('{primary}'): {primary_error} | Fallback ('{last_fallback_model}'): {last_fallback_error}"
            ) from last_fallback_error

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> str:
        """
        Generate plain-text response with automatic model fallback on eligible failures.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        primary = model or settings.get_llm_model()
        fallback = fallback_model or settings.get_llm_fallback_model()
        start_time = time.time()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Try primary model
        try:
            content = self._call_completions_with_retry(
                model=primary,
                messages=messages,
                temperature=temperature,
            )
            duration = round(time.time() - start_time, 3)
            self.last_metadata = LLMExecutionMetadata(
                primary_model=primary,
                fallback_model=fallback,
                model_used=primary,
                fallback_activated=False,
                fallback_reason=None,
                attempts=1,
                duration_seconds=duration,
                status="success",
            )
            return content

        except Exception as primary_error:
            is_eligible, error_cat = self._is_eligible_for_fallback(primary_error)
            can_openrouter = bool(self.fallback_enabled and fallback and fallback != primary)
            can_gemini = self._can_use_gemini_fallback()
            if not is_eligible or (not can_openrouter and not can_gemini):
                raise primary_error

            fallback_reason = f"{error_cat}: {self._sanitize_error_reason(primary_error)}"
            skip_openrouter = self._should_skip_openrouter_fallback(primary_error)
            last_fallback_model = fallback
            last_fallback_error: Optional[Exception] = None

            if can_openrouter and not skip_openrouter:
                logger.warning(
                    f"Primary model '{primary}' failed text generation ({fallback_reason}). "
                    f"Activating fallback model '{fallback}'..."
                )
                try:
                    content = self._call_completions_with_retry(
                        model=fallback,
                        messages=messages,
                        temperature=temperature,
                    )
                    duration = round(time.time() - start_time, 3)
                    self.last_metadata = LLMExecutionMetadata(
                        primary_model=primary,
                        fallback_model=fallback,
                        model_used=fallback,
                        fallback_activated=True,
                        fallback_reason=fallback_reason,
                        attempts=2,
                        duration_seconds=duration,
                        status="fallback_success",
                    )
                    return content
                except Exception as openrouter_fb_err:
                    last_fallback_error = openrouter_fb_err

            if can_gemini:
                last_fallback_model = self.gemini_model
                logger.warning(
                    f"Activating Gemini fallback '{self.gemini_model}' for text generation ({fallback_reason})..."
                )
                try:
                    content = self._gemini_generate_text(messages=messages, temperature=temperature)
                    duration = round(time.time() - start_time, 3)
                    self.last_metadata = LLMExecutionMetadata(
                        primary_model=primary,
                        fallback_model=self.gemini_model,
                        model_used=self.gemini_model,
                        fallback_activated=True,
                        fallback_reason=fallback_reason,
                        attempts=2 if skip_openrouter or not can_openrouter else 3,
                        duration_seconds=duration,
                        status="fallback_success",
                    )
                    return content
                except Exception as gemini_fb_err:
                    last_fallback_error = gemini_fb_err

            raise RuntimeError(
                f"Text generation failed on primary ('{primary}') and fallback ('{last_fallback_model}'): {last_fallback_error}"
            ) from last_fallback_error

    def _stream_single_model_text(
        self,
        model: str,
        messages: list,
        temperature: float = 0.0,
    ) -> Iterator[Dict[str, Any]]:
        """Stream plain-text content deltas from a single OpenRouter model."""
        chunks: list[str] = []
        for _reasoning_delta, content_delta in self._stream_completions_with_retry(
            model=model,
            messages=messages,
            temperature=temperature,
        ):
            if content_delta:
                chunks.append(content_delta)
                yield {"event": "delta", "delta": content_delta}

        full_text = "".join(chunks)
        if not full_text.strip():
            raise RuntimeError(f"Streamed model '{model}' returned an empty text response.")
        yield {"event": "_model_result", "text": full_text}

    def stream_text(
        self,
        prompt: str,
        system_prompt: str = "",
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream plain-text generation events ('delta', optional 'reset', final 'result')
        with automatic model fallback on eligible failures.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        primary = model or settings.get_llm_model()
        fallback = fallback_model or settings.get_llm_fallback_model()
        start_time = time.time()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        emitted_any = False
        try:
            final_text = ""
            for ev in self._stream_single_model_text(
                model=primary,
                messages=messages,
                temperature=temperature,
            ):
                if ev["event"] == "_model_result":
                    final_text = ev["text"]
                else:
                    emitted_any = True
                    yield ev

            duration = round(time.time() - start_time, 3)
            self.last_metadata = LLMExecutionMetadata(
                primary_model=primary,
                fallback_model=fallback,
                model_used=primary,
                fallback_activated=False,
                fallback_reason=None,
                attempts=1,
                duration_seconds=duration,
                status="success",
            )
            yield {"event": "result", "text": final_text, "metadata": self.last_metadata}

        except Exception as primary_error:
            is_eligible, error_cat = self._is_eligible_for_fallback(primary_error)
            can_openrouter = bool(self.fallback_enabled and fallback and fallback != primary)
            can_gemini = self._can_use_gemini_fallback()
            if not is_eligible or (not can_openrouter and not can_gemini):
                raise primary_error

            fallback_reason = f"{error_cat}: {self._sanitize_error_reason(primary_error)}"
            skip_openrouter = self._should_skip_openrouter_fallback(primary_error)
            last_fallback_model = fallback
            last_fallback_error: Optional[Exception] = None

            if emitted_any:
                yield {"event": "reset"}

            if can_openrouter and not skip_openrouter:
                logger.warning(
                    f"Primary model '{primary}' failed streamed text generation ({fallback_reason}). "
                    f"Activating fallback model '{fallback}'..."
                )
                fb_emitted = False
                try:
                    final_text = ""
                    for ev in self._stream_single_model_text(
                        model=fallback,
                        messages=messages,
                        temperature=temperature,
                    ):
                        if ev["event"] == "_model_result":
                            final_text = ev["text"]
                        else:
                            if ev["event"] == "delta":
                                fb_emitted = True
                            yield ev

                    duration = round(time.time() - start_time, 3)
                    self.last_metadata = LLMExecutionMetadata(
                        primary_model=primary,
                        fallback_model=fallback,
                        model_used=fallback,
                        fallback_activated=True,
                        fallback_reason=fallback_reason,
                        attempts=2,
                        duration_seconds=duration,
                        status="fallback_success",
                    )
                    yield {"event": "result", "text": final_text, "metadata": self.last_metadata}
                    return
                except Exception as openrouter_fb_err:
                    last_fallback_error = openrouter_fb_err
                    if fb_emitted:
                        yield {"event": "reset"}

            if can_gemini:
                last_fallback_model = self.gemini_model
                logger.warning(
                    f"Activating Gemini fallback '{self.gemini_model}' for streamed text ({fallback_reason})..."
                )
                try:
                    chunks: list[str] = []
                    for delta in self._gemini_stream_text(messages=messages, temperature=temperature):
                        chunks.append(delta)
                        yield {"event": "delta", "model": self.gemini_model, "delta": delta}
                    final_text = "".join(chunks)
                    duration = round(time.time() - start_time, 3)
                    self.last_metadata = LLMExecutionMetadata(
                        primary_model=primary,
                        fallback_model=self.gemini_model,
                        model_used=self.gemini_model,
                        fallback_activated=True,
                        fallback_reason=fallback_reason,
                        attempts=2 if skip_openrouter or not can_openrouter else 3,
                        duration_seconds=duration,
                        status="fallback_success",
                    )
                    yield {"event": "result", "text": final_text, "metadata": self.last_metadata}
                    return
                except Exception as gemini_fb_err:
                    last_fallback_error = gemini_fb_err

            raise RuntimeError(
                f"Text generation failed on primary ('{primary}') and fallback ('{last_fallback_model}'): {last_fallback_error}"
            ) from last_fallback_error
