import json
import time
import random
import re
from dataclasses import dataclass
from typing import Type, TypeVar, Optional, Any, Tuple, Iterator, Dict
from pydantic import BaseModel, ValidationError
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
    ):
        self._api_key = api_key
        self.base_url = base_url or settings.OPENROUTER_BASE_URL
        self.max_retries = max_retries if max_retries is not None else settings.LLM_MAX_RETRIES
        self.base_delay = base_delay
        self.timeout = timeout if timeout is not None else settings.LLM_TIMEOUT_SECONDS
        self.fallback_enabled = (
            fallback_enabled if fallback_enabled is not None else settings.LLM_FALLBACK_ENABLED
        )
        self._client: Optional[OpenAI] = None
        self.last_metadata: Optional[LLMExecutionMetadata] = None
        self._last_structured_mode: str = "json_object"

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
                timeout=self.timeout,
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
        self._last_structured_mode = "json_object" if use_response_format else "prompt_json"

        for attempt in range(1, self.max_retries + 3):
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

                return self.client.chat.completions.create(**kwargs)

            except BadRequestError as e:
                err_low = str(e).lower()
                if use_reasoning_opt and ("reasoning" in err_low or "extra_body" in err_low):
                    logger.warning(f"Model '{model}' rejected reasoning extra_body ({e}); retrying without it.")
                    use_reasoning_opt = False
                    continue
                if use_response_format and ("response_format" in err_low or "json_object" in err_low or "json mode" in err_low):
                    logger.warning(f"Model '{model}' does not support response_format json_object ({e}); retrying with prompt-enforced JSON.")
                    use_response_format = False
                    self._last_structured_mode = "prompt_json"
                    continue
                status_code = getattr(e, "status_code", None)
                logger.error(
                    f"LLM API fail-fast error on model '{model}' (status={status_code}): {type(e).__name__}. "
                    "Aborting without retries."
                )
                raise

            except (AuthenticationError, PermissionDeniedError) as e:
                status_code = getattr(e, "status_code", None)
                logger.error(
                    f"LLM API fail-fast error on model '{model}' (status={status_code}): {type(e).__name__}. "
                    "Aborting without retries."
                )
                raise

            except (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError, APIStatusError) as e:
                status_code = getattr(e, "status_code", None)
                is_retryable = (
                    isinstance(e, (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError))
                    or (status_code and (status_code == 429 or status_code >= 500))
                )
                if is_retryable and attempt < self.max_retries:
                    delay = min(self.base_delay * (2 ** (attempt - 1)) + random.uniform(0.1, 0.5), 30.0)
                    logger.warning(
                        f"LLM API transient error on model '{model}' (status={status_code}): {e}. "
                        f"Retrying attempt {attempt}/{self.max_retries} in {delay:.2f}s..."
                    )
                    time.sleep(delay)
                else:
                    logger.error(f"LLM API call for model '{model}' failed permanently after attempt {attempt}: {e}")
                    raise

            except Exception as e:
                logger.error(f"Unexpected error during LLM completion on model '{model}': {e}")
                raise

        raise RuntimeError(f"Failed LLM completion on model '{model}' after {self.max_retries} attempts.")

    def _call_completions_with_retry(
        self,
        model: str,
        messages: list,
        temperature: float = 0.0,
        response_format: Optional[dict] = None,
    ) -> str:
        """Non-streaming completion helper returning full message text."""
        response = self._create_completion_with_retry(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format=response_format,
            stream=False,
        )
        return response.choices[0].message.content or ""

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
        for chunk in stream:
            reasoning_delta, content_delta = self._extract_delta_parts(chunk)
            if reasoning_delta or content_delta:
                yield reasoning_delta, content_delta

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
        """Build system+user message list enforcing JSON adherence to a compact Pydantic schema."""
        schema_json = json.dumps(schema.model_json_schema(), separators=(",", ":"))
        json_instruction = (
            f"\n\nRespond with ONLY valid JSON adhering to this schema:\n"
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

    def _validate_or_raise_repair_error(
        self,
        model: str,
        schema: Type[T],
        raw_output: str,
        is_repaired: bool = False,
    ) -> T:
        cleaned = self._extract_json_text(raw_output)
        try:
            return schema.model_validate_json(cleaned)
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
            self.last_metadata = LLMExecutionMetadata(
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
                structured_output_mode=self._last_structured_mode,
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
                self.last_metadata = LLMExecutionMetadata(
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
                    structured_output_mode=self._last_structured_mode,
                )
                logger.error(
                    f"Primary model '{primary}' failed with fail-fast error ({error_cat}). "
                    "Skipping fallback and raising immediately."
                )
                raise primary_error

            # If fallback is explicitly disabled or no distinct fallback is configured, raise cleanly
            if not self.fallback_enabled or not fallback or fallback == primary:
                duration = round(time.time() - start_time, 3)
                disabled_msg = (
                    "Fallback disabled via LLM_FALLBACK_ENABLED=false"
                    if not self.fallback_enabled
                    else f"No distinct fallback model configured (fallback={fallback})"
                )
                self.last_metadata = LLMExecutionMetadata(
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
                    structured_output_mode=self._last_structured_mode,
                )
                logger.error(
                    f"Primary model '{primary}' failed ({error_cat}: {primary_error}); {disabled_msg}."
                )
                raise primary_error

            # Step 2: Activate Controlled Fallback
            fallback_reason = f"{error_cat}: {str(primary_error)}"
            logger.warning(
                f"⚠️ Primary model '{primary}' failed evaluation ({fallback_reason}). "
                f"Activating fallback model '{fallback}' with identical rubric and prompt..."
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
                self.last_metadata = LLMExecutionMetadata(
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
                    structured_output_mode=self._last_structured_mode,
                )
                logger.info(
                    f"✅ Fallback model '{fallback}' successfully completed evaluation "
                    f"(schema={schema.__name__}, duration={duration}s)."
                )
                return fallback_result

            except Exception as fallback_error:
                duration = round(time.time() - start_time, 3)
                self.last_metadata = LLMExecutionMetadata(
                    primary_model=primary,
                    fallback_model=fallback,
                    model_used=fallback,
                    fallback_activated=True,
                    fallback_reason=fallback_reason,
                    attempts=2,
                    duration_seconds=duration,
                    status="failed",
                    error_category=f"primary_{error_cat}_fallback_failed",
                    fallback_enabled=self.fallback_enabled,
                    structured_output_mode=self._last_structured_mode,
                )
                logger.error(
                    f"❌ Both primary model '{primary}' and fallback model '{fallback}' failed evaluation. "
                    f"Primary error: {primary_error} | Fallback error: {fallback_error}"
                )
                raise RuntimeError(
                    f"Evaluation failed across both primary and fallback models. "
                    f"Primary ('{primary}'): {primary_error} | Fallback ('{fallback}'): {fallback_error}"
                ) from fallback_error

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
        return result, self.last_metadata  # type: ignore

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
            self.last_metadata = LLMExecutionMetadata(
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
                structured_output_mode=self._last_structured_mode,
            )
            yield {"event": "result", "result": final_result, "metadata": self.last_metadata}
            return

        except Exception as primary_error:
            is_eligible, error_cat = self._is_eligible_for_fallback(primary_error)
            if not is_eligible or not self.fallback_enabled or not fallback or fallback == primary:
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
                self.last_metadata = LLMExecutionMetadata(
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
                    structured_output_mode=self._last_structured_mode,
                )
                logger.error(
                    f"Primary model '{primary}' failed streamed evaluation ({error_cat}: {primary_error}). "
                    f"{reason_note or 'Fail-fast abort.'}"
                )
                raise primary_error

            fallback_reason = f"{error_cat}: {str(primary_error)}"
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
                self.last_metadata = LLMExecutionMetadata(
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
                    structured_output_mode=self._last_structured_mode,
                )
                yield {"event": "result", "result": fallback_result, "metadata": self.last_metadata}

            except Exception as fallback_error:
                duration = round(time.time() - start_time, 3)
                self.last_metadata = LLMExecutionMetadata(
                    primary_model=primary,
                    fallback_model=fallback,
                    model_used=fallback,
                    fallback_activated=True,
                    fallback_reason=fallback_reason,
                    attempts=2,
                    duration_seconds=duration,
                    status="failed",
                    error_category=f"primary_{error_cat}_fallback_failed",
                    fallback_enabled=self.fallback_enabled,
                    structured_output_mode=self._last_structured_mode,
                )
                raise RuntimeError(
                    f"Evaluation failed across both primary and fallback models. "
                    f"Primary ('{primary}'): {primary_error} | Fallback ('{fallback}'): {fallback_error}"
                ) from fallback_error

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
            if not is_eligible or not self.fallback_enabled or not fallback or fallback == primary:
                raise primary_error

            # Execute fallback
            fallback_reason = f"{error_cat}: {str(primary_error)}"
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
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Text generation failed on primary ('{primary}') and fallback ('{fallback}'): {fallback_error}"
                ) from fallback_error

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
            if not is_eligible or not self.fallback_enabled or not fallback or fallback == primary:
                raise primary_error

            fallback_reason = f"{error_cat}: {str(primary_error)}"
            logger.warning(
                f"Primary model '{primary}' failed streamed text generation ({fallback_reason}). "
                f"Activating fallback model '{fallback}'..."
            )
            if emitted_any:
                yield {"event": "reset"}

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
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Text generation failed on primary ('{primary}') and fallback ('{fallback}'): {fallback_error}"
                ) from fallback_error
