import json
import time
import random
import re
from dataclasses import dataclass
from typing import Type, TypeVar, Optional, Any, Tuple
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


class LLMProvider:
    """
    OpenRouter OpenAI-compatible LLM Provider with Controlled Model Fallback.
    Features:
    - Text and structured JSON generation
    - Pydantic schema validation with automatic 1-retry self-repair
    - Exponential-backoff retry on transient HTTP errors (429, 5xx, timeouts)
    - Controlled multi-model fallback: switches to LLM_FALLBACK_MODEL on eligible failures
    - Fail-fast protection: never attempts fallback on auth (401), permission (403), or bad input (400)
    - Full execution transparency: tracks metadata, duration, attempts, and model used
    - Sanitized logging (never logs API keys or secrets)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 5,
        base_delay: float = 2.0,
    ):
        self._api_key = api_key
        self.base_url = base_url or settings.OPENROUTER_BASE_URL
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._client: Optional[OpenAI] = None
        self.last_metadata: Optional[LLMExecutionMetadata] = None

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

    def _call_completions_with_retry(
        self,
        model: str,
        messages: list,
        temperature: float = 0.0,
        response_format: Optional[dict] = None,
    ) -> str:
        """
        Call OpenRouter completions with exponential backoff on transient errors (429, 5xx, timeouts).
        Fail-fast errors (401, 403, 400) abort immediately without burning retry attempts.
        """
        for attempt in range(1, self.max_retries + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                }
                if response_format:
                    kwargs["response_format"] = response_format

                response = self.client.chat.completions.create(**kwargs)
                return response.choices[0].message.content or ""

            except (AuthenticationError, PermissionDeniedError, BadRequestError) as e:
                # Fail-fast: do not retry authentication, permission, or malformed request errors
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
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        json_instruction = (
            f"\n\nYou MUST respond with ONLY valid JSON adhering to the following JSON Schema:\n"
            f"{schema_json}\nDo not include introductory prose, explanations, or commentary."
        )
        combined_system = (system_prompt + json_instruction).strip()

        messages = [
            {"role": "system", "content": combined_system},
            {"role": "user", "content": prompt},
        ]

        attempts_used = 1
        raw_output = self._call_completions_with_retry(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )

        try:
            cleaned = self._extract_json_text(raw_output)
            return schema.model_validate_json(cleaned), attempts_used
        except (ValidationError, json.JSONDecodeError) as err1:
            logger.warning(
                f"Model '{model}' produced invalid JSON for schema {schema.__name__}: {err1}. "
                f"Attempting 1 self-repair turn on '{model}'..."
            )

            attempts_used += 1
            repair_messages = [
                {"role": "system", "content": combined_system},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": raw_output},
                {
                    "role": "user",
                    "content": (
                        f"Your previous output failed JSON validation with the following error:\n{err1}\n\n"
                        f"Please output ONLY corrected, valid JSON conforming exactly to the required schema."
                    ),
                },
            ]

            repaired_output = self._call_completions_with_retry(
                model=model,
                messages=repair_messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            )

            try:
                cleaned_repaired = self._extract_json_text(repaired_output)
                return schema.model_validate_json(cleaned_repaired), attempts_used
            except (ValidationError, json.JSONDecodeError) as err2:
                logger.error(
                    f"Model '{model}' failed schema validation after self-repair attempt: {err2}"
                )
                raise ValueError(
                    f"Model '{model}' failed to produce valid {schema.__name__} JSON after repair: {err2}"
                )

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
                )
                logger.error(
                    f"Primary model '{primary}' failed with fail-fast error ({error_cat}). "
                    "Skipping fallback and raising immediately."
                )
                raise primary_error

            # If no fallback is configured or fallback model is identical to primary, raise
            if not fallback or fallback == primary:
                duration = round(time.time() - start_time, 3)
                self.last_metadata = LLMExecutionMetadata(
                    primary_model=primary,
                    fallback_model=fallback,
                    model_used=primary,
                    fallback_activated=False,
                    fallback_reason=f"No distinct fallback model configured (fallback={fallback})",
                    attempts=1,
                    duration_seconds=duration,
                    status="failed",
                    error_category=error_cat,
                )
                logger.error(
                    f"Primary model '{primary}' failed ({error_cat}: {primary_error}) "
                    f"and no alternate fallback model is configured."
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
            if not is_eligible or not fallback or fallback == primary:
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
