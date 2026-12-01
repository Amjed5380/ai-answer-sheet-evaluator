import time
import random
import asyncio
from typing import Callable, TypeVar, Any
from app.config import settings
from app.utils.logging_config import logger

T = TypeVar("T")

class RateLimitError(Exception):
    """Raised when Gemini API rate limit (429/RESOURCE_EXHAUSTED) is hit."""
    pass

class GeminiExtractionError(Exception):
    """Raised when Gemini extraction fails permanently."""
    pass

def is_retryable_exception(exc: Exception) -> bool:
    """Check if an exception is transient/rate-limiting and should be retried."""
    err_str = str(exc).lower()
    
    # 429 RESOURCE_EXHAUSTED
    if "429" in err_str or "resource_exhausted" in err_str or "rate limit" in err_str or "quota exceeded" in err_str:
        return True
    
    # Transient network/server errors
    if "503" in err_str or "500" in err_str or "unavailable" in err_str or "deadline exceeded" in err_str or "timed out" in err_str:
        return True
        
    return False

def execute_with_retry(func: Callable[[], T], operation_name: str = "Gemini API Call") -> tuple[T, int]:
    """
    Execute a synchronous callable with exponential backoff retry for transient and 429 errors.
    Returns (result, retry_count).
    """
    max_retries = settings.GEMINI_MAX_RETRIES
    base_delay = settings.GEMINI_RETRY_BASE_DELAY
    retries = 0

    while True:
        try:
            if settings.REQUEST_DELAY_SECONDS > 0:
                time.sleep(settings.REQUEST_DELAY_SECONDS)
            result = func()
            return result, retries
        except Exception as exc:
            if not is_retryable_exception(exc) or retries >= max_retries:
                logger.error(f"{operation_name} failed definitively after {retries} retries: {exc}")
                raise exc
            
            retries += 1
            # Exponential backoff: base_delay * 2^(retries - 1) + jitter
            delay = (base_delay * (2 ** (retries - 1))) + random.uniform(0.1, 0.5)
            logger.warning(
                f"{operation_name} encountered retryable error (attempt {retries}/{max_retries}): {exc}. "
                f"Retrying in {delay:.2f} seconds..."
            )
            time.sleep(delay)

async def execute_with_retry_async(func: Callable[[], Any], operation_name: str = "Gemini API Call") -> tuple[Any, int]:
    """
    Execute an async callable with exponential backoff retry for transient and 429 errors.
    Returns (result, retry_count).
    """
    max_retries = settings.GEMINI_MAX_RETRIES
    base_delay = settings.GEMINI_RETRY_BASE_DELAY
    retries = 0

    while True:
        try:
            if settings.REQUEST_DELAY_SECONDS > 0:
                await asyncio.sleep(settings.REQUEST_DELAY_SECONDS)
            result = await func()
            return result, retries
        except Exception as exc:
            if not is_retryable_exception(exc) or retries >= max_retries:
                logger.error(f"{operation_name} failed definitively after {retries} retries: {exc}")
                raise exc
            
            retries += 1
            delay = (base_delay * (2 ** (retries - 1))) + random.uniform(0.1, 0.5)
            logger.warning(
                f"{operation_name} encountered retryable error (attempt {retries}/{max_retries}): {exc}. "
                f"Retrying in {delay:.2f} seconds..."
            )
            await asyncio.sleep(delay)
