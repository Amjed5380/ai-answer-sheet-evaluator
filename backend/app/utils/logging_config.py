import logging
import sys
from app.config import settings

def setup_logger(name: str = "ai_evaluator") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(getattr(logging, settings.LOG_LEVEL, logging.INFO))
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(getattr(logging, settings.LOG_LEVEL, logging.INFO))
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger

logger = setup_logger()

def log_api_metrics(
    model: str,
    pdf_size_bytes: int,
    processing_time_seconds: float,
    status: str,
    retry_count: int = 0,
    usage: dict | None = None,
):
    """
    Log API usage metrics safely without exposing sensitive answers or API keys.
    """
    pdf_size_kb = round(pdf_size_bytes / 1024, 2)
    in_tok = usage.get("input_tokens") if usage else None
    out_tok = usage.get("output_tokens") if usage else None
    tot_tok = usage.get("total_tokens") if usage else None
    
    logger.info(
        f"METRICS | status={status} | model={model} | pdf_size={pdf_size_kb}KB | "
        f"time={processing_time_seconds:.2f}s | retries={retry_count} | "
        f"tokens[in={in_tok}, out={out_tok}, total={tot_tok}]"
    )
