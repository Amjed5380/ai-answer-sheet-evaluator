from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path
import re
import threading
import time
from typing import Optional
import httpx
from app.config import settings
from app.utils.logging_config import logger


SUPABASE_PDF_CATEGORIES = {
    "answer-sheets",
    "question-papers",
    "rubrics",
    "quick-extractor",
}


def build_supabase_pdf_path(
    category: str,
    filename: str,
    exam_id: Optional[int | str] = None,
    student_id: Optional[int | str] = None,
    user_id: Optional[int | str] = None,
) -> str:
    """
    Build standardized object-key prefix inside the existing `answer-sheets` bucket:
      - answer-sheets/{exam_id}/{student_id}/{filename}.pdf
      - question-papers/{exam_id}/{filename}.pdf
      - rubrics/{exam_id}/{filename}.pdf
      - quick-extractor/{user_id}/{filename}.pdf
    """
    if category not in SUPABASE_PDF_CATEGORIES:
        raise ValueError(f"Unsupported PDF storage category '{category}'.")
    base_name = (filename or "document.pdf").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", base_name) or "document.pdf"
    ts_name = f"{int(time.time() * 1000)}_{safe_name}"
    exam_seg = str(exam_id).strip() if exam_id is not None and str(exam_id).strip() else "general"

    if category == "answer-sheets":
        student_seg = str(student_id).strip() if student_id is not None and str(student_id).strip() else "unassigned"
        return f"answer-sheets/{exam_seg}/{student_seg}/{ts_name}"
    if category in ("question-papers", "rubrics"):
        return f"{category}/{exam_seg}/{ts_name}"
    user_seg = str(user_id).strip() if user_id is not None and str(user_id).strip() else "guest"
    return f"quick-extractor/{user_seg}/{ts_name}"


def upload_pdf_to_supabase(
    content: bytes,
    filename: str,
    category: str,
    exam_id: Optional[int | str] = None,
    student_id: Optional[int | str] = None,
    user_id: Optional[int | str] = None,
    content_type: str = "application/pdf",
) -> Optional[str]:
    """
    Shared backend Supabase Storage helper.
    Reuses the existing `answer-sheets` bucket with folder prefixes
    (`answer-sheets/`, `question-papers/`, `rubrics/`, `quick-extractor/`)
    and returns the permanent public HTTPS URL, or None if unavailable/blocked.
    """
    if category not in SUPABASE_PDF_CATEGORIES:
        raise ValueError(f"Unsupported PDF storage category '{category}'.")
    if not content:
        return None

    try:
        supabase_url = settings.get_supabase_url()
    except ValueError:
        return None
    storage_key = settings.get_supabase_storage_key()
    if not storage_key:
        return None

    bucket = (settings.SUPABASE_PDF_BUCKET or "answer-sheets").strip() or "answer-sheets"
    obj_path = build_supabase_pdf_path(
        category=category,
        filename=filename,
        exam_id=exam_id,
        student_id=student_id,
        user_id=user_id,
    )

    try:
        resp = httpx.post(
            f"{supabase_url}/storage/v1/object/{bucket}/{obj_path}",
            headers={
                "apikey": storage_key,
                "Authorization": f"Bearer {storage_key}",
                "Content-Type": content_type,
                "x-upsert": "false",
            },
            content=content,
            timeout=25.0,
        )
        if resp.status_code in (200, 201):
            return f"{supabase_url}/storage/v1/object/public/{bucket}/{obj_path}"
        logger.warning(
            f"Supabase Storage upload skipped (bucket={bucket}, status={resp.status_code}): {resp.text[:200]}"
        )
    except Exception as exc:
        logger.warning(f"Supabase Storage upload error (bucket={bucket}): {exc}")
    return None


class StorageProvider(ABC):
    """
    Abstract file storage interface.
    All file reads/writes go through this interface so local disk storage
    can be swapped cleanly for AWS S3 or Supabase Storage in production.
    """

    @abstractmethod
    def save_file(self, relative_path: str, content: bytes) -> str:
        """Persist raw bytes at relative_path and return the normalized storage key/path."""
        raise NotImplementedError

    @abstractmethod
    def read_file(self, relative_path: str) -> bytes:
        """Read and return raw bytes for relative_path."""
        raise NotImplementedError

    @abstractmethod
    def delete_file(self, relative_path: str) -> bool:
        """Delete file at relative_path. Returns True if deleted, False if missing."""
        raise NotImplementedError

    @abstractmethod
    def exists(self, relative_path: str) -> bool:
        """Check whether relative_path exists in storage."""
        raise NotImplementedError


class LocalStorageProvider(StorageProvider):
    """Stores uploaded PDFs and documents under settings.STORAGE_DIR."""

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = Path(base_dir or settings.STORAGE_DIR).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_safe_path(self, relative_path: str) -> Path:
        """Resolve relative_path safely inside base_dir, preventing path traversal."""
        cleaned = relative_path.lstrip("/\\").replace("\\", "/")
        target = (self.base_dir / cleaned).resolve()
        if target != self.base_dir and self.base_dir not in target.parents:
            raise ValueError(f"Invalid storage path outside base directory: {relative_path}")
        return target

    def save_file(self, relative_path: str, content: bytes) -> str:
        target = self._resolve_safe_path(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target.relative_to(self.base_dir).as_posix()

    def read_file(self, relative_path: str) -> bytes:
        target = self._resolve_safe_path(relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"Stored file not found: {relative_path}")
        return target.read_bytes()

    def delete_file(self, relative_path: str) -> bool:
        target = self._resolve_safe_path(relative_path)
        if target.is_file():
            target.unlink()
            return True
        return False

    def exists(self, relative_path: str) -> bool:
        target = self._resolve_safe_path(relative_path)
        return target.is_file()


class CloudOnlyStorageProvider(StorageProvider):
    """
    Production non-local-disk StorageProvider.
    Keeps zero files on local disk folders (`storage/`, `uploads/`, `tmp/`);
    stores transient hot bytes in a bounded in-memory LRU cache while durable PDFs
    live in Supabase Storage (`answer-sheets`) and PostgreSQL (`BYTEA`).
    """

    def __init__(self, max_entries: int = 32):
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._mem: "OrderedDict[str, bytes]" = OrderedDict()

    def _normalize_key(self, relative_path: str) -> str:
        cleaned = relative_path.lstrip("/\\").replace("\\", "/")
        if ".." in cleaned.split("/"):
            raise ValueError(f"Invalid storage path: {relative_path}")
        return cleaned

    def save_file(self, relative_path: str, content: bytes) -> str:
        key = self._normalize_key(relative_path)
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
            self._mem[key] = content
            while len(self._mem) > self._max_entries:
                self._mem.popitem(last=False)
        return key

    def read_file(self, relative_path: str) -> bytes:
        key = self._normalize_key(relative_path)
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
                return self._mem[key]
        raise FileNotFoundError(f"PDF not in hot cache; fallback to DB/Supabase URL: {relative_path}")

    def delete_file(self, relative_path: str) -> bool:
        key = self._normalize_key(relative_path)
        with self._lock:
            return self._mem.pop(key, None) is not None

    def exists(self, relative_path: str) -> bool:
        key = self._normalize_key(relative_path)
        with self._lock:
            return key in self._mem


def get_storage_provider() -> StorageProvider:
    """Factory returning the non-local-disk storage provider for cloud/multi-device persistence."""
    return CloudOnlyStorageProvider()
