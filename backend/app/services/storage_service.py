from abc import ABC, abstractmethod
from pathlib import Path
from app.config import settings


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


def get_storage_provider() -> StorageProvider:
    """Factory returning the configured storage provider."""
    return LocalStorageProvider()
