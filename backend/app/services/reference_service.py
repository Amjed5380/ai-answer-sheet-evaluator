import re
import uuid
from typing import Optional, Tuple
from sqlalchemy.orm import Session

from app.models import Basket, ReferenceDocument
from app.services.chunking_service import (
    VALID_DOC_TYPES,
    chunk_reference_document,
    extract_text_from_bytes,
)
from app.services.storage_service import StorageProvider, get_storage_provider
from app.services.vector_store import VectorStore
from app.utils.logging_config import logger


def _sanitize_filename(filename: str) -> str:
    """Keep only safe filename characters."""
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return re.sub(r"[^a-zA-Z0-9._-]", "_", name) or "document.pdf"


class ReferenceService:
    """
    Coordinates storing uploaded reference files, chunking them structurally,
    recording metadata in PostgreSQL, and indexing vectors in ChromaDB.
    """

    def __init__(
        self,
        storage: Optional[StorageProvider] = None,
        vector_store: Optional[VectorStore] = None,
    ):
        self.storage = storage or get_storage_provider()
        self._vector_store = vector_store

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore()
        return self._vector_store

    def ingest_reference(
        self,
        db: Session,
        basket_id: int,
        doc_type: str,
        filename: str,
        content: bytes,
    ) -> Tuple[ReferenceDocument, int]:
        """
        Validate, store, chunk, and index a reference document for an exam basket.
        Rolls back file & DB changes if vector indexing fails so stores stay in sync.
        Returns (ReferenceDocument, chunks_indexed_count).
        """
        if doc_type not in VALID_DOC_TYPES:
            raise ValueError(
                f"Invalid doc_type '{doc_type}'. Allowed values: {', '.join(sorted(VALID_DOC_TYPES))}."
            )

        # 1. Extract and verify readable text before writing to disk/DB
        text = extract_text_from_bytes(filename, content)

        # 2. Save raw document via StorageProvider
        safe_name = _sanitize_filename(filename)
        storage_key = f"baskets/{basket_id}/references/{uuid.uuid4().hex}_{safe_name}"
        saved_path = self.storage.save_file(storage_key, content)

        # 3. Create PostgreSQL record (flush to get ID before Chroma indexing)
        ref_doc = ReferenceDocument(
            basket_id=basket_id,
            doc_type=doc_type,
            file_name=filename,
            file_path=saved_path,
        )
        db.add(ref_doc)

        try:
            db.flush()
            chroma_doc_id = f"ref_{ref_doc.id}"

            # 4. Chunk structurally and index into ChromaDB
            chunks = chunk_reference_document(
                text=text,
                basket_id=basket_id,
                doc_id=chroma_doc_id,
                doc_type=doc_type,
                file_name=filename,
            )
            if not chunks:
                raise ValueError("No indexable chunks were produced from this document.")

            chunk_ids = [f"{basket_id}_{chroma_doc_id}_{i}" for i in range(len(chunks))]
            self.vector_store.add_chunks(
                collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
                chunks=[c.text for c in chunks],
                metadatas=[c.metadata for c in chunks],
                ids=chunk_ids,
            )

            db.commit()
            db.refresh(ref_doc)
            logger.info(
                f"Ingested {doc_type} '{filename}' into basket={basket_id} "
                f"(ref_id={ref_doc.id}, chunks={len(chunks)})."
            )
            return ref_doc, len(chunks)

        except Exception as e:
            db.rollback()
            self.storage.delete_file(saved_path)
            logger.error(f"Reference ingestion failed for '{filename}' (basket={basket_id}): {e}")
            raise

    def delete_reference(self, db: Session, ref_doc: ReferenceDocument) -> None:
        """Remove reference chunks from Chroma, file from storage, and row from PostgreSQL."""
        chroma_doc_id = f"ref_{ref_doc.id}"
        try:
            self.vector_store.delete_by_doc_id(
                collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
                doc_id=chroma_doc_id,
            )
        except Exception as e:
            logger.warning(f"Could not delete Chroma chunks for doc_id={chroma_doc_id}: {e}")

        self.storage.delete_file(ref_doc.file_path)
        db.delete(ref_doc)
        db.commit()
        logger.info(f"Deleted reference document id={ref_doc.id} from basket={ref_doc.basket_id}.")

    def cleanup_basket_assets(self, basket: Basket) -> None:
        """Delete all Chroma vectors and stored files belonging to a basket before DB cascade delete."""
        try:
            self.vector_store.delete_by_basket_id(
                collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
                basket_id=basket.id,
            )
            self.vector_store.delete_by_basket_id(
                collection_name=VectorStore.COLLECTION_STUDENT_ANSWERS,
                basket_id=basket.id,
            )
        except Exception as e:
            logger.warning(f"Failed Chroma cleanup for basket={basket.id}: {e}")

        for ref_doc in basket.reference_documents:
            self.storage.delete_file(ref_doc.file_path)
        for sheet in basket.answer_sheets:
            self.storage.delete_file(sheet.pdf_path)
