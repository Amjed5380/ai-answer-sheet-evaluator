import re
import uuid
from typing import Any, Dict, Optional, Tuple
from sqlalchemy.orm import Session

from app.models import Basket, ReferenceDocument
from app.services.chunking_service import (
    VALID_DOC_TYPES,
    chunk_reference_document,
    extract_text_from_bytes,
    is_notes_doc,
    is_question_paper_doc,
    is_scheme_or_key_doc,
)
from app.services.gemini_service import GeminiService
from app.services.pdf_service import PDFService
from app.services.question_paper_service import (
    chunk_question_paper,
    extract_question_paper,
    map_marking_scheme_to_question_paper,
)
from app.services.storage_service import StorageProvider, get_storage_provider, upload_pdf_to_supabase
from app.services.vector_store import VectorStore
from app.utils.logging_config import logger


def _sanitize_filename(filename: str) -> str:
    """Keep only safe filename characters."""
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return re.sub(r"[^a-zA-Z0-9._-]", "_", name) or "document.pdf"


def get_basket_reference_status(db: Session, basket_id: int) -> Dict[str, Any]:
    """
    Summarize whether mandatory Question Paper and Marking Scheme & Official Answer Key
    have been uploaded & successfully processed for an exam basket.
    """
    basket = db.query(Basket).filter(Basket.id == basket_id).first()
    refs = (
        db.query(ReferenceDocument)
        .filter(ReferenceDocument.basket_id == basket_id)
        .all()
    )
    has_qp = bool(
        basket is not None
        and basket.question_paper_status == "processed"
        and basket.question_paper_structure
        and any(is_question_paper_doc(r.doc_type) and r.processing_status == "processed" for r in refs)
    )
    has_scheme_key = any(
        is_scheme_or_key_doc(r.doc_type) and getattr(r, "processing_status", "processed") == "processed"
        for r in refs
    )
    has_notes = any(is_notes_doc(r.doc_type) for r in refs)
    return {
        "has_question_paper": has_qp,
        "has_marking_scheme_answer_key": has_scheme_key,
        "has_additional_notes": has_notes,
        "ready_for_digitization": has_qp and has_scheme_key,
        "ready_for_evaluation": has_qp and has_scheme_key,
    }


class ReferenceService:
    """
    Coordinates storing uploaded reference files (Question Paper, Marking Scheme & Official Answer Key,
    and optional Additional Notes), extracting Question Paper hierarchy first via Gemini VLM,
    mapping rubrics to authoritative questions, saving PostgreSQL state, and indexing ChromaDB.
    """

    def __init__(
        self,
        storage: Optional[StorageProvider] = None,
        vector_store: Optional[VectorStore] = None,
        gemini_service: Optional[GeminiService] = None,
    ):
        self.storage = storage or get_storage_provider()
        self._vector_store = vector_store
        self._gemini_service = gemini_service

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore()
        return self._vector_store

    @property
    def gemini_service(self) -> GeminiService:
        if self._gemini_service is None:
            self._gemini_service = GeminiService()
        return self._gemini_service

    def _realign_existing_schemes(self, db: Session, basket: Basket) -> None:
        """When a Question Paper is processed after a scheme/key, re-align existing scheme chunks & mappings."""
        if not basket.question_paper_structure:
            return
        refs = (
            db.query(ReferenceDocument)
            .filter(ReferenceDocument.basket_id == basket.id)
            .all()
        )
        for ref in refs:
            if not is_scheme_or_key_doc(ref.doc_type):
                continue
            try:
                raw_bytes = PDFService.read_reference_bytes(self.storage, ref)
                txt = extract_text_from_bytes(ref.file_name, raw_bytes)
                chroma_doc_id = f"ref_{ref.id}"
                chunks = chunk_reference_document(
                    text=txt,
                    basket_id=basket.id,
                    doc_id=chroma_doc_id,
                    doc_type=ref.doc_type,
                    file_name=ref.file_name,
                )
                mapping_info = map_marking_scheme_to_question_paper(chunks, basket.question_paper_structure)
                try:
                    self.vector_store.delete_by_doc_id(
                        VectorStore.COLLECTION_REFERENCE_CHUNKS, doc_id=chroma_doc_id
                    )
                except Exception:
                    pass
                chunk_ids = [f"{basket.id}_{chroma_doc_id}_{i}" for i in range(len(chunks))]
                self.vector_store.add_chunks(
                    collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
                    chunks=[c.text for c in chunks],
                    metadatas=[c.metadata for c in chunks],
                    ids=chunk_ids,
                )
                ref.structured_data = mapping_info
                ref.processing_status = "processed"
            except Exception as exc:
                logger.warning(f"Failed re-aligning scheme ref_id={ref.id} after Question Paper upload: {exc}")

    def ingest_reference(
        self,
        db: Session,
        basket_id: int,
        doc_type: str,
        filename: str,
        content: bytes,
        file_url: Optional[str] = None,
    ) -> Tuple[ReferenceDocument, int]:
        """
        Validate, store, process, and index a reference document for an exam basket.
        Rolls back storage & DB changes if indexing fails so stores stay in sync.
        """
        if doc_type not in VALID_DOC_TYPES:
            raise ValueError(
                f"Invalid doc_type '{doc_type}'. Allowed values: {', '.join(sorted(VALID_DOC_TYPES))}."
            )

        clean_file_url = PDFService.validate_remote_pdf_url(file_url)
        basket = db.query(Basket).filter(Basket.id == basket_id).first()

        # 1. Extract content & validate format before storing
        extracted_qp = None
        structured_payload: Optional[Dict[str, Any]] = None

        if is_question_paper_doc(doc_type):
            if not content:
                raise ValueError("Uploaded Question Paper file is empty (0 bytes).")
            extracted_qp, _ = extract_question_paper(
                file_bytes=content,
                filename=filename,
                gemini_service=self.gemini_service,
            )
            structured_payload = extracted_qp.model_dump()
        else:
            text = extract_text_from_bytes(filename, content)

        if not clean_file_url and type(self.storage).__name__ != "LocalStorageProvider":
            category = "question-papers" if is_question_paper_doc(doc_type) else "rubrics"
            ctype = "application/pdf" if filename.lower().endswith(".pdf") else "text/plain"
            clean_file_url = upload_pdf_to_supabase(
                content=content,
                filename=filename,
                category=category,
                exam_id=basket_id,
                content_type=ctype,
            )

        # 2. Save transient/key storage handle & PostgreSQL record
        safe_name = _sanitize_filename(filename)
        storage_key = f"baskets/{basket_id}/references/{uuid.uuid4().hex}_{safe_name}"
        saved_path = self.storage.save_file(storage_key, content)

        # 3. Create PostgreSQL record (flush to get ID before Chroma indexing)
        ref_doc = ReferenceDocument(
            basket_id=basket_id,
            doc_type=doc_type,
            file_name=filename,
            file_path=saved_path,
            file_url=clean_file_url,
            file_data=content,
            processing_status="processing",
            structured_data=structured_payload,
        )
        db.add(ref_doc)

        try:
            db.flush()
            chroma_doc_id = f"ref_{ref_doc.id}"

            # 4. Chunk structurally and align against Question Paper if applicable
            if is_question_paper_doc(doc_type) and extracted_qp is not None:
                chunks = chunk_question_paper(
                    qp=extracted_qp,
                    basket_id=basket_id,
                    doc_id=chroma_doc_id,
                    file_name=filename,
                )
                if basket is not None:
                    basket.question_paper_structure = structured_payload
                    basket.question_paper_status = "processed"
                    basket.question_paper_error = None
                    if clean_file_url:
                        basket.question_paper_url = clean_file_url
            else:
                chunks = chunk_reference_document(
                    text=text,
                    basket_id=basket_id,
                    doc_id=chroma_doc_id,
                    doc_type=doc_type,
                    file_name=filename,
                )
                if is_scheme_or_key_doc(doc_type) and basket is not None:
                    if clean_file_url:
                        basket.rubric_url = clean_file_url
                    if basket.question_paper_structure:
                        mapping_info = map_marking_scheme_to_question_paper(
                            chunks, basket.question_paper_structure
                        )
                        ref_doc.structured_data = mapping_info

            if not chunks:
                raise ValueError("No indexable chunks were produced from this document.")

            chunk_ids = [f"{basket_id}_{chroma_doc_id}_{i}" for i in range(len(chunks))]
            self.vector_store.add_chunks(
                collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
                chunks=[c.text for c in chunks],
                metadatas=[c.metadata for c in chunks],
                ids=chunk_ids,
            )

            ref_doc.processing_status = "processed"
            ref_doc.error_message = None

            if is_question_paper_doc(doc_type) and basket is not None:
                self._realign_existing_schemes(db, basket)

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
        was_qp = is_question_paper_doc(ref_doc.doc_type)
        was_scheme = is_scheme_or_key_doc(ref_doc.doc_type)
        basket_id = ref_doc.basket_id

        try:
            self.vector_store.delete_by_doc_id(
                collection_name=VectorStore.COLLECTION_REFERENCE_CHUNKS,
                doc_id=chroma_doc_id,
            )
        except Exception as e:
            logger.warning(f"Could not delete Chroma chunks for doc_id={chroma_doc_id}: {e}")

        self.storage.delete_file(ref_doc.file_path)
        db.delete(ref_doc)
        db.flush()

        if was_qp or was_scheme:
            basket = db.query(Basket).filter(Basket.id == basket_id).first()
            if basket is not None:
                all_remaining = db.query(ReferenceDocument).filter(ReferenceDocument.basket_id == basket_id).all()
                if was_qp:
                    remaining_qp = [
                        r for r in all_remaining
                        if is_question_paper_doc(r.doc_type) and r.processing_status == "processed"
                    ]
                    if not remaining_qp:
                        basket.question_paper_structure = None
                        basket.question_paper_status = "pending"
                        basket.question_paper_error = None
                        basket.question_paper_url = None
                    else:
                        basket.question_paper_structure = remaining_qp[0].structured_data
                        basket.question_paper_status = "processed"
                        basket.question_paper_url = getattr(remaining_qp[0], "file_url", None)
                if was_scheme:
                    remaining_schemes = [r for r in all_remaining if is_scheme_or_key_doc(r.doc_type)]
                    basket.rubric_url = getattr(remaining_schemes[0], "file_url", None) if remaining_schemes else None

        db.commit()
        logger.info(f"Deleted reference document id={ref_doc.id} from basket={basket_id}.")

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
