from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from app.config import settings
from app.services.embedding_provider import EmbeddingProvider
from app.utils.logging_config import logger


class ChromaEmbeddingFunction(EmbeddingFunction):
    """
    Adapter bridging our custom EmbeddingProvider to ChromaDB's EmbeddingFunction protocol.
    """

    def __init__(self, provider: Optional[EmbeddingProvider] = None):
        self.provider = provider or EmbeddingProvider()

    def __call__(self, input: Documents) -> Embeddings:
        # Embed list of document passages
        return self.provider.embed_documents(list(input))

    def name(self) -> str:
        return "openrouter_nemotron_embedding_function"


class VectorStore:
    """
    ChromaDB Persistent Vector Store Service.
    Features:
    - Persistent local storage at settings.CHROMA_DIR
    - Collections: 'reference_chunks' (marking schemes, answer keys, lecture notes)
                   'student_answers' (digitized student answers)
    - Metadata filtering by basket_id, question_no, doc_type, etc.
    - Automatic Chroma $and formatting for multi-key dictionary queries
    - Helpers: add_chunks, query_similar, get_by_filter (exact lookup), delete helpers
    """

    COLLECTION_REFERENCE_CHUNKS = "reference_chunks"
    COLLECTION_STUDENT_ANSWERS = "student_answers"

    def __init__(
        self,
        chroma_dir: Optional[Path] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
    ):
        self.chroma_dir = chroma_dir or settings.CHROMA_DIR
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_provider = embedding_provider or EmbeddingProvider()
        self.embedding_function = ChromaEmbeddingFunction(self.embedding_provider)
        
        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))

    def get_collection(self, name: str):
        """Get or create a Chroma collection configured with cosine distance and our embedding function."""
        return self.client.get_or_create_collection(
            name=name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure all metadata values are primitive types (str, int, float, bool) for Chroma."""
        clean = {}
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)):
                clean[k] = v
            elif v is None:
                clean[k] = ""
            else:
                clean[k] = str(v)
        return clean

    def _format_where(self, where: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        Chroma requires multi-condition queries to be explicitly wrapped in '$and':
        e.g. {'$and': [{'basket_id': 1}, {'question_no': '1'}]}.
        This helper automatically wraps multi-key dicts into the valid Chroma format.
        """
        if not where:
            return None
        if len(where) == 1 or "$and" in where or "$or" in where:
            return where
        return {"$and": [{k: v} for k, v in where.items()]}

    def add_chunks(
        self,
        collection_name: str,
        chunks: List[str],
        metadatas: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Add or upsert text chunks with metadata into the specified collection.
        If ids is not provided, generates deterministic IDs from basket_id and index.
        """
        if not chunks:
            return []

        collection = self.get_collection(collection_name)
        
        sanitized_metas = [self._sanitize_metadata(m) for m in metadatas]

        if ids is None:
            chunk_ids = [
                f"{m.get('basket_id', 'b')}_{m.get('doc_id', 'doc')}_{idx}"
                for idx, m in enumerate(sanitized_metas)
            ]
        else:
            chunk_ids = ids

        collection.upsert(
            documents=chunks,
            metadatas=sanitized_metas,
            ids=chunk_ids,
        )
        return chunk_ids

    def query_similar(
        self,
        collection_name: str,
        query_text: str,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Similarity search using vector embeddings with optional metadata filtering.
        Returns a list of dicts with 'id', 'text', 'metadata', and 'distance'.
        """
        collection = self.get_collection(collection_name)

        # Pre-embed the query text through our embedding provider to ensure query prefix is applied
        query_vec = self.embedding_provider.embed_query(query_text)

        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": n_results,
        }
        formatted_where = self._format_where(where)
        if formatted_where:
            kwargs["where"] = formatted_where

        results = collection.query(**kwargs)

        items = []
        if results and results.get("ids") and len(results["ids"]) > 0:
            doc_ids = results["ids"][0]
            docs = results["documents"][0] if results.get("documents") else [""] * len(doc_ids)
            metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(doc_ids)
            distances = results["distances"][0] if results.get("distances") else [0.0] * len(doc_ids)

            for i in range(len(doc_ids)):
                items.append({
                    "id": doc_ids[i],
                    "text": docs[i],
                    "metadata": metas[i],
                    "distance": distances[i],
                })
        return items

    def get_by_filter(
        self,
        collection_name: str,
        where: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Exact metadata lookup without computing vector similarity.
        Used for exact retrieval (e.g. retrieving marking scheme for Question 1a).
        """
        collection = self.get_collection(collection_name)
        formatted_where = self._format_where(where)
        results = collection.get(where=formatted_where)

        items = []
        if results and results.get("ids"):
            doc_ids = results["ids"]
            docs = results["documents"] if results.get("documents") else [""] * len(doc_ids)
            metas = results["metadatas"] if results.get("metadatas") else [{}] * len(doc_ids)

            for i in range(len(doc_ids)):
                items.append({
                    "id": doc_ids[i],
                    "text": docs[i],
                    "metadata": metas[i],
                })
        return items

    def delete_by_doc_id(self, collection_name: str, doc_id: str):
        """Delete all chunks belonging to a specific document."""
        collection = self.get_collection(collection_name)
        collection.delete(where={"doc_id": doc_id})

    def delete_by_basket_id(self, collection_name: str, basket_id: int):
        """Delete all chunks belonging to an entire basket."""
        collection = self.get_collection(collection_name)
        collection.delete(where={"basket_id": basket_id})
