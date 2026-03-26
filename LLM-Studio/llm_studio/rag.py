"""RAG (Retrieval-Augmented Generation) pipeline with local vector store."""

import json
import os
import pickle
import numpy as np
from pathlib import Path
from typing import Optional

from .document_loader import DocumentLoader, Document
from .config import Config


class EmbeddingModel:
    """Lightweight local embedding model using sentence-transformers."""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.model_name = model_name
        self.model = None

    def load(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_name)

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if self.model is None:
            self.load()
        embeddings = self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=len(texts) > 100,
            normalize_embeddings=True,
        )
        return np.array(embeddings, dtype=np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class VectorStore:
    """Simple local vector store using numpy (no external DB needed)."""

    def __init__(self):
        self.embeddings: Optional[np.ndarray] = None  # (N, D)
        self.documents: list[Document] = []

    def add_documents(self, documents: list[Document], embeddings: np.ndarray):
        if self.embeddings is None:
            self.embeddings = embeddings
            self.documents = list(documents)
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings])
            self.documents.extend(documents)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[tuple[Document, float]]:
        """Search for most similar documents using cosine similarity."""
        if self.embeddings is None or len(self.documents) == 0:
            return []

        # Cosine similarity (embeddings are already normalized)
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        scores = self.embeddings @ query_norm

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            results.append((self.documents[idx], float(scores[idx])))
        return results

    def save(self, path: str):
        """Save vector store to disk."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)

        np.save(str(p / "embeddings.npy"), self.embeddings)
        docs_data = [
            {"content": d.content, "metadata": d.metadata}
            for d in self.documents
        ]
        with open(p / "documents.json", "w", encoding="utf-8") as f:
            json.dump(docs_data, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        """Load vector store from disk."""
        p = Path(path)
        emb_path = p / "embeddings.npy"
        doc_path = p / "documents.json"

        if emb_path.exists() and doc_path.exists():
            self.embeddings = np.load(str(emb_path))
            with open(doc_path, "r", encoding="utf-8") as f:
                docs_data = json.load(f)
            self.documents = [
                Document(content=d["content"], metadata=d["metadata"])
                for d in docs_data
            ]

    @property
    def count(self) -> int:
        return len(self.documents)

    def clear(self):
        self.embeddings = None
        self.documents = []


class RAGPipeline:
    """Complete RAG pipeline: load documents → embed → store → query."""

    def __init__(
        self,
        config: Config,
        embedding_model: str = "BAAI/bge-small-zh-v1.5",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        self.config = config
        self.doc_loader = DocumentLoader(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedding = EmbeddingModel(embedding_model)
        self.vector_store = VectorStore()
        self.store_dir = config.datasets_dir / "vector_store"

    def ingest_file(self, file_path: str) -> int:
        """Ingest a single file into the vector store. Returns chunk count."""
        docs = self.doc_loader.load_file(file_path)
        if not docs:
            return 0

        texts = [d.content for d in docs]
        embeddings = self.embedding.encode(texts)
        self.vector_store.add_documents(docs, embeddings)
        return len(docs)

    def ingest_directory(self, dir_path: str, recursive: bool = True) -> int:
        """Ingest all supported files from a directory. Returns total chunk count."""
        docs = self.doc_loader.load_directory(dir_path, recursive=recursive)
        if not docs:
            return 0

        texts = [d.content for d in docs]
        embeddings = self.embedding.encode(texts)
        self.vector_store.add_documents(docs, embeddings)
        return len(docs)

    def query(self, question: str, top_k: int = 5) -> list[tuple[Document, float]]:
        """Retrieve relevant document chunks for a question."""
        query_emb = self.embedding.encode_single(question)
        return self.vector_store.search(query_emb, top_k=top_k)

    def build_rag_prompt(
        self,
        question: str,
        top_k: int = 5,
        system_template: str = "",
    ) -> str:
        """Build a RAG-enhanced prompt with retrieved context."""
        results = self.query(question, top_k=top_k)

        if not results:
            return question

        context_parts = []
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("filename", "unknown")
            context_parts.append(
                f"[文档片段 {i}] (来源: {source}, 相关度: {score:.2f})\n{doc.content}"
            )

        context_text = "\n\n".join(context_parts)

        if not system_template:
            system_template = (
                "你是一个智能助手。请根据以下参考资料回答用户的问题。"
                "如果参考资料中没有相关信息，请根据你的知识回答并说明。\n\n"
                "参考资料:\n{context}\n\n"
                "用户问题: {question}"
            )

        return system_template.format(context=context_text, question=question)

    def save(self):
        """Persist vector store to disk."""
        self.vector_store.save(str(self.store_dir))

    def load(self) -> bool:
        """Load persisted vector store. Returns True if loaded successfully."""
        store_path = self.store_dir
        if (store_path / "embeddings.npy").exists():
            self.vector_store.load(str(store_path))
            return True
        return False

    def clear(self):
        """Clear the vector store."""
        self.vector_store.clear()
        # Remove files
        import shutil
        if self.store_dir.exists():
            shutil.rmtree(self.store_dir, ignore_errors=True)

    @property
    def document_count(self) -> int:
        return self.vector_store.count

    def get_ingested_sources(self) -> list[str]:
        """Get list of unique source files that have been ingested."""
        sources = set()
        for doc in self.vector_store.documents:
            sources.add(doc.metadata.get("source", "unknown"))
        return sorted(sources)
