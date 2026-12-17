import hashlib
import json
from pathlib import Path
from typing import Sequence

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.documents import Document


DEFAULT_PERSIST_DIRECTORY = Path(__file__).resolve().parent / "chroma_db"
DEFAULT_COLLECTION_NAME = "hrms_chunks"


def _get_collection(
    persist_directory: str | Path, collection_name: str
) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(persist_directory))
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=DefaultEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )


def _document_id(document: Document) -> str:
    content = json.dumps(
        {"content": document.page_content, "metadata": document.metadata},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def store_documents(
    documents: Sequence[Document],
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> None:
    """Embed document chunks and persist them in Chroma."""
    if not documents:
        raise ValueError("At least one document chunk is required.")

    texts = [document.page_content for document in documents]
    embedding_function = DefaultEmbeddingFunction()
    collection = _get_collection(persist_directory, collection_name)
    collection.upsert(
        ids=[_document_id(document) for document in documents],
        embeddings=embedding_function(texts),
        documents=texts,
        metadatas=[document.metadata for document in documents],
    )


def search_similar(
    query: str,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = 3,
) -> list[tuple[Document, float]]:
    """Return the closest chunks as (Document, cosine_distance) pairs."""
    if not query.strip():
        raise ValueError("The search query cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    embedding_function = DefaultEmbeddingFunction()
    collection = _get_collection(persist_directory, collection_name)
    result_count = min(top_k, collection.count())
    if result_count == 0:
        return []

    results = collection.query(
        query_embeddings=embedding_function([query]),
        n_results=result_count,
        include=["documents", "metadatas", "distances"],
    )

    matches: list[tuple[Document, float]] = []
    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        if text is None or distance is None:
            raise RuntimeError("Chroma returned a match without its text or distance.")
        document = Document(page_content=text, metadata=metadata or {})
        matches.append((document, float(distance)))
    return matches
