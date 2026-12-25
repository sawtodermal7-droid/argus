"""Repository indexing, chunking, embeddings, and hybrid search package."""

from argus.indexing.chunker import Chunk, chunk_file
from argus.indexing.embeddings import Embedder, FakeEmbedder, FastEmbedEmbedder
from argus.indexing.indexer import index_repo_commit
from argus.indexing.repo_files import extract_repo_files
from argus.indexing.search import SearchResult, hybrid_search, rrf_merge

__all__ = [
    "Chunk",
    "Embedder",
    "FakeEmbedder",
    "FastEmbedEmbedder",
    "SearchResult",
    "chunk_file",
    "extract_repo_files",
    "hybrid_search",
    "index_repo_commit",
    "rrf_merge",
]
