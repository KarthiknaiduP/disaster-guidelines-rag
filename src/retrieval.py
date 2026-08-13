"""BM25 + dense retrieval, fused with Reciprocal Rank Fusion.

Dense search uses a brute-force numpy cosine index rather than FAISS: this
environment (macOS x86_64 / Python 3.12) has no prebuilt faiss-cpu wheel and
building from source requires swig/cmake that aren't available here. For a
corpus of this size (~30 chunks) brute-force cosine over a normalized numpy
matrix is exactly what FAISS's IndexFlatIP would compute, just without the
library. Swap in faiss.IndexFlatIP if the corpus grows and a wheel is
available.
"""
from dataclasses import dataclass
from typing import List

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from chunking import Chunk


@dataclass
class Candidate:
    chunk: Chunk
    bm25_rank: int = None
    dense_rank: int = None
    dense_score: float = 0.0            # cosine(question, chunk), independent of top_k cutoff
    rrf_score: float = 0.0
    rerank_score: float = 0.0


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


class HybridIndex:
    def __init__(self, chunks: List[Chunk], embedding_model: str):
        self.chunks = chunks
        self.bm25 = BM25Okapi([_tokenize(c.search_text) for c in chunks])
        self.embedder = SentenceTransformer(embedding_model)
        embeddings = self.embedder.encode([c.search_text for c in chunks], normalize_embeddings=True)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)

    def bm25_search(self, query: str, top_k: int) -> List[int]:
        scores = self.bm25.get_scores(_tokenize(query))
        return list(np.argsort(scores)[::-1][:top_k])

    def dense_scores(self, query: str) -> np.ndarray:
        q_emb = self.embedder.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        return self.embeddings @ q_emb  # cosine similarity (both normalized)

    def dense_search(self, query: str, top_k: int) -> List[int]:
        scores = self.dense_scores(query)
        return list(np.argsort(scores)[::-1][:top_k])

    def hybrid_search(self, query: str, bm25_top_k: int, dense_top_k: int, rrf_k: int, pool_size: int) -> List[Candidate]:
        bm25_ranks = self.bm25_search(query, bm25_top_k)
        dense_scores = self.dense_scores(query)
        dense_ranks = list(np.argsort(dense_scores)[::-1][:dense_top_k])

        candidates = {}
        for rank, idx in enumerate(bm25_ranks):
            candidates.setdefault(idx, Candidate(chunk=self.chunks[idx])).bm25_rank = rank
        for rank, idx in enumerate(dense_ranks):
            candidates.setdefault(idx, Candidate(chunk=self.chunks[idx])).dense_rank = rank

        for idx, c in candidates.items():
            c.dense_score = float(dense_scores[idx])  # semantic similarity regardless of top_k cutoff

        for c in candidates.values():
            score = 0.0
            if c.bm25_rank is not None:
                score += 1.0 / (rrf_k + c.bm25_rank + 1)
            if c.dense_rank is not None:
                score += 1.0 / (rrf_k + c.dense_rank + 1)
            c.rrf_score = score

        ranked = sorted(candidates.values(), key=lambda c: c.rrf_score, reverse=True)
        return ranked[:pool_size]


if __name__ == "__main__":
    from config import CONFIG
    from ingestion import load_all_sections

    secs = load_all_sections(CONFIG.docs_dir, CONFIG.metadata_csv)
    from chunking import build_chunks

    chunks = build_chunks(secs, CONFIG.max_chunk_chars, CONFIG.chunk_overlap_chars)
    index = HybridIndex(chunks, CONFIG.embedding_model)
    results = index.hybrid_search("When should the district control room be activated?",
                                   CONFIG.bm25_top_k, CONFIG.dense_top_k, CONFIG.rrf_k, CONFIG.candidate_pool_size)
    assert results, "no candidates returned"
    assert results[0].chunk.section_id == "IRP-1", f"expected IRP-1 top hit, got {results[0].chunk.section_id}"
    print("top hit:", results[0].chunk.section_id, results[0].rrf_score)
