"""Cross-encoder reranking of RRF candidates."""
from typing import List

from sentence_transformers import CrossEncoder

from retrieval import Candidate


class Reranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[Candidate], top_n: int) -> List[Candidate]:
        if not candidates:
            return []
        pairs = [(query, c.chunk.search_text) for c in candidates]
        scores = self.model.predict(pairs)
        for c, s in zip(candidates, scores):
            c.rerank_score = float(s)
        ranked = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)
        return ranked[:top_n]


if __name__ == "__main__":
    from config import CONFIG
    from ingestion import load_all_sections
    from chunking import build_chunks
    from retrieval import HybridIndex

    secs = load_all_sections(CONFIG.docs_dir, CONFIG.metadata_csv)
    chunks = build_chunks(secs, CONFIG.max_chunk_chars, CONFIG.chunk_overlap_chars)
    index = HybridIndex(chunks, CONFIG.embedding_model)
    query = "What should be done before monsoon to reduce flood risk?"
    cands = index.hybrid_search(query, CONFIG.bm25_top_k, CONFIG.dense_top_k, CONFIG.rrf_k, CONFIG.candidate_pool_size)
    reranker = Reranker(CONFIG.reranker_model)
    top = reranker.rerank(query, cands, CONFIG.rerank_top_n)
    assert top
    assert top[0].chunk.section_id == "FLOOD-2", f"expected FLOOD-2, got {top[0].chunk.section_id}"
    print("reranked top:", [(c.chunk.section_id, round(c.rerank_score, 3)) for c in top])
