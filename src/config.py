"""All tunable settings in one place."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    docs_dir: Path = ROOT / "docs"
    metadata_csv: Path = ROOT / "data" / "source_metadata.csv"
    test_questions_csv: Path = ROOT / "outputs" / "test_questions.csv"

    # chunking
    max_chunk_chars: int = 800          # sections here are short; split only if longer
    chunk_overlap_chars: int = 100

    # retrieval
    bm25_top_k: int = 10
    dense_top_k: int = 10
    rrf_k: int = 60                     # RRF damping constant
    candidate_pool_size: int = 20       # candidates fed to reranker
    rerank_top_n: int = 5               # final evidence count (3-5)
    rerank_top_n_min: int = 3

    # answerability gate (all signals must pass, see answerability.py)
    min_rerank_score: float = 0.0       # cross-encoder logit for top evidence
    min_score_margin: float = 1.0       # top rerank score minus mean of the rest of the returned evidence
    min_semantic_similarity: float = 0.25  # cosine(question, top evidence chunk) from the dense embedder
    min_evidence_coverage: float = 0.4  # fraction of returned evidence found by both BM25 and dense search
    require_explicit_fact_for_sensitive_questions: bool = True

    # models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # local LLM via Ollama
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen3:1.7b"
    ollama_timeout: int = 60

    abstain_message: str = "Not found in the provided documents."


CONFIG = Config()
