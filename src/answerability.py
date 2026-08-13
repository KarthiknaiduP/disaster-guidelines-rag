"""Gate: decide whether retrieved evidence is strong enough to answer at all.

A single reranker-score threshold is too easy to fool (a confidently-worded
but wrong top hit, or a weakly-worded but correct one). This combines several
independent signals - all thresholds live in config.py:

  - top rerank score            : is the best evidence relevant at all
  - score margin                : does the top hit clearly stand out from the rest
                                   of the returned evidence (guards against a flat,
                                   undifferentiated set of mediocre matches)
  - semantic similarity          : does the evidence actually resemble the question
                                   in embedding space (independent of the reranker)
  - evidence coverage            : do BM25 and dense search agree on the returned set
  - explicit-fact presence       : for questions asking for a sensitive fact type
                                   (money, phone numbers, vendors, law, dates,
                                   quantities/percentages), require the evidence to
                                   literally contain a fact of that shape - otherwise
                                   abstain rather than let the LLM improvise one.

All signals must pass; any failure abstains.
"""
import re
from typing import List

from retrieval import Candidate

SENSITIVE_KEYWORDS = [
    "phone number", "compensation", "amount", "vendor", "telecom", "company",
    "provider", "law", "act", "regulation", "statute", "percentage", "percent",
    "salary", "cost", "price", "rupees", "date", "year", "satellite", "model",
    "return period",
]

# a sensitive question is only "answered" if the evidence contains a literal
# digit, currency mark, or percent sign - the shape of the fact it's asking for
EXPLICIT_FACT_RE = re.compile(r"\d|₹|\$|%")


_SENSITIVE_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in SENSITIVE_KEYWORDS) + r")\b")


def _is_sensitive_question(question: str) -> bool:
    return bool(_SENSITIVE_RE.search(question.lower()))


def _has_explicit_fact(evidence: List[Candidate]) -> bool:
    combined = " ".join(c.chunk.text for c in evidence)
    return bool(EXPLICIT_FACT_RE.search(combined))


def is_answerable(evidence: List[Candidate], question: str, config) -> bool:
    if not evidence:
        return False

    top = evidence[0]
    if top.rerank_score < config.min_rerank_score:
        return False

    rest = evidence[1:]
    margin = top.rerank_score - (sum(c.rerank_score for c in rest) / len(rest)) if rest else top.rerank_score
    if margin < config.min_score_margin:
        return False

    if top.dense_score < config.min_semantic_similarity:
        return False

    covered = sum(1 for c in evidence if c.bm25_rank is not None and c.dense_rank is not None)
    coverage = covered / len(evidence)
    if coverage < config.min_evidence_coverage:
        return False

    if config.require_explicit_fact_for_sensitive_questions and _is_sensitive_question(question):
        if not _has_explicit_fact(evidence):
            return False

    return True


if __name__ == "__main__":
    from dataclasses import replace

    from config import CONFIG
    from chunking import Chunk

    chunk_a = Chunk("X-1", "X-1", "t", "d", "f.md", "Evacuate when water rises above 2 meters.")
    chunk_b = Chunk("X-2", "X-2", "t", "d", "f.md", "General preparedness text.")
    chunk_c = Chunk("X-3", "X-3", "t", "d", "f.md", "More general text.")

    strong = [
        Candidate(chunk=chunk_a, rerank_score=8.0, dense_score=0.6, bm25_rank=0, dense_rank=0),
        Candidate(chunk=chunk_b, rerank_score=1.0, dense_score=0.3, bm25_rank=1, dense_rank=1),
        Candidate(chunk=chunk_c, rerank_score=0.5, dense_score=0.2, bm25_rank=2, dense_rank=None),
    ]
    assert is_answerable(strong, "When should we evacuate?", CONFIG) is True

    weak = [Candidate(chunk=chunk_b, rerank_score=-9.0, dense_score=0.1, bm25_rank=None, dense_rank=0)]
    assert is_answerable(weak, "What is the compensation amount?", CONFIG) is False

    # strong scores but the evidence has no literal figure for a money question -> still abstain
    no_fact = [
        Candidate(chunk=chunk_b, rerank_score=8.0, dense_score=0.6, bm25_rank=0, dense_rank=0),
        Candidate(chunk=chunk_c, rerank_score=1.0, dense_score=0.3, bm25_rank=1, dense_rank=1),
    ]
    assert is_answerable(no_fact, "What is the exact compensation amount?", CONFIG) is False

    assert is_answerable([], "anything", CONFIG) is False
    print("answerability gate ok")
