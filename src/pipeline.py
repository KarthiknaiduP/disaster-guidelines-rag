"""End-to-end RAG pipeline: parse -> chunk -> hybrid retrieve -> rerank ->
answerability gate -> generate -> validate citations -> grounded answer.
"""
from dataclasses import dataclass, field
from typing import List

from answerability import is_answerable
from chunking import Chunk, build_chunks
from citation_validator import validate
from config import CONFIG, Config
from generation import generate_answer
from ingestion import load_all_sections
from reranking import Reranker
from retrieval import Candidate, HybridIndex


@dataclass
class EvidenceItem:
    section_id: str
    section_title: str
    doc_title: str
    file_name: str
    text: str
    rrf_score: float
    rerank_score: float


@dataclass
class AnswerResult:
    question: str
    answer: str
    citations: List[str]
    evidence: List[EvidenceItem]
    abstained: bool
    invalid_citations_removed: List[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, config: Config = CONFIG):
        self.config = config
        sections = load_all_sections(config.docs_dir, config.metadata_csv)
        self.chunks: List[Chunk] = build_chunks(sections, config.max_chunk_chars, config.chunk_overlap_chars)
        self.index = HybridIndex(self.chunks, config.embedding_model)
        self.reranker = Reranker(config.reranker_model)

    def retrieve(self, question: str) -> List[Candidate]:
        candidates = self.index.hybrid_search(
            question,
            self.config.bm25_top_k,
            self.config.dense_top_k,
            self.config.rrf_k,
            self.config.candidate_pool_size,
        )
        return self.reranker.rerank(question, candidates, self.config.rerank_top_n)

    def answer(self, question: str) -> AnswerResult:
        evidence = self.retrieve(question)

        if not is_answerable(evidence, question, self.config):
            return AnswerResult(
                question=question,
                answer=self.config.abstain_message,
                citations=[],
                evidence=self._to_evidence_items(evidence),
                abstained=True,
            )

        allowed_ids = [c.chunk.section_id for c in evidence]
        raw_answer = generate_answer(question, evidence, self.config)
        result = validate(raw_answer, allowed_ids)

        abstained = result.cleaned_answer.strip() == self.config.abstain_message
        return AnswerResult(
            question=question,
            answer=result.cleaned_answer,
            citations=result.used_citations,
            evidence=self._to_evidence_items(evidence),
            abstained=abstained,
            invalid_citations_removed=result.invalid_citations,
        )

    @staticmethod
    def _to_evidence_items(evidence: List[Candidate]) -> List[EvidenceItem]:
        return [
            EvidenceItem(
                section_id=c.chunk.section_id,
                section_title=c.chunk.section_title,
                doc_title=c.chunk.doc_title,
                file_name=c.chunk.file_name,
                text=c.chunk.text,
                rrf_score=c.rrf_score,
                rerank_score=c.rerank_score,
            )
            for c in evidence
        ]


if __name__ == "__main__":
    rag = RAGPipeline()
    r = rag.answer("When should the district control room be activated?")
    print(r.answer)
    print(r.citations)
    assert not r.abstained
    assert "IRP-1" in r.citations

    r2 = rag.answer("What is the exact compensation amount for damaged crops?")
    print(r2.answer)
    assert r2.abstained or r2.answer == CONFIG.abstain_message
    print("pipeline smoke test ok")
