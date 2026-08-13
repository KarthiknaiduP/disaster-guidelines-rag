"""Run outputs/test_questions.csv through the pipeline and report metrics:
Recall@K, MRR, answer accuracy, citation accuracy, groundedness, abstention
accuracy, hallucination rate. Also dumps sample Q&A and an error analysis.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import CONFIG  # noqa: E402
from pipeline import RAGPipeline  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "outputs" / "eval_results.json"
OUT_SAMPLES = ROOT / "outputs" / "sample_qa.md"
OUT_ERRORS = ROOT / "outputs" / "error_analysis.md"


def doc_to_section_prefix(file_name: str) -> str:
    """Map a source doc file name to the section-id prefix used inside it."""
    return {
        "flood_sop.md": "FLOOD",
        "heatwave_action_plan.md": "HEAT",
        "cyclone_preparedness_sop.md": "CYC",
        "district_incident_response_protocol.md": "IRP",
        "relief_shelter_management_guidelines.md": "SHELTER",
        "risk_communication_checklist.md": "COMMS",
    }.get(file_name, "")


def load_questions():
    with open(CONFIG.test_questions_csv, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate():
    rag = RAGPipeline()
    questions = load_questions()

    rows = []
    recall_hits, mrr_scores = [], []
    answer_correct, citation_correct, grounded_correct = [], [], []
    abstain_correct = []
    hallucinations = 0

    for q in questions:
        qid = q["question_id"]
        question = q["question"]
        should_answer = q["answer_present_in_documents"].strip().lower() == "yes"
        expected_prefix = doc_to_section_prefix(q["likely_source_document"])

        result = rag.answer(question)
        retrieved_ids = [e.section_id for e in result.evidence]

        # Recall@K / MRR: did evidence for the expected doc show up, and where.
        if expected_prefix:
            hit_rank = next((i for i, sid in enumerate(retrieved_ids) if sid.startswith(expected_prefix)), None)
            recall_hits.append(1 if hit_rank is not None else 0)
            mrr_scores.append(1.0 / (hit_rank + 1) if hit_rank is not None else 0.0)
        else:
            recall_hits.append(None)
            mrr_scores.append(None)

        # Abstention accuracy: should we have answered or not?
        abstained = result.abstained
        abstain_ok = (abstained and not should_answer) or (not abstained and should_answer)
        abstain_correct.append(abstain_ok)

        # Answer accuracy proxy: for answerable questions, did we answer (not abstain)
        # AND cite a section from the expected document?
        if should_answer:
            cited_expected_doc = any(c.startswith(expected_prefix) for c in result.citations) if expected_prefix else bool(result.citations)
            answer_correct.append((not abstained) and cited_expected_doc)
        else:
            answer_correct.append(abstained)  # correct = abstained on an unanswerable question

        # Citation accuracy: every citation in the final answer must be among retrieved section ids.
        citation_valid = all(c in retrieved_ids for c in result.citations)
        citation_correct.append(citation_valid)

        # Groundedness: for a non-abstained answer, every claim sentence must carry a valid citation.
        # citation_validator already enforces this at generation time, so a non-abstained answer
        # with no invalid citations left over counts as grounded.
        if not abstained:
            grounded = citation_valid and len(result.citations) > 0
            grounded_correct.append(grounded)
        else:
            grounded_correct.append(True)  # nothing asserted, nothing to ground

        # Hallucination: answered with an unanswerable question, or used an invalid/fabricated citation.
        is_hallucination = (not abstained and not should_answer) or bool(result.invalid_citations_removed)
        if is_hallucination:
            hallucinations += 1

        rows.append({
            "question_id": qid,
            "question": question,
            "should_answer": should_answer,
            "answer": result.answer,
            "citations": result.citations,
            "retrieved_section_ids": retrieved_ids,
            "abstained": abstained,
            "abstain_ok": abstain_ok,
            "answer_ok": answer_correct[-1],
            "citation_ok": citation_correct[-1],
            "grounded_ok": grounded_correct[-1],
            "hallucination": is_hallucination,
            "invalid_citations_removed": result.invalid_citations_removed,
        })

    def avg(values):
        clean = [v for v in values if v is not None]
        return sum(clean) / len(clean) if clean else None

    def rate(values):
        return sum(1 for v in values if v) / len(values) if values else None

    metrics = {
        "num_questions": len(questions),
        "recall_at_k": avg(recall_hits),
        "mrr": avg(mrr_scores),
        "answer_accuracy": rate(answer_correct),
        "citation_accuracy": rate(citation_correct),
        "groundedness": rate(grounded_correct),
        "abstention_accuracy": rate(abstain_correct),
        "hallucination_rate": hallucinations / len(questions) if questions else None,
    }

    OUT_JSON.write_text(json.dumps({"metrics": metrics, "rows": rows}, indent=2))

    # Sample Q&A (10-20)
    with open(OUT_SAMPLES, "w", encoding="utf-8") as f:
        f.write("# Sample Q&A Outputs\n\n")
        for row in rows:
            f.write(f"## {row['question_id']}: {row['question']}\n\n")
            f.write(f"**Answer:** {row['answer']}\n\n")
            f.write(f"**Citations:** {row['citations']}\n\n")
            f.write(f"**Retrieved evidence sections:** {row['retrieved_section_ids']}\n\n")
            f.write(f"**Expected answerable:** {row['should_answer']} | **Abstained:** {row['abstained']}\n\n---\n\n")

    # Error analysis
    with open(OUT_ERRORS, "w", encoding="utf-8") as f:
        f.write("# Error Analysis\n\n")
        f.write(f"Metrics: {json.dumps(metrics, indent=2)}\n\n")
        for row in rows:
            problems = []
            if not row["abstain_ok"]:
                problems.append("abstention: wrong decision to answer/abstain")
            if not row["answer_ok"]:
                problems.append("generation/retrieval: answer missing expected source citation")
            if not row["citation_ok"]:
                problems.append("citation: cited a section id not in retrieved evidence")
            if not row["grounded_ok"]:
                problems.append("grounding: unsupported claim slipped through")
            if row["hallucination"]:
                problems.append("hallucination: answered an unanswerable question or fabricated a citation")
            if problems:
                f.write(f"## {row['question_id']}: {row['question']}\n")
                for p in problems:
                    f.write(f"- {p}\n")
                f.write(f"- answer: {row['answer']}\n")
                f.write(f"- retrieved: {row['retrieved_section_ids']}\n\n")

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    evaluate()
