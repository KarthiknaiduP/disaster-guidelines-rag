# Error Analysis

Metrics: {
  "num_questions": 20,
  "recall_at_k": 1.0,
  "mrr": 1.0,
  "answer_accuracy": 0.8,
  "citation_accuracy": 1.0,
  "groundedness": 1.0,
  "abstention_accuracy": 0.8,
  "hallucination_rate": 0.0
}

## Q004: What should a cyclone shelter contain?
- abstention: wrong decision to answer/abstain
- generation/retrieval: answer missing expected source citation
- answer: Not found in the provided documents.
- retrieved: ['CYC-3', 'SHELTER-5', 'CYC-2', 'SHELTER-1', 'IRP-3']

## Q014: How should rumours be controlled?
- abstention: wrong decision to answer/abstain
- generation/retrieval: answer missing expected source citation
- answer: Not found in the provided documents.
- retrieved: ['COMMS-4', 'IRP-1', 'SHELTER-4', 'SHELTER-3', 'FLOOD-3']

## Q017: What should be logged for major decisions?
- abstention: wrong decision to answer/abstain
- generation/retrieval: answer missing expected source citation
- answer: Not found in the provided documents.
- retrieved: ['IRP-5', 'CYC-4', 'CYC-5', 'SHELTER-4', 'IRP-3']

## Q018: What low-cost measures reduce heat stress?
- abstention: wrong decision to answer/abstain
- generation/retrieval: answer missing expected source citation
- answer: Not found in the provided documents.
- retrieved: ['HEAT-5', 'HEAT-4', 'HEAT-1', 'HEAT-2', 'SHELTER-4']

