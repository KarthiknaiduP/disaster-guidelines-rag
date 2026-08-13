# Disaster Guidelines RAG Assistant

Evidence-grounded question answering over disaster-management SOPs.

This project implements a Retrieval-Augmented Generation (RAG) pipeline that answers questions strictly from the provided disaster-management documents and abstains when the retrieved evidence does not support an answer.

## Architecture

```
User Query
    │
    ▼
Section-aware Query Processing
    │
    ├───────────────┐
    ▼               ▼
  BM25        Dense Retrieval
    │               │
    └───────┬───────┘
            ▼
        RRF Fusion
            │
            ▼
   Cross-Encoder Reranking
            │
            ▼
    Evidence Selection
            │
            ▼
    Answerability Gate
       │           │
     FAIL         PASS
       │           │
       ▼           ▼
  Not Found       LLM
                    │
                    ▼
          Citation Validation
                    │
                    ▼
            Grounded Response

```

Key Features
Section-aware document parsing and chunking
Hybrid lexical and semantic retrieval
Reciprocal Rank Fusion (RRF)
Cross-encoder reranking
Evidence-based answerability gating
Context-constrained generation
Section-level citation attribution
Citation and claim validation
Deterministic abstention for unsupported questions
Retrieval and response evaluation
Error analysis for failed queries


Project Structure

```

.
├── app.py
├── evaluate.py
├── notebook.ipynb
├── requirements.txt
│
├── data/
│   └── source_metadata.csv
│
├── docs/
│   ├── cyclone_preparedness_sop.md
│   ├── district_incident_response_protocol.md
│   ├── flood_sop.md
│   ├── heatwave_action_plan.md
│   ├── relief_shelter_management_guidelines.md
│   └── risk_communication_checklist.md
│
├── src/
│   ├── answerability.py
│   ├── chunking.py
│   ├── citation_validator.py
│   ├── config.py
│   ├── generation.py
│   ├── ingestion.py
│   ├── pipeline.py
│   ├── reranking.py
│   └── retrieval.py
│
└── outputs/
    ├── error_analysis.md
    ├── eval_results.json
    ├── sample_qa.md
    └── test_questions.csv

```

Core Pipeline
1. Document Processing

The Markdown SOPs are parsed while preserving document and section identifiers. Text is chunked without losing its source section, allowing retrieved evidence to retain traceable section metadata.

2. Hybrid Retrieval

The system combines lexical BM25 retrieval with dense semantic retrieval. Candidate results are fused using Reciprocal Rank Fusion before being passed to the reranking stage.

3. Reranking

A cross-encoder reranks the retrieved candidate evidence against the user query to select the most relevant context for downstream answering.

4. Answerability Gate

Before generation, the retrieved evidence is checked for sufficient support. Queries that cannot be answered from the provided documents are rejected with:

Not found in the provided documents.

5. Grounded Generation

The language model receives only the selected evidence and is instructed to answer strictly from that context without introducing unsupported information.

6. Citation Validation

Generated citations are checked against the retrieved section identifiers. Unsupported or invalid citations are rejected rather than being treated as valid sources.

Evaluation

The project includes evaluation outputs covering retrieval quality, response grounding, citation behavior, abstention behavior, and error analysis.

See:
outputs/eval_results.json
outputs/error_analysis.md
outputs/sample_qa.md

Running the Project
```


Install dependencies:

pip install -r requirements.txt

Run the application:

python app.py

Run evaluation:

python evaluate.py
Design Principle

The system is designed around an evidence boundary:

Retrieval
    ↓
Evidence Verification
    ↓
Controlled Generation
    ↓
Citation Validation
    ↓
Grounded Answer / Abstention

```


The model is not allowed to substitute outside knowledge when the required information is absent from the provided SOPs.
