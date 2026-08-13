import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pipeline import RAGPipeline  # noqa: E402


@st.cache_resource
def load_pipeline():
    return RAGPipeline()


st.set_page_config(page_title="District Disaster Management RAG Assistant")
st.title("District Disaster Management RAG Assistant")
st.caption("Answers are grounded strictly in the SOP documents in docs/. No outside knowledge.")

rag = load_pipeline()

question = st.text_input("Ask a question about flood, cyclone, heatwave, shelter, incident response, or risk communication SOPs:")

if question:
    with st.spinner("Retrieving and generating..."):
        result = rag.answer(question)

    if result.abstained:
        st.warning(result.answer)
    else:
        st.subheader("Answer")
        st.write(result.answer)
        st.subheader("Citations")
        st.write(", ".join(f"[{c}]" for c in result.citations) or "none")

    with st.expander("Retrieved evidence / debug info"):
        for e in result.evidence:
            st.markdown(f"**[{e.section_id}] {e.section_title}** — {e.doc_title} ({e.file_name})")
            st.markdown(f"RRF score: `{e.rrf_score:.4f}` | Rerank score: `{e.rerank_score:.3f}`")
            st.markdown(f"> {e.text}")
            st.divider()
        if result.invalid_citations_removed:
            st.error(f"Invalid citations rejected during validation: {result.invalid_citations_removed}")
