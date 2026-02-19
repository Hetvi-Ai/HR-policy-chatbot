import streamlit as st
from rag_pipeline import HRRAGPipeline
from data_loader import load_docs
from logger import log_query

st.set_page_config(page_title="HR Policy Chatbot", layout="wide")

st.title(" HR Policy Chatbot")
st.markdown("---")

@st.cache_resource
def init_pipeline():
    docs = load_docs()
    return HRRAGPipeline(docs)

pipeline = init_pipeline()

query = st.text_input("Ask your HR question:", placeholder="e.g., What is the leave policy?")

if query:
    with st.spinner("Searching policies..."):
        result = pipeline.generate_answer(query)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("💡 Answer")
        st.write(result["answer"])

    with col2:
        st.subheader(" Confidence")
        st.progress(result["confidence"])
        st.write(f"Confidence Score: {result['confidence']*100:.1f}%")

        st.subheader(" Sources")
        for i, doc in enumerate(result["sources"]):
            with st.expander(f"Source {i+1}: {doc.metadata.get('source', 'Unknown')}"):
                st.write(doc.page_content)

    log_query(query, result)
