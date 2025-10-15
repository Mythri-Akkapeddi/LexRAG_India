import streamlit as st
import os
import tempfile
import numpy as np
import json

from utils.extract_text import extract_text
from utils.split_clauses import split_into_clauses
from utils.embed_and_retrieve import (
    embed_clauses,
    load_faiss_index,
    load_metadata,
    search_similar_clauses,
)
from utils.llm_risk_analyzer import assess_clause_risk

# Page config
st.set_page_config(page_title="Lex-RAG India - Contract and NDAs Risk Analyzer", layout="wide")
st.title("Lex-RAG India: Contract and NDAs Clause Risk Analyzer")

# File uploader
uploaded_file = st.file_uploader("Upload a contract file (.pdf, .docx, .txt)", type=["pdf", "docx", "txt"])

if uploaded_file:
    # Save uploaded file with correct extension
    _, file_extension = os.path.splitext(uploaded_file.name)

    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    # Extract text
    try:
        with st.spinner("Extracting text from file..."):
            raw_text = extract_text(file_path)
    except ValueError as e:
        st.error(f"{str(e)}")
        st.stop()

    # Show extracted text
    st.subheader("Raw Contract Text")
    st.text_area("Extracted Text", raw_text, height=300)

    # Split into clauses
    with st.spinner("Splitting text into clauses..."):
        clauses = split_into_clauses(raw_text)

    if not clauses:
        st.warning("No valid clauses found.")
        st.stop()

    # Let user choose how many clauses to analyze
    st.subheader("Risk Analysis Per Clause")
    max_clauses = st.slider(
        "How many clauses do you want to analyze?",
        min_value=1,
        max_value=len(clauses),
        value=min(10, len(clauses))
    )
    selected_clauses = clauses[:max_clauses]

    # Load index and metadata
    try:
        index = load_faiss_index()
        metadata = load_metadata()
    except Exception as e:
        st.error(f"Error loading FAISS index or metadata: {str(e)}")
        st.stop()

    # Embed and analyze each clause
    embeddings = embed_clauses(selected_clauses)

    for i, (clause, embedding) in enumerate(zip(selected_clauses, embeddings)):
        st.markdown(f"### Clause {i + 1}")
        st.markdown(f"**Clause Text:** {clause}")

        # Search similar clauses
        query_embedding = np.array([embedding])
        similar_clauses = search_similar_clauses(query_embedding, index, metadata, top_k=3)[0]

        # LLM risk assessment
        with st.spinner("Analyzing risk via LLM..."):
            try:
                risk_analysis = assess_clause_risk(clause, similar_clauses)
                try:
                    analysis_data = json.loads(risk_analysis)
                    st.markdown("**Risk Analysis**")
                    st.markdown(f"**Risk Category:** {analysis_data.get('risk_category', 'N/A')}")
                    st.markdown(f"**Risk Level:** `{analysis_data.get('risk_level', 'N/A')}`")
                    st.markdown(f"**Explanation:** {analysis_data.get('explanation', 'N/A')}")
                    
                except json.JSONDecodeError:
                    st.warning("Could not parse LLM response as JSON. Showing raw output:")
                    st.code(risk_analysis)

            except Exception as e:
                st.error(f"LLM error: {e}")

        st.divider()
