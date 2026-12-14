
import streamlit as st
from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings


@st.cache_resource
def create_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"batch_size": 8}
    )
