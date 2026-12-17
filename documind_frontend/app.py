
import streamlit as st
import sys
import hashlib
from pathlib import Path
import gc

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="DOCUMIND | AI Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# 2. PROJECT PATH
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==================================================
# 3. LAZY BACKEND IMPORTS + CACHING
# ==================================================

@st.cache_resource(show_spinner=False)
def get_backend():

    from config import DATA_DIR

    from documind_backend.rag_pipeline import (
        load_pdf,
        load_url,
        get_chunks,
        generate_llm_response
    )

    from documind_backend.bm25_store.create_bm25 import (
        bm25_keyword_search
    )

    from documind_backend.vector_store.create_vector_db import (
        add_in_vector_store,
        return_vector_store_results
    )

    from documind_backend.reranked_docs.preprocess_resullts import (
        preprocess_combined_resullts
    )

    from documind_backend.reranked_docs.reranked_retrived_docs import (
        create_ranked_docs
    )

    return {
        "DATA_DIR": DATA_DIR,
        "load_pdf": load_pdf,
        "load_url": load_url,
        "get_chunks": get_chunks,
        "generate_llm_response": generate_llm_response,
        "bm25_keyword_search": bm25_keyword_search,
        "add_in_vector_store": add_in_vector_store,
        "return_vector_store_results": return_vector_store_results,
        "preprocess_combined_resullts": preprocess_combined_resullts,
        "create_ranked_docs": create_ranked_docs
    }


# ==================================================
# 4. SESSION STATE
# ==================================================

DEFAULT_STATE = {
    "chunks": [],
    "vector_store": None,
    "combined_results": [],
    "retrived_results": [],
    "reranked_results": [],
    "llm_results": "",
    "processed_sources": set(),
    "document_names": []
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# 5. CUSTOM CSS
# ==================================================



st.markdown("""
<style>

/* ==================================================
   1. MAIN BACKGROUND
================================================== */

.stApp {
    background-color: #18181B;
    color: #FAFAFA;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}

/* ==================================================
   2. GLOBAL TEXT
================================================== */

.stApp,
.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stApp .stMarkdown {
    color: #E4E4E7;
}

/* ==================================================
   3. MAIN HEADING
================================================== */

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #FB923C;
    letter-spacing: -1.5px;
    margin-bottom: 0;
}

.subtitle {
    font-size: 16px;
    color: #A1A1AA;
    margin-top: 5px;
    margin-bottom: 25px;
}

/* ==================================================
   4. SECTION HEADINGS
================================================== */

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #FDBA74;
    margin-bottom: 5px;
}

.section-description {
    color: #A1A1AA;
    font-size: 14px;
    margin-bottom: 18px;
}

/* ==================================================
   5. CARDS
================================================== */

.custom-card,
.metric-card {
    background-color: #27272A;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #3F3F46;
    margin-bottom: 15px;
}

.metric-card {
    text-align: center;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: #FB923C;
}

.metric-label {
    font-size: 13px;
    color: #D4D4D8;
    margin-top: 4px;
}

/* ==================================================
   6. ANSWER CARD
================================================== */

.answer-card {
    background-color: #27272A;
    border: 1px solid #3F3F46;
    border-left: 5px solid #F97316;
    border-radius: 12px;
    padding: 22px;
    margin-top: 15px;
    color: #FAFAFA;
}

/* ==================================================
   7. BUTTONS
================================================== */

div.stButton > button {
    background-color: #EA580C;
    color: #FFFFFF;
    border-radius: 9px;
    border: 1px solid #EA580C;
    padding: 10px 20px;
    font-weight: 600;
    min-height: 45px;
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    background-color: #FB923C;
    color: #18181B;
    border-color: #FB923C;
}

div.stButton > button:focus {
    box-shadow: 0 0 0 2px #FDBA74;
    outline: none;
}

/* ==================================================
   8. TEXT INPUT
================================================== */

.stTextInput input {
    background-color: #27272A;
    color: #FFFFFF;
    border: 1px solid #52525B;
    border-radius: 9px;
}

.stTextInput input::placeholder {
    color: #A1A1AA;
    opacity: 1;
}

.stTextInput input:focus {
    border-color: #FB923C;
    box-shadow: 0 0 0 1px #FB923C;
}

/* ==================================================
   9. FILE UPLOADER
================================================== */

[data-testid="stFileUploader"] {
    background-color: #27272A;
    border: 1px dashed #F97316;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background-color: #27272A;
}

[data-testid="stFileUploader"] button {
    background-color: #EA580C;
    color: #FFFFFF;
    border: none;
    border-radius: 7px;
}

[data-testid="stFileUploader"] button:hover {
    background-color: #FB923C;
    color: #18181B;
}

/* ==================================================
   10. RADIO BUTTONS
================================================== */

div[role="radiogroup"] {
    gap: 20px;
}

div[role="radiogroup"] label {
    color: #E4E4E7 !important;
}

/* ==================================================
   11. EXPANDER
================================================== */

[data-testid="stExpander"] {
    background-color: #27272A;
    border: 1px solid #3F3F46;
    border-radius: 12px;
}

[data-testid="stExpander"] summary {
    color: #FAFAFA;
}

/* ==================================================
   12. CONTAINERS
================================================== */

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #27272A;
    border-color: #3F3F46;
    border-radius: 12px;
}

/* ==================================================
   13. DIVIDERS
================================================== */

hr {
    border-color: #3F3F46;
}

/* ==================================================
   14. PROGRESS BAR
================================================== */

.stProgress > div > div > div > div {
    background-color: #F97316;
}

/* ==================================================
   15. ALERTS
================================================== */

[data-testid="stAlert"] {
    border-radius: 10px;
}

/* ==================================================
   16. FOOTER
================================================== */

.footer {
    text-align: center;
    color: #A1A1AA;
    font-size: 13px;
}

/* ==================================================
   17. SCROLLBAR
================================================== */

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #18181B;
}

::-webkit-scrollbar-thumb {
    background: #52525B;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #EA580C;
}

/* ==================================================
   18. SELECTION
================================================== */

::selection {
    background-color: #EA580C;
    color: #FFFFFF;
}

</style>
""", unsafe_allow_html=True)




# ==================================================
# 6. HEADER
# ==================================================

st.markdown(
    '<div class="main-title">🤖 DocuMind</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent AI-powered document assistant. '
    'Upload documents, search information, and get meaningful answers.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 7. DOCUMENT UPLOAD SECTION
# ==================================================

st.markdown(
    '<div class="section-title">📂 Add Your Documents</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Choose a PDF document or enter a website URL to get started.'
    '</div>',
    unsafe_allow_html=True
)

input_type = st.radio(
    "Choose your source",
    ["PDF Document", "Website URL"],
    horizontal=True,
    label_visibility="collapsed"
)


# ==================================================
# 8. INPUT SOURCE
# ==================================================

pdf_file = None
url = ""

if input_type == "PDF Document":

    pdf_file = st.file_uploader(
        "Upload PDF Document",
        type=["pdf"],
        help="Select a PDF document from your computer."
    )

else:

    url = st.text_input(
        "Website URL",
        placeholder="https://example.com",
        help="Enter the complete website URL."
    )


st.write("")



# ==================================================
# 9. PROCESS DOCUMENT - MEMORY OPTIMIZED
# ==================================================

if st.button("🚀 Process Document", use_container_width=True):

    new_documents = []
    new_chunks = []
    file_path = None

    try:
        # ------------------------------------------
        # VALIDATE INPUT
        # ------------------------------------------

        if input_type == "PDF Document":

            if pdf_file is None:
                st.warning("Please upload a PDF document.")
                st.stop()

            # Limit upload size to 10 MB
            if pdf_file.size > 10 * 1024 * 1024:
                st.error("PDF is too large. Please upload a PDF below 10 MB.")
                st.stop()

            # Hash without creating another full bytes copy
            source_key = hashlib.sha256(
                pdf_file.getbuffer()
            ).hexdigest()

            source_name = pdf_file.name

            if source_key in st.session_state.processed_sources:
                st.info("This document has already been processed.")
                st.stop()

        else:

            if not url.strip():
                st.warning("Please enter a website URL.")
                st.stop()

            source_key = hashlib.sha256(
                url.strip().encode("utf-8")
            ).hexdigest()

            source_name = url.strip()

            if source_key in st.session_state.processed_sources:
                st.info("This website has already been processed.")
                st.stop()

        # ------------------------------------------
        # LOAD BACKEND
        # ------------------------------------------

        with st.spinner("Initializing DocuMind..."):
            backend = get_backend()

        # ------------------------------------------
        # LOAD PDF OR URL
        # ------------------------------------------

        if input_type == "PDF Document":

            data_dir = Path(backend["DATA_DIR"])
            data_dir.mkdir(parents=True, exist_ok=True)

            file_path = data_dir / Path(pdf_file.name).name

            with open(file_path, "wb") as file:
                file.write(pdf_file.getbuffer())

            with st.spinner("Reading PDF..."):
                new_documents = backend["load_pdf"](
                    str(file_path)
                )

        else:

            with st.spinner("Fetching website..."):
                new_documents = backend["load_url"](
                    url.strip()
                )

        if not new_documents:
            st.warning("No content found.")
            st.stop()

        # ------------------------------------------
        # CHUNKING
        # ------------------------------------------

        with st.spinner("Creating text chunks..."):

            new_chunks = backend["get_chunks"](
                new_documents
            )

        if not new_chunks:
            st.warning("No chunks generated.")
            st.stop()

        # Release extracted documents as soon as possible
        del new_documents
        new_documents = []
        gc.collect()

        # ------------------------------------------
        # CREATE / UPDATE VECTOR STORE
        # ------------------------------------------

        with st.spinner("Updating vector database..."):

            batch_size = 16

            for start in range(0, len(new_chunks), batch_size):

                batch = new_chunks[start:start + batch_size]

                if st.session_state.vector_store is None:

                    vector_store = backend["add_in_vector_store"](
                        batch
                    )

                    st.session_state.vector_store = vector_store

                else:

                    st.session_state.vector_store.add_documents(
                        batch
                    )

                del batch
                gc.collect()

        # ------------------------------------------
        # UPDATE SESSION STATE
        # ------------------------------------------

        st.session_state.chunks.extend(new_chunks)

        st.session_state.processed_sources.add(source_key)

        st.session_state.document_names.append(source_name)

        st.success(
            f"Successfully processed {source_name}!"
        )

    except Exception as e:

        st.error(f"Document processing error: {e}")

    finally:

        # Release temporary objects
        new_documents.clear()
        new_chunks.clear()

        if file_path is not None and file_path.exists():
            try:
                file_path.unlink()
            except OSError:
                pass

        gc.collect()



# ==================================================
# 10. DOCUMENT STATISTICS
# ==================================================

if st.session_state.document_names:
    st.divider()

    st.markdown(
        '<div class="section-title">📊 Document Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">
                {len(st.session_state.document_names)}
            </div>
            <div class="metric-label">
                Loaded Documents
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">
                {len(st.session_state.chunks)}
            </div>
            <div class="metric-label">
                Text Chunks
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">
                {"Ready" if st.session_state.vector_store is not None else "Pending"}
            </div>
            <div class="metric-label">
                Vector Database
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Show loaded source names

    with st.expander("View loaded documents"):

        for name in st.session_state.document_names:

            st.write(f"📄 {name}")


# ==================================================
# 11. DOCUMENT SEARCH
# ==================================================

if st.session_state.vector_store is not None:

    st.divider()

    st.markdown(
        '<div class="section-title">🔍 Ask Your Documents</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Ask any question related to your uploaded documents '
        'or website content.'
        '</div>',
        unsafe_allow_html=True
    )

    query = st.text_input(
        "Your Question",
        placeholder="e.g. What are the main concepts explained in this document?",
        label_visibility="collapsed"
    )

    if st.button(
        "🔎 Search & Generate Answer",
        use_container_width=True
    ):

        if not query.strip():

            st.warning("Please enter a question.")

        else:

            try:

                # ----------------------------------
                # LOAD CACHED BACKEND
                # ----------------------------------

                backend = get_backend()

                # ----------------------------------
                # HYBRID RETRIEVAL
                # ----------------------------------

                with st.spinner("Searching relevant information..."):

                    # Vector search

                    vector_results = backend[
                        "return_vector_store_results"
                    ](
                        query,
                        k=3
                    )

                    # BM25 keyword search

                    bm25_results = backend[
                        "bm25_keyword_search"
                    ](
                        st.session_state.chunks,
                        query
                    )

                    # Combine results

                    combined_results = (
                        vector_results + bm25_results
                    )

                    st.session_state.combined_results = (
                        combined_results
                    )

                    # Remove duplicates

                    retrieved_results = backend[
                        "preprocess_combined_resullts"
                    ](
                        combined_results
                    )

                    st.session_state.retrived_results = (
                        retrieved_results
                    )

                    # Reranking

                    reranked_results = backend[
                        "create_ranked_docs"
                    ](
                        retrieved_results,
                        query
                    )

                    st.session_state.reranked_results = (
                        reranked_results
                    )

                # ----------------------------------
                # LLM RESPONSE GENERATION
                # ----------------------------------

                with st.spinner(
                    "DocuMind AI is generating your answer..."
                ):

                    llm_response = backend[
                        "generate_llm_response"
                    ](
                        query,
                        reranked_results
                    )

                    st.session_state.llm_results = llm_response

                st.success("Answer generated successfully!")

            except Exception as e:

                st.error(f"Search error: {e}")


# ==================================================
# 12. AI ANSWER DISPLAY
# ==================================================

if st.session_state.llm_results:

    st.divider()

    st.markdown(
        '<div class="section-title">🤖 DocuMind AI Answer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Here is the answer generated using your retrieved document content.'
        '</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.markdown(st.session_state.llm_results)


# ==================================================
# 13. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#AEB99B;
        font-size:13px;
    ">
        Built with ❤️ using Streamlit, LangChain, ChromaDB & AI
        <br>
        DocuMind | Intelligent Document Question Answering
    </div>
    """,
    unsafe_allow_html=True
)
