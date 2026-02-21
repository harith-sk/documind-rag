import streamlit as st
import os
import shutil
from backend.ingestion import ingest_pdf, get_vector_store
from backend.retriever import retrieve_context
from backend.generator import generate_answer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_DIR = os.path.join(BASE_DIR, "vector_store")

# ---------- INITIAL RESET (ONLY ON APP START) ----------
if "initialized" not in st.session_state:
    if os.path.exists(VECTOR_DIR):
        shutil.rmtree(VECTOR_DIR)

    os.makedirs(VECTOR_DIR, exist_ok=True)

    st.session_state.initialized = True
    st.session_state.uploaded_files = []
    st.session_state.chat_history = []

# ---------- LAYOUT ----------
st.set_page_config(layout="wide")
left_col, right_col = st.columns([1, 3])

# ---------- LEFT PANEL ----------
with left_col:
    st.header("Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.uploaded_files:

                file_path = os.path.join(BASE_DIR, file.name)

                with open(file_path, "wb") as f:
                    f.write(file.read())

                ingest_pdf(file_path, VECTOR_DIR)

                st.session_state.uploaded_files.append(file.name)

        st.success("Files uploaded successfully.")

    st.subheader("Uploaded Files")
    for file_name in st.session_state.uploaded_files:
        st.write(f"• {file_name}")

# ---------- RIGHT PANEL (CHAT) ----------
with right_col:
    st.header("Chat")

    query = st.text_input("Ask a question")

    if query:
        contexts = retrieve_context(query)
        answer = generate_answer(query, contexts)

        st.session_state.chat_history.append(("You", query))
        st.session_state.chat_history.append(("Assistant", answer))

    for speaker, message in st.session_state.chat_history:
        if speaker == "You":
            st.markdown(f"**You:** {message}")
        else:
            st.markdown(f"**Assistant:** {message}")