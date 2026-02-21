import re
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def normalize_text(text: str) -> str:
    text = re.sub(r"-\n", "", text)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_vector_store(persist_dir: str):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )


def ingest_pdf(pdf_path: str, persist_dir: str):

    vectordb = get_vector_store(persist_dir)

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    for doc in documents:
        doc.page_content = normalize_text(doc.page_content)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120
    )

    chunks = splitter.split_documents(documents)

    # Deduplicate within file
    unique = []
    seen = set()

    for chunk in chunks:
        text = chunk.page_content.strip()
        if text not in seen:
            seen.add(text)
            unique.append(chunk)

    # Add metadata
    for i, chunk in enumerate(unique):
        chunk.metadata["source"] = os.path.basename(pdf_path)
        chunk.metadata["chunk_id"] = f"{os.path.basename(pdf_path)}_{i}"

    vectordb.add_documents(unique)

    print(f"Ingested {len(unique)} chunks from {os.path.basename(pdf_path)}")