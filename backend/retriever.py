import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERSIST_DIR = os.path.join(BASE_DIR, "vector_store")

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def get_vector_store():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings
    )


def retrieve_context(query: str, initial_k: int = 10, final_k: int = 3):

    vectordb = get_vector_store()

    candidate_docs = vectordb.similarity_search(query, k=initial_k)

    if not candidate_docs:
        return []

    print("Candidate count:", len(candidate_docs))

    pairs = [(query, doc.page_content) for doc in candidate_docs]
    scores = reranker.predict(pairs)

    scored = list(zip(scores, candidate_docs))
    scored.sort(key=lambda x: x[0], reverse=True)

    print("\n--- CROSS ENCODER SCORES ---")
    for score, doc in scored:
        print(f"{score:.4f} | {doc.metadata.get('chunk_id')}")

    #Deduplicate AFTER rerank
    seen = set()
    top_docs = []

    for score, doc in scored:
        text = doc.page_content.strip()
        if text not in seen:
            seen.add(text)
            top_docs.append(doc)
        if len(top_docs) == final_k:
            break

    return [doc.page_content for doc in top_docs]