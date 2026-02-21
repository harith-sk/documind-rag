import requests
import re

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"


def clean_context(texts):
    cleaned = []
    for t in texts:
        t = re.sub(r"\s+", " ", t)
        t = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)
        cleaned.append(t.strip())
    return cleaned


def generate_answer(question: str, contexts: list[str]):

    print("\n=== GENERATOR STAGE ===")
    print("Question:", question)
    print("Retrieved context count:", len(contexts))

    if not contexts:
        return "Not found in document."

    contexts = clean_context(contexts)
    context_text = "\n\n".join(contexts)
    context_text = context_text[:3000]

    prompt = f"""
You are a strict information extraction system.

RULES:
- Use ONLY the provided context.
- If answer is missing, respond exactly: Not found in document.
- Be concise.
- Use bullet points for lists.
- Do not add external knowledge.

Context:
{context_text}

Question:
{question}

Final Answer:
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1}
        },
    )

    if response.status_code != 200:
        return f"Ollama error: {response.text}"

    answer = response.json()["response"].strip()

    print("\n--- LLM OUTPUT ---")
    print(answer)
    print("=" * 60)

    return answer