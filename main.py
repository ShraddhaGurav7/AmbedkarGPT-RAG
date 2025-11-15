print("DEBUG: main.py started running")

import os
import faiss
import numpy as np
from huggingface_hub import InferenceClient
import ollama

SPEECH_FILE = "speech.txt"
INDEX_FILE = "faiss.index"
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN missing.")


# ------------------ EMBEDDING MODEL ------------------
client = InferenceClient(
    "sentence-transformers/all-MiniLM-L6-v2",
    token=HF_TOKEN
)

def embed(text):
    print("DEBUG: Embedding via HF API...")
    emb = client.feature_extraction(text)
    return np.array(emb, dtype="float32")


# ------------------ LOAD SPEECH ------------------
def load_text():
    print("DEBUG: Loading speech.txt...")
    with open(SPEECH_FILE, "r", encoding="utf-8") as f:
        return f.read()


# ------------------ TEXT SPLITTING ------------------
def chunk_text(text, chunk_size=800, overlap=100):
    print("DEBUG: Chunking text...")
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks


# ------------------ BUILD VECTOR STORE ------------------
def build_vector_index(rebuild=False):

    if os.path.exists(INDEX_FILE) and not rebuild:
        print("DEBUG: Loading existing FAISS index...")
        index = faiss.read_index(INDEX_FILE)
        with open("chunks.txt", "r", encoding="utf-8") as f:
            chunks = f.read().split("-----SPLIT-----")
        return index, chunks

    print("DEBUG: Creating new FAISS index...")
    text = load_text()
    chunks = chunk_text(text)

    embeddings = [embed(c) for c in chunks]
    dim = embeddings[0].shape[0]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    faiss.write_index(index, INDEX_FILE)

    with open("chunks.txt", "w", encoding="utf-8") as f:
        f.write("-----SPLIT-----".join(chunks))

    print("DEBUG: FAISS index created.")

    return index, chunks


# ------------------ QA USING OLLAMA ------------------
def answer_question(query, index, chunks):
    print("DEBUG: Answering question...")

    q_emb = embed(query)

    D, I = index.search(q_emb.reshape(1, -1), 3)

    context = "\n\n".join([chunks[i] for i in I[0]])

    prompt = f"""
Use ONLY this context to answer:

Context:
{context}

Question: {query}

Answer:
"""

    resp = ollama.generate(model="mistral", prompt=prompt)
    return resp["response"]


# ------------------ CLI LOOP ------------------
def cli_loop(index, chunks):
    print("\n--------------------------------------------")
    print("🤖 AmbedkarGPT is ready! (FAISS + HF + Ollama)")
    print("--------------------------------------------")
    print("Ask anything about the speech.")
    print("Type 'exit' to quit.")
    print("--------------------------------------------\n")

    while True:
        q = input("Your question: ")

        if q.strip().lower() == "exit":
            print("👋 Goodbye!")
            break

        if not q.strip():
            continue

        print("\n🔍 Thinking...\n")
        ans = answer_question(q, index, chunks)
        print("💬 Answer:\n", ans, "\n")


# ------------------ MAIN ------------------
def main():
    print("DEBUG: main() running...")
    index, chunks = build_vector_index()
    cli_loop(index, chunks)


if __name__ == "__main__":
    main()
