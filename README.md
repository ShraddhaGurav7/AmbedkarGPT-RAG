# AmbedkarGPT-Intern-Task

A simple command-line Q&A (RAG) prototype for the Kalpit Pvt Ltd AI Intern assignment.
It ingests `speech.txt`, creates embeddings (sentence-transformers/all-MiniLM-L6-v2), stores them in local ChromaDB,
and answers questions using Ollama (Mistral 7B) via LangChain.

---

## Files
- `main.py` — main CLI script (Python)
- `speech.txt` — provided speech excerpt (to be used as data)
- `requirements.txt` — Python dependencies
- `README.md` — this file

---

## Prerequisites
- Python 3.8+
- Git
- `ollama` CLI installed and Mistral model pulled (see below)
- Enough disk space for model(s) and embeddings

---

## 1) Setup Python environment (recommended)
```bash
# create and activate venv
python3 -m venv venv
# Linux/macOS:
source venv/bin/activate
# Windows PowerShell:
# .\venv\Scripts\Activate.ps1

# upgrade pip
pip install --upgrade pip setuptools wheel
# install dependencies
pip install -r requirements.txt
