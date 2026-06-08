# OmegaTK RAG Coding Assistant

A retrieval-augmented coding assistant for the [OmegaTK Python toolkit](https://docs.eyesopen.com/toolkits/python/omegatk/) by OpenEye Scientific Software.

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit web UI — the main way to use the assistant |
| `6670_final.ipynb` | Jupyter notebook version with individual test cells |
| `test_prompts.py` | Automated test suite covering all OmegaTK prompt categories |
| `requirements.txt` | Python dependencies |

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

Create a `.env` file in this directory:

```
GOOGLE_API_KEY=your_key_here
```

Get a key at [aistudio.google.com](https://aistudio.google.com).

Add `.env` to `.gitignore` so it is never committed:

```bash
echo ".env" >> .gitignore
```

### 3. Run

**Streamlit UI (recommended):**
```bash
streamlit run app.py
```

**Notebook:**
Open `6670_final.ipynb` in VS Code and run cells top to bottom.

**Automated tests:**
```bash
python test_prompts.py
```
Results are written to `test_results.md`.

## First run note

On first run the assistant fetches 8 OmegaTK documentation pages and builds
a FAISS vector index. This takes about 60 seconds. The index is saved to
`faiss_index/` on disk and loaded instantly on all subsequent runs.

To force a rebuild (e.g. after docs change), delete the folder:
```bash
rm -rf faiss_index/
```
Or use the **Rebuild index** button in the Streamlit sidebar.

## Architecture

```
User question
     │
     ▼
History-aware retriever
  (condenses history + question → search query)
     │
     ▼
FAISS MMR search (k=8, fetch_k=20)
  over OmegaTK docs chunks
     │
     ▼
Gemini 2.5 Flash
  (system prompt + chat history + retrieved context)
     │
     ▼
Answer + source URLs
```

## What it handles

| Prompt type | Behaviour |
|-------------|-----------|
| Clear OmegaTK request | Generates executable Python code using official API |
| Vague request | Asks clarifying questions (input format, output format, options) |
| Out-of-scope | Politely declines |
| Follow-up (e.g. "add error handling") | Uses conversation history to understand context |
