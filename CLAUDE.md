# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

A local Retrieval-Augmented Generation (RAG) app: ask questions about a PDF in a Streamlit chat and get an answer with source pages. It uses the bundled AWS Prescriptive Guidance PDF by default, or a PDF the user uploads. Embeddings, vector search and generation all run locally, with no cloud LLM. It is a learning prototype, not a production deployment, and has no authentication.

Stack: Python, Streamlit, LangChain, FAISS, sentence-transformers, Ollama, Docker. MIT licensed.

## Commands

Run everything from the repository root. `data/` and `storage/` are resolved relative to the working directory, and imports use the `src.` prefix.

```powershell
# Setup
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install pytest          # not in requirements.txt
ollama pull llama3.2:3b

# Run the app (http://localhost:8501); Ollama must be running
python -m streamlit run app.py

# Tests
python -m pytest tests
python -m pytest tests/test_rag_pipeline.py::test_ask_question_returns_answer_and_sources

# Demo scripts: print output, no assertions
python -m src.loader                  # page and chunk counts, first chunk
python -m src.test_rag                # full pipeline, needs Ollama
python -m src.test_retrieval          # retrieval only

# Retrieval evaluation: 30 questions with known answer pages
python -m eval.retrieval

# Docker: compose.yaml has no build section, so build the image first
docker build -t enterprise-rag:v1 .
docker compose up -d
```

No linter, formatter, type checker or CI is configured.

## Architecture

```
app.py (Streamlit UI)
  |
  |-- load_retriever()  [st.cache_resource]
  |     `-- rag_pipeline.build_rag_pipeline(pdf_path)
  |           sha256(PDF bytes)               -> document_id
  |           loader.load_pdf                 -> one Document per page
  |           splitter.split_documents        -> chunks
  |           vectorstore.create_vector_store -> load or create storage/faiss/<document_id>/
  |           retriever.create_retriever      -> HybridRetriever: FAISS + BM25, fused, top 4
  |
  `-- rag_pipeline.ask_question(question, retriever) -> (answer, documents)
        retriever.invoke
        generation.generate_answer
          context.format_context -> prompts.RAG_PROMPT -> llm.get_llm
```

### Modules

| File | Responsibility |
| --- | --- |
| `app.py` | Chat UI, PDF upload, session history, source list |
| `src/rag_pipeline.py` | Orchestration: `build_rag_pipeline(pdf_path=PDF_PATH)`, `ask_question(question, retriever)` |
| `src/loader.py` | `load_pdf(file_path)` using `PyPDFLoader`. Live code starts below two commented-out older versions |
| `src/splitter.py` | `split_documents(documents)` using `RecursiveCharacterTextSplitter` |
| `src/embeddings.py` | `get_embedding_model()` using `HuggingFaceEmbeddings` |
| `src/vectorstore.py` | `create_vector_store(chunks, document_id)`: loads a saved FAISS index or creates and saves one |
| `src/retriever.py` | `HybridRetriever` and `create_retriever(vector_store, chunks)`: semantic and BM25 rankings merged with reciprocal rank fusion |
| `src/context.py` | `get_page_number(document)`: 1-based page for display. `format_context(documents)`: numbered `[Document i]` blocks with source, page and text |
| `src/prompts.py` | `RAG_PROMPT`: answer only from context, with a fixed refusal sentence otherwise |
| `src/llm.py` | `get_llm()` using `ChatOllama` |
| `src/generation.py` | `generate_answer(question, documents)`: runs `RAG_PROMPT \| llm`, returns the text |
| `src/test_rag.py`, `src/test_retrieval.py` | Demo scripts, not tests despite their names |
| `tests/test_rag_pipeline.py` | The real unit tests; they monkeypatch names on `src.rag_pipeline` |
| `eval/retrieval.py`, `eval/questions.csv` | Retrieval evaluation: 30 questions, each with its 1-based answer pages |

### Settings (hardcoded where listed)

| Setting | Value | Where |
| --- | --- | --- |
| Chunk size / overlap | 800 / 150 characters | `src/splitter.py` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) | `src/embeddings.py` |
| Retrieval | Hybrid: top 20 from FAISS and from BM25, fused with RRF (`rrf_k=60`), `k=4` returned, no score threshold | `src/retriever.py` |
| Retrieval score | 77% correct page first, 97% in top 4 (semantic-only was 33% / 83%) | `python -m eval.retrieval` |
| LLM | `llama3.2:3b`, temperature 0 | `src/llm.py` |
| Default PDF | `data/aws_rag_guide.pdf` (38 pages, 108 chunks) | `src/rag_pipeline.py`, and `app.py` for display |
| Index location | `storage/faiss/<sha256 of PDF>/` with `index.faiss` (`IndexFlatL2`) and `index.pkl` | `src/vectorstore.py` |

Environment variables:

- `OLLAMA_BASE_URL`: Ollama address, default `http://localhost:11434`. The only variable the application code reads.
- `.env` defines `OPENAI_API_KEY`, but nothing uses it and no code loads `.env`. It is left over from an earlier OpenAI embeddings setup. Never print or commit it.

### Behavior to know before changing things

- **Saved indexes can go stale.** The index key is the PDF's bytes only. After changing the splitter settings or embedding model, delete `storage/faiss/`, or the old index is silently reused (or fails if the dimensions differ).
- **A saved index skips embedding, not parsing.** The PDF is still loaded and split every time the pipeline is built.
- **Metadata is saved with the index.** Re-uploading identical bytes under a new filename still shows the original filename as the source.
- **Any existing index directory counts as valid.** If saving fails partway, delete that `<document_id>` directory.
- **Index files are pickles.** `FAISS.load_local` runs with `allow_dangerous_deserialization=True`, so never load index files from an untrusted source.
- **Uploads are temporary files.** The PDF is deleted once its index is built; only the index persists.
- **Questions are independent.** Chat history is displayed but not sent to the LLM, so follow-up questions have no context. Switching PDFs clears the chat.
- **The BM25 index is rebuilt in memory** from the chunks each time the pipeline is built; only FAISS is saved to disk.
- **Measure retrieval changes.** Run `python -m eval.retrieval` before and after changing chunking, embeddings or retrieval. Don't edit the questions to fit results.
- **Page metadata is zero-based.** `PyPDFLoader` stores `page` from 0. Display it through `context.get_page_number`, not directly; `page_label` holds the printed label.
- **First run needs internet** to download the embedding model from Hugging Face.

## Docker

- `Dockerfile`: `python:3.11-slim`, with CPU-only PyTorch installed before the other requirements to avoid CUDA packages. Copies `app.py`, `src/` and `data/`; serves port 8501.
- `compose.yaml`: runs `enterprise-rag:v1`, published on `127.0.0.1:8501` only. The `rag_storage` volume at `/app/storage` keeps the FAISS indexes.
- Ollama runs on the host, reached at `http://host.docker.internal:11434`. Plain Linux Docker Engine also needs an `extra_hosts` entry for `host.docker.internal`.
- The Hugging Face cache is not in a volume, so recreating the container downloads the embedding model again.

## Known issues

Checked 2026-12-15. Remove entries as they are fixed.

1. **PDFs without extractable text** (such as scans) are not handled: there is no OCR and no check for empty chunks. Missing Ollama is not handled in the UI either.
2. **Dependencies are unpinned**, and local Python (3.13) differs from Docker (3.11). `langchain-community`, which provides `PyPDFLoader` and `FAISS`, is being sunset upstream.
3. **Keyword search favours the table of contents.** Page 3 lists every service name, so it can appear as a source. Skipping pages before the introduction is a possible fix; check it with the evaluation.
4. **Repository clutter.** Two `src/__pycache__/*.pyc` files are tracked despite `.gitignore`.

## Conventions

- One small module per pipeline stage, exposing plain functions. Keep orchestration in `src/rag_pipeline.py` and UI code in `app.py`.
- Use `pathlib.Path` for paths. Code must run on both Windows and Linux (Docker).
- Put new tests in `tests/`, and mock the embedding model and Ollama so tests run offline.
- `data/` is gitignored, but `data/aws_rag_guide.pdf` is tracked and the Docker build needs it. Adding another PDF requires `git add -f`.
- `storage/` is not ignored by name; only `*.faiss` and `*.pkl` files are.
- Recent commits use Conventional Commit prefixes (`feat: ...`).
