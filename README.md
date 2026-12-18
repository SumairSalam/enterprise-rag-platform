# Enterprise RAG Platform

A learning project that answers questions about a PDF (the bundled AWS
Prescriptive Guidance document, or one you upload) using Retrieval-Augmented Generation (RAG). The current implementation runs
locally: hybrid search (FAISS plus BM25 keywords) retrieves relevant text chunks, and Ollama generates an answer
using those chunks as context.

## What the project does

1. Loads the uploaded PDF, or `data/aws_rag_guide.pdf` by default, one PDF page per document.
2. Splits pages into overlapping text chunks.
3. Embeds each chunk and saves the vectors in a FAISS index under
   `storage/faiss/`, which is reused the next time the same PDF is opened.
4. Retrieves the four most relevant chunks for a question by combining semantic
   search (FAISS) with keyword search (BM25) using reciprocal rank fusion.
5. Formats the retrieved text and its source metadata as context.
6. Sends the question and context to the local Ollama model.
7. Shows the answer and source pages in a Streamlit chat interface.

## Requirements

- Python 3.10 or newer
- Ollama installed and running locally
- The `llama3.2:3b` model pulled into Ollama
- Internet access on first run to download the embedding model

## Run on Windows (PowerShell)

Run these commands from the repository root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
python -m streamlit run app.py
```

Open the local URL printed by Streamlit in your browser. The app builds its
retriever on the first question and caches it while the Streamlit process is
running. FAISS indexes are saved in `storage/faiss/`, so they survive restarts.
Delete that folder after changing the chunking settings or the embedding model;
otherwise the old index is reused.

If PowerShell blocks virtual-environment activation, allow it only for the
current terminal process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

## Run the command-line demos

```powershell
python -m src.test_retrieval
python -m eval.retrieval
python -m src.test_rag
```

These modules print example results; they are demos rather than automated tests
with pass/fail assertions.

## Retrieval evaluation

`eval/questions.csv` holds 30 questions about the bundled guide, each with the
page that answers it. `python -m eval.retrieval` measures how often the search
returns that page.

| Search | Correct page first | Correct page in top 4 |
| --- | --- | --- |
| Semantic only (FAISS) | 10/30 (33%) | 25/30 (83%) |
| Hybrid (FAISS + BM25, current) | 23/30 (77%) | 29/30 (97%) |

30 questions is a small test set, so treat small differences with caution.

## Run the tests

```powershell
python -m pip install pytest
python -m pytest tests
```

## Run with Docker

Ollama must be running on the host with `llama3.2:3b` pulled.

```powershell
docker build -t enterprise-rag:v1 .
docker compose up -d
```

Open <http://localhost:8501>. Saved indexes are kept in the `rag_storage` volume.
The container finds Ollama through the `OLLAMA_BASE_URL` environment variable,
which defaults to `http://localhost:11434` outside Docker.

## Module guide

| Module | Responsibility |
| --- | --- |
| `app.py` | Streamlit chat UI, session history, and source display |
| `src/loader.py` | Load PDF pages and their metadata |
| `src/splitter.py` | Split page documents into overlapping chunks |
| `src/embeddings.py` | Create the sentence-transformer embedding model |
| `src/vectorstore.py` | Create a FAISS index, or load a saved one |
| `src/retriever.py` | Hybrid search: merge FAISS and BM25 rankings |
| `src/rag_pipeline.py` | Build the retriever and coordinate question answering |
| `src/context.py` | Format retrieved chunks and source metadata for the prompt |
| `src/prompts.py` | Define instructions that ground answers in retrieved context |
| `src/llm.py` | Configure the local Ollama chat model |
| `src/generation.py` | Send the question and formatted context to the model |

## Current scope and next steps

This is a local learning prototype, not an AWS deployment. A deployment-ready
version still needs broader application configuration, wider test coverage, and
authentication. A possible AWS path is S3
for PDF storage, Amazon Bedrock for generation, persistent vector search such as
OpenSearch Serverless, and a container deployment on ECS Fargate with IAM
permissions, HTTPS, monitoring, and access control.