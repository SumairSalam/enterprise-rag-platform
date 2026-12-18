import hashlib

import pytest

from src import rag_pipeline
from src.context import format_context, get_page_number
from src.retriever import HybridRetriever


def test_build_pipeline_uses_supplied_pdf(monkeypatch, tmp_path):
    pdf_bytes = b"sample pdf content"
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(pdf_bytes)
    document_id = hashlib.sha256(pdf_bytes).hexdigest()
    documents = ["loaded document"]
    chunks = ["split chunk"]
    vector_store = object()
    retriever = object()
    calls = []

    def fake_load_pdf(path):
        calls.append(("load_pdf", path))
        return documents

    def fake_split_documents(received_documents):
        calls.append(("split_documents", received_documents))
        return chunks

    def fake_create_vector_store(received_chunks, received_id):
        calls.append(("create_vector_store", received_chunks, received_id))
        return vector_store

    def fake_create_retriever(received_store, received_chunks):
        calls.append(("create_retriever", received_store, received_chunks))
        return retriever

    monkeypatch.setattr(rag_pipeline, "load_pdf", fake_load_pdf)
    monkeypatch.setattr(rag_pipeline, "split_documents", fake_split_documents)
    monkeypatch.setattr(
        rag_pipeline, "create_vector_store", fake_create_vector_store
    )
    monkeypatch.setattr(
        rag_pipeline, "create_retriever", fake_create_retriever
    )

    result = rag_pipeline.build_rag_pipeline(pdf_path)

    assert result is retriever
    assert calls == [
        ("load_pdf", str(pdf_path)),
        ("split_documents", documents),
        ("create_vector_store", chunks, document_id),
        ("create_retriever", vector_store, chunks),
    ]


def test_ask_question_returns_answer_and_sources(monkeypatch):
    question = "What does this document say?"
    documents = ["matching passage"]
    generated = []

    class FakeRetriever:
        def invoke(self, received_question):
            assert received_question == question
            return documents

    def fake_generate_answer(question, documents):
        generated.append((question, documents))
        return "The answer"

    monkeypatch.setattr(
        rag_pipeline, "generate_answer", fake_generate_answer
    )

    answer, sources = rag_pipeline.ask_question(question, FakeRetriever())

    assert generated == [(question, documents)]
    assert answer == "The answer"
    assert sources == documents


class FakeDocument:
    def __init__(self, metadata):
        self.page_content = "text"
        self.metadata = metadata


def test_page_numbers_are_one_based():
    first_page = FakeDocument({"source": "sample.pdf", "page": 0})

    assert get_page_number(first_page) == 1
    assert "Page: 1" in format_context([first_page])


def test_missing_page_number():
    assert get_page_number(FakeDocument({})) == "Unknown page"


class Chunk:
    def __init__(self, text, page):
        self.page_content = text
        self.metadata = {"source": "sample.pdf", "page": page}


class FakeVectorStore:
    def __init__(self, ranking):
        self.ranking = ranking

    def similarity_search(self, query, k):
        return self.ranking[:k]


def test_hybrid_retriever_ranks_chunks_found_by_both_searches_first():
    pinecone = Chunk("pinecone is billed by multiplying the pod price", 30)
    summary = Chunk("this guide describes vector databases", 36)
    kendra = Chunk("amazon kendra is an intelligent search service", 23)
    chunks = [pinecone, summary, kendra]

    # Semantic search ranks the summary first and Pinecone second.
    store = FakeVectorStore([summary, pinecone, kendra])
    retriever = HybridRetriever(store, chunks, k=2)

    # Keyword search ranks Pinecone first, so it wins after fusion.
    assert retriever.invoke("How is Pinecone billed?") == [pinecone, summary]


def test_hybrid_retriever_returns_each_chunk_once():
    chunk = Chunk("only chunk", 0)
    retriever = HybridRetriever(FakeVectorStore([chunk]), [chunk])

    assert retriever.invoke("only chunk") == [chunk]


def test_hybrid_retriever_rejects_a_pdf_without_text():
    with pytest.raises(ValueError):
        HybridRetriever(FakeVectorStore([]), [])
