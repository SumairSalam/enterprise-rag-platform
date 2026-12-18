
import hashlib
from pathlib import Path

from src.loader import load_pdf
from src.splitter import split_documents
from src.vectorstore import create_vector_store
from src.retriever import create_retriever
from src.generation import generate_answer


PDF_PATH = Path("data") / "aws_rag_guide.pdf"


def build_rag_pipeline(pdf_path: str | Path = PDF_PATH):
    pdf_path = Path(pdf_path)

    # Generate a unique ID for the PDF
    document_id = hashlib.sha256(
        pdf_path.read_bytes()
    ).hexdigest()

    # Load PDF
    documents = load_pdf(str(pdf_path))

    # Split into chunks
    chunks = split_documents(documents)

    # Create or load persistent FAISS index
    vector_store = create_vector_store(
        chunks,
        document_id
    )

    # Create hybrid (semantic + keyword) retriever
    retriever = create_retriever(vector_store, chunks)

    return retriever


def ask_question(question, retriever):
    documents = retriever.invoke(question)

    answer = generate_answer(
        question=question,
        documents=documents
    )

    return answer, documents
