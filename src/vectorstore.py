
from pathlib import Path

from langchain_community.vectorstores import FAISS
from src.embeddings import get_embedding_model


STORAGE_DIR = Path("storage") / "faiss"


def create_vector_store(chunks, document_id: str):
    embeddings = get_embedding_model()
    index_path = STORAGE_DIR / document_id

    # Check whether an index already exists
    if index_path.exists():
        print(f"Loading existing FAISS index: {document_id}")

        return FAISS.load_local(
            str(index_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    # Create a new FAISS index
    print(f"Creating new FAISS index: {document_id}")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    # Save index to persistent storage
    index_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(index_path))

    return vector_store
