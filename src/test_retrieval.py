from src.context import get_page_number
from src.rag_pipeline import build_rag_pipeline


def main():
    retriever = build_rag_pipeline()

    query = "What are the main challenges discussed?"

    results = retriever.invoke(query)

    for i, document in enumerate(results, start=1):
        print(f"\n--- RESULT {i} (page {get_page_number(document)}) ---")
        print(document.page_content)
        print("\nMetadata:")
        print(document.metadata)


if __name__ == "__main__":
    main()
