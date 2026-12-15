def get_page_number(document):
    """Return the 1-based page number (PyPDFLoader stores it zero-based)."""
    page = document.metadata.get("page")

    if page is None:
        return "Unknown page"

    return page + 1


def format_context(documents):
    formatted_chunks = []

    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "Unknown source")
        page = get_page_number(doc)

        chunk = f"""
[Document {i}]
Source: {source}
Page: {page}

{doc.page_content}
"""

        formatted_chunks.append(chunk.strip())

    return "\n\n".join(formatted_chunks)