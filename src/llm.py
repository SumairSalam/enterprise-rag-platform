import os

from langchain_ollama import ChatOllama


def get_llm():
    llm = ChatOllama(
        model="llama3.2:3b",
        temperature=0,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )

    return llm