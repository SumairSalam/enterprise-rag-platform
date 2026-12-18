import re

from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    """Combine semantic (FAISS) and keyword (BM25) search.

    Each search returns its best `candidates` chunks. The two rankings are
    merged with reciprocal rank fusion: a chunk scores 1 / (rrf_k + rank) in
    each list it appears in, so chunks ranked well by both searches come first.
    """

    def __init__(self, vector_store, chunks, k=4, candidates=20, rrf_k=60):
        if not chunks:
            raise ValueError("No text was found in the PDF to search.")

        self.vector_store = vector_store
        self.chunks = chunks
        self.k = k
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([tokenize(chunk.page_content) for chunk in chunks])

    def semantic_search(self, query):
        return self.vector_store.similarity_search(query, k=self.candidates)

    def keyword_search(self, query):
        scores = self.bm25.get_scores(tokenize(query))
        best = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in best[: self.candidates]]

    def invoke(self, query):
        scores = {}
        documents = {}

        for ranking in (self.semantic_search(query), self.keyword_search(query)):
            for rank, document in enumerate(ranking, start=1):
                key = (
                    document.page_content,
                    document.metadata.get("source"),
                    document.metadata.get("page"),
                )
                scores[key] = scores.get(key, 0) + 1 / (self.rrf_k + rank)
                documents[key] = document

        best = sorted(scores, key=scores.get, reverse=True)
        return [documents[key] for key in best[: self.k]]


def create_retriever(vector_store, chunks):
    return HybridRetriever(vector_store, chunks)
