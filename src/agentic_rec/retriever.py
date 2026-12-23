"""Retrieval tool: embedding search over the catalog.

TF-IDF vectors keep the project runnable offline. Any sentence-embedding
model can be dropped in by replacing `_embed`.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .catalog import item_text


class Retriever:
    def __init__(self, catalog: list[dict]):
        self.catalog = catalog
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([item_text(i) for i in catalog])

    def _embed(self, text: str):
        return self.vectorizer.transform([text])

    def search(self, query: str, k: int = 50, filters: dict | None = None) -> list[dict]:
        scores = (self.matrix @ self._embed(query).T).toarray().ravel()
        order = np.argsort(-scores)
        hits = []
        for idx in order:
            item = self.catalog[idx]
            if filters and any(item.get(f) != v for f, v in filters.items()):
                continue
            hits.append({**item, "retrieval_score": float(scores[idx])})
            if len(hits) == k:
                break
        return hits
