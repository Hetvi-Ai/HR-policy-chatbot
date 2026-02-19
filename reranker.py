import os
import ssl
from sentence_transformers import CrossEncoder

# Bypass SSL for model downloads
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

class Reranker:
    def __init__(self):
        try:
            self.model = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2"
            )
            self.enabled = True
        except Exception as e:
            print(f"Warning: Reranker failed to load ({e}). Reranking will be disabled.")
            self.enabled = False

    def rerank(self, query, docs, top_k=3):
        if not self.enabled or not docs:
            return docs[:top_k]
            
        pairs = [(query, doc.page_content) for doc in docs]
        scores = self.model.predict(pairs)

        ranked = sorted(
            zip(docs, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [doc for doc, _ in ranked[:top_k]]
