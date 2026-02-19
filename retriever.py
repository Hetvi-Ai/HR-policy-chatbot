import os
import ssl
from langchain_community.vectorstores import Chroma
try:
    from langchain_ollama import OllamaEmbeddings
except ImportError:
    from langchain_community.embeddings import OllamaEmbeddings
from rank_bm25 import BM25Okapi
import numpy as np

# Bypass SSL for model downloads if necessary (common in some restricted environments)
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

class HybridRetriever:
    def __init__(self, docs):
        self.docs = docs
        
        # Ollama embeddings (nomic-embed-text)
        self.embedding = OllamaEmbeddings(
            model="nomic-embed-text"
        )
        
        # Initialize Vector Store
        persist_dir = "./vectorstore/chroma_db"
        os.makedirs(persist_dir, exist_ok=True)
        
        self.vectorstore = Chroma.from_documents(
            docs,
            self.embedding,
            persist_directory=persist_dir,
            collection_name="hr_policies_optimized"
        )

        # BM25
        tokenized_docs = [doc.page_content.split() for doc in docs]
        self.bm25 = BM25Okapi(tokenized_docs)

    def retrieve(self, query, k=10):
        # Dense retrieval
        dense_results = self.vectorstore.similarity_search(query, k=k)

        # BM25 retrieval
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_idx = np.argsort(bm25_scores)[-k:]
        bm25_results = [self.docs[i] for i in top_bm25_idx]

        # Combine and deduplicate
        combined = []
        seen = set()
        for doc in dense_results + bm25_results:
            if doc.page_content not in seen:
                combined.append(doc)
                seen.add(doc.page_content)
                
        return combined[:k]
