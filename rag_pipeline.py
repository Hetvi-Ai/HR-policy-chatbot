import os
from langchain_community.llms import Ollama
from retriever import HybridRetriever
from reranker import Reranker
import numpy as np

class HRRAGPipeline:
    def __init__(self, docs):
        self.retriever = HybridRetriever(docs)
        self.reranker = Reranker()
        self.llm = Ollama(model="tinyllama") # Switching to tinyllama for memory efficiency

    def generate_answer(self, query):
        # 1. Retrieve
        retrieved_docs = self.retriever.retrieve(query, k=10)
        
        # 2. Rerank
        reranked_docs = self.reranker.rerank(query, retrieved_docs, top_k=3)
        
        # 3. Construct Context
        context = "\n\n".join([doc.page_content for doc in reranked_docs])
        
        # 4. Generate
        prompt = f"""
        You are an HR Assistant. Answer the following question based ONLY on the provided context.
        If the answer is not in the context, say "I don't know based on the provided policies."
        
        Context:
        {context}
        
        Question: {query}
        
        Answer:
        """
        
        response = self.llm.invoke(prompt)
        
        # 5. Simple Confidence Score (heuristic based on reranker score or doc presence)
        # Using a fixed value for now, could be improved with actual reranker scores
        confidence = 0.85 if len(reranked_docs) > 0 else 0.0
        
        return {
            "answer": response,
            "sources": reranked_docs,
            "confidence": confidence
        }
