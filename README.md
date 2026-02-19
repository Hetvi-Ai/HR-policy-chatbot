# HR Policy Chatbot (AI-RAG)

A professional, domain-specific HR Policy Chatbot built using **Retrieval-Augmented Generation (RAG)**. This chatbot answers employee queries based on private company PDF policies with source citations and confidence scores.

![Chatbot Output](results/result.png)

## Features
- **Local AI**: Runs entirely on your local machine using **Ollama** (No API keys needed!).
- **Smart Retrieval**: Uses a Hybrid Search (Dense + Keyword/BM25) for high accuracy.
- **Source Citation**: Clearly lists which HR policy PDF was used to generate the answer.
- **Reranking**: Includes a Cross-Encoder reranker to ensure the most relevant context is used.
- **Memory Optimized**: Pre-configured to run with low RAM (uses `nomic-embed-text` and `tinyllama`).

## Technology Stack
- **Frontend**: Streamlit
- **Framework**: LangChain
- **Vector Database**: ChromaDB (Local)
- **Local Models**: Ollama
  - **Embeddings**: `nomic-embed-text`
  - **LLM**: `tinyllama`

## Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/hr-policy-chatbot.git
   cd hr-policy-chatbot
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Install Ollama**:
   Download from [ollama.com](https://ollama.com/).

4. **Pull Required Models**:
   ```bash
   ollama pull nomic-embed-text
   ollama pull tinyllama
   ```

5. **Run the Chatbot**:
   ```bash
   streamlit run main.py
   ```

## 💡 Important Project Details
- **Hybrid Search**: Combines ChromaDB vector search with BM25 keyword matching.
- **Memory Efficiency**: Explicitly tuned for hardware with < 4GB RAM.
- **Reranker**: Uses `ms-marco-MiniLM` to significantly reduce "AI hallucinations".
- **Citability**: Metadata filtering ensures every answer points back to a specific PDF page.
