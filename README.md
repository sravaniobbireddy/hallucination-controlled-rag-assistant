# Hallucination-Controlled Multi-Document RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) system that answers questions across multiple PDF documents — with **hallucination control**, **confidence scoring**, and **source citation**. Built completely locally with zero API costs.

## 🎯 Problem Statement
Standard RAG systems often "hallucinate" (make up answers) when the answer is not present in the provided documents. This project solves that by:
- Explicitly prompting the LLM to say *"I don't have that information in the provided documents"* when the context does not contain the answer.
- Returning a **confidence score** based on the retrieval distance to help users trust the answer.
- Citing the exact **source document and page number** for every generated response.

## 🏗️ System Architecture
```text
PDF Documents → Text Chunking → BGE Embeddings → FAISS Vector Store
                                                       ↓
User Query → Retriever (Top-K) → Prompt + Context → Local LLM (Ollama) → Answer
                                                       ↓
                                         Confidence Score + Source Citations