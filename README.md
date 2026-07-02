# AI Chat with PDF

## Overview
AI Chat with PDF is an offline Retrieval-Augmented Generation (RAG) application that allows users to ask questions about a PDF document. It uses Ollama, LangChain, FAISS, and Python.

## Technologies Used
- Python
- LangChain
- Ollama
- FAISS
- PyPDF
- Streamlit

## Features
- Reads PDF documents
- Splits text into chunks
- Creates embeddings
- Stores vectors using FAISS
- Retrieves relevant information
- Answers questions using Llama 3.2
- Works completely offline

## Project Flow

PDF
↓
Read PDF
↓
Split Text
↓
Embeddings
↓
FAISS
↓
Retriever
↓
Llama 3.2
↓
Answer

## Future Improvements
- Upload multiple PDFs
- Chat history
- Save FAISS index
- Better UI
- Page number citations