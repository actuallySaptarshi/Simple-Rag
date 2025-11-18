# Simple pdf RAG UI with Ollama + ChromaDB + Langchain + Streamlit

Ask questions from any PDF using LangChain + Ollama + ChromaDB + Streamlit

This project provides a simple, fast, and fully local Retrieval-Augmented Generation (RAG) pipeline.
Upload a PDF, index it using embeddings, and ask natural-language questions.

### 🚀 Features

    📥 PDF Upload via Streamlit

    📚 Text Extraction (PyPDF)

    🔍 Chunking & Embedding using LangChain

    🧠 Local Vector Store with ChromaDB

    🤖 Local LLM Inference with Ollama (Llama3, Gemma3, etc.)

    💬 Natural-language Q&A from your PDF

    ⚡ Fast, offline, privacy-safe


## Requirements

 - Python 3.10+
 - Ollama 
 

## Install dependencies

Python Packages:

    pip install streamlit requests langchain-ollama langchain-core langchain-text-splitters langchain-community langchain-chroma

Ollama models (Recommended for this use case, can use other models with the script as well):

    ollama pull gemma3:4b-it-q8_0

    ollama pull embeddinggemma:latest

## Script Configuration

`CHAT_MODEL`: Chat Model (str) 

`CHAT_CONTEXT_WINDOW`: Chat context window (int)

`EMBEDDING_MODEL`: Embedding model (str)

`EMBEDDING_CONTEXT_WINDOW`: Embedding context window (int) 

`FILE_PATH`: Path to source pdf file (str)

`template`: System prompt for the AI model (str)

## Run the Script

`streamlit run chroma_db.py`



