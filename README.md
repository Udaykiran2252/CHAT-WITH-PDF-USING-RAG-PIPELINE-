**📄 Chat with PDF using RAG**
**Overview**
Chat with PDF using RAG is a Retrieval-Augmented Generation (RAG) application that enables users to upload one or multiple PDF documents and ask questions in natural language. The application extracts text from uploaded PDFs, generates semantic embeddings, stores them in a FAISS vector database, retrieves the most relevant content, and produces context-aware answers using the Llama 3.1 Large Language Model through the Groq API.
This project demonstrates the practical implementation of modern LLM technologies, including document processing, semantic search, vector databases, and Retrieval-Augmented Generation.
**Features**
Upload one or multiple PDF documents
Extract text from PDF files
Split documents into semantic text chunks
Generate embeddings using Hugging Face Sentence Transformers
Store embeddings in a FAISS vector database
Retrieve relevant document context
Generate accurate answers using Llama 3.1 via Groq
Interactive Streamlit web interface
**Technology Stack**
Programming Language: Python
Framework: Streamlit
LLM: Llama 3.1 (Groq)
Framework: LangChain
Embeddings: Hugging Face Sentence Transformers (all-MiniLM-L6-v2)
Vector Database: FAISS
PDF Processing: pdfminer.six
**Project Workflow**
Upload one or more PDF documents.
Extract text from the uploaded PDFs.
Split the extracted text into overlapping chunks.
Generate vector embeddings for each chunk.
Store the embeddings in a FAISS vector database.
Accept user questions through the Streamlit interface.
Retrieve the most relevant document chunks.
Generate context-aware answers using Llama 3.1 and LangChain RetrievalQA.
