# 📄 RAG-Based Question Answering App

A **Retrieval-Augmented Generation (RAG)** based Question Answering application that allows users to upload documents and ask natural language questions.  
The system retrieves the most relevant document chunks using **FAISS vector search** and generates grounded answers using **LangChain** with **Hugging Face embeddings**, all wrapped in an interactive **Streamlit UI**.

---

## 🚀 Features

- 📂 Upload documents (PDF / TXT / DOCX)
- 🔍 Semantic search using **FAISS**
- 🧠 Context-aware answers using **LangChain**
- 🤗 Uses **Hugging Face sentence embeddings**
- ⚡ Fast, simple UI with **Streamlit**
- 🧩 Modular and extensible RAG pipeline
- 🔐 Works fully locally (no paid APIs required)

---

## 🏗️ Tech Stack

| Layer | Technology |
|-----|-----------|
| Frontend | Streamlit |
| Backend | Python |
| LLM Orchestration | LangChain |
| Vector Database | FAISS |
| Embeddings | Hugging Face (`sentence-transformers`) |
| Document Parsing | PyPDF / python-docx |

---
## 📐 RAG Architecture (Workflow)

Document Upload
│
▼
Text Chunking
│
▼
Hugging Face Embeddings
│
▼
FAISS Vector Store
│
▼
User Query
│
▼
Similarity Search
│
▼
Relevant Context
│
▼
LLM via LangChain
│
▼
Final Answer

