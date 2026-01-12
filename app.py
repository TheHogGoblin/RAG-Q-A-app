import streamlit as st
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

import nest_asyncio
nest_asyncio.apply()

# Config

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


# Streamlit UI

st.set_page_config(page_title="RAG with LangChain", layout="wide")
st.title("📄 RAG Q&A with Gemini")

uploaded_file = st.file_uploader(
    "Upload a PDF, DOCX, or TXT file",
    type=["pdf", "docx", "txt"]
)


# File Processing

if uploaded_file is not None:
    file_path = f"temp_{uploaded_file.name}"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())

    # Document loader
    if uploaded_file.name.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif uploaded_file.name.endswith(".docx"):
        loader = Docx2txtLoader(file_path)
    elif uploaded_file.name.endswith(".txt"):
        loader = TextLoader(file_path)
    else:
        st.error("Unsupported file type")
        st.stop()

    docs = loader.load()

    # Split documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)

    # Vector store
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever()

    # QA Chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    st.success("✅ File processed successfully!")

    
    # User Query
    
    user_query = st.text_input("Ask a question from the document")

    if user_query and st.button("Get Answer"):
        with st.spinner("Fetching answer..."):
            response = qa.invoke(user_query)

        st.subheader("Answer")
        st.write(response["result"])

        st.subheader("Sources / Metadata")
        for i, doc in enumerate(response["source_documents"], 1):
            st.markdown(f"**Source {i}**")
            st.write(doc.metadata)
            st.write(doc.page_content[:200] + "...")
