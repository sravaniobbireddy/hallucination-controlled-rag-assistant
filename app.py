import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Page Configuration (UI Makeover)
st.set_page_config(page_title="AI Document Assistant", page_icon="🧠", layout="wide")

# Custom CSS for UI Colors
st.markdown("""
    <style>
    .stApp { background-color: #f4f6f9; }
    .main-title { color: #1E3A8A; text-align: center; font-weight: bold; }
    .sub-text { text-align: center; color: #4B5563; margin-bottom: 30px; }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-title'>🧠 Smart Document RAG Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-text'>Upload your PDFs, ask questions, and get cited answers with confidence scores.</p>", unsafe_allow_html=True)

# GROQ API Key (Nee key ikkada undi)
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

# Session State for Vectorstore
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# Sidebar for File Upload
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader("Choose PDF files", accept_multiple_files=True, type="pdf")
    
    if st.button("Process Documents"):
        if uploaded_files:
            with st.spinner("Processing PDFs..."):
                docs = []
                for uploaded_file in uploaded_files:
                    # Save temporarily to load
                    with open(uploaded_file.name, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    loader = PyPDFLoader(uploaded_file.name)
                    docs.extend(loader.load())
                    os.remove(uploaded_file.name) # Delete temp file

                # Chunking
                splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
                chunks = splitter.split_documents(docs)

                # Embeddings & FAISS
                embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
                st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
                st.success(f"Processed {len(uploaded_files)} PDFs into {len(chunks)} chunks!")
        else:
            st.error("Please upload at least one PDF.")

# Main Chat Interface
if st.session_state.vectorstore is not None:
    vectorstore = st.session_state.vectorstore
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Groq LLM (Cloud, fast, free)
    llm = ChatGroq(temperature=0, groq_api_key=GROQ_API_KEY, model_name="openai/gpt-oss-20b")

    prompt = PromptTemplate.from_template(
        """You are a helpful assistant. Answer the question ONLY using the context below.
If the answer is not present in the context, say exactly: "I don't have that information in the provided documents."
Do NOT make up answers.

Context:
{context}

Question: {question}

Answer:"""
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                st.caption(msg["meta"])

    if question := st.chat_input("Ask a question about your uploaded documents..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = chain.invoke(question)
                
                # Confidence & Sources
                docs_with_scores = vectorstore.similarity_search_with_score(question, k=4)
                scores = [score for _, score in docs_with_scores[:2]]
                avg_distance = sum(scores) / len(scores)
                confidence = max(0.0, min(1.0, (1.2 - avg_distance) / 0.9))
                confidence = round(confidence, 2)
                
                docs = vectorstore.similarity_search(question, k=4)
                sources = list({f"{os.path.basename(doc.metadata.get('source', 'unknown'))} (page {doc.metadata.get('page', '?')})" for doc in docs})
                
                meta = f"Confidence: {confidence} | Sources: {', '.join(sources)}"
                st.markdown(answer)
                st.caption(meta)
        
        st.session_state.messages.append({"role": "assistant", "content": answer, "meta": meta})
else:
    st.info("👈 Please upload PDFs from the sidebar and click 'Process Documents' to start.")