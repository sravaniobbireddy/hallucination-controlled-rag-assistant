import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄", layout="wide")

@st.cache_resource
def load_rag():
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vectorstore = FAISS.load_local(
        "faiss_index", embeddings, allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = OllamaLLM(model="qwen2.5:3b", temperature=0)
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
    return vectorstore, chain

def get_confidence(vectorstore, question):
    docs_with_scores = vectorstore.similarity_search_with_score(question, k=4)
    if not docs_with_scores:
        return 0.0
    scores = [score for _, score in docs_with_scores[:2]]
    avg_distance = sum(scores) / len(scores)
    confidence = max(0.0, min(1.0, (1.2 - avg_distance) / 0.9))
    return round(confidence, 2)

vectorstore, chain = load_rag()

st.title("📄 Hallucination-Controlled Multi-Document RAG Assistant")
st.caption("Ask questions across multiple PDFs — with confidence scoring and source citation.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            st.caption(msg["meta"])

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating answer..."):
            answer = chain.invoke(question)
            confidence = get_confidence(vectorstore, question)
            docs = vectorstore.similarity_search(question, k=4)
            sources = list({f"{doc.metadata.get('source', 'unknown')} (page {doc.metadata.get('page', '?')})" for doc in docs})
            meta = f"Confidence: {confidence} | Sources: {', '.join(sources)}"
            st.markdown(answer)
            st.caption(meta)
    st.session_state.messages.append({"role": "assistant", "content": answer, "meta": meta})