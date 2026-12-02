from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Load vector store
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vectorstore = FAISS.load_local(
    "faiss_index", embeddings, allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# 2. Load local LLM
llm = OllamaLLM(model="qwen2.5:3b", temperature=0)

# 3. Prompt with hallucination control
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

# 4. RAG chain
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 5. Confidence score based on retrieval distance
def get_confidence(question):
    docs_with_scores = vectorstore.similarity_search_with_score(question, k=4)
    if not docs_with_scores:
        return 0.0
    scores = [score for _, score in docs_with_scores[:2]]
    avg_distance = sum(scores) / len(scores)
    confidence = max(0.0, min(1.0, (1.2 - avg_distance) / 0.9))
    return round(confidence, 2)

def ask(question):
    answer = rag_chain.invoke(question)
    confidence = get_confidence(question)
    docs = vectorstore.similarity_search(question, k=4)
    sources = list({f"{doc.metadata.get('source', 'unknown')} (page {doc.metadata.get('page', '?')})" for doc in docs})
    return {
        "answer": answer.strip(),
        "confidence": confidence,
        "sources": sources
    }

if __name__ == "__main__":
    print("RAG Assistant ready. Type 'exit' to quit.\n")
    while True:
        q = input("You: ")
        if q.lower() in ["exit", "quit"]:
            break
        result = ask(q)
        print(f"\nAnswer: {result['answer']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Sources: {', '.join(result['sources'])}\n")