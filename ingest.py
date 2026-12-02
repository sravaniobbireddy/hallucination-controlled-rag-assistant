from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

def ingest_pdfs(pdf_folder="docs", persist_dir="faiss_index"):
    docs = []
    pdf_files = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]

    for file in pdf_files:
        loader = PyPDFLoader(os.path.join(pdf_folder, file))
        file_docs = loader.load()
        print(f"  - {file}: {len(file_docs)} pages")
        docs.extend(file_docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(persist_dir)
    print(f"Stored {len(chunks)} chunks from {len(docs)} pages.")

if __name__ == "__main__":
    ingest_pdfs()