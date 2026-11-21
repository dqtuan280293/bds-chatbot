import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

def ingest_docs():
    # 1. Đọc file PDF dự án BĐS
    loader = PyPDFLoader("du_an_bds.pdf")
    documents = loader.load()

    # 2. Cắt nhỏ văn bản thành các đoạn 1000 ký tự để AI dễ tìm kiếm
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    # 3. Lưu vào Vector DB cục bộ
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory="./chroma_db")
    print("Đã nạp xong dữ liệu dự án vào bộ nhớ!")

if __name__ == "__main__":
    ingest_docs()
