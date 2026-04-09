from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from app.utils import fetch_stock_data, dataframe_to_text, create_documents


def create_vectorstore(ticker):
    df = fetch_stock_data(ticker)
    text = dataframe_to_text(df, ticker)
    documents = create_documents(text)
    embeddings = HuggingFaceEmbeddings()
    db = FAISS.from_documents(documents, embeddings)
    return db


def save_vectorstore(db, path="app/database/vectorstore"):
    db.save_local(path)
