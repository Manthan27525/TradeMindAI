from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from app.utils import create_documents

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"


@lru_cache(maxsize=1)
def get_embeddings():
    # Loading the model is slow, so do it once per process.
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def create_vectorstore(stocks):
    """Build one in-memory index over the documents of all requested stocks."""
    documents = [doc for data in stocks for doc in create_documents(data)]
    db = FAISS.from_documents(documents, get_embeddings())
    return db, documents
