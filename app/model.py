from app.llm import get_llm
from app.vectorstore import create_vectorstore
from app.utils import extract_ticker
from app.vectorstore import save_vectorstore

llm = get_llm()
ticker = extract_ticker("What's going on with NVIDIA stocks price right now", llm=llm)
db = create_vectorstore(ticker=ticker)
save_vectorstore(db)
