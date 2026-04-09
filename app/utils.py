from app.prompts import TICKER_PROMPT
from langchain_core.documents import Document
import yfinance as yf


def extract_ticker(query, llm):
    prompt = TICKER_PROMPT.invoke({"query": query})
    ticker = llm.invoke(prompt).strip()
    return ticker


def fetch_stock_data(ticker):
    stock = yf.Ticker(ticker)
    df = stock.history(period="5y")
    return df


def dataframe_to_text(df, ticker):
    texts = []

    for index, row in df.iterrows():
        text = f"""
        Stock: {ticker}
        Date: {index.date()}
        Open: {row["Open"]}
        High: {row["High"]}
        Low: {row["Low"]}
        Close: {row["Close"]}
        Volume: {row["Volume"]}
        """
        texts.append(text)

    return texts


def create_documents(texts):
    return [Document(page_content=t) for t in texts]
