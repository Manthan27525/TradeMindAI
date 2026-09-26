import pandas as pd
from langchain_core.language_models.fake import FakeListLLM

from app import model
from app.utils import StockData


def test_analyze_single_ticker():
    llm = FakeListLLM(responses=['{"tickers": ["AAPL"], "question": "How is Apple?"}', "Apple is up."])
    result = model.analyze("How is Apple?", llm=llm)

    assert result.error is None
    assert result.tickers == ["AAPL"]
    assert result.answer == "Apple is up."
    assert "RSI (14)" in result.prompt and "Trailing P/E" in result.prompt
    assert "AAPL launches new product" in result.prompt


def test_analyze_compares_multiple_tickers():
    llm = FakeListLLM(responses=['{"tickers": ["TCS.NS", "INFY.NS"], "question": "Compare"}', "Comparison"])
    result = model.analyze("Compare TCS and Infosys", llm=llm)

    assert [s.ticker for s in result.stocks] == ["TCS.NS", "INFY.NS"]
    assert "Stock: TCS.NS" in result.prompt and "Stock: INFY.NS" in result.prompt


def test_follow_up_uses_history_and_standalone_question():
    llm = FakeListLLM(responses=['{"tickers": ["NVDA"], "question": "What is the latest news about NVDA?"}', "News"])
    history = [{"role": "user", "content": "How is NVIDIA?"}, {"role": "assistant", "content": "NVDA is up 5%."}]
    result = model.analyze("What about its news?", history=history, llm=llm)

    assert result.tickers == ["NVDA"]
    assert "Question: What is the latest news about NVDA?" in result.prompt
    assert "NVDA is up 5%." in result.prompt


def test_no_ticker_returns_error_without_answer_call():
    llm = FakeListLLM(responses=['{"tickers": [], "question": "markets?"}'])
    result = model.analyze("Tell me about the stock market", llm=llm)
    assert result.error and not result.answer


def test_invalid_ticker_reported(monkeypatch, make_stock_data):
    def fetch(ticker):
        if ticker == "FAKE":
            return StockData(ticker="FAKE", history=pd.DataFrame())
        return make_stock_data(ticker)

    monkeypatch.setattr(model, "fetch_stock_data", fetch)

    llm = FakeListLLM(responses=['{"tickers": ["FAKE"], "question": "q"}'])
    assert "FAKE" in model.analyze("q", llm=llm).error

    llm = FakeListLLM(responses=['{"tickers": ["AAPL", "FAKE"], "question": "q"}', "answer"])
    result = model.analyze("q", llm=llm)
    assert result.missing == ["FAKE"] and "No data was found for: FAKE" in result.prompt


def test_stream_answer_collects_full_text():
    llm = FakeListLLM(responses=['{"tickers": ["AAPL"], "question": "q"}', "Streamed answer"])
    analysis = model.prepare("q", llm=llm)
    chunks = list(model.stream_answer(analysis, llm))
    assert "".join(chunks) == "Streamed answer"
    assert analysis.answer == "Streamed answer"
