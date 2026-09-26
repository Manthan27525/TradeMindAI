import pandas as pd
import pytest
from langchain_core.language_models.fake import FakeListLLM

from app import utils


@pytest.mark.parametrize(
    "response, expected",
    [
        ('{"tickers": ["AAPL"], "question": "How is Apple?"}', (["AAPL"], "How is Apple?")),
        ('```json\n{"tickers": ["tcs.ns", "INFY.NS"], "question": "Compare"}\n```', (["TCS.NS", "INFY.NS"], "Compare")),
        ('{"tickers": [], "question": "Tell me about markets"}', ([], "Tell me about markets")),
        ('{"tickers": ["NONE", "not a ticker!"], "question": ""}', ([], "original")),
        ("garbage output", ([], "original")),
        ('{"tickers": ["A", "B", "C", "D", "A"], "question": "q"}', (["A", "B", "C"], "q")),
    ],
)
def test_parse_query(response, expected):
    llm = FakeListLLM(responses=[response])
    assert utils.parse_query("original", llm) == expected


def test_parse_query_includes_history_in_prompt():
    seen = []

    class SpyLLM:
        def invoke(self, prompt):
            seen.append(prompt.to_string())
            return '{"tickers": ["NVDA"], "question": "NVDA news?"}'

    history = [{"role": "user", "content": "How is NVIDIA doing?"}]
    assert utils.parse_query("What about its news?", SpyLLM(), history) == (["NVDA"], "NVDA news?")
    assert "How is NVIDIA doing?" in seen[0]


def test_format_history_truncates_and_limits():
    history = [{"role": "user", "content": str(i) * 1000} for i in range(10)]
    text = utils.format_history(history, max_turns=2, max_chars=10)
    assert text.count("user:") == 2
    assert "8888888888..." in text
    assert utils.format_history([]) == "(no previous conversation)"


def test_parse_news_handles_both_formats():
    news = [
        {
            "content": {
                "title": "New format",
                "summary": "s",
                "pubDate": "2026-01-01",
                "provider": {"displayName": "Yahoo"},
                "canonicalUrl": {"url": "https://a"},
            }
        },
        {"title": "Old format", "publisher": "Reuters", "providerPublishTime": 1, "link": "https://b"},
        {"content": {"title": ""}},
    ]
    parsed = utils.parse_news(news)
    assert [p["title"] for p in parsed] == ["New format", "Old format"]
    assert parsed[0]["publisher"] == "Yahoo" and parsed[0]["url"] == "https://a"
    assert parsed[1]["publisher"] == "Reuters" and parsed[1]["url"] == "https://b"


def test_rsi_extremes():
    rising = pd.Series(range(1, 60), dtype=float)
    falling = rising[::-1].reset_index(drop=True)
    assert utils.rsi(rising).iloc[-1] > 99
    assert utils.rsi(falling).iloc[-1] < 1
    assert utils.rsi_label(75) == "overbought" and utils.rsi_label(25) == "oversold"


def test_macd_positive_in_uptrend():
    close = pd.Series([100 * 1.01**i for i in range(100)])
    macd_line, signal_line, hist = utils.macd(close)
    assert macd_line.iloc[-1] > 0 and hist.iloc[-1] > 0


def test_pct_change_and_formatting(make_stock_data):
    df = make_stock_data().history
    assert utils.pct_change(df, 1) == pytest.approx((df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1) * 100)
    assert utils.pct_change(df.head(3), 5) is None
    assert utils.fmt_pct(None) == "N/A"
    assert utils.fmt_number(4.97e12) == "4.97T"
    assert utils.fmt_number(1_500_000) == "1.50M"


def test_summary_text_contains_indicators(make_stock_data):
    text = utils.summary_text(make_stock_data().history, "AAPL")
    for label in ("Latest Close", "52-Week High", "50-Day Moving Average", "RSI (14)", "MACD", "Uptrend"):
        assert label in text


def test_fundamentals_skips_missing_values():
    rows = dict(utils.fundamentals({"trailingPE": 22.5, "dividendYield": 0.49, "forwardPE": None, "sector": "Energy"}))
    assert rows == {"Sector": "Energy", "Trailing P/E": "22.50", "Dividend Yield": "0.49%"}
    assert utils.fundamentals_text({}, "BTC-USD") is None


def test_create_documents(make_stock_data):
    docs = utils.create_documents(make_stock_data())
    assert [d.metadata["type"] for d in docs] == ["summary", "table", "fundamentals", "news"]
    assert all(d.metadata["ticker"] == "AAPL" for d in docs)


def test_fetch_stock_data_caches(monkeypatch, make_stock_data):
    calls = []

    class FakeTicker:
        def __init__(self, ticker):
            calls.append(ticker)
            self.news = []
            self.info = {}

        def history(self, period):
            return make_stock_data().history

    monkeypatch.setattr(utils.yf, "Ticker", FakeTicker)
    utils.fetch_stock_data("AAPL")
    utils.fetch_stock_data("AAPL")
    assert calls == ["AAPL"]
