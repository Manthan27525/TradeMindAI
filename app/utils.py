import json
import re
import time
from dataclasses import dataclass, field

import pandas as pd
import yfinance as yf
from langchain_core.documents import Document

from app.prompts import QUERY_PROMPT

MAX_TICKERS = 3
CACHE_TTL_SECONDS = 600
TICKER_PATTERN = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")


@dataclass
class StockData:
    ticker: str
    history: pd.DataFrame
    news: list = field(default_factory=list)
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------- query parsing


def format_history(history, max_turns=6, max_chars=800):
    """Render the last few chat turns as plain text for prompts."""
    if not history:
        return "(no previous conversation)"

    lines = []
    for m in history[-max_turns:]:
        content = m["content"]
        if len(content) > max_chars:
            content = content[:max_chars] + "..."
        lines.append(f"{m['role']}: {content}")
    return "\n".join(lines)


def parse_query(query, llm, history=None):
    """Return (tickers, standalone_question) for the latest question, using chat history for follow-ups."""
    prompt = QUERY_PROMPT.invoke(
        {"query": query, "history": format_history(history), "max_tickers": MAX_TICKERS}
    )
    response = llm.invoke(prompt)

    # The model sometimes wraps the JSON in a ```json fence or adds text around it.
    match = re.search(r"\{.*\}", response, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}

    tickers = []
    for t in data.get("tickers") or []:
        t = str(t).strip().upper()
        if TICKER_PATTERN.match(t) and t != "NONE" and t not in tickers:
            tickers.append(t)

    question = str(data.get("question") or "").strip() or query
    return tickers[:MAX_TICKERS], question


# ---------------------------------------------------------------- data fetching

_cache = {}


def fetch_stock_data(ticker):
    """Fetch price history, news and fundamentals, cached for CACHE_TTL_SECONDS."""
    cached = _cache.get(ticker)
    if cached and time.time() - cached[0] < CACHE_TTL_SECONDS:
        return cached[1]

    stock = yf.Ticker(ticker)
    df = stock.history(period="5y")

    # News and fundamentals are nice-to-have; a failure there shouldn't break the answer.
    try:
        news = parse_news(stock.news or [])
    except Exception:
        news = []
    try:
        info = stock.info or {}
    except Exception:
        info = {}

    data = StockData(ticker=ticker, history=df, news=news, info=info)
    if not df.empty:
        _cache[ticker] = (time.time(), data)
    return data


def parse_news(news):
    """Normalise yfinance news items (new nested and old flat formats) into flat dicts."""
    items = []

    for item in news:
        content = item.get("content", item)
        provider = content.get("provider") or {}
        link = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}

        items.append(
            {
                "title": content.get("title", ""),
                "summary": content.get("summary") or content.get("description", ""),
                "publisher": provider.get("displayName") or item.get("publisher", ""),
                "published": content.get("pubDate") or item.get("providerPublishTime", ""),
                "url": link.get("url") or item.get("link", ""),
            }
        )

    return [i for i in items if i["title"]]


# ---------------------------------------------------------------- indicators


def rsi(close, period=14):
    """Wilder's Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss
    return 100 - 100 / (1 + rs)


def macd(close, fast=12, slow=26, signal=9):
    """Return (macd_line, signal_line, histogram)."""
    macd_line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def rsi_label(value):
    if value >= 70:
        return "overbought"
    if value <= 30:
        return "oversold"
    return "neutral"


def pct_change(df, days):
    """Percent change of the close over the last `days` trading days, or None if not enough data."""
    if len(df) <= days:
        return None
    return (df["Close"].iloc[-1] / df["Close"].iloc[-1 - days] - 1) * 100


def fmt_pct(value):
    return "N/A" if value is None else f"{value:+.2f}%"


def fmt_number(value):
    if value is None:
        return "N/A"
    for unit, size in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if abs(value) >= size:
            return f"{value / size:.2f}{unit}"
    return f"{value:,.2f}"


# ---------------------------------------------------------------- documents


def table_to_text(df, ticker):
    df = df.tail(7).reset_index()

    table = f"Stock: {ticker}\nRecent Price Data:\n\n"
    table += "| Date | Open | High | Low | Close | Volume |\n"
    table += "|------|------|------|-----|-------|--------|\n"

    for _, row in df.iterrows():
        table += f"| {row['Date'].date()} | {row['Open']:.2f} | {row['High']:.2f} | {row['Low']:.2f} | {row['Close']:.2f} | {int(row['Volume'])} |\n"

    return table


def news_to_text(news, ticker):
    texts = []

    for item in news:
        text = f"""
Stock: {ticker}
News Title: {item["title"]}
Source: {item["publisher"]}
Published Time: {item["published"]}
Summary: {item["summary"] or "No summary available."}
"""
        texts.append(text.strip())

    return texts


def summary_text(df, ticker):
    close = df["Close"]
    last_year = df.tail(252)
    sma50 = close.tail(50).mean()
    sma200 = close.tail(200).mean()
    latest = close.iloc[-1]
    rsi_value = rsi(close).iloc[-1]
    macd_line, signal_line, hist = macd(close)

    return f"""
Stock: {ticker}
As of: {df.index[-1].date()}

Latest Close: {latest:.2f}
1-Day Change: {fmt_pct(pct_change(df, 1))}
1-Week Change: {fmt_pct(pct_change(df, 5))}
1-Month Change: {fmt_pct(pct_change(df, 21))}
1-Year Change: {fmt_pct(pct_change(df, 252))}
5-Year Change: {fmt_pct((latest / close.iloc[0] - 1) * 100)}

52-Week High: {last_year["High"].max():.2f}
52-Week Low: {last_year["Low"].min():.2f}
5-Year High: {df["High"].max():.2f}
5-Year Low: {df["Low"].min():.2f}

50-Day Moving Average: {sma50:.2f} (price is {"above" if latest > sma50 else "below"})
200-Day Moving Average: {sma200:.2f} (price is {"above" if latest > sma200 else "below"})
Short-term Trend: {"Uptrend" if sma50 > sma200 else "Downtrend"} (50-day vs 200-day average)

RSI (14): {rsi_value:.1f} ({rsi_label(rsi_value)})
MACD (12, 26, 9): {macd_line.iloc[-1]:.2f}, Signal: {signal_line.iloc[-1]:.2f}, Histogram: {hist.iloc[-1]:.2f} ({"bullish" if hist.iloc[-1] > 0 else "bearish"} momentum)
""".strip()


FUNDAMENTAL_FIELDS = [
    ("Sector", "sector", str),
    ("Industry", "industry", str),
    ("Market Cap", "marketCap", fmt_number),
    ("Trailing P/E", "trailingPE", lambda v: f"{v:.2f}"),
    ("Forward P/E", "forwardPE", lambda v: f"{v:.2f}"),
    ("EPS (TTM)", "trailingEps", lambda v: f"{v:.2f}"),
    ("Dividend Yield", "dividendYield", lambda v: f"{v:.2f}%"),  # yfinance already gives a percentage
    ("Profit Margin", "profitMargins", lambda v: f"{v * 100:.2f}%"),
    ("Revenue Growth (YoY)", "revenueGrowth", lambda v: f"{v * 100:+.2f}%"),
    ("Earnings Growth (YoY)", "earningsGrowth", lambda v: f"{v * 100:+.2f}%"),
    ("Beta", "beta", lambda v: f"{v:.2f}"),
    ("Analyst Recommendation", "recommendationKey", lambda v: v.replace("_", " ")),
    ("Analyst Mean Target Price", "targetMeanPrice", lambda v: f"{v:.2f}"),
    ("Number of Analysts", "numberOfAnalystOpinions", str),
]


def fundamentals(info):
    """Return [(label, formatted_value)] for fundamentals that are available."""
    rows = []
    for label, key, fmt in FUNDAMENTAL_FIELDS:
        value = info.get(key)
        if value in (None, "", "none"):
            continue
        try:
            rows.append((label, fmt(value)))
        except (TypeError, ValueError):
            continue
    return rows


def fundamentals_text(info, ticker):
    rows = fundamentals(info)
    if not rows:
        return None

    name = info.get("longName") or info.get("shortName") or ticker
    currency = info.get("currency", "")
    lines = [f"Stock: {ticker}", f"Company: {name}", f"Currency: {currency}", "Fundamentals:"]
    lines += [f"{label}: {value}" for label, value in rows]
    return "\n".join(lines)


def create_documents(data: StockData):
    ticker, df = data.ticker, data.history
    docs = [
        Document(
            page_content=summary_text(df, ticker),
            metadata={"type": "summary", "ticker": ticker},
        ),
        Document(
            page_content=table_to_text(df, ticker),
            metadata={"type": "table", "ticker": ticker},
        ),
    ]

    fundamentals_doc = fundamentals_text(data.info, ticker)
    if fundamentals_doc:
        docs.append(
            Document(
                page_content=fundamentals_doc,
                metadata={"type": "fundamentals", "ticker": ticker},
            )
        )

    for n in news_to_text(data.news, ticker):
        docs.append(
            Document(page_content=n, metadata={"type": "news", "ticker": ticker})
        )

    return docs
