# TradeMind AI 📈

An AI stock research assistant. Ask a question in plain English ("Is Reliance in an uptrend?") and get an answer grounded in live Yahoo Finance prices, technical indicators, fundamentals, and news.

## Features

- **Chat with follow-ups**: "How is NVIDIA doing?" → "What about its news?"
- **Compare up to 3 stocks**: "Compare TCS and Infosys" gives a side-by-side table and a % return chart
- **Technical analysis**: 1D/1W/1M/1Y/5Y returns, 52-week range, 50/200-day moving averages, RSI, MACD
- **Fundamentals**: market cap, P/E, EPS, margins, growth, dividend yield, analyst targets
- **Streaming answers**, with market data cached for 10 minutes
- Works for US stocks, Indian NSE stocks, crypto, and anything else on Yahoo Finance

> Not financial advice.

## How it works

```
question + chat history ──► Gemini: tickers + standalone question
                                               │
                                               ▼
                         yfinance: 5y prices, news, fundamentals (cached)
                                               │
                                               ▼
               stats & indicators, fundamentals, recent prices, news → Documents
                                               │
                                               ▼
                           FAISS (in-memory, all-mpnet-base-v2 embeddings)
                                               │
          all stats + fundamentals, plus the most relevant news for the question
                                               │
                                               ▼
                      Gemini streams the answer ──► Streamlit UI
```

| File | Purpose |
|------|---------|
| `app/llm.py` | Gemini wrapper as a LangChain LLM, with streaming, retry, and fallback model |
| `app/prompts.py` | Query understanding (tickers + follow-up rewriting) and answer prompts |
| `app/utils.py` | Data fetching/caching, indicators (RSI, MACD), fundamentals, documents |
| `app/vectorstore.py` | Builds the FAISS index |
| `app/model.py` | `prepare` / `stream_answer` / `analyze` pipeline and interactive CLI |
| `tests/` | Offline tests (fake LLM, fake embeddings, synthetic prices) |
| `streamlit_app.py` | Chat UI with price chart, key metrics, and news |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) and either:

- set an environment variable: `GEMINI_API_KEY=<your-key>`, or
- create `app/key.json` containing `{"key": "<your-key>"}` (this file is git-ignored)

## Run

Web app:

```bash
streamlit run streamlit_app.py
```

Interactive CLI (supports follow-ups; empty line to quit):

```bash
python -m app.model
python -m app.model "What's going on with NVIDIA stock?"
```

The first run downloads the embedding model (~420 MB).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Tests run offline and don't need an API key.

## Supported tickers

Anything on Yahoo Finance: US stocks (`AAPL`), Indian NSE stocks (`RELIANCE.NS`), crypto (`BTC-USD`), and more.
