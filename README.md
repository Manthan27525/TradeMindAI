# TradeMind AI 📈

**An AI stock research assistant that answers questions in plain English, grounded in live market data.**

Ask *"Is Reliance overbought?"* or *"Compare Apple and Microsoft"* and TradeMind AI fetches live prices, technical indicators, fundamentals and news from Yahoo Finance. It then retrieves the most relevant context (RAG) and has Google Gemini write a concise, data-backed answer.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-lightgrey)

> ⚠️ **Disclaimer:** TradeMind AI is an educational project. Nothing it produces is financial advice.

---

## Table of Contents

- [Features](#features)
- [Example Questions](#example-questions)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

---

## Features

| | Feature | Details |
|---|---|---|
| 💬 | **Conversational** | Ask follow-ups such as *"What about its news?"* or *"Which of them is cheaper?"* The assistant uses chat history to work out what "it" or "them" refers to. |
| ⚖️ | **Multi-stock comparison** | Compare up to 3 stocks in one question, with a side-by-side table, per-stock metrics and a normalized % return chart. |
| 📊 | **Technical analysis** | 1D / 1W / 1M / 1Y / 5Y returns, 52-week and 5-year range, 50 / 200-day moving averages, RSI (14), MACD (12, 26, 9). |
| 🏦 | **Fundamentals** | Market cap, trailing and forward P/E, EPS, dividend yield, profit margin, revenue and earnings growth, beta, analyst rating and target price. |
| 📰 | **News-aware** | Pulls recent headlines and summaries, and uses semantic search to pick the news most relevant to your question. |
| ⚡ | **Fast and resilient** | Streams answers as they're written, caches market data for 10 minutes, fetches stocks in parallel, and retries Gemini with a fallback model when the API is overloaded. |
| 🌍 | **Global coverage** | Works for anything on Yahoo Finance: US stocks (`AAPL`), Indian NSE stocks (`RELIANCE.NS`), crypto (`BTC-USD`), and more. |
| 🖥️ | **Two interfaces** | A Streamlit web app and an interactive command-line chat. |

---

## Example Questions

```text
What's going on with NVIDIA stock right now?
Is Reliance in an uptrend?
Compare TCS and Infosys
  └─ Which of them has better valuation?        ← follow-up, no names needed
How do Apple's valuation and growth look?
Is Bitcoin overbought?
Should I be worried about Tesla's recent drop?
```

---

## How It Works

TradeMind AI is a **Retrieval-Augmented Generation (RAG)** pipeline. It runs fresh for every question, so answers always reflect current data.

```
 ┌──────────────────────────┐
 │ User question + history  │
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────────────────────────┐
 │ 1. Query understanding (Gemini)              │
 │    → tickers:   ["TCS.NS", "INFY.NS"]        │
 │    → question:  standalone rewrite of the    │
 │                 follow-up                    │
 └────────────┬─────────────────────────────────┘
              ▼
 ┌──────────────────────────────────────────────┐
 │ 2. Data fetching (yfinance, parallel, cached)│
 │    5y price history · news · fundamentals    │
 └────────────┬─────────────────────────────────┘
              ▼
 ┌──────────────────────────────────────────────┐
 │ 3. Document building                         │
 │    summary + indicators · recent price table │
 │    fundamentals · one document per news item │
 └────────────┬─────────────────────────────────┘
              ▼
 ┌──────────────────────────────────────────────┐
 │ 4. Retrieval (FAISS, in memory)              │
 │    all stats + fundamentals are always kept, │
 │    plus the top news by semantic similarity  │
 └────────────┬─────────────────────────────────┘
              ▼
 ┌──────────────────────────────────────────────┐
 │ 5. Answer generation (Gemini, streamed)      │
 │    direct answer → supporting numbers →      │
 │    news sentiment → disclaimer               │
 └────────────┬─────────────────────────────────┘
              ▼
   Streamlit UI (answer + metrics + chart + fundamentals + news)
```

**Design decisions**

- **One LLM call understands the query.** Ticker extraction and follow-up rewriting happen in a single JSON-returning call, which saves latency.
- **Numbers are never left to retrieval chance.** Price statistics, indicators and fundamentals are always in the context. Semantic search only ranks news, the part where relevance varies from question to question.
- **In-memory vector store.** The index is rebuilt for each question, so data is never stale and nothing generated is committed to the repo.
- **Indicators are computed locally** with pandas, not by the LLM, so the numbers are exact.

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Google Gemini (`gemini-flash-latest`, falling back to `gemini-flash-lite-latest`) via `google-genai` |
| Orchestration | LangChain (custom `LLM` wrapper with streaming, prompt templates) |
| Embeddings | `sentence-transformers/all-mpnet-base-v2` via `langchain-huggingface` |
| Vector store | FAISS (`faiss-cpu`) |
| Market data | `yfinance` (Yahoo Finance) |
| Data processing | pandas, NumPy |
| UI | Streamlit |
| Testing | pytest |

---

## Project Structure

```
TradeMindAI/
├── app/
│   ├── llm.py            # Gemini wrapper as a LangChain LLM: streaming, retry, fallback model, API key loading
│   ├── prompts.py        # QUERY_PROMPT (tickers + standalone question) and ANSWER_PROMPT
│   ├── utils.py          # Query parsing, cached data fetching, RSI/MACD, fundamentals, document building
│   ├── vectorstore.py    # Embedding model (loaded once) and FAISS index construction
│   └── model.py          # Pipeline: prepare() → stream_answer() / analyze(), plus interactive CLI
├── tests/
│   ├── conftest.py       # Offline fixtures: synthetic prices, fake embeddings, mocked data fetching
│   ├── test_utils.py     # Parsing, indicators, formatting, documents, caching
│   └── test_model.py     # End-to-end pipeline: single/multi ticker, follow-ups, errors, streaming
├── streamlit_app.py      # Web chat UI
├── requirements.txt      # Runtime dependencies
├── requirements-dev.txt  # Runtime + test dependencies
└── pytest.ini
```

---

## Getting Started

### Prerequisites

- **Python 3.10+**
- A **Google Gemini API key** (free tier available): [get one from Google AI Studio](https://aistudio.google.com/apikey)
- ~1 GB of free disk space for the embedding model and PyTorch

### 1. Clone the repository

```bash
git clone https://github.com/Manthan27525/TradeMindAI.git
cd TradeMindAI
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Add your Gemini API key

Choose **one** of these:

**Option A: environment variable**

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY = "your-key-here"
# macOS / Linux
export GEMINI_API_KEY="your-key-here"
```

**Option B: key file.** Create `app/key.json`:

```json
{ "key": "your-key-here" }
```

`app/key.json` is listed in `.gitignore`. **Never commit your API key.**

---

## Usage

### Web app (recommended)

```bash
streamlit run streamlit_app.py
```

Then open http://localhost:8501. Type a question or click one of the examples in the sidebar. Each answer includes:

- the streamed AI answer
- key metrics per stock (price and daily change, 52-week high/low, RSI)
- an interactive price chart (1M / 6M / 1Y / 5Y), shown as % return when comparing stocks
- expandable **Fundamentals** and **Recent news** sections, with links

### Command line

```bash
# Interactive chat with follow-ups (press Enter on an empty line to quit)
python -m app.model

# Start with a question
python -m app.model "What's going on with NVIDIA stock?"
```

### Use it from Python

```python
from app.model import analyze

result = analyze("Compare Apple and Microsoft")
print(result.tickers)   # ['AAPL', 'MSFT']
print(result.answer)

# Follow-up with history
history = [
    {"role": "user", "content": "Compare Apple and Microsoft"},
    {"role": "assistant", "content": result.answer},
]
follow_up = analyze("Which one has the higher profit margin?", history=history)
print(follow_up.answer)
```

> The first run downloads the embedding model (~420 MB), so it takes longer. Later runs use the local copy.

---

## Configuration

| Setting | Location | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | environment variable | none | Gemini API key (takes priority over `app/key.json`) |
| Gemini model | `GemmaLLM(model=...)` in `app/llm.py` | `gemini-flash-latest` | Primary model |
| `FALLBACK_MODELS` | `app/llm.py` | `["gemini-flash-lite-latest"]` | Tried when the primary model is overloaded |
| `RETRYABLE_CODES` | `app/llm.py` | `429, 500, 503` | API errors that trigger a retry with backoff |
| `MAX_TICKERS` | `app/utils.py` | `3` | Maximum stocks per question |
| `CACHE_TTL_SECONDS` | `app/utils.py` | `600` | How long fetched market data is reused |
| `NEWS_PER_TICKER` | `app/model.py` | `4` | News items retrieved per stock |
| `EMBEDDING_MODEL` | `app/vectorstore.py` | `all-mpnet-base-v2` | Sentence-transformers embedding model |

---

## Testing

The test suite runs **fully offline**. It uses a fake LLM, deterministic fake embeddings and synthetic price data, so no API key or internet connection is needed.

```bash
pip install -r requirements-dev.txt
pytest
```

What's covered:

- LLM output parsing: JSON inside code fences, invalid tickers, de-duplication, the 3-ticker limit, garbage output
- Chat-history formatting and truncation
- News parsing for both old and new yfinance formats
- RSI / MACD correctness on known trends
- Formatting of returns, large numbers and fundamentals, including skipping missing values
- Data caching
- The full pipeline: single stock, comparison, follow-ups, unknown tickers, partially invalid tickers, streaming

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Gemini API key not found` | Set `GEMINI_API_KEY` or create `app/key.json` (see [step 3](#3-add-your-gemini-api-key)). |
| `503 UNAVAILABLE ... high demand` | Gemini is temporarily overloaded. The app already retries and falls back automatically, so wait a moment and try again. |
| `No price data found for 'XYZ'` | The ticker isn't on Yahoo Finance. Try the full company name, or the exchange suffix (`.NS` for NSE, `.BO` for BSE). |
| `I couldn't find a company or ticker` | Mention a company or ticker explicitly, e.g. *"How is AAPL doing?"* |
| `UnicodeEncodeError` in the Windows terminal | Run `set PYTHONIOENCODING=utf-8` (cmd) or `$env:PYTHONIOENCODING="utf-8"` (PowerShell). |
| First question is slow | The embedding model is downloading or loading. This happens only once. |
| `HF_TOKEN` warning | Harmless. Optionally set a Hugging Face token for faster model downloads. |

---

## Limitations

- **Data source:** Yahoo Finance data via `yfinance` is unofficial, can be delayed, and may occasionally be rate-limited.
- **No real-time quotes:** prices are daily closes, and the latest bar may reflect the current trading session.
- **The LLM can make mistakes:** answers are grounded in the retrieved data, but always verify important numbers.
- **Stateless sessions:** chat history lives only in the current browser session or CLI run.

---

## Roadmap

- [ ] Deploy to Streamlit Community Cloud
- [ ] Portfolio tracking (analyze a list of holdings)
- [ ] More indicators (Bollinger Bands, volume analysis)
- [ ] Earnings calendar and financial statement analysis
- [ ] Price alerts

---

## Author

**Manthan Singh**, [GitHub](https://github.com/Manthan27525)

If you find this project useful, consider giving it a ⭐!
