import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from app.llm import get_llm
from app.prompts import ANSWER_PROMPT
from app.utils import StockData, fetch_stock_data, format_history, parse_query
from app.vectorstore import create_vectorstore

NEWS_PER_TICKER = 4


@dataclass
class Analysis:
    question: str
    standalone_question: str = ""
    tickers: list = field(default_factory=list)
    stocks: list = field(default_factory=list)  # list[StockData] with price data
    missing: list = field(default_factory=list)  # tickers with no price data
    prompt: str = ""
    answer: str = ""
    error: str | None = None


def retrieve_context(db, documents, question, tickers):
    # Price stats and fundamentals matter for almost every question, so include
    # them directly; use similarity search only to pick the most relevant news.
    core = [d for d in documents if d.metadata["type"] != "news"]
    news = db.similarity_search(
        question, k=NEWS_PER_TICKER * len(tickers), filter={"type": "news"}
    )
    return "\n\n---\n\n".join(d.page_content for d in core + news)


def prepare(question, history=None, llm=None):
    """Resolve tickers, fetch data and build the answer prompt (everything except the final LLM call)."""
    llm = llm or get_llm()
    result = Analysis(question=question)

    result.tickers, result.standalone_question = parse_query(question, llm, history)
    if not result.tickers:
        result.error = "I couldn't find a company or ticker in your question. Try mentioning one, e.g. 'How is AAPL doing?'"
        return result

    with ThreadPoolExecutor(max_workers=len(result.tickers)) as pool:
        fetched: list[StockData] = list(pool.map(fetch_stock_data, result.tickers))

    result.stocks = [s for s in fetched if not s.history.empty]
    result.missing = [s.ticker for s in fetched if s.history.empty]
    if not result.stocks:
        result.error = f"No price data found for {', '.join(result.missing)}. Check that the ticker is valid on Yahoo Finance."
        return result

    found = [s.ticker for s in result.stocks]
    db, documents = create_vectorstore(result.stocks)
    context = retrieve_context(db, documents, result.standalone_question, found)
    if result.missing:
        context += f"\n\n---\n\nNo data was found for: {', '.join(result.missing)}."

    result.prompt = ANSWER_PROMPT.invoke(
        {
            "tickers": ", ".join(found),
            "history": format_history(history),
            "context": context,
            "question": result.standalone_question,
        }
    ).to_string()
    return result


def stream_answer(analysis, llm):
    """Yield the answer in chunks and store the full text on `analysis.answer`."""
    parts = []
    for chunk in llm.stream(analysis.prompt):
        parts.append(chunk)
        yield chunk
    analysis.answer = "".join(parts).strip()


def analyze(question, history=None, llm=None):
    llm = llm or get_llm()
    result = prepare(question, history, llm)
    if not result.error:
        result.answer = llm.invoke(result.prompt).strip()
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles can't print symbols like ₹

    llm = get_llm()
    history = []
    question = " ".join(sys.argv[1:])
    print("TradeMind AI — ask about any stock. Empty line to quit.\n")

    while True:
        question = question or input("You: ").strip()
        if not question:
            break

        analysis = prepare(question, history, llm)
        print(f"\n[{', '.join(analysis.tickers) or 'no ticker'}]")
        if analysis.error:
            print(analysis.error, "\n")
        else:
            for chunk in stream_answer(analysis, llm):
                print(chunk, end="", flush=True)
            print("\n")
            history += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": analysis.answer},
            ]
        question = ""
