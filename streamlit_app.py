import pandas as pd
import streamlit as st

from app.llm import get_llm
from app.model import prepare, stream_answer
from app.utils import fundamentals, rsi
from app.vectorstore import get_embeddings

st.set_page_config(page_title="TradeMind AI", page_icon="📈", layout="wide")

PERIODS = {"1M": 21, "6M": 126, "1Y": 252, "5Y": None}


@st.cache_resource
def load_llm():
    return get_llm()


@st.cache_resource(show_spinner="Loading embedding model...")
def warm_up_embeddings():
    return get_embeddings()


def closes_by_date(stock):
    # Exchanges in different time zones have different timestamps; align on calendar date.
    close = stock.history["Close"].copy()
    close.index = pd.to_datetime(close.index.date)
    return close


def render_metrics(stock):
    df = stock.history
    latest = df["Close"].iloc[-1]
    prev = df["Close"].iloc[-2] if len(df) > 1 else latest
    last_year = df.tail(252)
    rsi_value = rsi(df["Close"]).iloc[-1]
    currency = stock.info.get("currency", "")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{stock.ticker} close {currency}".strip(), f"{latest:,.2f}", f"{(latest / prev - 1) * 100:+.2f}%")
    c2.metric("52-week high", f"{last_year['High'].max():,.2f}")
    c3.metric("52-week low", f"{last_year['Low'].min():,.2f}")
    c4.metric("RSI (14)", f"{rsi_value:.1f}")


def render_chart(stocks, key):
    period = st.radio("Chart period", list(PERIODS), index=2, horizontal=True, key=f"period-{key}")
    days = PERIODS[period]

    if len(stocks) == 1:
        close = stocks[0].history["Close"]
        st.line_chart(close.tail(days) if days else close, height=280)
        return

    # Different prices/currencies aren't comparable, so chart % return over the period.
    df = pd.DataFrame({s.ticker: closes_by_date(s) for s in stocks}).sort_index().ffill()
    df = (df.tail(days) if days else df).dropna()
    st.caption("Return over period (%)")
    st.line_chart((df / df.iloc[0] - 1) * 100, height=280)


def render_details(analysis, key):
    if analysis.missing:
        st.caption(f"No data found for: {', '.join(analysis.missing)}")

    for stock in analysis.stocks:
        render_metrics(stock)
    render_chart(analysis.stocks, key)

    rows = {s.ticker: dict(fundamentals(s.info)) for s in analysis.stocks}
    if any(rows.values()):
        with st.expander("Fundamentals"):
            st.dataframe(pd.DataFrame(rows).fillna("N/A"), use_container_width=True)

    news = [(s.ticker, item) for s in analysis.stocks for item in s.news]
    if news:
        with st.expander(f"Recent news ({len(news)})"):
            for ticker, item in news:
                title = f"[{item['title']}]({item['url']})" if item["url"] else item["title"]
                st.markdown(f"**{title}**  \n`{ticker}` · {item['publisher']} · {item['published']}")
                if item["summary"]:
                    st.caption(item["summary"])


def chat_history():
    """Past turns in the plain-text form the prompts expect (errors are left out)."""
    history = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            history.append({"role": "user", "content": msg["content"]})
        elif not msg["analysis"].error:
            history.append({"role": "assistant", "content": msg["analysis"].answer})
        elif history:
            history.pop()  # drop the question that produced an error
    return history


st.title("📈 TradeMind AI")
st.caption(
    "Ask about any stock, compare up to 3, and ask follow-ups. "
    "Answers are grounded in live Yahoo Finance data. Not financial advice."
)

try:
    llm = load_llm()
except RuntimeError as e:
    st.error(str(e))
    st.stop()

warm_up_embeddings()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Try asking")
    examples = [
        "What's going on with NVIDIA stock right now?",
        "Compare TCS and Infosys",
        "Is Reliance overbought?",
        "How do Apple's valuation and growth look?",
        "Bitcoin price outlook",
    ]
    clicked = next((q for q in examples if st.button(q, use_container_width=True)), None)
    if st.button("Clear chat", type="secondary"):
        st.session_state.messages = []
        st.rerun()

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        elif msg["analysis"].error:
            st.warning(msg["analysis"].error)
        else:
            st.markdown(msg["analysis"].answer)
            render_details(msg["analysis"], key=i)

question = st.chat_input("e.g. Should I be worried about Tesla's recent drop?") or clicked

if question:
    history = chat_history()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Fetching market data..."):
                analysis = prepare(question, history, llm)
            if analysis.error:
                st.warning(analysis.error)
            else:
                st.write_stream(stream_answer(analysis, llm))
                render_details(analysis, key=len(st.session_state.messages))
        except Exception as e:
            st.session_state.messages.pop()
            st.error(f"Something went wrong: {e}")
            st.stop()

    st.session_state.messages.append({"role": "assistant", "analysis": analysis})
