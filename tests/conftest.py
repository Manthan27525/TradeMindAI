import numpy as np
import pandas as pd
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from app import model, utils, vectorstore
from app.utils import StockData


def make_history(days=300, start=100.0, step=0.5):
    index = pd.date_range("2025-01-01", periods=days, freq="B", tz="America/New_York", name="Date")
    close = start + np.arange(days) * step
    return pd.DataFrame(
        {"Open": close - 1, "High": close + 2, "Low": close - 2, "Close": close, "Volume": 1_000_000},
        index=index,
    )


def make_stock(ticker="AAPL", **kwargs):
    return StockData(
        ticker=ticker,
        history=make_history(**kwargs),
        news=[
            {
                "title": f"{ticker} launches new product",
                "summary": "Analysts expect strong demand.",
                "publisher": "Reuters",
                "published": "2026-09-25T10:00:00Z",
                "url": "https://example.com/news",
            }
        ],
        info={"longName": f"{ticker} Inc.", "currency": "USD", "trailingPE": 30.5, "profitMargins": 0.25},
    )


@pytest.fixture
def make_stock_data():
    return make_stock


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Never hit Yahoo Finance or download embedding models in tests."""
    utils._cache.clear()
    monkeypatch.setattr(vectorstore, "get_embeddings", lambda: DeterministicFakeEmbedding(size=32))
    monkeypatch.setattr(model, "fetch_stock_data", lambda ticker: make_stock(ticker))
