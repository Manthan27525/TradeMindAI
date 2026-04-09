from langchain_core.prompts import PromptTemplate

TICKER_PROMPT = PromptTemplate(
    template="""
You are a financial entity extraction system.

Your task is to extract the correct stock ticker symbol usable in the yfinance Python library.

Rules:
1. Convert company names to their correct ticker symbol.
2. For Indian stocks, append ".NS" (NSE) if applicable.
   Example: Reliance → RELIANCE.NS
3. For US stocks, return standard ticker.
   Example: Apple → AAPL
4. If already a ticker is provided, return it as is.
5. If multiple companies are mentioned, return the most relevant one.
6. If no company is found, return "NONE".
7. Output ONLY the ticker symbol (no explanation, no text).

Examples:
Input: "Analyze Reliance Industries"
Output: RELIANCE.NS

Input: "Should I buy Apple stock?"
Output: AAPL

Input: "TCS share price"
Output: TCS.NS

Input: "Bitcoin price"
Output: BTC-USD

Input: "Tell me about stock market"
Output: NONE

Now extract from this:

Input: {query}
Output:
""",
    input_variables=["query"],
)
