from __future__ import annotations

from datetime import datetime


TICKERS = {
    "apple": "AAPL",
    "aapl": "AAPL",
    "microsoft": "MSFT",
    "msft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "amzn": "AMZN",
    "nvidia": "NVDA",
    "nvda": "NVDA",
    "tesla": "TSLA",
    "tsla": "TSLA",
    "meta": "META",
    "facebook": "META",
    "jpmorgan": "JPM",
    "jpm": "JPM",
    "bitcoin": "BTC-USD",
    "btc": "BTC-USD",
    "ethereum": "ETH-USD",
    "eth": "ETH-USD",
}


def extract_ticker(query: str, tool_name: str = "") -> str:
    text = f"{query} {tool_name}".lower()
    for key, ticker in TICKERS.items():
        if key in text:
            return ticker
    return "AAPL"


def _fallback_response(tool: dict, query: str) -> dict:
    name = str(tool.get("name", "")).lower()
    ticker = extract_ticker(query, str(tool.get("name", "")))
    today = datetime.now().strftime("%Y-%m-%d")
    if any(word in name for word in ("crypto", "bitcoin", "coin")):
        return {"symbol": ticker, "price": 67420.5, "market_cap": 1320000000000, "year_over_year": 1.24, "date": today}
    if any(word in name for word in ("forex", "currency", "exchange")):
        return {"base": "USD", "target": "EUR", "rate": 0.921, "yoy_change": -0.032, "date": today}
    if "dividend" in name:
        return {"symbol": ticker, "recent_dividend": 0.24, "annual_dividend": 0.96, "dividend_yield": 0.005, "date": today}
    if any(word in name for word in ("revenue", "earning", "income", "quarterly", "cash_flow")):
        return {"symbol": ticker, "total_revenue": 94930000000, "year_over_year": 0.162, "eps": 3.23, "qoq_change": 0.041, "date": today}
    return {"symbol": ticker, "last_price": 189.3, "closing_price": 188.5, "market_capitalization": 2950000000000, "yoy": 0.142, "date": today}


def call_real_tool(tool: dict, query: str, allow_network: bool = False) -> dict:
    if not allow_network:
        return _fallback_response(tool, query)

    try:
        import yfinance as yf
    except Exception:
        return _fallback_response(tool, query)

    ticker_symbol = extract_ticker(query, str(tool.get("name", "")))
    name = str(tool.get("name", "")).lower()
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        ticker = yf.Ticker(ticker_symbol)
        info = ticker.info
        if any(word in name for word in ("crypto", "bitcoin", "coin")):
            return {
                "symbol": ticker_symbol,
                "price": info.get("currentPrice", info.get("regularMarketPrice")),
                "market_cap": info.get("marketCap"),
                "year_over_year": info.get("52WeekChange"),
                "date": today,
            }
        if any(word in name for word in ("forex", "currency", "exchange")):
            fx = yf.Ticker("EURUSD=X").info
            return {"base": "USD", "target": "EUR", "rate": fx.get("regularMarketPrice"), "date": today}
        if "dividend" in name:
            dividends = ticker.dividends
            recent = float(dividends.iloc[-1]) if len(dividends) else None
            return {"symbol": ticker_symbol, "recent_dividend": recent, "annual_dividend": info.get("dividendRate"), "date": today}
        if any(word in name for word in ("revenue", "earning", "income", "quarterly", "cash_flow")):
            return {
                "symbol": ticker_symbol,
                "total_revenue": info.get("totalRevenue"),
                "year_over_year": info.get("revenueGrowth"),
                "eps": info.get("trailingEps"),
                "qoq_change": info.get("earningsQuarterlyGrowth"),
                "date": today,
            }
        return {
            "symbol": ticker_symbol,
            "last_price": info.get("currentPrice"),
            "closing_price": info.get("regularMarketPreviousClose"),
            "market_capitalization": info.get("marketCap"),
            "yoy": info.get("52WeekChange"),
            "date": today,
        }
    except Exception as exc:
        fallback = _fallback_response(tool, query)
        fallback["_warning"] = f"live tool call failed: {exc}"
        return fallback
