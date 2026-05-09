from __future__ import annotations

from datetime import datetime
import re


FISCAL_YEAR_MAP = {
    "AAPL": {"name": "Apple", "fiscal_year_end_month": 9},
    "MSFT": {"name": "Microsoft", "fiscal_year_end_month": 6},
    "GOOG": {"name": "Google", "fiscal_year_end_month": 12},
    "GOOGL": {"name": "Google", "fiscal_year_end_month": 12},
    "AMZN": {"name": "Amazon", "fiscal_year_end_month": 12},
    "META": {"name": "Meta", "fiscal_year_end_month": 12},
    "TSLA": {"name": "Tesla", "fiscal_year_end_month": 12},
    "NVDA": {"name": "Nvidia", "fiscal_year_end_month": 1},
    "JPM": {"name": "JPMorgan", "fiscal_year_end_month": 12},
    "WMT": {"name": "Walmart", "fiscal_year_end_month": 1},
}


KEY_NORMALIZATION_MAP = {
    "yoy": "yoy_change",
    "yoy_change": "yoy_change",
    "year_over_year": "yoy_change",
    "annual_change": "yoy_change",
    "qoq": "qoq_change",
    "qoq_change": "qoq_change",
    "quarter_over_quarter": "qoq_change",
    "quarterly_change": "qoq_change",
    "rev": "revenue",
    "total_revenue": "revenue",
    "net_revenue": "revenue",
    "revenues": "revenue",
    "sales": "revenue",
    "eps": "earnings_per_share",
    "diluted_eps": "earnings_per_share",
    "last_price": "close_price",
    "closing_price": "close_price",
    "price": "close_price",
    "last": "close_price",
    "market_capitalization": "market_cap",
    "marketcap": "market_cap",
    "mkt_cap": "market_cap",
    "timestamp": "date",
    "fiscal_date": "date",
    "report_date": "date",
}


UNIT_PATTERNS = {
    "billions": "bn",
    "billion": "bn",
    "(billions)": "bn",
    "millions": "mn",
    "million": "mn",
    "(millions)": "mn",
    "thousands": "k",
    "thousand": "k",
    "percent": "pct",
    "percentage": "pct",
    "(%)": "pct",
}


DATE_PATTERNS = [
    r"\b(20\d{2})\b",
    r"\b(19\d{2})\b",
    r"(q[1-4]\s*20\d{2})",
    r"(fy\s*20\d{2})",
]


def normalize_key(key: str) -> str:
    cleaned = str(key).lower().strip().replace("-", "_").replace(" ", "_")
    return KEY_NORMALIZATION_MAP.get(cleaned, cleaned)


def detect_change_type(api_response: dict) -> str:
    keys = [str(key).lower() for key in api_response.keys()]
    has_yoy = any("yoy" in key or "year" in key or "annual" in key for key in keys)
    has_qoq = any("qoq" in key or "quarter" in key for key in keys)
    if has_yoy and has_qoq:
        return "both"
    if has_yoy:
        return "yoy"
    if has_qoq:
        return "qoq"
    return "unknown"


def detect_fiscal_year(ticker: str, date_str: str | None = None) -> dict:
    ticker = ticker.upper()
    info = FISCAL_YEAR_MAP.get(ticker)
    if not info:
        return {"ticker": ticker, "fiscal_year_end": "unknown", "is_calendar_year": True}
    month = info["fiscal_year_end_month"]
    result = {
        "ticker": ticker,
        "company": info["name"],
        "fiscal_year_end_month": month,
        "is_calendar_year": month == 12,
    }
    if date_str and month != 12:
        try:
            parsed = datetime.strptime(str(date_str)[:10], "%Y-%m-%d")
            result["fiscal_year_label"] = f"FY{parsed.year + 1 if parsed.month > month else parsed.year}"
        except ValueError:
            pass
    return result


def reconcile_schema(api_response: dict, ticker: str | None = None) -> dict:
    if not isinstance(api_response, dict):
        return {"error": "Input must be a dict", "original": api_response}
    normalized = {}
    change_summary = {}
    for raw_key, value in api_response.items():
        key = normalize_key(raw_key)
        if isinstance(value, dict):
            normalized[key] = reconcile_schema(value, ticker)
        elif isinstance(value, list):
            normalized[key] = [reconcile_schema(item, ticker) if isinstance(item, dict) else item for item in value]
        else:
            normalized[key] = value
        if key in {"yoy_change", "qoq_change"}:
            change_summary[key] = value
    meta = {"_reconciled": True, "_change_types_found": detect_change_type(api_response)}
    if ticker:
        meta["_fiscal_year_info"] = detect_fiscal_year(ticker, normalized.get("date"))
    if change_summary:
        meta["_change_summary"] = change_summary
    normalized["_meta"] = meta
    return normalized


def reconcile_tool_response(tool_name: str, raw_response: dict) -> dict:
    ticker = None
    upper = tool_name.upper()
    for candidate in FISCAL_YEAR_MAP:
        if candidate in upper:
            ticker = candidate
            break
    return reconcile_schema(raw_response, ticker=ticker)


def normalize_column_header(header: str) -> str:
    value = str(header).lower().strip()
    for pattern, replacement in UNIT_PATTERNS.items():
        value = value.replace(pattern, replacement)
    value = re.sub(r"[^\w\s]", "_", value)
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def detect_scale(headers: list) -> str:
    text = " ".join(str(header).lower() for header in headers)
    for pattern, unit in UNIT_PATTERNS.items():
        if pattern in text:
            return unit
    return "unknown"


def detect_date_columns(headers: list) -> list[int]:
    indices = []
    for idx, header in enumerate(headers):
        text = str(header).lower()
        if any(re.search(pattern, text) for pattern in DATE_PATTERNS):
            indices.append(idx)
    return indices


def reconcile_table(table: list, ticker: str | None = None) -> dict:
    if not table or len(table) < 2:
        return {"error": "empty table"}
    raw_headers = table[0]
    headers = [normalize_column_header(header) for header in raw_headers]
    date_indices = detect_date_columns(raw_headers)
    rows = {}
    for row in table[1:]:
        if not row:
            continue
        row_name = normalize_column_header(row[0])
        values = {}
        for idx, header in enumerate(headers[1:], start=1):
            if idx >= len(row):
                continue
            value = row[idx]
            if isinstance(value, str):
                clean = value.replace("$", "").replace(",", "").replace("%", "").strip()
                clean = clean.replace("(", "-").replace(")", "")
                try:
                    value = float(clean)
                except ValueError:
                    value = clean
            values[header] = value
        rows[row_name] = values
    return {
        "headers_original": raw_headers,
        "headers_normalized": headers,
        "scale_detected": detect_scale(raw_headers),
        "date_columns": [headers[idx] for idx in date_indices if idx < len(headers)],
        "rows": rows,
        "_meta": {
            "_reconciled": True,
            "_ticker": ticker,
            "_row_count": len(rows),
            "_col_count": len(headers),
        },
    }


def table_to_flat_reconciled(table: list, ticker: str | None = None) -> dict:
    reconciled = reconcile_table(table, ticker)
    if "error" in reconciled:
        return reconciled
    scale = reconciled.get("scale_detected", "unknown")
    suffix = f"_{scale}" if scale not in {"", "unknown"} else ""
    flat = {}
    for row_name, columns in reconciled.get("rows", {}).items():
        for column, value in columns.items():
            flat[f"{row_name}__{column}{suffix}"] = value
    flat["_scale"] = scale
    flat["_date_columns"] = reconciled.get("date_columns", [])
    return flat
