from __future__ import annotations

from src.bfcl_execution import parse_function_calls, score_bfcl_ast
from src.router import SemanticRouter
from src.schema_reconciler import reconcile_schema, table_to_flat_reconciled


def test_router_lexical_candidate_ranking():
    router = SemanticRouter(prefer_embeddings=False)
    tools = [
        {"name": "stock_price", "description": "Get latest stock price"},
        {"name": "weather_forecast", "description": "Get city weather"},
    ]
    routed = router.route("Apple stock price", candidate_tools=tools)
    assert routed[0]["name"] == "stock_price"
    assert "_score" in routed[0]


def test_router_can_abstain_when_score_is_too_low():
    router = SemanticRouter(prefer_embeddings=False)
    tools = [
        {"name": "stock_price", "description": "Get latest stock price"},
        {"name": "weather_forecast", "description": "Get city weather"},
    ]
    assert router.route("write a poem", candidate_tools=tools, abstain_threshold=0.01) == []


def test_schema_reconciler_normalizes_financial_keys():
    result = reconcile_schema({"total_revenue": 10, "year_over_year": 0.2, "market_capitalization": 100}, ticker="AAPL")
    assert result["revenue"] == 10
    assert result["yoy_change"] == 0.2
    assert result["market_cap"] == 100
    assert result["_meta"]["_fiscal_year_info"]["ticker"] == "AAPL"


def test_table_reconciler_detects_scale():
    table = [["", "amount ( in millions )"], ["2015 revenue", "$ 5,829"]]
    flat = table_to_flat_reconciled(table)
    assert flat["_scale"] == "mn"
    assert flat["2015_revenue__amount_in_mn_mn"] == 5829.0


def test_bfcl_parse_function_calls():
    calls, error = parse_function_calls('{"calls":[{"name":"math.factorial","arguments":{"number":5}}]}')
    assert error is None
    assert calls == [{"math.factorial": {"number": 5}}]


def test_bfcl_ast_score_checks_arguments():
    functions = [
        {
            "name": "math.factorial",
            "parameters": {
                "properties": {"number": {"type": "integer"}},
                "required": ["number"],
            },
        }
    ]
    possible = [{"math.factorial": {"number": [5]}}]
    assert score_bfcl_ast(functions, [{"math.factorial": {"number": 5}}], possible, "simple")["valid"]
    assert not score_bfcl_ast(functions, [{"math.factorial": {"number": 4}}], possible, "simple")["valid"]
