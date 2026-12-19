"""Cost-aware reward extension for Search-R1's search environment."""
from math import isfinite


def parse_search_call_cost(value: str) -> float:
    cost = float(value)
    if not isfinite(cost) or cost < 0:
        raise ValueError("SEARCH_CALL_COST must be a finite non-negative number")
    return cost


def cost_adjusted_score(answer_score: float, executed_calls: int, cost: float) -> float:
    return answer_score - cost * executed_calls
