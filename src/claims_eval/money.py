"""
Deterministic Monetary Arithmetic & Actuarial Calculation Engine
Enforces integer-cent arithmetic to eliminate IEEE 754 floating-point inaccuracies.
"""

from typing import Union, Dict, Any

def parse_dollar_to_cents(amount: Union[float, int, str]) -> int:
    """
    Converts standard currency representations to exact integer cents.
    Raises ValueError on negative amounts or invalid formats.
    """
    if isinstance(amount, (int, float)):
        if amount < 0:
            raise ValueError(f"Monetary amount cannot be negative: {amount}")
        return int(round(float(amount) * 100))
    
    cleaned = str(amount).replace("$", "").replace(",", "").strip()
    try:
        val = float(cleaned)
    except ValueError as e:
        raise ValueError(f"Invalid monetary format '{amount}': {e}")
        
    if val < 0:
        raise ValueError(f"Monetary amount cannot be negative: {amount}")
    return int(round(val * 100))


def format_cents_to_dollar(cents: int) -> str:
    """Formats integer cents to standard USD representation."""
    if cents < 0:
        raise ValueError(f"Cents cannot be negative: {cents}")
    dollars = cents / 100.0
    return f"${dollars:,.2f}"


def calculate_illustrative_payout_cents(
    loss_cents: int,
    deductible_cents: int,
    coverage_cap_cents: int = 5000000
) -> Dict[str, Any]:
    """
    Computes deterministic insurance payout using standard actuarial rules:
    illustrative_payout = min(max(loss_cents - deductible_cents, 0), coverage_cap_cents)
    
    All inputs and outputs are exact integer cents.
    """
    if loss_cents < 0:
        raise ValueError(f"Loss amount cannot be negative: {loss_cents}")
    if deductible_cents < 0:
        raise ValueError(f"Deductible cannot be negative: {deductible_cents}")
    if coverage_cap_cents < 0:
        raise ValueError(f"Coverage cap cannot be negative: {coverage_cap_cents}")

    loss_after_deductible = max(loss_cents - deductible_cents, 0)
    net_payout = min(loss_after_deductible, coverage_cap_cents)
    is_capped = loss_after_deductible > coverage_cap_cents

    return {
        "loss_cents": loss_cents,
        "deductible_cents": deductible_cents,
        "net_payout_cents": net_payout,
        "coverage_cap_cents": coverage_cap_cents,
        "is_capped": is_capped,
        "formatted_net_payout": format_cents_to_dollar(net_payout)
    }
