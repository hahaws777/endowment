"""Annual spending rule for the endowment guarantee.

The rule is written as a pure single-period function so the order of operations
is explicit and easy to test. The simulation module applies the same logic
vectorized over many paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp


@dataclass(frozen=True)
class SpendingRuleResult:
    """Output of one spending-rule application."""

    s_after: float
    r_after: float
    disbursement: float
    guarantee_cashflow: float
    real_gain_after_top_up: float
    reserve_used_for_top_up: float
    reserve_used_for_spending: float
    reserve_deposit: float
    capital_deposit: float


def apply_spending_rule(
    *,
    s_begin: float,
    s_pre: float,
    r_pre: float,
    expense: float,
    fsp_rate: float,
    reserve_cap_rate: float,
    inflation_rate: float,
    dt: float,
    policy: str = "preserve_capital",
) -> SpendingRuleResult:
    """Apply the paper's annual spending rule to one path and period."""

    if min(s_begin, s_pre, r_pre, expense) < 0:
        raise ValueError("Capital, reserve, and expense inputs must be non-negative.")
    if policy not in {"preserve_capital", "no_preserve_capital", "no_spend_underwater"}:
        raise ValueError("Unknown spending policy.")

    s_target = s_begin * exp(inflation_rate * dt)
    reserve_cap = reserve_cap_rate * s_begin
    max_disbursement = fsp_rate * dt * s_begin

    s_work = s_pre
    r_work = r_pre
    real_gain = s_pre - s_target

    if policy == "no_spend_underwater" and real_gain < 0.0:
        return SpendingRuleResult(
            s_after=s_work,
            r_after=r_work,
            disbursement=0.0,
            guarantee_cashflow=expense,
            real_gain_after_top_up=0.0,
            reserve_used_for_top_up=0.0,
            reserve_used_for_spending=0.0,
            reserve_deposit=0.0,
            capital_deposit=0.0,
        )

    reserve_used_for_top_up = 0.0
    if policy == "preserve_capital" and real_gain < 0.0:
        top_up = min(-real_gain, r_work)
        s_work += top_up
        r_work -= top_up
        reserve_used_for_top_up = top_up

    real_gain_after_top_up = max(0.0, s_work - s_target)

    # D_i is the spending-rule capacity up to Fsp*S_begin, not the amount
    # finally paid to beneficiaries. If D_i exceeds E_i, the excess is retained.
    from_real_gain = min(real_gain_after_top_up, max_disbursement)
    reserve_used_for_spending = min(r_work, max_disbursement - from_real_gain)
    disbursement = from_real_gain + reserve_used_for_spending
    guarantee_cashflow = max(0.0, expense - disbursement)

    s_work -= from_real_gain
    r_work -= reserve_used_for_spending

    # Retain D_i - E_i, first by restoring/filling reserve up to its cap and
    # then by leaving the rest in endowment capital. The disbursement amount has
    # already been removed from S/R, so this return adds back to balances.
    excess_disbursement = max(0.0, disbursement - expense)
    reserve_deposit = min(max(0.0, reserve_cap - r_work), excess_disbursement)
    r_work += reserve_deposit
    capital_deposit = excess_disbursement - reserve_deposit
    s_work += capital_deposit

    # Any positive real return above the spending cap also stays in the system,
    # reserve first and capital second. A reserve deposit here is a transfer out
    # of S; the capital portion is already in S.
    remaining_real_return = max(0.0, s_work - s_target)
    reserve_deposit_2 = min(max(0.0, reserve_cap - r_work), remaining_real_return)
    s_work -= reserve_deposit_2
    r_work += reserve_deposit_2
    reserve_deposit += reserve_deposit_2
    capital_deposit += remaining_real_return - reserve_deposit_2

    return SpendingRuleResult(
        s_after=s_work,
        r_after=r_work,
        disbursement=disbursement,
        guarantee_cashflow=guarantee_cashflow,
        real_gain_after_top_up=real_gain_after_top_up,
        reserve_used_for_top_up=reserve_used_for_top_up,
        reserve_used_for_spending=reserve_used_for_spending,
        reserve_deposit=reserve_deposit,
        capital_deposit=capital_deposit,
    )
