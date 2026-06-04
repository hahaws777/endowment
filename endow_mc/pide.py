"""Helpers for the optimal-switching figure.

The paper solves the Bermudan one-time switch problem with a full three-state
PIDE. For this reproduction package, the public interface is kept separate from
the Monte Carlo plotting helpers so the heavier solver can be refined without
changing the CLI. This module includes the deterministic B(S, tau) continuation
value that appears in equation (4.7).
"""

from __future__ import annotations

import numpy as np

from .params import ModelParams
from .simulation import _annual_expense, simulate_guarantee_value
from .spending_rule import apply_spending_rule


def risk_free_continuation_value(
    *,
    total_capital: float,
    params: ModelParams,
    start_step: int = 0,
) -> float:
    """Compute B(S, tau) from equation (4.7) by deterministic recursion.

    `start_step` is the number of annual valuation dates that have already
    occurred. The returned value is measured at that date and discounts only
    the remaining guarantee cash flows.
    """

    if total_capital < 0.0:
        raise ValueError("total_capital must be non-negative.")
    if not 0 <= start_step <= params.n_steps:
        raise ValueError("start_step must be between 0 and params.n_steps.")

    risk_free_params = ModelParams(
        **{
            **params.__dict__,
            "sigma": 0.0,
            "jump_lambda": 0.0,
            "reserve_investment": "risk_free",
            "measure": "risk_neutral",
        }
    )

    capital = float(total_capital)
    reserve = 0.0
    pv_loss = 0.0
    for step in range(start_step + 1, risk_free_params.n_steps + 1):
        local_step = step - start_step
        capital_pre = capital * np.exp(risk_free_params.r * risk_free_params.dt)
        reserve_pre = reserve * np.exp(risk_free_params.r * risk_free_params.dt)
        result = apply_spending_rule(
            s_begin=capital,
            s_pre=capital_pre,
            r_pre=reserve_pre,
            expense=_annual_expense(risk_free_params, step),
            fsp_rate=risk_free_params.fsp_rate,
            reserve_cap_rate=risk_free_params.reserve_cap_rate,
            inflation_rate=risk_free_params.inflation_rate,
            dt=risk_free_params.dt,
            policy=risk_free_params.spending_policy,
        )
        pv_loss += np.exp(-risk_free_params.r * local_step * risk_free_params.dt) * (
            result.guarantee_cashflow
        )
        capital = result.s_after
        reserve = result.r_after

    return -float(pv_loss)


def risk_free_guarantee_value(s0: float, params: ModelParams) -> float:
    """Value when all capital is invested in the risk-free asset."""

    return risk_free_continuation_value(total_capital=s0, params=params, start_step=0)


def optimal_switch_curve(
    *,
    s0_grid: np.ndarray,
    sigma: float,
    paths: int,
    seed: int = 12345,
    params: ModelParams | None = None,
) -> np.ndarray:
    """Approximate the Figure 5.4 optimal one-time switch curve.

    Values are guarantor-perspective values, so the optimal academic-unit
    choice is the larger value between risky continuation and risk-free
    investment. This preserves the valuation-date comparison in equation (4.7)
    at inception on the displayed grid.
    """

    base = params or ModelParams()
    values = []
    for i, s0 in enumerate(s0_grid):
        risky_params = ModelParams(**{**base.__dict__, "sigma": sigma})
        risky = simulate_guarantee_value(
            s0=float(s0),
            paths=paths,
            params=risky_params,
            seed=seed + i,
        ).guarantee_value
        risk_free = risk_free_guarantee_value(float(s0), risky_params)
        values.append(max(risky, risk_free))
    return np.asarray(values, dtype=np.float64)
