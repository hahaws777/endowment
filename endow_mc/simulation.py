"""Vectorized risk-neutral Monte Carlo simulation for the guarantee."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import ModelParams


@dataclass(frozen=True)
class SimulationResult:
    """Summary statistics and path losses from a Monte Carlo run."""

    guarantee_value: float
    liability_pv: float
    standard_error: float
    standard_deviation: float
    cvar_95: float
    losses: np.ndarray


def _annual_expense(params: ModelParams, step: int) -> float:
    """Promised expense paid at t_i, for i starting at 1."""

    t_i = step * params.dt
    return params.e0_rate * np.exp(params.academic_inflation_rate * t_i) * params.dt


def simulate_losses(
    *,
    s0: float,
    paths: int,
    params: ModelParams | None = None,
    sigma: float | None = None,
    seed: int | None = 12345,
    batch_size: int | None = None,
) -> np.ndarray:
    """Simulate present-value guarantee losses path by path."""

    if paths <= 0:
        raise ValueError("paths must be positive.")
    if s0 < 0:
        raise ValueError("s0 must be non-negative.")

    base = params or ModelParams()
    if sigma is not None:
        base = ModelParams(**{**base.__dict__, "sigma": sigma})
    if base.jump_lambda != 0.0:
        raise NotImplementedError("The first implementation covers the lambda=0 GBM base case.")
    if base.reserve_investment != "risk_free":
        raise NotImplementedError("Only risk_free reserve investment is implemented.")

    batch_size = batch_size or min(paths, 100_000)
    rng = np.random.default_rng(seed)
    losses = np.empty(paths, dtype=np.float64)

    drift = (base.r - 0.5 * base.sigma**2) * base.dt
    vol = base.sigma * np.sqrt(base.dt)
    reserve_growth = np.exp(base.r * base.dt)

    out = 0
    while out < paths:
        n = min(batch_size, paths - out)
        s_begin = np.full(n, s0, dtype=np.float64)
        s = np.full(n, s0, dtype=np.float64)
        reserve = np.full(n, base.r0, dtype=np.float64)
        pv_loss = np.zeros(n, dtype=np.float64)

        for step in range(1, base.n_steps + 1):
            t_i = step * base.dt
            if base.sigma == 0.0:
                s_pre = s * np.exp(base.r * base.dt)
            else:
                z = rng.standard_normal(n)
                s_pre = s * np.exp(drift + vol * z)

            reserve_pre = reserve * reserve_growth
            s_target = s_begin * np.exp(base.inflation_rate * base.dt)
            reserve_cap = base.reserve_cap_rate * s_begin
            max_disbursement = base.fsp_rate * base.dt * s_begin
            expense = _annual_expense(base, step)

            # 1. Preserve real capital.
            shortfall = np.maximum(s_target - s_pre, 0.0)
            top_up = np.minimum(shortfall, reserve_pre)
            s_work = s_pre + top_up
            r_work = reserve_pre - top_up

            # 2. Compute disbursement capacity D_i. Real gain funds D_i first,
            # reserve second. D_i may exceed the promised cash flow E_i.
            real_gain = np.maximum(s_work - s_target, 0.0)
            from_gain = np.minimum(real_gain, max_disbursement)
            from_reserve = np.minimum(r_work, max_disbursement - from_gain)
            disbursement = from_gain + from_reserve
            guarantee_cashflow = np.maximum(expense - disbursement, 0.0)

            s_work = s_work - from_gain
            r_work = r_work - from_reserve

            # 3. Retain excess D_i over E_i, reserve first and then capital.
            excess_disbursement = np.maximum(disbursement - expense, 0.0)
            reserve_room = np.maximum(reserve_cap - r_work, 0.0)
            reserve_deposit = np.minimum(reserve_room, excess_disbursement)
            r_work = r_work + reserve_deposit
            s_work = s_work + (excess_disbursement - reserve_deposit)

            # 4. Retain real return above the spending cap, again reserve first.
            remaining_real_return = np.maximum(s_work - s_target, 0.0)
            reserve_room = np.maximum(reserve_cap - r_work, 0.0)
            reserve_deposit = np.minimum(reserve_room, remaining_real_return)
            s_work = s_work - reserve_deposit
            r_work = r_work + reserve_deposit

            pv_loss += np.exp(-base.r * t_i) * guarantee_cashflow
            s_begin = s_work
            s = s_work
            reserve = r_work

        losses[out : out + n] = pv_loss
        out += n

    return losses


def summarize_losses(losses: np.ndarray) -> SimulationResult:
    """Convert path losses into the guarantor-perspective value and risk stats."""

    liability_pv = float(np.mean(losses))
    standard_deviation = float(np.std(losses, ddof=1)) if losses.size > 1 else 0.0
    standard_error = standard_deviation / float(np.sqrt(losses.size))
    threshold = float(np.quantile(losses, 0.95))
    cvar_95 = float(np.mean(losses[losses >= threshold]))
    return SimulationResult(
        guarantee_value=-liability_pv,
        liability_pv=liability_pv,
        standard_error=standard_error,
        standard_deviation=standard_deviation,
        cvar_95=cvar_95,
        losses=losses,
    )


def simulate_guarantee_value(
    *,
    s0: float,
    paths: int,
    params: ModelParams | None = None,
    sigma: float | None = None,
    seed: int | None = 12345,
    batch_size: int | None = None,
) -> SimulationResult:
    """Run Monte Carlo and return valuation summary statistics."""

    losses = simulate_losses(
        s0=s0,
        paths=paths,
        params=params,
        sigma=sigma,
        seed=seed,
        batch_size=batch_size,
    )
    return summarize_losses(losses)
