"""Vectorized Monte Carlo simulation for the endowment guarantee."""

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
    terminal_capital_mean: float | None = None
    terminal_capital_std: float | None = None
    terminal_capitals: np.ndarray | None = None
    probability_shortfall: float | None = None
    expected_total_shortfall: float | None = None
    total_shortfall_cvar_95: float | None = None
    terminal_reserve_mean: float | None = None
    terminal_reserve_std: float | None = None
    average_annual_spending: float | None = None
    annual_spending_std: float | None = None


@dataclass(frozen=True)
class PolicySimulationPaths:
    """Path-level outputs needed for policy guarantee summaries."""

    discounted_losses: np.ndarray
    total_shortfalls: np.ndarray
    terminal_capitals: np.ndarray
    terminal_reserves: np.ndarray
    spending_sum: float
    spending_sumsq: float
    spending_count: int


@dataclass(frozen=True)
class PathTrace:
    """One simulated path, useful for reproducing Figure 5.8-style diagnostics."""

    time: np.ndarray
    s_pre: np.ndarray
    s_target: np.ndarray
    s_after: np.ndarray
    reserve_pre: np.ndarray
    reserve_after: np.ndarray
    guarantee_cashflow: np.ndarray
    expense: np.ndarray


def _annual_expense(params: ModelParams, step: int) -> float:
    """Promised expense paid at t_i, for i starting at 1."""

    t_i = step * params.dt
    return params.e0_rate * np.exp(params.academic_inflation_rate * t_i) * params.dt


def compute_promised_spending(
    *,
    params: ModelParams,
    step: int,
    prior_spending: float | np.ndarray,
    prior_capital: float | np.ndarray,
    s0: float | None = None,
    reserve_pre: float | np.ndarray | None = None,
) -> float | np.ndarray:
    """Compute promised spending for one annual step.

    Supports five spending modes:
      - ``fixed``: deterministic annuity with academic-inflation growth.
      - ``yale_smoothing``: smoothed spending with collars.
      - ``percent_of_capital``: constant fraction of beginning-of-period capital.
      - ``hybrid``: floor (percent of s0, grown at inflation) plus percent-of-capital.
      - ``reserve_dual``: high rate when reserve >= threshold * capital, else low rate.
    """

    import numpy as np

    if params.spending_mode == "fixed":
        fixed = _annual_expense(params, step)
        if isinstance(prior_capital, np.ndarray):
            return np.full_like(prior_capital, fixed, dtype=np.float64)
        return fixed

    if params.spending_mode == "percent_of_capital":
        return params.percent_spending_rate * prior_capital

    if params.spending_mode == "hybrid":
        _s0 = s0 if s0 is not None else 100.0
        t_i = step * params.dt
        floor = params.hybrid_floor_rate * _s0 * np.exp(params.inflation_rate * t_i)
        variable = params.percent_spending_rate * prior_capital
        if isinstance(prior_capital, np.ndarray):
            floor_arr = np.full_like(prior_capital, floor, dtype=np.float64)
            return np.maximum(floor_arr, variable)
        return max(floor, variable)

    if params.spending_mode == "reserve_dual":
        _rp = reserve_pre
        if _rp is None:
            _rp = np.zeros_like(prior_capital) if isinstance(prior_capital, np.ndarray) else 0.0
        if isinstance(prior_capital, np.ndarray):
            _rp_arr = _rp if isinstance(_rp, np.ndarray) else np.full_like(prior_capital, _rp)
            high = params.high_spend_rate * prior_capital
            low = params.low_spend_rate * prior_capital
            return np.where(_rp_arr >= params.reserve_threshold * prior_capital, high, low)
        if _rp >= params.reserve_threshold * prior_capital:
            return params.high_spend_rate * prior_capital
        return params.low_spend_rate * prior_capital

    # yale_smoothing
    raw = (
        params.yale_rho * prior_spending
        + (1.0 - params.yale_rho) * params.yale_spending_rate * prior_capital
    )
    if params.yale_lower_collar is not None:
        raw = np.maximum(params.yale_lower_collar * prior_capital, raw)
    if params.yale_upper_collar is not None:
        raw = np.minimum(params.yale_upper_collar * prior_capital, raw)
    return raw


def _replace_params(params: ModelParams, **overrides) -> ModelParams:
    values = {**params.__dict__, **overrides}
    return ModelParams(**values)


def _asset_return_multipliers(
    *,
    rng: np.random.Generator,
    n: int,
    params: ModelParams,
) -> np.ndarray:
    """Generate exact one-period risky return multipliers."""

    drift = (params.path_drift - 0.5 * params.sigma**2) * params.dt
    vol = params.sigma * np.sqrt(params.dt)
    if params.sigma == 0.0:
        multipliers = np.full(n, np.exp(params.path_drift * params.dt), dtype=np.float64)
    else:
        multipliers = np.exp(drift + vol * rng.standard_normal(n))

    if params.jump_lambda > 0.0:
        counts = rng.poisson(params.jump_lambda * params.dt, size=n)
        has_jump = counts > 0
        if np.any(has_jump):
            active_counts = counts[has_jump]
            if params.jump_model == "lognormal":
                jump_log = (
                    active_counts * params.jump_mu
                    + np.sqrt(active_counts) * params.jump_gamma * rng.standard_normal(np.sum(has_jump))
                )
            else:
                jump_log = np.empty(np.sum(has_jump), dtype=np.float64)
                for jump_count in np.unique(active_counts):
                    rows = active_counts == jump_count
                    shape = (np.sum(rows), int(jump_count))
                    up_jump = rng.random(shape) < params.double_exp_p_up
                    upward = rng.exponential(
                        scale=1.0 / params.double_exp_eta_up,
                        size=shape,
                    )
                    downward = rng.exponential(
                        scale=1.0 / params.double_exp_eta_down,
                        size=shape,
                    )
                    jump_log[rows] = np.sum(np.where(up_jump, upward, -downward), axis=1)
            multipliers[has_jump] *= np.exp(jump_log)
    return multipliers


def _apply_spending_rule_vectorized(
    *,
    s_begin: np.ndarray,
    s_pre: np.ndarray,
    reserve_pre: np.ndarray,
    expense: float,
    params: ModelParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized form of the annual spending rule."""

    s_target = s_begin * np.exp(params.inflation_rate * params.dt)
    reserve_cap = params.reserve_cap_rate * s_begin
    max_disbursement = params.fsp_rate * params.dt * s_begin

    s_work = s_pre.copy()
    r_work = reserve_pre.copy()

    if params.spending_policy == "no_spend_underwater":
        underwater = s_pre < s_target
    else:
        underwater = np.zeros_like(s_pre, dtype=bool)

    if params.spending_policy == "preserve_capital":
        shortfall = np.maximum(s_target - s_pre, 0.0)
        reserve_buffer = params.reserve_buffer_years * expense
        available_for_top_up = np.maximum(r_work - reserve_buffer, 0.0)
        top_up = np.minimum(shortfall, available_for_top_up)
        s_work = s_work + top_up
        r_work = r_work - top_up

    real_gain = np.maximum(s_work - s_target, 0.0)
    from_gain = np.minimum(real_gain, max_disbursement)
    from_reserve = np.minimum(r_work, np.maximum(max_disbursement - from_gain, 0.0))
    disbursement = from_gain + from_reserve
    guarantee_cashflow = np.maximum(expense - disbursement, 0.0)

    if np.any(underwater):
        from_gain = np.where(underwater, 0.0, from_gain)
        from_reserve = np.where(underwater, 0.0, from_reserve)
        disbursement = np.where(underwater, 0.0, disbursement)
        guarantee_cashflow = np.where(underwater, expense, guarantee_cashflow)

    s_work = s_work - from_gain
    r_work = r_work - from_reserve

    excess_disbursement = np.maximum(disbursement - expense, 0.0)
    reserve_room = np.maximum(reserve_cap - r_work, 0.0)
    reserve_deposit = np.minimum(reserve_room, excess_disbursement)
    r_work = r_work + reserve_deposit
    s_work = s_work + (excess_disbursement - reserve_deposit)

    remaining_real_return = np.maximum(s_work - s_target, 0.0)
    reserve_room = np.maximum(reserve_cap - r_work, 0.0)
    reserve_deposit = np.minimum(reserve_room, remaining_real_return)
    s_work = s_work - reserve_deposit
    r_work = r_work + reserve_deposit

    return s_work, r_work, guarantee_cashflow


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

    losses, _ = simulate_loss_and_terminal_capital(
        s0=s0,
        paths=paths,
        params=params,
        sigma=sigma,
        seed=seed,
        batch_size=batch_size,
    )
    return losses


def simulate_endowment_policy(
    *,
    s0: float,
    paths: int,
    params: ModelParams | None = None,
    sigma: float | None = None,
    initial_reserve_fraction: float = 0.0,
    seed: int | None = 12345,
    batch_size: int | None = None,
) -> PolicySimulationPaths:
    """Simulate endowment capital, reserve, spending, and guarantee shortfalls."""

    if paths <= 0:
        raise ValueError("paths must be positive.")
    if s0 < 0:
        raise ValueError("s0 must be non-negative.")
    if not 0.0 <= initial_reserve_fraction <= 1.0:
        raise ValueError("initial_reserve_fraction must be between 0 and 1.")

    base = params or ModelParams()
    if sigma is not None:
        base = _replace_params(base, sigma=sigma)
    base.validate()

    batch_size = batch_size or min(paths, 100_000)
    rng = np.random.default_rng(seed)
    losses = np.empty(paths, dtype=np.float64)
    total_shortfalls = np.empty(paths, dtype=np.float64)
    terminal_capitals = np.empty(paths, dtype=np.float64)
    terminal_reserves = np.empty(paths, dtype=np.float64)
    spending_sum = 0.0
    spending_sumsq = 0.0
    spending_count = 0
    reserve_growth = np.exp(base.r * base.dt)

    out = 0
    while out < paths:
        n = min(batch_size, paths - out)
        reserve0 = s0 * initial_reserve_fraction + base.r0
        capital0 = s0 * (1.0 - initial_reserve_fraction)
        s_begin = np.full(n, capital0, dtype=np.float64)
        s = np.full(n, capital0, dtype=np.float64)
        reserve = np.full(n, reserve0, dtype=np.float64)
        pv_loss = np.zeros(n, dtype=np.float64)
        total_shortfall = np.zeros(n, dtype=np.float64)
        prior_spending = np.full(n, base.e0_rate, dtype=np.float64)

        for step in range(1, base.n_steps + 1):
            t_i = step * base.dt
            risky_multiplier = _asset_return_multipliers(rng=rng, n=n, params=base)
            s_pre = s * risky_multiplier

            if base.reserve_investment == "risky":
                reserve_pre = reserve * risky_multiplier
            else:
                reserve_pre = reserve * reserve_growth
            expense = compute_promised_spending(
                params=base,
                step=step,
                prior_spending=prior_spending,
                prior_capital=s_begin,
                s0=s0,
                reserve_pre=reserve_pre,
            )
            spending_sum += float(np.sum(expense))
            spending_sumsq += float(np.sum(expense * expense))
            spending_count += n

            s_work, r_work, guarantee_cashflow = _apply_spending_rule_vectorized(
                s_begin=s_begin,
                s_pre=s_pre,
                reserve_pre=reserve_pre,
                expense=expense,
                params=base,
            )

            pv_loss += np.exp(-base.r * t_i) * guarantee_cashflow
            total_shortfall += guarantee_cashflow
            prior_spending = expense
            s_begin = s_work
            s = s_work
            reserve = r_work

        losses[out : out + n] = pv_loss
        total_shortfalls[out : out + n] = total_shortfall
        terminal_capitals[out : out + n] = s
        terminal_reserves[out : out + n] = reserve
        out += n

    return PolicySimulationPaths(
        discounted_losses=losses,
        total_shortfalls=total_shortfalls,
        terminal_capitals=terminal_capitals,
        terminal_reserves=terminal_reserves,
        spending_sum=spending_sum,
        spending_sumsq=spending_sumsq,
        spending_count=spending_count,
    )


def simulate_loss_and_terminal_capital(
    *,
    s0: float,
    paths: int,
    params: ModelParams | None = None,
    sigma: float | None = None,
    initial_reserve_fraction: float = 0.0,
    seed: int | None = 12345,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate present-value guarantee losses and terminal capital."""

    policy_paths = simulate_endowment_policy(
        s0=s0,
        paths=paths,
        params=params,
        sigma=sigma,
        initial_reserve_fraction=initial_reserve_fraction,
        seed=seed,
        batch_size=batch_size,
    )
    return policy_paths.discounted_losses, policy_paths.terminal_capitals


def summarize_losses(
    losses: np.ndarray,
    terminal_capitals: np.ndarray | None = None,
) -> SimulationResult:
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
        terminal_capital_mean=(
            float(np.mean(terminal_capitals)) if terminal_capitals is not None else None
        ),
        terminal_capital_std=(
            float(np.std(terminal_capitals, ddof=1))
            if terminal_capitals is not None and terminal_capitals.size > 1
            else None
        ),
        terminal_capitals=terminal_capitals,
    )


def summarize_guarantee_metrics(policy_paths: PolicySimulationPaths) -> SimulationResult:
    """Summarize path-level policy outputs into guarantee metrics."""

    discounted_losses = policy_paths.discounted_losses
    total_shortfalls = policy_paths.total_shortfalls
    terminal_capitals = policy_paths.terminal_capitals
    terminal_reserves = policy_paths.terminal_reserves
    liability_pv = float(np.mean(discounted_losses))
    standard_deviation = float(np.std(discounted_losses, ddof=1)) if discounted_losses.size > 1 else 0.0
    standard_error = standard_deviation / float(np.sqrt(discounted_losses.size))
    pv_threshold = float(np.quantile(discounted_losses, 0.95))
    total_threshold = float(np.quantile(total_shortfalls, 0.95))
    spending_mean = policy_paths.spending_sum / policy_paths.spending_count
    spending_variance = max(
        policy_paths.spending_sumsq / policy_paths.spending_count - spending_mean**2,
        0.0,
    )
    return SimulationResult(
        guarantee_value=-liability_pv,
        liability_pv=liability_pv,
        standard_error=standard_error,
        standard_deviation=standard_deviation,
        cvar_95=float(np.mean(discounted_losses[discounted_losses >= pv_threshold])),
        losses=discounted_losses,
        terminal_capital_mean=float(np.mean(terminal_capitals)),
        terminal_capital_std=(
            float(np.std(terminal_capitals, ddof=1)) if terminal_capitals.size > 1 else 0.0
        ),
        terminal_capitals=terminal_capitals,
        probability_shortfall=float(np.mean(total_shortfalls > 0.0)),
        expected_total_shortfall=float(np.mean(total_shortfalls)),
        total_shortfall_cvar_95=float(np.mean(total_shortfalls[total_shortfalls >= total_threshold])),
        terminal_reserve_mean=float(np.mean(terminal_reserves)),
        terminal_reserve_std=(
            float(np.std(terminal_reserves, ddof=1)) if terminal_reserves.size > 1 else 0.0
        ),
        average_annual_spending=float(spending_mean),
        annual_spending_std=float(np.sqrt(spending_variance)),
    )


def simulate_guarantee_value(
    *,
    s0: float,
    paths: int,
    params: ModelParams | None = None,
    sigma: float | None = None,
    initial_reserve_fraction: float = 0.0,
    seed: int | None = 12345,
    batch_size: int | None = None,
) -> SimulationResult:
    """Run Monte Carlo and return valuation summary statistics."""

    policy_paths = simulate_endowment_policy(
        s0=s0,
        paths=paths,
        params=params,
        sigma=sigma,
        initial_reserve_fraction=initial_reserve_fraction,
        seed=seed,
        batch_size=batch_size,
    )
    return summarize_guarantee_metrics(policy_paths)


def simulate_path_trace(
    *,
    s0: float,
    params: ModelParams | None = None,
    seed: int | None = 12345,
) -> PathTrace:
    """Generate a single path trace for diagnostic figures."""

    base = params or ModelParams()
    base.validate()
    rng = np.random.default_rng(seed)
    reserve_growth = np.exp(base.r * base.dt)
    s_begin = np.array([s0], dtype=np.float64)
    s = np.array([s0], dtype=np.float64)
    reserve = np.array([base.r0], dtype=np.float64)
    prior_spending = np.array([base.e0_rate], dtype=np.float64)

    time = []
    s_pre_values = []
    s_target_values = []
    s_after_values = []
    reserve_pre_values = []
    reserve_after_values = []
    guarantee_values = []
    expense_values = []

    for step in range(1, base.n_steps + 1):
        risky_multiplier = _asset_return_multipliers(rng=rng, n=1, params=base)
        s_pre = s * risky_multiplier
        if base.reserve_investment == "risky":
            reserve_pre = reserve * risky_multiplier
        else:
            reserve_pre = reserve * reserve_growth
        expense = compute_promised_spending(
            params=base,
            step=step,
            prior_spending=prior_spending,
            prior_capital=s_begin,
            s0=s0,
            reserve_pre=reserve_pre,
        )
        s_target = s_begin * np.exp(base.inflation_rate * base.dt)
        s_after, reserve_after, guarantee = _apply_spending_rule_vectorized(
            s_begin=s_begin,
            s_pre=s_pre,
            reserve_pre=reserve_pre,
            expense=expense,
            params=base,
        )

        time.append(step * base.dt)
        s_pre_values.append(float(s_pre[0]))
        s_target_values.append(float(s_target[0]))
        s_after_values.append(float(s_after[0]))
        reserve_pre_values.append(float(reserve_pre[0]))
        reserve_after_values.append(float(reserve_after[0]))
        guarantee_values.append(float(guarantee[0]))
        expense_values.append(float(expense[0]))

        s_begin = s_after
        s = s_after
        reserve = reserve_after
        prior_spending = expense

    return PathTrace(
        time=np.asarray(time),
        s_pre=np.asarray(s_pre_values),
        s_target=np.asarray(s_target_values),
        s_after=np.asarray(s_after_values),
        reserve_pre=np.asarray(reserve_pre_values),
        reserve_after=np.asarray(reserve_after_values),
        guarantee_cashflow=np.asarray(guarantee_values),
        expense=np.asarray(expense_values),
    )
