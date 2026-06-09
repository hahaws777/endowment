from math import exp, isclose

from endow_mc.params import ModelParams
from endow_mc.pide import risk_free_continuation_value, risk_free_guarantee_value
from endow_mc.simulation import (
    _asset_return_multipliers,
    simulate_guarantee_value,
)


def test_real_world_drift_uses_market_price_of_risk():
    params = ModelParams(measure="real_world", sigma=0.30, market_price_of_risk=0.25)

    assert isclose(params.path_drift, params.r + 0.25 * 0.30)


def test_jump_lambda_zero_reduces_to_deterministic_gbm_when_sigma_zero():
    params = ModelParams(sigma=0.0, jump_lambda=0.0)

    multipliers = _asset_return_multipliers(
        rng=__import__("numpy").random.default_rng(7),
        n=5,
        params=params,
    )

    assert all(isclose(value, exp(params.r * params.dt)) for value in multipliers)


def test_double_exponential_jump_kappa_matches_closed_form():
    params = ModelParams(
        jump_model="double_exponential",
        double_exp_p_up=0.20,
        double_exp_eta_up=5.00,
        double_exp_eta_down=1.20,
    )

    expected = 0.20 * 5.00 / 4.00 + 0.80 * 1.20 / 2.20 - 1.0

    assert isclose(params.jump_kappa, expected)


def test_double_exponential_jump_model_runs_with_jumps():
    params = ModelParams(
        sigma=0.10,
        jump_lambda=0.10,
        jump_model="double_exponential",
    )

    result = simulate_guarantee_value(s0=100.0, paths=2_000, params=params, seed=41)

    assert result.liability_pv > 0.0
    assert result.standard_deviation > 0.0


def test_risky_reserve_changes_value_with_same_seed():
    risk_free = simulate_guarantee_value(
        s0=150.0,
        paths=2_000,
        params=ModelParams(sigma=0.30, reserve_investment="risk_free"),
        seed=11,
    )
    risky = simulate_guarantee_value(
        s0=150.0,
        paths=2_000,
        params=ModelParams(sigma=0.30, reserve_investment="risky"),
        seed=11,
    )

    assert abs(risk_free.guarantee_value - risky.guarantee_value) > 1e-6


def test_larger_reserve_cap_reduces_guarantee_magnitude_smoke():
    no_reserve = simulate_guarantee_value(
        s0=200.0,
        paths=5_000,
        params=ModelParams(reserve_cap_rate=0.0),
        seed=21,
    )
    base_reserve = simulate_guarantee_value(
        s0=200.0,
        paths=5_000,
        params=ModelParams(reserve_cap_rate=0.15),
        seed=21,
    )
    large_reserve = simulate_guarantee_value(
        s0=200.0,
        paths=5_000,
        params=ModelParams(reserve_cap_rate=0.30),
        seed=21,
    )

    assert large_reserve.guarantee_value >= base_reserve.guarantee_value
    assert base_reserve.guarantee_value >= no_reserve.guarantee_value


def test_no_preserve_policy_moves_high_capital_value_toward_zero():
    preserving = simulate_guarantee_value(
        s0=250.0,
        paths=5_000,
        params=ModelParams(spending_policy="preserve_capital"),
        seed=31,
    )
    not_preserving = simulate_guarantee_value(
        s0=250.0,
        paths=5_000,
        params=ModelParams(spending_policy="no_preserve_capital"),
        seed=31,
    )

    assert not_preserving.guarantee_value >= preserving.guarantee_value


def test_reserve_buffer_changes_preserving_value():
    no_buffer = simulate_guarantee_value(
        s0=150.0,
        paths=5_000,
        params=ModelParams(spending_policy="preserve_capital", reserve_buffer_years=0.0),
        seed=51,
    )
    one_year_buffer = simulate_guarantee_value(
        s0=150.0,
        paths=5_000,
        params=ModelParams(spending_policy="preserve_capital", reserve_buffer_years=1.0),
        seed=51,
    )

    assert abs(no_buffer.guarantee_value - one_year_buffer.guarantee_value) > 1e-6


def test_risk_free_b_value_matches_sigma_zero_from_inception():
    params = ModelParams(sigma=0.10)
    b_value = risk_free_guarantee_value(100.0, params)
    deterministic_mc = simulate_guarantee_value(
        s0=100.0,
        paths=1,
        params=ModelParams(sigma=0.0),
        seed=1,
    )

    assert isclose(b_value, deterministic_mc.guarantee_value)


def test_risk_free_b_value_is_zero_at_maturity():
    params = ModelParams()

    value = risk_free_continuation_value(
        total_capital=100.0,
        params=params,
        start_step=params.n_steps,
    )

    assert isclose(value, 0.0)
