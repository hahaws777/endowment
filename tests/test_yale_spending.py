from math import isclose

import numpy as np

from endow_mc.params import ModelParams
from endow_mc.simulation import compute_promised_spending, simulate_guarantee_value


def test_yale_rho_zero_without_collar_equals_rate_times_prior_capital():
    params = ModelParams(
        spending_mode="yale_smoothing",
        yale_rho=0.0,
        yale_spending_rate=0.0525,
        yale_lower_collar=None,
        yale_upper_collar=None,
    )
    prior_capital = np.array([80.0, 100.0, 120.0])

    spending = compute_promised_spending(
        params=params,
        step=1,
        prior_spending=np.array([5.0, 5.0, 5.0]),
        prior_capital=prior_capital,
    )

    assert np.allclose(spending, 0.0525 * prior_capital)


def test_yale_collar_bounds_smoothed_spending():
    params = ModelParams(
        spending_mode="yale_smoothing",
        yale_rho=0.8,
        yale_spending_rate=0.0525,
        yale_lower_collar=0.04,
        yale_upper_collar=0.065,
    )

    spending = compute_promised_spending(
        params=params,
        step=1,
        prior_spending=np.array([1.0, 20.0]),
        prior_capital=np.array([100.0, 100.0]),
    )

    assert np.allclose(spending, np.array([4.0, 6.5]))


def test_high_rho_stays_close_to_prior_spending_without_collar():
    params = ModelParams(
        spending_mode="yale_smoothing",
        yale_rho=0.99,
        yale_spending_rate=0.0525,
        yale_lower_collar=None,
        yale_upper_collar=None,
    )

    spending = compute_promised_spending(
        params=params,
        step=1,
        prior_spending=5.0,
        prior_capital=200.0,
    )

    assert isclose(spending, 5.055)


def test_yale_simulation_is_reproducible_with_fixed_seed():
    params = ModelParams(spending_mode="yale_smoothing")

    first = simulate_guarantee_value(s0=100.0, paths=2_000, params=params, seed=91)
    second = simulate_guarantee_value(s0=100.0, paths=2_000, params=params, seed=91)

    assert isclose(first.liability_pv, second.liability_pv)
    assert isclose(first.probability_shortfall, second.probability_shortfall)
    assert isclose(first.average_annual_spending, second.average_annual_spending)
