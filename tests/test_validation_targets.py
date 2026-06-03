from math import exp

from endow_mc.params import ModelParams
from endow_mc.simulation import simulate_guarantee_value


def real_annuity_pv(params: ModelParams) -> float:
    return sum(
        exp(-params.r * i * params.dt)
        * params.e0_rate
        * exp(params.academic_inflation_rate * i * params.dt)
        * params.dt
        for i in range(1, params.n_steps + 1)
    )


def test_s0_zero_matches_negative_annuity_value():
    params = ModelParams()
    result = simulate_guarantee_value(s0=0.0, paths=1_000, params=params, seed=7)

    assert abs(result.guarantee_value + real_annuity_pv(params)) < 1e-10


def test_s0_100_base_case_smoke_target_with_mc_tolerance():
    result = simulate_guarantee_value(s0=100.0, paths=25_000, sigma=0.10, seed=12345)

    assert abs(result.guarantee_value - (-38.89)) < 1.50
