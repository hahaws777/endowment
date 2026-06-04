from math import exp, isclose

from endow_mc.spending_rule import apply_spending_rule


def test_negative_real_gain_reserve_insufficient():
    result = apply_spending_rule(
        s_begin=100.0,
        s_pre=95.0,
        r_pre=2.0,
        expense=5.0,
        fsp_rate=0.05,
        reserve_cap_rate=0.15,
        inflation_rate=0.02,
        dt=1.0,
    )

    assert isclose(result.s_after, 97.0)
    assert isclose(result.r_after, 0.0)
    assert isclose(result.disbursement, 0.0)
    assert result.guarantee_cashflow > 4.99


def test_negative_real_gain_reserve_sufficient_then_spending_shortfall():
    result = apply_spending_rule(
        s_begin=100.0,
        s_pre=100.0,
        r_pre=10.0,
        expense=5.0,
        fsp_rate=0.05,
        reserve_cap_rate=0.15,
        inflation_rate=0.02,
        dt=1.0,
    )

    top_up = 100.0 * exp(0.02) - 100.0
    assert isclose(result.reserve_used_for_top_up, top_up)
    assert isclose(result.disbursement, 5.0)
    assert isclose(result.guarantee_cashflow, 0.0)


def test_positive_real_gain_smaller_than_promised_cash_flow():
    result = apply_spending_rule(
        s_begin=100.0,
        s_pre=104.0,
        r_pre=0.0,
        expense=5.0,
        fsp_rate=0.05,
        reserve_cap_rate=0.15,
        inflation_rate=0.02,
        dt=1.0,
    )

    real_gain = 104.0 - 100.0 * exp(0.02)
    assert isclose(result.disbursement, real_gain)
    assert isclose(result.guarantee_cashflow, 5.0 - real_gain)


def test_positive_real_gain_larger_than_max_disbursement():
    result = apply_spending_rule(
        s_begin=100.0,
        s_pre=125.0,
        r_pre=0.0,
        expense=8.0,
        fsp_rate=0.05,
        reserve_cap_rate=0.15,
        inflation_rate=0.02,
        dt=1.0,
    )

    assert isclose(result.disbursement, 5.0)
    assert isclose(result.guarantee_cashflow, 3.0)
    assert result.reserve_deposit > 0.0


def test_disbursement_capacity_excess_returned_to_reserve_and_capital():
    result = apply_spending_rule(
        s_begin=100.0,
        s_pre=125.0,
        r_pre=14.0,
        expense=3.0,
        fsp_rate=0.05,
        reserve_cap_rate=0.15,
        inflation_rate=0.02,
        dt=1.0,
    )

    assert isclose(result.disbursement, 5.0)
    assert isclose(result.guarantee_cashflow, 0.0)
    assert isclose(result.r_after, 15.0)
    assert result.capital_deposit > 0.0


def test_reserve_cap_is_binding():
    result = apply_spending_rule(
        s_begin=100.0,
        s_pre=150.0,
        r_pre=15.0,
        expense=5.0,
        fsp_rate=0.05,
        reserve_cap_rate=0.15,
        inflation_rate=0.02,
        dt=1.0,
    )

    assert isclose(result.r_after, 15.0)
    assert result.capital_deposit > 0.0


def test_no_preserve_capital_uses_reserve_for_spending_before_top_up():
    result = apply_spending_rule(
        s_begin=100.0,
        s_pre=100.0,
        r_pre=10.0,
        expense=5.0,
        fsp_rate=0.05,
        reserve_cap_rate=0.15,
        inflation_rate=0.02,
        dt=1.0,
        policy="no_preserve_capital",
    )

    assert isclose(result.reserve_used_for_top_up, 0.0)
    assert isclose(result.disbursement, 5.0)
    assert isclose(result.guarantee_cashflow, 0.0)


def test_no_spend_underwater_halts_rule_spending():
    result = apply_spending_rule(
        s_begin=100.0,
        s_pre=100.0,
        r_pre=10.0,
        expense=5.0,
        fsp_rate=0.05,
        reserve_cap_rate=0.15,
        inflation_rate=0.02,
        dt=1.0,
        policy="no_spend_underwater",
    )

    assert isclose(result.disbursement, 0.0)
    assert isclose(result.guarantee_cashflow, 5.0)
    assert isclose(result.r_after, 10.0)
