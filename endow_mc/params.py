"""Parameter definitions for the endowment guarantee Monte Carlo model."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp


@dataclass(frozen=True)
class ModelParams:
    """Base-case model parameters from Huang, Forsyth, and Vetzal.

    Rates are continuously compounded where the paper specifies exponential
    growth, and one Monte Carlo step represents one annual valuation period in
    the base case.
    """

    e0_rate: float = 5.0
    r0: float = 0.0
    reserve_cap_rate: float = 0.15
    fsp_rate: float = 0.05
    maturity: int = 20
    dt: float = 1.0
    reserve_investment: str = "risk_free"
    spending_policy: str = "preserve_capital"
    spending_mode: str = "fixed"
    percent_spending_rate: float = 0.05
    hybrid_floor_rate: float = 0.03
    reserve_threshold: float = 0.15
    high_spend_rate: float = 0.06
    low_spend_rate: float = 0.03
    reserve_buffer_years: float = 0.0
    measure: str = "risk_neutral"
    inflation_rate: float = 0.02
    academic_inflation_rate: float = 0.02
    yale_rho: float = 0.80
    yale_spending_rate: float = 0.0525
    yale_lower_collar: float | None = 0.04
    yale_upper_collar: float | None = 0.065
    sigma: float = 0.10
    r: float = 0.04
    market_price_of_risk: float = 0.30
    jump_lambda: float = 0.0
    jump_model: str = "lognormal"
    jump_mu: float = -0.90
    jump_gamma: float = 0.45
    double_exp_p_up: float = 0.20
    double_exp_eta_up: float = 5.00
    double_exp_eta_down: float = 1.20

    @property
    def n_steps(self) -> int:
        """Number of valuation periods."""

        return int(round(self.maturity / self.dt))

    @property
    def jump_kappa(self) -> float:
        """Expected relative jump size E[eta - 1]."""

        if self.jump_model == "lognormal":
            return exp(self.jump_mu + 0.5 * self.jump_gamma**2) - 1.0
        if self.jump_model == "double_exponential":
            p = self.double_exp_p_up
            q = 1.0 - p
            return (
                p * self.double_exp_eta_up / (self.double_exp_eta_up - 1.0)
                + q * self.double_exp_eta_down / (self.double_exp_eta_down + 1.0)
                - 1.0
            )
        raise ValueError("jump_model must be 'lognormal' or 'double_exponential'.")

    @property
    def path_drift(self) -> float:
        """Continuously compounded drift used for simulating S paths."""

        if self.measure == "risk_neutral":
            return self.r - self.jump_lambda * self.jump_kappa
        if self.measure == "real_world":
            return self.r + self.market_price_of_risk * self.sigma
        raise ValueError("measure must be 'risk_neutral' or 'real_world'.")

    def validate(self) -> None:
        """Validate enum-like parameter fields."""

        if self.reserve_investment not in {"risk_free", "risky"}:
            raise ValueError("reserve_investment must be 'risk_free' or 'risky'.")
        if self.spending_policy not in {
            "preserve_capital",
            "no_preserve_capital",
            "no_spend_underwater",
        }:
            raise ValueError(
                "spending_policy must be 'preserve_capital', "
                "'no_preserve_capital', or 'no_spend_underwater'."
            )
        if self.spending_mode not in {
            "fixed",
            "yale_smoothing",
            "percent_of_capital",
            "hybrid",
            "reserve_dual",
        }:
            raise ValueError(
                "spending_mode must be 'fixed', 'yale_smoothing', "
                "'percent_of_capital', 'hybrid', or 'reserve_dual'."
            )
        if not 0.0 <= self.yale_rho <= 1.0:
            raise ValueError("yale_rho must be between 0 and 1.")
        if self.yale_spending_rate < 0.0:
            raise ValueError("yale_spending_rate must be non-negative.")
        if self.yale_lower_collar is not None and self.yale_lower_collar < 0.0:
            raise ValueError("yale_lower_collar must be non-negative or None.")
        if self.yale_upper_collar is not None and self.yale_upper_collar < 0.0:
            raise ValueError("yale_upper_collar must be non-negative or None.")
        if (
            self.yale_lower_collar is not None
            and self.yale_upper_collar is not None
            and self.yale_lower_collar > self.yale_upper_collar
        ):
            raise ValueError("yale_lower_collar cannot exceed yale_upper_collar.")
        if self.measure not in {"risk_neutral", "real_world"}:
            raise ValueError("measure must be 'risk_neutral' or 'real_world'.")
        if self.jump_lambda < 0.0:
            raise ValueError("jump_lambda must be non-negative.")
        if self.jump_model not in {"lognormal", "double_exponential"}:
            raise ValueError("jump_model must be 'lognormal' or 'double_exponential'.")
        if not 0.0 <= self.double_exp_p_up <= 1.0:
            raise ValueError("double_exp_p_up must be between 0 and 1.")
        if self.double_exp_eta_up <= 1.0:
            raise ValueError("double_exp_eta_up must be greater than 1 for finite E[exp(Y)].")
        if self.double_exp_eta_down <= 0.0:
            raise ValueError("double_exp_eta_down must be positive.")
        if self.percent_spending_rate < 0.0:
            raise ValueError("percent_spending_rate must be non-negative.")
        if self.hybrid_floor_rate < 0.0:
            raise ValueError("hybrid_floor_rate must be non-negative.")
        if not 0.0 <= self.reserve_threshold <= 1.0:
            raise ValueError("reserve_threshold must be between 0 and 1.")
        if self.high_spend_rate < 0.0:
            raise ValueError("high_spend_rate must be non-negative.")
        if self.low_spend_rate < 0.0:
            raise ValueError("low_spend_rate must be non-negative.")
        if self.reserve_buffer_years < 0.0:
            raise ValueError("reserve_buffer_years must be non-negative.")
