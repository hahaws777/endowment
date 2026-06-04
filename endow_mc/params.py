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
    measure: str = "risk_neutral"
    inflation_rate: float = 0.02
    academic_inflation_rate: float = 0.02
    sigma: float = 0.10
    r: float = 0.04
    market_price_of_risk: float = 0.30
    jump_lambda: float = 0.0
    jump_mu: float = -0.90
    jump_gamma: float = 0.45

    @property
    def n_steps(self) -> int:
        """Number of valuation periods."""

        return int(round(self.maturity / self.dt))

    @property
    def jump_kappa(self) -> float:
        """Expected relative jump size E[eta - 1] for lognormal eta."""

        return exp(self.jump_mu + 0.5 * self.jump_gamma**2) - 1.0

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
        if self.measure not in {"risk_neutral", "real_world"}:
            raise ValueError("measure must be 'risk_neutral' or 'real_world'.")
        if self.jump_lambda < 0.0:
            raise ValueError("jump_lambda must be non-negative.")
