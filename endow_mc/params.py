"""Parameter definitions for the endowment guarantee Monte Carlo model."""

from __future__ import annotations

from dataclasses import dataclass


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
    inflation_rate: float = 0.02
    academic_inflation_rate: float = 0.02
    sigma: float = 0.10
    r: float = 0.04
    jump_lambda: float = 0.0

    @property
    def n_steps(self) -> int:
        """Number of valuation periods."""

        return int(round(self.maturity / self.dt))
