"""Plotting helpers for reproducing Section 5 figures."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .params import ModelParams
from .pide import optimal_switch_curve
from .simulation import simulate_guarantee_value, simulate_path_trace

S0_GRID = np.linspace(0.0, 250.0, 26)


def _prepare_output(path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def _value_grid(
    *,
    s0_grid: np.ndarray,
    paths: int,
    seed: int,
    params_factory: Callable[[float], ModelParams],
    initial_reserve_fraction: float = 0.0,
) -> list[float]:
    values = []
    for i, s0 in enumerate(s0_grid):
        result = simulate_guarantee_value(
            s0=float(s0),
            paths=paths,
            params=params_factory(float(s0)),
            initial_reserve_fraction=initial_reserve_fraction,
            seed=seed + i,
        )
        values.append(result.guarantee_value)
    return values


def _finish_value_plot(output: Path, title: str) -> Path:
    import matplotlib.pyplot as plt

    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("Initial Capital")
    plt.ylabel("Guarantee Value")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
    return output


def generate_figure_5_1_mc(
    *,
    output_path: str | Path = "figures/figure_5_1_mc.png",
    paths: int = 1_000_000,
    seed: int = 12345,
) -> Path:
    """Generate Figure 5.1-style base-case curves."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    plt.figure(figsize=(8.5, 5.5))
    for sigma in [0.0, 0.10, 0.30]:
        values = _value_grid(
            s0_grid=S0_GRID,
            paths=paths,
            seed=seed,
            params_factory=lambda _s0, sigma=sigma: ModelParams(sigma=sigma),
        )
        plt.plot(S0_GRID, values, marker="o", linewidth=1.8, label=f"sigma = {sigma:.2f}")
    return _finish_value_plot(output, "Figure 5.1: Base Case")


def generate_figure_5_2_mc(
    *,
    output_path: str | Path = "figures/figure_5_2_mc.png",
    paths: int = 1_000_000,
    seed: int = 12345,
) -> Path:
    """Reserve invested risk-free versus risky."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    plt.figure(figsize=(8.5, 5.5))
    styles = {"risk_free": "-", "risky": "--"}
    for sigma in [0.10, 0.30]:
        for reserve_investment in ["risk_free", "risky"]:
            values = _value_grid(
                s0_grid=S0_GRID,
                paths=paths,
                seed=seed,
                params_factory=lambda _s0, sigma=sigma, reserve_investment=reserve_investment: ModelParams(
                    sigma=sigma,
                    reserve_investment=reserve_investment,
                ),
            )
            plt.plot(
                S0_GRID,
                values,
                linestyle=styles[reserve_investment],
                linewidth=1.8,
                label=f"sigma={sigma:.2f}, reserve={reserve_investment}",
            )
    return _finish_value_plot(output, "Figure 5.2: Reserve Investment")


def generate_figure_5_3_mc(
    *,
    output_path: str | Path = "figures/figure_5_3_mc.png",
    paths: int = 1_000_000,
    seed: int = 12345,
) -> Path:
    """Reserve cap sensitivity."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    plt.figure(figsize=(8.5, 5.5))
    for cap in [0.0, 0.15, 0.30]:
        values = _value_grid(
            s0_grid=S0_GRID,
            paths=paths,
            seed=seed,
            params_factory=lambda _s0, cap=cap: ModelParams(reserve_cap_rate=cap),
        )
        plt.plot(S0_GRID, values, marker="o", linewidth=1.8, label=f"Cr = {cap:.2f}")
    return _finish_value_plot(output, "Figure 5.3: Reserve Cap")


def generate_figure_5_4_pide(
    *,
    output_path: str | Path = "figures/figure_5_4_pide.png",
    paths: int = 1_000_000,
    seed: int = 12345,
) -> Path:
    """Optimal one-time switch figure."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    plt.figure(figsize=(8.5, 5.5))
    base_values = _value_grid(
        s0_grid=S0_GRID,
        paths=paths,
        seed=seed,
        params_factory=lambda _s0: ModelParams(sigma=0.10),
    )
    plt.plot(S0_GRID, base_values, linewidth=1.8, label="Base case")
    for sigma in [0.10, 0.30]:
        values = optimal_switch_curve(
            s0_grid=S0_GRID,
            sigma=sigma,
            paths=paths,
            seed=seed,
        )
        plt.plot(S0_GRID, values, linestyle="--", linewidth=1.8, label=f"sigma={sigma:.2f} switch")
    return _finish_value_plot(output, "Figure 5.4: Optimal Switch")


def generate_figure_5_5_mc(
    *,
    output_path: str | Path = "figures/figure_5_5_mc.png",
    paths: int = 1_000_000,
    seed: int = 12345,
) -> Path:
    """Jump-diffusion comparison."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    plt.figure(figsize=(8.5, 5.5))
    cases = [
        ("Base case", ModelParams(sigma=0.10)),
        ("Jump diffusion", ModelParams(sigma=0.10, jump_lambda=0.10)),
        ("sigma = 0.2811", ModelParams(sigma=0.2811)),
    ]
    for label, params in cases:
        values = _value_grid(
            s0_grid=S0_GRID,
            paths=paths,
            seed=seed,
            params_factory=lambda _s0, params=params: params,
        )
        plt.plot(S0_GRID, values, linewidth=1.8, label=label)
    return _finish_value_plot(output, "Figure 5.5: Jump Diffusion")


def generate_figure_5_5_dej_mc(
    *,
    output_path: str | Path = "figures/figure_5_5_double_exponential_mc.png",
    paths: int = 1_000_000,
    seed: int = 12345,
) -> Path:
    """Jump-diffusion comparison with a Kou double-exponential jump variant."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    plt.figure(figsize=(8.5, 5.5))
    cases = [
        ("Base case", ModelParams(sigma=0.10)),
        ("Merton lognormal jump", ModelParams(sigma=0.10, jump_lambda=0.10)),
        (
            "Double-exp jump",
            ModelParams(
                sigma=0.10,
                jump_lambda=0.10,
                jump_model="double_exponential",
                double_exp_p_up=0.20,
                double_exp_eta_up=5.00,
                double_exp_eta_down=1.20,
            ),
        ),
        ("sigma = 0.2811", ModelParams(sigma=0.2811)),
    ]
    for label, params in cases:
        values = _value_grid(
            s0_grid=S0_GRID,
            paths=paths,
            seed=seed,
            params_factory=lambda _s0, params=params: params,
        )
        plt.plot(S0_GRID, values, linewidth=1.8, label=label)
    return _finish_value_plot(output, "Figure 5.5 Variant: Double-Exponential Jumps")


def generate_figure_5_6_mc(
    *,
    output_path: str | Path = "figures/figure_5_6_mc.png",
    paths: int = 1_000_000,
    seed: int = 12345,
) -> Path:
    """No spending if the endowment is underwater."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    plt.figure(figsize=(8.5, 5.5))
    cases = [
        ("Base case", ModelParams(sigma=0.10)),
        ("No spending underwater", ModelParams(sigma=0.10, spending_policy="no_spend_underwater")),
        ("sigma = 0.0", ModelParams(sigma=0.0)),
    ]
    for label, params in cases:
        values = _value_grid(
            s0_grid=S0_GRID,
            paths=paths,
            seed=seed,
            params_factory=lambda _s0, params=params: params,
        )
        plt.plot(S0_GRID, values, linewidth=1.8, label=label)
    return _finish_value_plot(output, "Figure 5.6: Underwater Endowments")


def generate_figure_5_7_mc(
    *,
    output_path: str | Path = "figures/figure_5_7_mc.png",
    paths: int = 1_000_000,
    seed: int = 12345,
) -> Path:
    """Initial allocation to reserve fund."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    plt.figure(figsize=(8.5, 5.5))
    for fraction in [0.0, 0.10, 0.20]:
        values = _value_grid(
            s0_grid=S0_GRID,
            paths=paths,
            seed=seed,
            params_factory=lambda _s0: ModelParams(reserve_cap_rate=0.20),
            initial_reserve_fraction=fraction,
        )
        plt.plot(S0_GRID, values, linewidth=1.8, label=f"{fraction:.0%} in reserve")
    return _finish_value_plot(output, "Figure 5.7: Initial Reserve Allocation")


def generate_figure_5_8_mc(
    *,
    output_path: str | Path = "figures/figure_5_8_mc.png",
    seed: int = 12345,
) -> Path:
    """Single-path diagnostic plot."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    trace = simulate_path_trace(s0=200.0, params=ModelParams(), seed=seed)

    plt.figure(figsize=(8.5, 5.5))
    plt.plot(trace.time, trace.s_pre - trace.s_target, linewidth=1.8, label="S - Starg")
    plt.plot(trace.time, trace.reserve_after, linewidth=1.8, label="R")
    plt.plot(trace.time, -trace.guarantee_cashflow, linewidth=1.8, label="-G")
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("Time")
    plt.ylabel("Value")
    plt.title("Figure 5.8: Sample Path")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
    return output


def generate_figure_5_9_mc(
    *,
    output_path: str | Path = "figures/figure_5_9_mc.png",
    paths: int = 1_000_000,
    seed: int = 12345,
) -> Path:
    """Preserving versus not preserving real capital year by year."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    grid = np.linspace(50.0, 250.0, 21)
    plt.figure(figsize=(8.5, 5.5))
    for sigma in [0.10, 0.30]:
        for policy, linestyle in [("preserve_capital", "-"), ("no_preserve_capital", "--")]:
            values = _value_grid(
                s0_grid=grid,
                paths=paths,
                seed=seed,
                params_factory=lambda _s0, sigma=sigma, policy=policy: ModelParams(
                    sigma=sigma,
                    spending_policy=policy,
                ),
            )
            label = f"sigma={sigma:.2f}, {policy}"
            plt.plot(grid, values, linestyle=linestyle, linewidth=1.8, label=label)
    return _finish_value_plot(output, "Figure 5.9: Modified Spending Rule")


def generate_figure_5_10_mc(
    *,
    output_path: str | Path = "figures/figure_5_10_mc.png",
    paths: int = 1_000_000,
    seed: int = 12345,
) -> Path:
    """Expected value under the real-world measure."""

    import matplotlib.pyplot as plt

    output = _prepare_output(output_path)
    plt.figure(figsize=(8.5, 5.5))
    for sigma in [0.0, 0.10, 0.30]:
        values = _value_grid(
            s0_grid=S0_GRID,
            paths=paths,
            seed=seed,
            params_factory=lambda _s0, sigma=sigma: ModelParams(
                sigma=sigma,
                measure="real_world",
                market_price_of_risk=0.30,
            ),
        )
        plt.plot(S0_GRID, values, linewidth=1.8, label=f"sigma = {sigma:.2f}")
    return _finish_value_plot(output, "Figure 5.10: Expected Value")


FIGURE_GENERATORS = {
    "5.1": generate_figure_5_1_mc,
    "5.2": generate_figure_5_2_mc,
    "5.3": generate_figure_5_3_mc,
    "5.4": generate_figure_5_4_pide,
    "5.5": generate_figure_5_5_mc,
    "5.5-dej": generate_figure_5_5_dej_mc,
    "5.6": generate_figure_5_6_mc,
    "5.7": generate_figure_5_7_mc,
    "5.8": generate_figure_5_8_mc,
    "5.9": generate_figure_5_9_mc,
    "5.10": generate_figure_5_10_mc,
}


def generate_figures(
    *,
    figure: str,
    paths: int = 1_000_000,
    seed: int = 12345,
) -> list[Path]:
    """Generate one Section 5 figure or all available figures."""

    if figure == "all":
        figures = list(FIGURE_GENERATORS)
    else:
        figures = [figure]
    outputs = []
    for fig in figures:
        if fig not in FIGURE_GENERATORS:
            raise ValueError(f"Unknown figure {fig!r}.")
        generator = FIGURE_GENERATORS[fig]
        if fig == "5.8":
            outputs.append(generator(seed=seed))
        else:
            outputs.append(generator(paths=paths, seed=seed))
    return outputs
