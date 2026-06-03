"""Plotting helpers for reproducing Figure 5.1-style Monte Carlo output."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .params import ModelParams
from .simulation import simulate_guarantee_value


def generate_figure_5_1_mc(
    *,
    output_path: str | Path = "figures/figure_5_1_mc.png",
    paths: int = 25_000,
    seed: int = 12345,
) -> Path:
    """Generate guarantee value versus initial capital for selected volatilities."""

    import matplotlib.pyplot as plt

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    s0_grid = np.linspace(0.0, 250.0, 26)
    sigmas = [0.0, 0.10, 0.30]

    plt.figure(figsize=(8.5, 5.5))
    for sigma in sigmas:
        values = []
        for i, s0 in enumerate(s0_grid):
            result = simulate_guarantee_value(
                s0=float(s0),
                paths=paths,
                params=ModelParams(sigma=sigma),
                seed=seed + i,
            )
            values.append(result.guarantee_value)
        plt.plot(s0_grid, values, marker="o", linewidth=1.8, label=f"sigma = {sigma:.2f}")

    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("Initial Capital")
    plt.ylabel("Guarantee Value")
    plt.title("Monte Carlo Guarantee Value by Initial Capital")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
    return output
