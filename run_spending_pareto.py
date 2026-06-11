#!/usr/bin/env python
"""Spending-rule Pareto frontier: sweep five strategy families across their
parameter spaces and map the full three-way trade-off among expected total
spending, expected terminal capital, and guarantee present value.

Each strategy × parameter combination is evaluated with two independent
Monte Carlo runs:

  * real-world measure  →  E[total promised spending], E[terminal capital]
  * risk-neutral measure →  guarantee_pv

Pareto-efficient points are identified and highlighted in 3‑D and 2‑D plots.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from endow_mc.params import ModelParams
from endow_mc.simulation import simulate_endowment_policy, summarize_guarantee_metrics

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PATHS = 50_000
S0 = 100.0
SEED = 42
OUT_DIR = Path("figures") / "pareto"

# ---------------------------------------------------------------------------
# Strategy definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrategySpec:
    label: str  # human-readable short name
    mode: str  # spending_mode value
    overrides: dict  # extra ModelParams field overrides


def build_sweep() -> list[StrategySpec]:
    specs: list[StrategySpec] = []

    # ---- fixed (baseline) ----
    for e0 in [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]:
        specs.append(StrategySpec(f"fixed(e0={e0:.1f})", "fixed", {"e0_rate": e0}))

    # ---- yale_smoothing ----
    for rate in [0.03, 0.04, 0.05, 0.06, 0.07]:
        for rho in [0.6, 0.7, 0.8, 0.9]:
            specs.append(
                StrategySpec(
                    f"yale(r={rate:.3f},rho={rho:.1f})",
                    "yale_smoothing",
                    {"yale_spending_rate": rate, "yale_rho": rho},
                )
            )

    # ---- percent_of_capital ----
    for pct in [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10]:
        specs.append(
            StrategySpec(f"pct_cap({pct:.0%})", "percent_of_capital", {"percent_spending_rate": pct})
        )

    # ---- hybrid ----
    for floor in [0.02, 0.03, 0.04]:
        for pct in [0.04, 0.06, 0.08]:
            specs.append(
                StrategySpec(
                    f"hybrid(fl={floor:.0%},pct={pct:.0%})",
                    "hybrid",
                    {"hybrid_floor_rate": floor, "percent_spending_rate": pct},
                )
            )

    # ---- reserve_dual ----
    for high in [0.05, 0.07, 0.09]:
        for low in [0.02, 0.03, 0.04]:
            for thresh in [0.10, 0.15, 0.20]:
                if high <= low:
                    continue
                specs.append(
                    StrategySpec(
                        f"dual(h={high:.0%},l={low:.0%},th={thresh:.0%})",
                        "reserve_dual",
                        {"high_spend_rate": high, "low_spend_rate": low, "reserve_threshold": thresh},
                    )
                )

    return specs


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Point3D:
    """One point in the three-objective space."""

    spec: StrategySpec
    total_spending: float  # E[sum of promised spending] (real-world)
    terminal_capital: float  # E[terminal capital] (real-world)
    guarantee_pv: float  # guarantee present value (risk-neutral)


def _eval_one(spec: StrategySpec, s0: float, paths: int, seed: int) -> Point3D:
    """Run real-world + risk-neutral sims for one strategy spec."""
    base = ModelParams(**spec.overrides)
    base = ModelParams(**{**base.__dict__, "spending_mode": spec.mode})
    base.validate()

    # Real-world: spending and terminal capital
    rw = ModelParams(**{**base.__dict__, "measure": "real_world"})
    pol_rw = simulate_endowment_policy(s0=s0, paths=paths, params=rw, seed=seed)
    result_rw = summarize_guarantee_metrics(pol_rw)

    total_spending = pol_rw.spending_sum / paths  # sum of promised spending across paths
    terminal_capital = result_rw.terminal_capital_mean or 0.0

    # Risk-neutral: guarantee PV
    rn = ModelParams(**{**base.__dict__, "measure": "risk_neutral"})
    pol_rn = simulate_endowment_policy(s0=s0, paths=paths, params=rn, seed=seed + 1)
    guarantee_pv = float(pol_rn.discounted_losses.mean())

    return Point3D(
        spec=spec,
        total_spending=total_spending,
        terminal_capital=terminal_capital,
        guarantee_pv=guarantee_pv,
    )


def is_pareto_efficient(costs: np.ndarray) -> np.ndarray:
    """Return boolean mask of Pareto-efficient rows (minimise all objectives).

    `costs` columns are objectives to *minimise*.
    """
    n = costs.shape[0]
    efficient = np.ones(n, dtype=bool)
    for i in range(n):
        if not efficient[i]:
            continue
        dominated = np.all(costs[i] <= costs, axis=1) & np.any(costs[i] < costs, axis=1)
        efficient[dominated] = False
    return efficient


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _family_color(mode: str) -> str:
    return {
        "fixed": "#1f77b4",
        "yale_smoothing": "#ff7f0e",
        "percent_of_capital": "#2ca02c",
        "hybrid": "#d62728",
        "reserve_dual": "#9467bd",
    }.get(mode, "#7f7f7f")


def _family_marker(mode: str) -> str:
    return {
        "fixed": "o",
        "yale_smoothing": "s",
        "percent_of_capital": "^",
        "hybrid": "D",
        "reserve_dual": "v",
    }.get(mode, "o")


def generate_pareto_plots(points: list[Point3D], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    out_dir.mkdir(parents=True, exist_ok=True)

    spending = np.array([p.total_spending for p in points])
    terminal = np.array([p.terminal_capital for p in points])
    guarantee = np.array([p.guarantee_pv for p in points])
    families = np.array([p.spec.mode for p in points])
    labels = [p.spec.label for p in points]

    # Pareto: we want maximising spending & terminal, minimising guarantee
    # Transform to costs (all minimise)
    costs = np.column_stack([-spending, -terminal, guarantee])
    pareto_mask = is_pareto_efficient(costs)
    n_pareto = int(np.sum(pareto_mask))

    # ---------- 3D scatter ----------
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")

    for fam in np.unique(families):
        idx = families == fam
        ax.scatter(
            spending[idx],
            guarantee[idx],
            terminal[idx],
            c=_family_color(fam),
            marker=_family_marker(fam),
            s=30,
            alpha=0.55,
            label=fam,
        )

    # Highlight Pareto
    ax.scatter(
        spending[pareto_mask],
        guarantee[pareto_mask],
        terminal[pareto_mask],
        c="black",
        marker="*",
        s=120,
        edgecolors="white",
        linewidths=0.8,
        label=f"Pareto ({n_pareto})",
    )

    ax.set_xlabel("E[Total Spending]  →")
    ax.set_ylabel("Guarantee PV  →")
    ax.set_zlabel("E[Terminal Capital]  →")
    ax.set_title(f"Spending-Rule Pareto Frontier\n{S0=}, sigma=0.10, {PATHS:,} paths")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "pareto_3d.png", dpi=160)
    plt.close(fig)
    print(f"  3D plot saved → {out_dir / 'pareto_3d.png'}")

    # ---------- 2D projections ----------
    projections = [
        (
            "spending_vs_guarantee",
            spending,
            guarantee,
            "E[Total Spending]  →",
            "Guarantee PV  →",
        ),
        (
            "terminal_vs_guarantee",
            terminal,
            guarantee,
            "E[Terminal Capital]  →",
            "Guarantee PV  →",
        ),
        (
            "spending_vs_terminal",
            spending,
            terminal,
            "E[Total Spending]  →",
            "E[Terminal Capital]  →",
        ),
    ]

    for name, x_vals, y_vals, xlabel, ylabel in projections:
        fig, ax = plt.subplots(figsize=(10, 7))
        for fam in np.unique(families):
            idx = families == fam
            ax.scatter(
                x_vals[idx],
                y_vals[idx],
                c=_family_color(fam),
                marker=_family_marker(fam),
                s=30,
                alpha=0.55,
                label=fam,
            )
        ax.scatter(
            x_vals[pareto_mask],
            y_vals[pareto_mask],
            c="black",
            marker="*",
            s=100,
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{name.replace('_', ' ').title()}  --  {n_pareto} Pareto-optimal")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png", dpi=160)
        plt.close(fig)

    print(f"  2D projections saved → {out_dir}/")
    print(f"  Total: {len(points)} strategies, {n_pareto} on Pareto frontier")


def save_results_csv(points: list[Point3D], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "pareto_results.csv"
    with open(path, "w") as f:
        f.write("label,mode,total_spending,terminal_capital,guarantee_pv\n")
        for p in points:
            f.write(
                f"{p.spec.label},{p.spec.mode},"
                f"{p.total_spending:.4f},{p.terminal_capital:.4f},{p.guarantee_pv:.4f}\n"
            )
    print(f"  CSV saved → {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Spending-rule Pareto frontier")
    parser.add_argument("--paths", type=int, default=PATHS, help="Monte Carlo paths per run")
    parser.add_argument("--s0", type=float, default=S0, help="Initial endowment capital")
    parser.add_argument("--seed", type=int, default=SEED, help="RNG seed base")
    args = parser.parse_args(argv)

    specs = build_sweep()
    print(f"Sweeping {len(specs)} strategy × parameter combinations "
          f"({args.paths:,} paths each) …\n")

    points: list[Point3D] = []
    for i, spec in enumerate(specs):
        p = _eval_one(spec, args.s0, args.paths, args.seed + 2 * i)
        points.append(p)
        if (i + 1) % 20 == 0 or i == len(specs) - 1:
            print(f"  [{i + 1:3d}/{len(specs)}] {spec.label:45s}  "
                  f"spend={p.total_spending:8.1f}  term={p.terminal_capital:8.1f}  "
                  f"gtee={p.guarantee_pv:7.2f}")

    print("\nGenerating plots …")
    generate_pareto_plots(points, OUT_DIR)
    save_results_csv(points, OUT_DIR)

    # Print top Pareto points
    costs = np.column_stack(
        [-np.array([p.total_spending for p in points]),
         -np.array([p.terminal_capital for p in points]),
         np.array([p.guarantee_pv for p in points])]
    )
    pareto_mask = is_pareto_efficient(costs)
    pareto_points = [p for p, m in zip(points, pareto_mask) if m]
    pareto_points.sort(key=lambda p: p.total_spending, reverse=True)
    print(f"\nTop 10 Pareto-optimal strategies (by spending):")
    for p in pareto_points[:10]:
        print(f"  {p.spec.label:50s}  spend={p.total_spending:8.1f}  "
              f"term={p.terminal_capital:8.1f}  gtee={p.guarantee_pv:7.2f}")


if __name__ == "__main__":
    main()
