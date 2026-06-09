"""Yale-style spending rule experiment.

This script compares the paper's fixed deterministic promised spending rule
with a Yale-style smoothed, endowment-linked promised spending rule.

Outputs are written under figures/yale_spending/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import numpy as np

from endow_mc.params import ModelParams
from endow_mc.simulation import SimulationResult, simulate_guarantee_value


COLLAR_CASES = [
    ("no_collar", None, None),
    ("collar_040_065", 0.04, 0.065),
    ("collar_030_060", 0.03, 0.06),
    ("collar_045_055", 0.045, 0.055),
]


def _metric_row(case: str, params: ModelParams, result: SimulationResult) -> dict[str, object]:
    return {
        "case": case,
        "spending_mode": params.spending_mode,
        "rho": params.yale_rho if params.spending_mode == "yale_smoothing" else "",
        "target_spending_rate": (
            params.yale_spending_rate if params.spending_mode == "yale_smoothing" else ""
        ),
        "lower_collar": params.yale_lower_collar if params.spending_mode == "yale_smoothing" else "",
        "upper_collar": params.yale_upper_collar if params.spending_mode == "yale_smoothing" else "",
        "guarantee_value": result.guarantee_value,
        "liability_pv": result.liability_pv,
        "standard_error": result.standard_error,
        "probability_shortfall": result.probability_shortfall,
        "expected_total_shortfall": result.expected_total_shortfall,
        "total_shortfall_cvar_95": result.total_shortfall_cvar_95,
        "terminal_capital_mean": result.terminal_capital_mean,
        "terminal_reserve_mean": result.terminal_reserve_mean,
        "average_annual_spending": result.average_annual_spending,
        "annual_spending_std": result.annual_spending_std,
    }


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run_case(
    *,
    case: str,
    params: ModelParams,
    paths: int,
    seed: int,
    s0: float,
) -> dict[str, object]:
    result = simulate_guarantee_value(s0=s0, paths=paths, params=params, seed=seed)
    return _metric_row(case, params, result)


def fixed_vs_yale(*, paths: int, seed: int, s0: float) -> list[dict[str, object]]:
    cases = [
        ("fixed", ModelParams(spending_mode="fixed")),
        ("yale_default", ModelParams(spending_mode="yale_smoothing")),
    ]
    return [
        _run_case(case=case, params=params, paths=paths, seed=seed, s0=s0)
        for case, params in cases
    ]


def rho_sensitivity(*, paths: int, seed: int, s0: float) -> list[dict[str, object]]:
    rows = []
    for rho in [0.0, 0.5, 0.8, 0.9]:
        params = ModelParams(spending_mode="yale_smoothing", yale_rho=rho)
        rows.append(_run_case(case=f"rho_{rho:g}", params=params, paths=paths, seed=seed, s0=s0))
    return rows


def full_sensitivity(*, paths: int, seed: int, s0: float) -> list[dict[str, object]]:
    rows = []
    for rho in [0.0, 0.5, 0.8, 0.9]:
        for spending_rate in [0.04, 0.045, 0.0525, 0.06]:
            for collar_name, lower, upper in COLLAR_CASES:
                params = ModelParams(
                    spending_mode="yale_smoothing",
                    yale_rho=rho,
                    yale_spending_rate=spending_rate,
                    yale_lower_collar=lower,
                    yale_upper_collar=upper,
                )
                case = f"rho_{rho:g}_s_{spending_rate:g}_{collar_name}"
                rows.append(
                    _run_case(case=case, params=params, paths=paths, seed=seed, s0=s0)
                )
    return rows


def _plot_rho_metric(
    rows: Iterable[dict[str, object]],
    *,
    y_field: str,
    y_label: str,
    title: str,
    output: Path,
) -> None:
    import matplotlib.pyplot as plt

    rows = sorted(rows, key=lambda row: float(row["rho"]))
    plt.figure(figsize=(8.5, 5.2))
    plt.plot(
        [float(row["rho"]) for row in rows],
        [float(row[y_field]) for row in rows],
        marker="o",
        linewidth=2.0,
    )
    plt.xlabel("Yale smoothing rho")
    plt.ylabel(y_label)
    plt.title(title)
    if y_field == "probability_shortfall":
        plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def plot_average_spending_vs_guarantee(rows: list[dict[str, object]], output: Path) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8.5, 5.5))
    x = [float(row["average_annual_spending"]) for row in rows]
    y = [float(row["liability_pv"]) for row in rows]
    colors = [float(row["rho"]) for row in rows]
    sizes = [1200.0 * float(row["target_spending_rate"]) for row in rows]
    scatter = plt.scatter(x, y, c=colors, s=sizes, alpha=0.75, cmap="viridis")
    plt.colorbar(scatter, label="rho")
    for row in rows:
        if (
            float(row["rho"]) == 0.8
            and abs(float(row["target_spending_rate"]) - 0.0525) < 1e-12
            and row["lower_collar"] == 0.04
            and row["upper_collar"] == 0.065
        ):
            plt.text(
                float(row["average_annual_spending"]) + 0.015,
                float(row["liability_pv"]) + 0.15,
                "default Yale",
                fontsize=8,
            )

    plt.xlabel("Average annual promised spending")
    plt.ylabel("Liability PV (lower is cheaper)")
    plt.title("Average Spending versus Guarantee Cost")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def write_summary(
    *,
    comparison_rows: list[dict[str, object]],
    rho_rows: list[dict[str, object]],
    output: Path,
    paths: int,
    s0: float,
) -> None:
    fixed = next(row for row in comparison_rows if row["case"] == "fixed")
    yale = next(row for row in comparison_rows if row["case"] == "yale_default")
    with output.open("w", encoding="utf-8") as handle:
        handle.write("# Yale-Style Spending Experiment\n\n")
        handle.write(f"Paths: {paths:,}. Initial capital S0: {s0}.\n\n")
        handle.write("## Fixed vs Yale Default\n\n")
        handle.write(
            "| case | liability PV | guarantee value | prob shortfall | expected total shortfall | "
            "95% total shortfall CVaR | terminal S mean | terminal R mean | avg annual spending | spending std |\n"
        )
        handle.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in comparison_rows:
            handle.write(
                f"| {row['case']} | {float(row['liability_pv']):.4f} | "
                f"{float(row['guarantee_value']):.4f} | "
                f"{float(row['probability_shortfall']):.4f} | "
                f"{float(row['expected_total_shortfall']):.4f} | "
                f"{float(row['total_shortfall_cvar_95']):.4f} | "
                f"{float(row['terminal_capital_mean']):.4f} | "
                f"{float(row['terminal_reserve_mean']):.4f} | "
                f"{float(row['average_annual_spending']):.4f} | "
                f"{float(row['annual_spending_std']):.4f} |\n"
            )
        handle.write("\n")
        handle.write(
            f"Default Yale changes liability PV by "
            f"{float(yale['liability_pv']) - float(fixed['liability_pv']):+.4f} "
            "relative to fixed promised spending.\n\n"
        )
        handle.write("## Rho Sensitivity\n\n")
        handle.write("| rho | liability PV | prob shortfall | avg annual spending | spending std |\n")
        handle.write("|---:|---:|---:|---:|---:|\n")
        for row in sorted(rho_rows, key=lambda item: float(item["rho"])):
            handle.write(
                f"| {float(row['rho']):.2f} | {float(row['liability_pv']):.4f} | "
                f"{float(row['probability_shortfall']):.4f} | "
                f"{float(row['average_annual_spending']):.4f} | "
                f"{float(row['annual_spending_std']):.4f} |\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--s0", type=float, default=100.0)
    parser.add_argument("--outdir", type=Path, default=Path("figures/yale_spending"))
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    comparison_rows = fixed_vs_yale(paths=args.paths, seed=args.seed, s0=args.s0)
    rho_rows = rho_sensitivity(paths=args.paths, seed=args.seed, s0=args.s0)
    sensitivity_rows = full_sensitivity(paths=args.paths, seed=args.seed, s0=args.s0)

    _write_csv(comparison_rows, args.outdir / "fixed_vs_yale_comparison.csv")
    _write_csv(rho_rows, args.outdir / "yale_rho_sensitivity.csv")
    _write_csv(sensitivity_rows, args.outdir / "yale_full_sensitivity.csv")

    _plot_rho_metric(
        rho_rows,
        y_field="liability_pv",
        y_label="Liability PV",
        title="Guarantee Cost versus Yale Smoothing",
        output=args.outdir / "guarantee_value_vs_rho.png",
    )
    _plot_rho_metric(
        rho_rows,
        y_field="probability_shortfall",
        y_label="Probability of at least one shortfall",
        title="Shortfall Probability versus Yale Smoothing",
        output=args.outdir / "shortfall_probability_vs_rho.png",
    )
    plot_average_spending_vs_guarantee(
        sensitivity_rows,
        args.outdir / "average_spending_vs_guarantee.png",
    )
    write_summary(
        comparison_rows=comparison_rows,
        rho_rows=rho_rows,
        output=args.outdir / "yale_spending_summary.md",
        paths=args.paths,
        s0=args.s0,
    )

    print(f"Wrote outputs under {args.outdir}")


if __name__ == "__main__":
    main()
