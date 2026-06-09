"""Standalone reserve-buffer experiment for presentation/reporting.

This script isolates one policy idea:

    Keep part of the reserve fund unavailable for capital top-ups, so the
    reserve can still fund promised spending in bad years.

Outputs are written under figures/reserve_buffer/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from endow_mc.params import ModelParams
from endow_mc.simulation import simulate_guarantee_value


BUFFER_CASES = [
    ("base_no_buffer", 0.0, "Base: reserve can be fully used to top up capital"),
    ("buffer_0_5y", 0.5, "Keep 0.5 year of spending in reserve"),
    ("buffer_1y", 1.0, "Keep 1 year of spending in reserve"),
    ("buffer_2y", 2.0, "Keep 2 years of spending in reserve"),
]


def run_grid(*, paths: int, seed: int, s0_grid: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case_index, (case, buffer_years, note) in enumerate(BUFFER_CASES):
        params = ModelParams(reserve_buffer_years=buffer_years)
        for grid_index, s0 in enumerate(s0_grid):
            result = simulate_guarantee_value(
                s0=float(s0),
                paths=paths,
                params=params,
                seed=seed + case_index * 10_000 + grid_index,
            )
            rows.append(
                {
                    "case": case,
                    "reserve_buffer_years": buffer_years,
                    "s0": float(s0),
                    "guarantee_value": result.guarantee_value,
                    "liability_pv": result.liability_pv,
                    "standard_error": result.standard_error,
                    "loss_cvar_95": result.cvar_95,
                    "terminal_capital_mean": result.terminal_capital_mean,
                    "terminal_capital_std": result.terminal_capital_std,
                    "note": note,
                }
            )
    return rows


def write_csv(rows: list[dict[str, object]], output: Path) -> None:
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(rows: list[dict[str, object]], output: Path) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 5.7))
    for case, buffer_years, _note in BUFFER_CASES:
        case_rows = [row for row in rows if row["case"] == case]
        case_rows.sort(key=lambda row: float(row["s0"]))
        label = "No buffer" if buffer_years == 0.0 else f"{buffer_years:g}y buffer"
        plt.plot(
            [float(row["s0"]) for row in case_rows],
            [float(row["guarantee_value"]) for row in case_rows],
            marker="o",
            linewidth=2.0,
            label=label,
        )

    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("Initial Capital")
    plt.ylabel("Guarantee Value")
    plt.title("Reserve Buffer: No-Arbitrage Guarantee Value")
    plt.grid(True, alpha=0.25)
    plt.legend(title="Capital top-up buffer")
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def plot_s0_100_bars(rows: list[dict[str, object]], output: Path) -> None:
    import matplotlib.pyplot as plt

    s0_rows = [row for row in rows if abs(float(row["s0"]) - 100.0) < 1e-9]
    labels = [
        "No buffer" if float(row["reserve_buffer_years"]) == 0.0 else f"{row['reserve_buffer_years']:g}y"
        for row in s0_rows
    ]
    liability = [float(row["liability_pv"]) for row in s0_rows]
    cvar = [float(row["loss_cvar_95"]) for row in s0_rows]

    x = np.arange(len(labels))
    width = 0.36
    plt.figure(figsize=(8.8, 5.5))
    plt.bar(x - width / 2, liability, width, label="Liability PV")
    plt.bar(x + width / 2, cvar, width, label="95% loss CVaR")
    plt.xticks(x, labels)
    plt.ylabel("Present Value")
    plt.title("Reserve Buffer at S0=100")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def write_summary(rows: list[dict[str, object]], output: Path, *, paths: int) -> None:
    s0_rows = [row for row in rows if abs(float(row["s0"]) - 100.0) < 1e-9]
    base = next(row for row in s0_rows if row["case"] == "base_no_buffer")

    with output.open("w", encoding="utf-8") as handle:
        handle.write("# Reserve Buffer Experiment\n\n")
        handle.write(f"Paths per point: {paths:,}. Base parameters otherwise follow Table 5.1.\n\n")
        handle.write(
            "Reserve buffer means the reserve fund must keep a minimum cash-flow cushion; "
            "only reserve above that cushion can be used to top up endowment capital.\n\n"
        )
        handle.write("## S0 = 100 Results\n\n")
        handle.write(
            "| case | liability PV | vs base | 95% loss CVaR | CVaR vs base | terminal capital mean |\n"
        )
        handle.write("|---|---:|---:|---:|---:|---:|\n")
        for row in s0_rows:
            handle.write(
                f"| {row['case']} | {float(row['liability_pv']):.4f} | "
                f"{float(row['liability_pv']) - float(base['liability_pv']):+.4f} | "
                f"{float(row['loss_cvar_95']):.4f} | "
                f"{float(row['loss_cvar_95']) - float(base['loss_cvar_95']):+.4f} | "
                f"{float(row['terminal_capital_mean']):.4f} |\n"
            )
        handle.write("\n## Interpretation\n\n")
        handle.write(
            "A reserve buffer improves the guarantee because reserve cash is not exhausted "
            "by the capital-preservation top-up before annual spending is funded. The tradeoff "
            "is that the endowment principal is less strictly protected year by year.\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--outdir", type=Path, default=Path("figures/reserve_buffer"))
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    s0_grid = np.linspace(50.0, 250.0, 21)
    rows = run_grid(paths=args.paths, seed=args.seed, s0_grid=s0_grid)

    write_csv(rows, args.outdir / "reserve_buffer_results.csv")
    plot_curves(rows, args.outdir / "reserve_buffer_guarantee_value.png")
    plot_s0_100_bars(rows, args.outdir / "reserve_buffer_s0_100_bars.png")
    write_summary(rows, args.outdir / "reserve_buffer_summary.md", paths=args.paths)

    print(f"Wrote outputs under {args.outdir}")


if __name__ == "__main__":
    main()
