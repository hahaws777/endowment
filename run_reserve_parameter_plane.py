"""Reserve cap and initial-capital parameter-plane experiment.

This script sweeps two dimensions only:

    1. reserve_cap_rate: maximum reserve balance as a fraction of capital.
    2. s0: initial endowment capital.

Outputs are written under figures/reserve_cap_initial_value/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from endow_mc.params import ModelParams
from endow_mc.simulation import simulate_guarantee_value


def run_plane(
    *,
    paths: int,
    seed: int,
    cap_rates: list[float],
    s0_values: list[float],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, s0 in enumerate(s0_values):
        for j, cap in enumerate(cap_rates):
            params = ModelParams(reserve_cap_rate=cap)
            result = simulate_guarantee_value(
                s0=s0,
                paths=paths,
                params=params,
                seed=seed + i * 1_000 + j,
            )
            rows.append(
                {
                    "reserve_cap_rate": cap,
                    "reserve_cap_percent": cap * 100.0,
                    "s0": s0,
                    "guarantee_value": result.guarantee_value,
                    "liability_pv": result.liability_pv,
                    "standard_error": result.standard_error,
                    "loss_cvar_95": result.cvar_95,
                    "terminal_capital_mean": result.terminal_capital_mean,
                    "terminal_capital_std": result.terminal_capital_std,
                }
            )
    return rows


def write_csv(rows: list[dict[str, object]], output: Path) -> None:
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _matrix(
    rows: list[dict[str, object]],
    *,
    cap_rates: list[float],
    s0_values: list[float],
    field: str,
) -> np.ndarray:
    values = np.zeros((len(s0_values), len(cap_rates)), dtype=float)
    for row in rows:
        i = s0_values.index(float(row["s0"]))
        j = cap_rates.index(float(row["reserve_cap_rate"]))
        values[i, j] = float(row[field])
    return values


def plot_heatmap(
    rows: list[dict[str, object]],
    *,
    cap_rates: list[float],
    s0_values: list[float],
    field: str,
    title: str,
    output: Path,
) -> None:
    import matplotlib.pyplot as plt

    data = _matrix(rows, cap_rates=cap_rates, s0_values=s0_values, field=field)

    plt.figure(figsize=(10, 6))
    image = plt.imshow(data, origin="lower", aspect="auto", cmap="viridis")
    plt.xticks(range(len(cap_rates)), [f"{cap:.0%}" for cap in cap_rates])
    plt.yticks(range(len(s0_values)), [f"{s0:g}" for s0 in s0_values])
    plt.xlabel("Reserve cap as % of capital")
    plt.ylabel("Initial capital S0")
    plt.title(title)
    for i in range(len(s0_values)):
        for j in range(len(cap_rates)):
            plt.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", color="white")
    plt.colorbar(image, label=field)
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def plot_curves(
    rows: list[dict[str, object]],
    *,
    cap_rates: list[float],
    s0_values: list[float],
    output: Path,
) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9.5, 5.8))
    for cap in cap_rates:
        case_rows = [row for row in rows if abs(float(row["reserve_cap_rate"]) - cap) < 1e-12]
        case_rows.sort(key=lambda row: float(row["s0"]))
        plt.plot(
            [float(row["s0"]) for row in case_rows],
            [float(row["guarantee_value"]) for row in case_rows],
            marker="o",
            linewidth=2.0,
            label=f"Cr={cap:.0%}",
        )
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("Initial capital S0")
    plt.ylabel("Guarantee Value")
    plt.title("Reserve Cap Sensitivity Across Initial Capital")
    plt.grid(True, alpha=0.25)
    plt.legend(title="Reserve cap")
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def write_summary(
    rows: list[dict[str, object]],
    output: Path,
    *,
    paths: int,
) -> None:
    base = next(
        row
        for row in rows
        if abs(float(row["reserve_cap_rate"]) - 0.15) < 1e-12
        and abs(float(row["s0"]) - 100.0) < 1e-12
    )

    with output.open("w", encoding="utf-8") as handle:
        handle.write("# Reserve Cap and Initial Capital Plane\n\n")
        handle.write(f"Paths per point: {paths:,}.\n\n")
        handle.write(
            "This plane sweeps only reserve cap rate and initial endowment capital. "
            "No reserve buffer is used in this experiment.\n\n"
        )
        handle.write("## Base Point\n\n")
        handle.write(
            f"Base `S0=100`, `Cr=15%`: liability PV "
            f"{float(base['liability_pv']):.4f}, CVaR "
            f"{float(base['loss_cvar_95']):.4f}, terminal mean "
            f"{float(base['terminal_capital_mean']):.4f}.\n\n"
        )
        handle.write("## S0 = 100 Slice\n\n")
        handle.write("| reserve cap | liability PV | guarantee value | 95% loss CVaR | terminal mean |\n")
        handle.write("|---:|---:|---:|---:|---:|\n")
        s0_rows = [row for row in rows if abs(float(row["s0"]) - 100.0) < 1e-12]
        s0_rows.sort(key=lambda row: float(row["reserve_cap_rate"]))
        for row in s0_rows:
            handle.write(
                f"| {float(row['reserve_cap_rate']):.0%} | "
                f"{float(row['liability_pv']):.4f} | "
                f"{float(row['guarantee_value']):.4f} | "
                f"{float(row['loss_cvar_95']):.4f} | "
                f"{float(row['terminal_capital_mean']):.4f} |\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--outdir", type=Path, default=Path("figures/reserve_cap_initial_value"))
    args = parser.parse_args()

    cap_rates = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    s0_values = [50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 200.0, 225.0, 250.0]

    args.outdir.mkdir(parents=True, exist_ok=True)
    rows = run_plane(paths=args.paths, seed=args.seed, cap_rates=cap_rates, s0_values=s0_values)

    write_csv(rows, args.outdir / "reserve_cap_initial_value_results.csv")
    plot_heatmap(
        rows,
        cap_rates=cap_rates,
        s0_values=s0_values,
        field="liability_pv",
        title="Reserve Cap x Initial Capital: Liability PV",
        output=args.outdir / "reserve_cap_initial_liability_pv.png",
    )
    plot_heatmap(
        rows,
        cap_rates=cap_rates,
        s0_values=s0_values,
        field="loss_cvar_95",
        title="Reserve Cap x Initial Capital: 95% Loss CVaR",
        output=args.outdir / "reserve_cap_initial_cvar_95.png",
    )
    plot_heatmap(
        rows,
        cap_rates=cap_rates,
        s0_values=s0_values,
        field="terminal_capital_mean",
        title="Reserve Cap x Initial Capital: Terminal Capital Mean",
        output=args.outdir / "reserve_cap_initial_terminal_mean.png",
    )
    plot_curves(
        rows,
        cap_rates=cap_rates,
        s0_values=s0_values,
        output=args.outdir / "reserve_cap_initial_guarantee_value.png",
    )
    write_summary(
        rows,
        args.outdir / "reserve_cap_initial_value_summary.md",
        paths=args.paths,
    )

    print(f"Wrote outputs under {args.outdir}")


if __name__ == "__main__":
    main()
