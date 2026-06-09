"""Standalone double-exponential jump-diffusion experiment.

This script isolates the asset-model variant:

    Replace the paper's lognormal Merton jump sizes with Kou-style
    double-exponential log jump sizes.

Outputs are written under figures/double_exponential/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from endow_mc.params import ModelParams
from endow_mc.simulation import simulate_guarantee_value


CURVE_CASES = [
    ("base_gbm", ModelParams(sigma=0.10), "Base GBM, sigma=0.10"),
    (
        "merton_lognormal_jump",
        ModelParams(sigma=0.10, jump_lambda=0.10),
        "Paper-style Merton lognormal jumps: lambda=0.10, mu=-0.90, gamma=0.45",
    ),
    (
        "double_exponential_jump",
        ModelParams(
            sigma=0.10,
            jump_lambda=0.10,
            jump_model="double_exponential",
            double_exp_p_up=0.20,
            double_exp_eta_up=5.00,
            double_exp_eta_down=1.20,
        ),
        "Kou double-exponential jumps: p_up=0.20, eta_up=5.00, eta_down=1.20",
    ),
    ("high_vol_diffusion", ModelParams(sigma=0.2811), "No jumps, sigma=0.2811"),
]


def run_curve_grid(*, paths: int, seed: int, s0_grid: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case_index, (case, params, note) in enumerate(CURVE_CASES):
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


def run_parameter_sweep(*, paths: int, seed: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    p_up_values = [0.10, 0.20, 0.30, 0.40]
    eta_down_values = [1.05, 1.20, 1.50, 2.00]
    for p_index, p_up in enumerate(p_up_values):
        for eta_index, eta_down in enumerate(eta_down_values):
            params = ModelParams(
                sigma=0.10,
                jump_lambda=0.10,
                jump_model="double_exponential",
                double_exp_p_up=p_up,
                double_exp_eta_up=5.00,
                double_exp_eta_down=eta_down,
            )
            result = simulate_guarantee_value(
                s0=100.0,
                paths=paths,
                params=params,
                seed=seed + 50_000 + p_index * 100 + eta_index,
            )
            rows.append(
                {
                    "p_up": p_up,
                    "eta_up": 5.00,
                    "eta_down": eta_down,
                    "jump_kappa": params.jump_kappa,
                    "liability_pv": result.liability_pv,
                    "standard_error": result.standard_error,
                    "loss_cvar_95": result.cvar_95,
                    "terminal_capital_mean": result.terminal_capital_mean,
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
    labels = {
        "base_gbm": "Base GBM",
        "merton_lognormal_jump": "Merton lognormal jump",
        "double_exponential_jump": "Double-exponential jump",
        "high_vol_diffusion": "High-vol diffusion",
    }
    for case, _params, _note in CURVE_CASES:
        case_rows = [row for row in rows if row["case"] == case]
        case_rows.sort(key=lambda row: float(row["s0"]))
        plt.plot(
            [float(row["s0"]) for row in case_rows],
            [float(row["guarantee_value"]) for row in case_rows],
            marker="o",
            linewidth=2.0,
            label=labels[case],
        )

    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("Initial Capital")
    plt.ylabel("Guarantee Value")
    plt.title("Double-Exponential Jump Diffusion Comparison")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def plot_s0_100_bars(rows: list[dict[str, object]], output: Path) -> None:
    import matplotlib.pyplot as plt

    s0_rows = [row for row in rows if abs(float(row["s0"]) - 100.0) < 1e-9]
    labels = ["Base", "Merton", "Double exp", "High vol"]
    liability = [float(row["liability_pv"]) for row in s0_rows]
    cvar = [float(row["loss_cvar_95"]) for row in s0_rows]

    x = np.arange(len(labels))
    width = 0.36
    plt.figure(figsize=(8.8, 5.5))
    plt.bar(x - width / 2, liability, width, label="Liability PV")
    plt.bar(x + width / 2, cvar, width, label="95% loss CVaR")
    plt.xticks(x, labels)
    plt.ylabel("Present Value")
    plt.title("Jump Model Comparison at S0=100")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def plot_sweep_heatmaps(rows: list[dict[str, object]], output: Path) -> None:
    import matplotlib.pyplot as plt

    p_values = sorted({float(row["p_up"]) for row in rows})
    d_values = sorted({float(row["eta_down"]) for row in rows})
    liability = np.zeros((len(p_values), len(d_values)))
    cvar = np.zeros_like(liability)
    for row in rows:
        i = p_values.index(float(row["p_up"]))
        j = d_values.index(float(row["eta_down"]))
        liability[i, j] = float(row["liability_pv"])
        cvar[i, j] = float(row["loss_cvar_95"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for axis, data, title in [
        (axes[0], liability, "Liability PV"),
        (axes[1], cvar, "95% loss CVaR"),
    ]:
        image = axis.imshow(data, origin="lower", aspect="auto", cmap="viridis")
        axis.set_xticks(range(len(d_values)), [f"{value:g}" for value in d_values])
        axis.set_yticks(range(len(p_values)), [f"{value:g}" for value in p_values])
        axis.set_xlabel("eta_down")
        axis.set_ylabel("p_up")
        axis.set_title(title)
        for i in range(len(p_values)):
            for j in range(len(d_values)):
                axis.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", color="white")
        fig.colorbar(image, ax=axis, shrink=0.85)

    fig.suptitle("Double-Exponential Parameter Sweep at S0=100")
    plt.savefig(output, dpi=180)
    plt.close()


def write_summary(
    curve_rows: list[dict[str, object]],
    sweep_rows: list[dict[str, object]],
    output: Path,
    *,
    paths: int,
    sweep_paths: int,
) -> None:
    s0_rows = [row for row in curve_rows if abs(float(row["s0"]) - 100.0) < 1e-9]
    base = next(row for row in s0_rows if row["case"] == "base_gbm")
    best_sweep = min(sweep_rows, key=lambda row: float(row["loss_cvar_95"]))

    with output.open("w", encoding="utf-8") as handle:
        handle.write("# Double-Exponential Jump Experiment\n\n")
        handle.write(
            f"Curve paths per point: {paths:,}. Parameter sweep paths per point: {sweep_paths:,}.\n\n"
        )
        handle.write(
            "The double-exponential model uses log jumps with an exponential right tail "
            "and an exponential left tail. Risk-neutral drift is adjusted by "
            "`lambda * (E[exp(Y)] - 1)`.\n\n"
        )
        handle.write("## S0 = 100 Results\n\n")
        handle.write("| case | liability PV | vs base | 95% loss CVaR | CVaR vs base | terminal mean |\n")
        handle.write("|---|---:|---:|---:|---:|---:|\n")
        for row in s0_rows:
            handle.write(
                f"| {row['case']} | {float(row['liability_pv']):.4f} | "
                f"{float(row['liability_pv']) - float(base['liability_pv']):+.4f} | "
                f"{float(row['loss_cvar_95']):.4f} | "
                f"{float(row['loss_cvar_95']) - float(base['loss_cvar_95']):+.4f} | "
                f"{float(row['terminal_capital_mean']):.4f} |\n"
            )
        handle.write("\n## Parameter Sweep Note\n\n")
        handle.write(
            f"Best CVaR in the tested double-exponential grid was p_up={best_sweep['p_up']}, "
            f"eta_down={best_sweep['eta_down']}, with liability PV "
            f"{float(best_sweep['liability_pv']):.4f} and CVaR "
            f"{float(best_sweep['loss_cvar_95']):.4f}.\n\n"
        )
        handle.write(
            "In this experiment, double-exponential jumps improve over the high-volatility "
            "diffusion approximation but do not dominate the base GBM or the paper's "
            "Merton jump case on tail risk.\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=100_000)
    parser.add_argument("--sweep-paths", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--outdir", type=Path, default=Path("figures/double_exponential"))
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    s0_grid = np.linspace(50.0, 250.0, 21)
    curve_rows = run_curve_grid(paths=args.paths, seed=args.seed, s0_grid=s0_grid)
    sweep_rows = run_parameter_sweep(paths=args.sweep_paths, seed=args.seed)

    write_csv(curve_rows, args.outdir / "double_exponential_curve_results.csv")
    write_csv(sweep_rows, args.outdir / "double_exponential_parameter_sweep.csv")
    plot_curves(curve_rows, args.outdir / "double_exponential_guarantee_value.png")
    plot_s0_100_bars(curve_rows, args.outdir / "double_exponential_s0_100_bars.png")
    plot_sweep_heatmaps(sweep_rows, args.outdir / "double_exponential_parameter_sweep.png")
    write_summary(
        curve_rows,
        sweep_rows,
        args.outdir / "double_exponential_summary.md",
        paths=args.paths,
        sweep_paths=args.sweep_paths,
    )

    print(f"Wrote outputs under {args.outdir}")


if __name__ == "__main__":
    main()
