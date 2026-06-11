#!/usr/bin/env python
"""Loss-function optimization: find the optimal (sigma, spending_mode, params)
that minimises a composite loss = -E[spending] + lambda * guarantee_pv.

Loads the existing Pareto-frontier CSV (sigma=0.10) and extends it with a
focused sigma sweep over representative strategies, then solves the scalarised
single-objective problem across a range of lambda values.

Outputs:
  figures/loss_optimization/loss_heatmap_3d.png    -- 3D surface: lambda x sigma x min-loss
  figures/loss_optimization/lambda_traces.png       -- per-strategy loss vs lambda
  figures/loss_optimization/optimal_regime_map.png  -- optimal mode as sigma,lambda vary
  figures/loss_optimization/loss_optimization_results.csv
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

PATHS = 30_000
S0 = 100.0
SEED = 42
OUT_DIR = Path("figures") / "loss_optimization"
PARETO_CSV = Path("figures") / "pareto" / "pareto_results.csv"

# Lambda grid for the scalarisation
LAMBDA_GRID = np.logspace(-2, 2, 41)  # 0.01 to 100

# Sigma values to sweep
SIGMA_SWEEP = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalPoint:
    label: str
    mode: str
    sigma: float
    total_spending: float
    terminal_capital: float
    guarantee_pv: float

    def loss(self, lam: float) -> float:
        return -self.total_spending + lam * self.guarantee_pv


# ---------------------------------------------------------------------------
# Load existing Pareto CSV
# ---------------------------------------------------------------------------


def load_pareto_csv(path: Path) -> list[EvalPoint]:
    """Load the existing sigma=0.10 Pareto sweep.

    Labels may contain commas, so rsplit from the right.
    """
    points: list[EvalPoint] = []
    with open(path, newline="", encoding="utf-8") as f:
        f.readline()  # skip header
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(",", 4)
            if len(parts) != 5:
                continue
            label, mode, ts, tc, gp = parts
            points.append(
                EvalPoint(
                    label=label,
                    mode=mode,
                    sigma=0.10,
                    total_spending=float(ts),
                    terminal_capital=float(tc),
                    guarantee_pv=float(gp),
                )
            )
    return points


# ---------------------------------------------------------------------------
# Sigma sweep: representative strategies
# ---------------------------------------------------------------------------


def _pick_representatives(points: list[EvalPoint]) -> list[EvalPoint]:
    """Pick one or two representative strategies from each spending mode family.

    Chooses the strategy with highest total_spending per family (since
    spending drives the loss function most).
    """
    by_mode: dict[str, list[EvalPoint]] = {}
    for p in points:
        by_mode.setdefault(p.mode, []).append(p)

    reps: list[EvalPoint] = []
    for mode, pts in by_mode.items():
        # Pick top-2 by spending
        pts_sorted = sorted(pts, key=lambda x: x.total_spending, reverse=True)
        reps.extend(pts_sorted[:2])
    return reps


def run_sigma_sweep(
    representatives: list[EvalPoint],
    paths: int,
    s0: float,
    seed: int,
    sigma_values: list[float],
) -> list[EvalPoint]:
    """Evaluate representative strategies across a range of sigma values."""
    new_points: list[EvalPoint] = []
    for rep in representatives:
        # Parse the original param overrides from the label
        overrides = _parse_overrides_from_label(rep)
        for sigma in sigma_values:
            if sigma == 0.10:
                new_points.append(rep)
                continue
            base = ModelParams(**overrides)
            base = ModelParams(**{**base.__dict__, "spending_mode": rep.mode, "sigma": sigma})
            base.validate()

            rw = ModelParams(**{**base.__dict__, "measure": "real_world"})
            pol_rw = simulate_endowment_policy(s0=s0, paths=paths, params=rw, seed=seed)
            result_rw = summarize_guarantee_metrics(pol_rw)
            total_spending = pol_rw.spending_sum / paths

            rn = ModelParams(**{**base.__dict__, "measure": "risk_neutral"})
            pol_rn = simulate_endowment_policy(s0=s0, paths=paths, params=rn, seed=seed + 1)
            guarantee_pv = float(pol_rn.discounted_losses.mean())

            new_points.append(
                EvalPoint(
                    label=f"{rep.label}_sig={sigma:.2f}",
                    mode=rep.mode,
                    sigma=sigma,
                    total_spending=total_spending,
                    terminal_capital=float(result_rw.terminal_capital_mean or 0.0),
                    guarantee_pv=guarantee_pv,
                )
            )
            print(f"    sigma={sigma:.2f} {rep.label:50s} "
                  f"spend={total_spending:7.1f} gtee={guarantee_pv:7.2f}")

    return new_points


def _parse_overrides_from_label(point: EvalPoint) -> dict:
    """Reverse-engineer ModelParams overrides from a strategy label."""
    label = point.label
    overrides: dict = {}
    mode = point.mode

    if mode == "fixed":
        # fixed(e0=X.X)
        import re
        m = re.search(r"e0=([\d.]+)", label)
        if m:
            overrides["e0_rate"] = float(m.group(1))

    elif mode == "yale_smoothing":
        import re
        m_rate = re.search(r"r=([\d.]+)", label)
        m_rho = re.search(r"rho=([\d.]+)", label)
        if m_rate:
            overrides["yale_spending_rate"] = float(m_rate.group(1))
        if m_rho:
            overrides["yale_rho"] = float(m_rho.group(1))

    elif mode == "percent_of_capital":
        import re
        m = re.search(r"pct_cap\(([\d.]+)%\)", label)
        if m:
            overrides["percent_spending_rate"] = float(m.group(1)) / 100.0

    elif mode == "hybrid":
        import re
        m_fl = re.search(r"fl=([\d.]+)%", label)
        m_pct = re.search(r"pct=([\d.]+)%", label)
        if m_fl:
            overrides["hybrid_floor_rate"] = float(m_fl.group(1)) / 100.0
        if m_pct:
            overrides["percent_spending_rate"] = float(m_pct.group(1)) / 100.0

    elif mode == "reserve_dual":
        import re
        m_h = re.search(r"h=([\d.]+)%", label)
        m_l = re.search(r"l=([\d.]+)%", label)
        m_th = re.search(r"th=([\d.]+)%", label)
        if m_h:
            overrides["high_spend_rate"] = float(m_h.group(1)) / 100.0
        if m_l:
            overrides["low_spend_rate"] = float(m_l.group(1)) / 100.0
        if m_th:
            overrides["reserve_threshold"] = float(m_th.group(1)) / 100.0

    return overrides


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------


def find_optimal_per_lambda(
    points: list[EvalPoint],
    lambda_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each lambda, find the point that minimises loss.

    Returns arrays: min_loss, opt_sigma, opt_spending, opt_guarantee.
    """
    n_lambdas = len(lambda_grid)
    min_loss = np.empty(n_lambdas)
    opt_sigma = np.empty(n_lambdas)
    opt_spending = np.empty(n_lambdas)
    opt_guarantee = np.empty(n_lambdas)
    opt_mode = np.empty(n_lambdas, dtype=object)
    opt_label = np.empty(n_lambdas, dtype=object)

    for i, lam in enumerate(lambda_grid):
        best_loss = float("inf")
        best_point = points[0]
        for p in points:
            l = p.loss(float(lam))
            if l < best_loss:
                best_loss = l
                best_point = p
        min_loss[i] = best_loss
        opt_sigma[i] = best_point.sigma
        opt_spending[i] = best_point.total_spending
        opt_guarantee[i] = best_point.guarantee_pv
        opt_mode[i] = best_point.mode
        opt_label[i] = best_point.label

    return min_loss, opt_sigma, opt_spending, opt_guarantee, opt_mode, opt_label


# ---------------------------------------------------------------------------
# Visualisation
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


def generate_plots(
    points: list[EvalPoint],
    lambda_grid: np.ndarray,
    min_loss: np.ndarray,
    opt_sigma: np.ndarray,
    opt_spending: np.ndarray,
    opt_guarantee: np.ndarray,
    opt_mode: np.ndarray,
    opt_label: np.ndarray,
    out_dir: Path,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 3D heatmap: lambda x sigma x min_loss ----
    sigma_vals = sorted(set(p.sigma for p in points))
    loss_surface = np.full((len(lambda_grid), len(sigma_vals)), np.nan)
    for i, lam in enumerate(lambda_grid):
        for j, sig in enumerate(sigma_vals):
            relevant = [p for p in points if abs(p.sigma - sig) < 1e-9]
            if relevant:
                best = min(relevant, key=lambda p: p.loss(float(lam)))
                loss_surface[i, j] = best.loss(float(lam))

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")
    L, S = np.meshgrid(lambda_grid, sigma_vals, indexing="ij")
    surf = ax.plot_surface(
        np.log10(L), S, loss_surface,
        cmap="viridis", edgecolor="none", alpha=0.9,
    )
    # Overlay optimal sigma path
    ax.plot(
        np.log10(lambda_grid), opt_sigma, min_loss,
        color="red", linewidth=3, label="Optimal (sigma, loss)",
    )
    ax.set_xlabel("log10(lambda)")
    ax.set_ylabel("sigma")
    ax.set_zlabel("Min Loss")
    ax.set_title("Loss Landscape: min_Loss(sigma, lambda)")
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=20, label="Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "loss_heatmap_3d.png", dpi=160)
    plt.close(fig)
    print(f"  3D heatmap -> {out_dir / 'loss_heatmap_3d.png'}")

    # ---- Lambda traces: per-family best loss vs lambda ----
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    families = sorted(set(p.mode for p in points))
    for fam in families:
        fam_points = [p for p in points if p.mode == fam]
        best_losses = np.array([
            min(p.loss(float(lam)) for p in fam_points) for lam in lambda_grid
        ])
        ax1.semilogx(lambda_grid, best_losses, color=_family_color(fam),
                      linewidth=2, label=fam)

    ax1.set_ylabel("Best-family Loss")
    ax1.set_title("Per-Family Best Loss vs lambda")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.25)

    # Bottom: optimal sigma vs lambda
    ax2.semilogx(lambda_grid, opt_sigma, color="black", linewidth=2.5)
    ax2.set_xlabel("lambda (trade-off parameter)")
    ax2.set_ylabel("Optimal sigma")
    ax2.set_title("Optimal Sigma vs lambda")
    ax2.grid(True, alpha=0.25)

    # Shade regions by mode
    colors = [_family_color(m) for m in opt_mode]
    for idx in range(len(lambda_grid)):
        ax2.axvspan(
            lambda_grid[max(0, idx - 1)], lambda_grid[min(idx, len(lambda_grid) - 1)],
            alpha=0.08, color=colors[idx],
        )

    fig.tight_layout()
    fig.savefig(out_dir / "lambda_traces.png", dpi=160)
    plt.close(fig)
    print(f"  Lambda traces -> {out_dir / 'lambda_traces.png'}")

    # ---- Optimal regime map: sigma vs lambda, colored by optimal mode ----
    fig, ax = plt.subplots(figsize=(12, 8))
    mode_matrix = np.empty((len(lambda_grid), len(sigma_vals)), dtype=object)
    for i, lam in enumerate(lambda_grid):
        for j, sig in enumerate(sigma_vals):
            relevant = [p for p in points if abs(p.sigma - sig) < 1e-9]
            if relevant:
                mode_matrix[i, j] = min(relevant, key=lambda p: p.loss(float(lam))).mode
            else:
                mode_matrix[i, j] = "unknown"

    mode_to_int = {m: i for i, m in enumerate(families)}
    int_matrix = np.array([[mode_to_int.get(m, -1) for m in row] for row in mode_matrix])

    im = ax.imshow(
        int_matrix.T, origin="lower", aspect="auto",
        cmap=cm.get_cmap("tab10", len(families)),
        extent=[np.log10(lambda_grid[0]), np.log10(lambda_grid[-1]),
                sigma_vals[0], sigma_vals[-1]],
    )
    ax.set_xlabel("log10(lambda)")
    ax.set_ylabel("sigma")
    ax.set_title("Optimal Spending Mode as (sigma, lambda) Vary")
    cbar = fig.colorbar(im, ax=ax, ticks=range(len(families)))
    cbar.ax.set_yticklabels(families)
    fig.tight_layout()
    fig.savefig(out_dir / "optimal_regime_map.png", dpi=160)
    plt.close(fig)
    print(f"  Regime map -> {out_dir / 'optimal_regime_map.png'}")

    # ---- 3D scatter: all points in (spending, guarantee_pv, sigma) space ----
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")
    for fam in families:
        fam_points = [p for p in points if p.mode == fam]
        xs = [p.total_spending for p in fam_points]
        ys = [p.guarantee_pv for p in fam_points]
        zs = [p.sigma for p in fam_points]
        ax.scatter(xs, ys, zs, c=_family_color(fam), marker=_family_marker(fam),
                   s=30, alpha=0.6, label=fam)

    # Plot 3 lambda contours: low, med, high
    for lam, ls, lw in [(0.1, "dotted", 1.5), (1.0, "dashed", 2.0), (10.0, "solid", 2.5)]:
        contour_pts = []
        for i, lv in enumerate(lambda_grid):
            if abs(lv - lam) < 0.02:
                contour_pts.append((opt_spending[i], opt_guarantee[i], opt_sigma[i]))
                break
        if contour_pts:
            ax.plot(
                [p[0] for p in contour_pts], [p[1] for p in contour_pts], [p[2] for p in contour_pts],
                color="black", linestyle=ls, linewidth=lw, marker="*", markersize=10,
                label=f"lambda={lam:.1f}",
            )

    ax.set_xlabel("E[Total Spending]")
    ax.set_ylabel("Guarantee PV")
    ax.set_zlabel("sigma")
    ax.set_title("Strategy Space: Spending x Guarantee x Sigma")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "strategy_space_3d.png", dpi=160)
    plt.close(fig)
    print(f"  Strategy space 3D -> {out_dir / 'strategy_space_3d.png'}")


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------


def save_results(
    points: list[EvalPoint],
    lambda_grid: np.ndarray,
    min_loss: np.ndarray,
    opt_sigma: np.ndarray,
    opt_spending: np.ndarray,
    opt_guarantee: np.ndarray,
    opt_mode: np.ndarray,
    opt_label: np.ndarray,
    out_dir: Path,
) -> None:
    # Full point cloud
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "loss_optimization_results.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("label,mode,sigma,total_spending,terminal_capital,guarantee_pv\n")
        for p in points:
            f.write(f"{p.label},{p.mode},{p.sigma:.3f},"
                    f"{p.total_spending:.4f},{p.terminal_capital:.4f},{p.guarantee_pv:.4f}\n")
    print(f"  Point cloud CSV -> {path}")

    # Optimal-per-lambda summary
    opt_path = out_dir / "optimal_per_lambda.csv"
    with open(opt_path, "w", newline="", encoding="utf-8") as f:
        f.write("lambda,min_loss,optimal_sigma,optimal_mode,optimal_spending,optimal_guarantee_pv,optimal_label\n")
        for i, lam in enumerate(lambda_grid):
            f.write(f"{lam:.4f},{min_loss[i]:.4f},{opt_sigma[i]:.3f},"
                    f"{opt_mode[i]},{opt_spending[i]:.4f},{opt_guarantee[i]:.4f},{opt_label[i]}\n")
    print(f"  Lambda-optimal CSV -> {opt_path}")


# ---------------------------------------------------------------------------
# Text summary
# ---------------------------------------------------------------------------


def print_summary(
    lambda_grid: np.ndarray,
    opt_mode: np.ndarray,
    opt_sigma: np.ndarray,
    opt_spending: np.ndarray,
    opt_guarantee: np.ndarray,
) -> None:
    print("\n=== Optimal Strategy by lambda ===")
    print(f"{'lambda':>10s}  {'mode':>20s}  {'sigma':>6s}  {'spending':>10s}  {'guarantee_pv':>12s}")
    print("-" * 70)

    # Print at a few representative lambdas
    key_lambdas = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0]
    for target in key_lambdas:
        idx = np.argmin(np.abs(lambda_grid - target))
        print(f"{lambda_grid[idx]:10.4f}  {opt_mode[idx]:>20s}  {opt_sigma[idx]:6.3f}  "
              f"{opt_spending[idx]:10.1f}  {opt_guarantee[idx]:12.2f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Loss-function optimisation over spending strategies")
    parser.add_argument("--paths", type=int, default=PATHS, help="Monte Carlo paths per eval")
    parser.add_argument("--s0", type=float, default=S0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip-sigma", action="store_true",
                        help="Skip sigma sweep (use existing sigma=0.10 data only)")
    args = parser.parse_args(argv)

    print("Loading existing Pareto CSV ...")
    existing = load_pareto_csv(PARETO_CSV)
    print(f"  Loaded {len(existing)} strategies (sigma=0.10)")

    points = list(existing)

    if not args.skip_sigma:
        print("\nPicking representative strategies for sigma sweep ...")
        reps = _pick_representatives(existing)
        print(f"  Selected {len(reps)} representatives across {len(set(r.mode for r in reps))} families")

        print(f"\nRunning sigma sweep ({args.paths:,} paths each) ...")
        new_points = run_sigma_sweep(
            reps, args.paths, args.s0, args.seed, SIGMA_SWEEP,
        )
        # Only add the non-sigma=0.10 ones (duplicates already exist)
        for p in new_points:
            if abs(p.sigma - 0.10) > 1e-9:
                points.append(p)
        print(f"  Total point cloud: {len(points)} points")

    print(f"\nOptimising over {len(points)} points for {len(LAMBDA_GRID)} lambda values ...")
    min_loss, opt_sigma, opt_spending, opt_guarantee, opt_mode, opt_label = \
        find_optimal_per_lambda(points, LAMBDA_GRID)

    print("\nGenerating plots ...")
    generate_plots(
        points, LAMBDA_GRID, min_loss, opt_sigma, opt_spending,
        opt_guarantee, opt_mode, opt_label, OUT_DIR,
    )

    save_results(
        points, LAMBDA_GRID, min_loss, opt_sigma, opt_spending,
        opt_guarantee, opt_mode, opt_label, OUT_DIR,
    )

    print_summary(LAMBDA_GRID, opt_mode, opt_sigma, opt_spending, opt_guarantee)
    print(f"\nDone. All outputs under {OUT_DIR}/")


if __name__ == "__main__":
    main()
