#!/usr/bin/env python
"""Dynamic optimal control runner.

Runs the discretised DP solver, trains a neural RL policy, and compares
all approaches against hand-designed parametric rules.

Outputs:
  figures/dynamic_policy/dp_policy_heatmaps.png   -- DP optimal policy heatmaps at key times
  figures/dynamic_policy/dp_value_function.png     -- DP cost-to-go across state space
  figures/dynamic_policy/rl_training_loss.png      -- RL training convergence
  figures/dynamic_policy/policy_comparison.png     -- bar chart: liability PV across methods
  figures/dynamic_policy/comparison_results.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from endow_mc.dynamic_policy import (
    DPResult,
    TwoLayerPolicy,
    compare_policies,
    evaluate_dp_policy_mc,
    evaluate_rl_policy,
    query_dp_policy,
    solve_dp,
    train_rl_policy,
    train_ppo_policy,
    train_ppo_policy,
)
from endow_mc.params import ModelParams

OUT_DIR = Path("figures") / "dynamic_policy"


# ============================================================================
# Plotting
# ============================================================================


def plot_dp_policy_heatmaps(dp: DPResult, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    n_T = dp.policy_grid.shape[0]
    n_s = dp.policy_grid.shape[1]
    n_r = dp.policy_grid.shape[2]

    s_c = dp.s_edges[1:] if len(dp.s_edges) > 1 else dp.s_edges
    r_c = (dp.r_edges[:-1] + dp.r_edges[1:]) / 2.0

    # Pick 4 representative time slices
    times = [0, n_T // 4, n_T // 2, 3 * n_T // 4, n_T - 1]
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for idx, t in enumerate(times):
        if idx >= len(axes):
            break
        ax = axes[idx]
        # If single-dimensional R, just plot S-slice
        if n_r == 1:
            ax.plot(s_c, dp.policy_grid[t, :, 0], linewidth=2)
            ax.set_xlabel("Capital S")
            ax.set_ylabel("Optimal spending")
            ax.set_title(f"t = {t}")
        else:
            im = ax.imshow(
                dp.policy_grid[t].T,
                origin="lower", aspect="auto",
                extent=[s_c[0], s_c[-1], r_c[0], r_c[-1]],
                cmap="viridis",
            )
            ax.set_xlabel("Capital S")
            ax.set_ylabel("Reserve R")
            ax.set_title(f"Optimal spending at t = {t}")
            plt.colorbar(im, ax=ax)

    # Hide unused subplot
    for idx in range(len(times), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("DP Optimal Spending Policy Across Time", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "dp_policy_heatmaps.png", dpi=160)
    plt.close(fig)
    print(f"  DP policy heatmaps -> {out_dir / 'dp_policy_heatmaps.png'}")


def plot_dp_value_function(dp: DPResult, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    n_T = dp.policy_grid.shape[0]
    n_s = dp.value_grid.shape[1]
    n_r = dp.value_grid.shape[2]

    s_c = dp.s_edges[1:] if len(dp.s_edges) > 1 else dp.s_edges
    r_c = (dp.r_edges[:-1] + dp.r_edges[1:]) / 2.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    time_labels = [0, n_T // 2, n_T - 1]
    for idx, t in enumerate(time_labels):
        ax = axes[idx]
        if n_r == 1:
            ax.plot(s_c, dp.value_grid[t, :, 0], linewidth=2)
            ax.set_xlabel("Capital S")
            ax.set_ylabel("Cost-to-go V(S)")
        else:
            im = ax.imshow(
                dp.value_grid[t].T,
                origin="lower", aspect="auto",
                extent=[s_c[0], s_c[-1], r_c[0], r_c[-1]],
                cmap="plasma",
            )
            ax.set_xlabel("Capital S")
            ax.set_ylabel("Reserve R")
            plt.colorbar(im, ax=ax)
        ax.set_title(f"V(S, R) at t = {t}")

    fig.suptitle("DP Cost-to-Go (Remaining Guarantee Liability)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "dp_value_function.png", dpi=160)
    plt.close(fig)
    print(f"  DP value function -> {out_dir / 'dp_value_function.png'}")


def plot_rl_training(loss_history: list[float], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(loss_history, linewidth=1.5, alpha=0.8)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Policy Gradient Loss")
    ax.set_title("RL Training: REINFORCE Loss")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "rl_training_loss.png", dpi=160)
    plt.close(fig)
    print(f"  RL training loss -> {out_dir / 'rl_training_loss.png'}")


def plot_policy_comparison(comparisons: list, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [c.label for c in comparisons]
    pvs = [c.liability_pv for c in comparisons]
    cvar = [c.cvar_95 for c in comparisons]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    bars1 = ax1.bar(labels, pvs, color=colors[:len(labels)])
    ax1.set_ylabel("Liability PV")
    ax1.set_title("Guarantee Cost by Policy")
    ax1.tick_params(axis="x", rotation=30)
    for bar, val in zip(bars1, pvs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(labels, cvar, color=colors[:len(labels)])
    ax2.set_ylabel("95% CVaR")
    ax2.set_title("Tail Risk by Policy")
    ax2.tick_params(axis="x", rotation=30)
    for bar, val in zip(bars2, cvar):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Policy Comparison: Hand-Designed vs Optimal Control", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "policy_comparison.png", dpi=160)
    plt.close(fig)
    print(f"  Policy comparison -> {out_dir / 'policy_comparison.png'}")


def save_comparison_csv(comparisons: list, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "comparison_results.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("policy,liability_pv,standard_error,cvar_95,average_spending\n")
        for c in comparisons:
            f.write(f"{c.label},{c.liability_pv:.4f},{c.standard_error:.4f},"
                    f"{c.cvar_95:.4f},{c.average_spending:.4f}\n")
    print(f"  Comparison CSV -> {path}")


# ============================================================================
# Main
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic optimal control for endowment guarantee")
    parser.add_argument("--paths", type=int, default=50_000, help="MC paths for evaluation")
    parser.add_argument("--s0", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dp-grid-s", type=int, default=25, help="DP S discretisation bins")
    parser.add_argument("--dp-grid-r", type=int, default=8, help="DP R discretisation bins")
    parser.add_argument("--rl-episodes", type=int, default=300, help="RL training episodes")
    parser.add_argument("--skip-dp", action="store_true", help="Skip DP solver")
    parser.add_argument("--skip-rl", action="store_true", help="Skip RL training")
    parser.add_argument("--ppo-episodes", type=int, default=0,
                        help="PPO training episodes (0 = skip)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- DP solver ----------
    dp_result = None
    if not args.skip_dp:
        print(f"Solving DP (grid: {args.dp_grid_s} x {args.dp_grid_r}) ...")
        dp_result = solve_dp(
            s0=args.s0,
            params=ModelParams(),
            n_s=args.dp_grid_s,
            n_r=args.dp_grid_r,
            n_scenarios=20,
            n_actions=20,
        )
        # Quick diagnostic
        dp_pv = dp_result.value_grid[0, args.dp_grid_s // 2, 0]
        print(f"  DP cost-to-go at (S0, R=0): {dp_pv:.4f}")
        plot_dp_policy_heatmaps(dp_result, OUT_DIR)
        plot_dp_value_function(dp_result, OUT_DIR)

    # ---------- REINFORCE training (analytical gradients) ----------
    rl_policy = None
    if not args.skip_rl and args.rl_episodes > 0:
        print(f"\nTraining REINFORCE policy ({args.rl_episodes} episodes, analytical) ...")
        rl_policy, loss_history = train_rl_policy(
            s0=args.s0,
            params=ModelParams(sigma=0.10),
            n_episodes=args.rl_episodes,
            lr=0.01,
            seed=args.seed,
        )
        plot_rl_training(loss_history, OUT_DIR)

    # ---------- PPO training ----------
    ppo_policy = None
    if args.ppo_episodes > 0:
        print(f"\nTraining PPO policy ({args.ppo_episodes} episodes) ...")
        ppo_policy, ppo_loss_history = train_ppo_policy(
            s0=args.s0,
            params=ModelParams(sigma=0.10),
            n_episodes=args.ppo_episodes,
            seed=args.seed,
        )
        plot_rl_training(ppo_loss_history, OUT_DIR / "ppo")

    # ---------- PPO training ----------
    ppo_policy = None
    if args.ppo_episodes > 0:
        print(f"\nTraining PPO policy ({args.ppo_episodes} episodes) ...")
        ppo_policy, ppo_loss_history = train_ppo_policy(
            s0=args.s0,
            params=ModelParams(sigma=0.10),
            n_episodes=args.ppo_episodes,
            seed=args.seed,
        )
        plot_rl_training(ppo_loss_history, OUT_DIR / "ppo")

    # ---------- Comparison ----------
    print(f"\nComparing policies ({args.paths:,} MC paths) ...")
    comparisons = compare_policies(
        s0=args.s0,
        paths=args.paths,
        dp_result=dp_result,
        rl_policy=rl_policy,
        ppo_policy=ppo_policy,
        seed=args.seed,
    )

    print("\n=== Policy Comparison ===")
    print(f"{'Policy':>25s}  {'Liability PV':>12s}  {'CVaR 95%':>10s}")
    print("-" * 52)
    for c in comparisons:
        print(f"{c.label:>25s}  {c.liability_pv:12.4f}  {c.cvar_95:10.4f}")

    plot_policy_comparison(comparisons, OUT_DIR)
    save_comparison_csv(comparisons, OUT_DIR)

    print(f"\nDone. All outputs under {OUT_DIR}/")


if __name__ == "__main__":
    main()
