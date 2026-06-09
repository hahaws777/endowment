"""Command-line reproduction script for the endowment guarantee Monte Carlo."""

from __future__ import annotations

import argparse
from math import exp

from endow_mc.params import ModelParams
from endow_mc.plots import FIGURE_GENERATORS, generate_figures
from endow_mc.simulation import simulate_guarantee_value


def pv_real_annuity(params: ModelParams) -> float:
    return sum(
        exp(-params.r * i * params.dt)
        * params.e0_rate
        * exp(params.academic_inflation_rate * i * params.dt)
        * params.dt
        for i in range(1, params.n_steps + 1)
    )


def print_result(label: str, result) -> None:
    print(label)
    print(f"  guarantee_value:   {result.guarantee_value: .6f}")
    print(f"  liability_pv:      {result.liability_pv: .6f}")
    print(f"  standard_error:    {result.standard_error: .6f}")
    print(f"  standard_deviation:{result.standard_deviation: .6f}")
    print(f"  loss_cvar_95:      {result.cvar_95: .6f}")
    if result.terminal_capital_mean is not None:
        print(f"  terminal_cap_mean: {result.terminal_capital_mean: .6f}")
        print(f"  terminal_cap_std:  {result.terminal_capital_std: .6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=1_000_000)
    parser.add_argument("--s0", type=float, default=100.0)
    parser.add_argument("--sigma", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--jump-lambda", type=float, default=0.0)
    parser.add_argument(
        "--double-exp-jump",
        action="store_true",
        help="Use the double-exponential jump variant instead of lognormal jumps.",
    )
    parser.add_argument("--plot", action="store_true", help="Generate figures/figure_5_1_mc.png")
    parser.add_argument(
        "--figure",
        choices=["all", *FIGURE_GENERATORS.keys()],
        help="Generate one Section 5 figure, e.g. 5.2, or all figures.",
    )
    parser.add_argument(
        "--table",
        action="store_true",
        help="Print Appendix A.3-style path convergence table.",
    )
    args = parser.parse_args()

    params = ModelParams(
        sigma=args.sigma,
        jump_lambda=args.jump_lambda,
        jump_model="double_exponential" if args.double_exp_jump else "lognormal",
    )
    result = simulate_guarantee_value(
        s0=args.s0,
        paths=args.paths,
        params=params,
        seed=args.seed,
    )
    print_result(f"Base run: S0={args.s0}, sigma={args.sigma}, paths={args.paths}", result)

    annuity = pv_real_annuity(params)
    zero_result = simulate_guarantee_value(s0=0.0, paths=1_000, params=params, seed=args.seed)
    print()
    print(f"S0=0 validation: guarantee_value={zero_result.guarantee_value:.6f}")
    print(f"Negative PV of promised real annuity: {-annuity:.6f}")

    if abs(result.guarantee_value - (-38.89)) > 2.0 and args.s0 == 100.0 and args.sigma == 0.10:
        print()
        print("Diagnostic: result is far from the paper target -38.89.")
        print("Review spending-rule ordering, reserve cap, and whether annual withdrawals start at t=1.")

    if args.table:
        print()
        print("Appendix A.3-style convergence table for S0=100, sigma=0.10")
        print("paths,guarantee_value,standard_error,liability_pv,cvar_95")
        for paths in [1_000, 5_000, 10_000, 25_000, 100_000, 1_000_000]:
            table_result = simulate_guarantee_value(
                s0=100.0,
                paths=paths,
                params=ModelParams(sigma=0.10),
                seed=args.seed,
            )
            print(
                f"{paths},{table_result.guarantee_value:.6f},"
                f"{table_result.standard_error:.6f},{table_result.liability_pv:.6f},"
                f"{table_result.cvar_95:.6f}"
            )

    figure = args.figure or ("5.1" if args.plot else None)
    if figure:
        outputs = generate_figures(figure=figure, paths=args.paths, seed=args.seed)
        print()
        for output in outputs:
            print(f"Saved plot: {output}")


if __name__ == "__main__":
    main()
