# Endowment Guarantee Monte Carlo

This project reproduces the Section 5 numerical examples from Huang, Forsyth,
and Vetzal, "Valuing Guarantees on Spending Funded by Endowments." The base
engine is annual exact-step Monte Carlo, with a small optimal-switching helper
for the Figure 5.4-style comparison.

## Main quantities

- `S` is endowment capital. It follows annual exact GBM or jump-diffusion steps.
- `R` is the reserve fund. It can be invested at the risk-free rate or in the
  same risky asset as `S`.
- `E_i` is the promised annual spending cash flow at time `t_i`.
- `D_i` is the actual spending-rule disbursement capacity funded by real gains
  and then reserve.
- `G_i = max(0, E_i - D_i)` is the guarantee cash flow paid by the guarantor.

The reported guarantee value is negative because it is from the guarantor's
perspective:

```text
guarantee_value = -mean(PV guarantee losses)
```

The positive number `liability_pv` is the beneficiary-side present value of
guarantee payments.

## Monte Carlo model

The base no-arbitrage calculation uses the risk-neutral measure. Under the
GBM base case, endowment capital evolves as:

```text
S_next = S_current * exp((r - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z)
```

The resulting discounted guarantee losses are averaged across simulated paths.
For the expected-value figures, paths use the real-world drift
`xi = r + lambda_R * sigma` and the cash flows are still discounted at `r`.
Jump-diffusion paths use the adjustment `r - lambda * (E[eta - 1])`. The
paper-style Figure 5.5 case uses lognormal Merton jumps. An experimental Kou
double-exponential jump variant is also available; its log jump is positive
exponential with probability `p_up` and negative exponential otherwise.

## Run

```bash
pip install -r requirements.txt
python run_reproduction.py --paths 1000000 --s0 100 --sigma 0.10
```

Useful options:

```bash
python run_reproduction.py --paths 25000 --s0 100 --sigma 0.10 --table
python run_reproduction.py --paths 25000 --plot
python run_reproduction.py --figure 5.2 --paths 25000
python run_reproduction.py --paths 25000 --jump-lambda 0.1 --double-exp-jump
python run_reproduction.py --figure all --paths 1000000
pytest
```

The plot commands save figures under `figures/`.

## Section 5 figures

- `--figure 5.1`: base case, `sigma = 0.0, 0.10, 0.30`.
- `--figure 5.2`: reserve invested risk-free versus in the risky asset.
- `--figure 5.3`: reserve cap `Cr = 0.0, 0.15, 0.30`.
- `--figure 5.4`: optimal one-time switch comparison, saved as
  `figures/figure_5_4_pide.png`.
- `--figure 5.5`: jump diffusion with `lambda = 0.10, mu = -0.90,
  gamma = 0.45`, plus base and `sigma = 0.2811` comparisons.
- `--figure 5.5-dej`: Figure 5.5 plus a double-exponential jump variant with
  `p_up = 0.20`, `eta_up = 5.00`, and `eta_down = 1.20`.
- `--figure 5.6`: no spending when the endowment is underwater.
- `--figure 5.7`: initial reserve allocations of `0%`, `10%`, and `20%`.
- `--figure 5.8`: one sample path with `S0 = 200`.
- `--figure 5.9`: preserving versus not preserving capital year by year.
- `--figure 5.10`: expected value under the real-world measure with
  `lambda_R = 0.30`.

The default is intentionally high precision (`1,000,000` paths). Use
`--paths 25000` while developing or checking that the pipeline works.

## Standalone experiments

These scripts generate presentation-ready figures, CSV results, and short
Markdown summaries for the current extension experiments:

```bash
python run_double_exponential_experiment.py --paths 100000 --sweep-paths 50000
python run_reserve_buffer_experiment.py --paths 100000
python run_reserve_parameter_plane.py --paths 100000
python run_yale_spending_experiment.py --paths 100000
```

- `run_double_exponential_experiment.py` writes to `figures/double_exponential/`.
- `run_reserve_buffer_experiment.py` writes to `figures/reserve_buffer/`.
- `run_reserve_parameter_plane.py` sweeps reserve cap by initial capital and
  writes to `figures/reserve_cap_initial_value/`.
- `run_yale_spending_experiment.py` compares the fixed promised expense rule
  against a Yale-style smoothed spending rule and writes to
  `figures/yale_spending/`.


### Pareto frontier: spending rules (`run_spending_pareto.py`)

Sweeps five strategy families (fixed, Yale smoothing, percent-of-capital,
hybrid floor+percent, and reserve-triggered dual-rate) across their parameter
spaces and maps the full 3-D trade-off among expected total spending, expected
terminal capital, and guarantee present value.

```bash
python run_spending_pareto.py --paths 50000
```

Output:

- `figures/pareto/pareto_3d.png`: 3-D scatter of all strategies, Pareto
  frontier highlighted.
- `figures/pareto/spending_vs_guarantee.png`, `terminal_vs_guarantee.png`,
  `spending_vs_terminal.png`: 2-D projections.
- `figures/pareto/pareto_results.csv`: full results table.

## Spending modes

Five spending rules are available via `spending_mode` in `ModelParams`:

| Mode               | Description                                                  | Key parameters                            |
|--------------------|--------------------------------------------------------------|-------------------------------------------|
| `fixed`            | Deterministic annuity with academic-inflation growth (paper) | `e0_rate`                                 |
| `yale_smoothing`   | Smoothed spending with collars (Yale model)                  | `yale_spending_rate`, `yale_rho`          |
| `percent_of_capital` | Constant fraction of beginning-of-period capital           | `percent_spending_rate`                   |
| `hybrid`           | Floor (percentage of `S0`, grown at inflation) + percent     | `hybrid_floor_rate`, `percent_spending_rate` |
| `reserve_dual`     | High rate when reserve above threshold, low rate otherwise   | `high_spend_rate`, `low_spend_rate`, `reserve_threshold` |

## Validation targets

- With `S0 = 0`, the guarantee value equals the negative present value of the
  promised 20-year academic-inflation-indexed annuity, about `-81.60`.
- With `S0 = 100`, `sigma = 0.10`, `T = 20`, and many paths, the target paper
  value is approximately `-38.89`.
- A 25,000-path run should be near the same value, with visible Monte Carlo
  error.
