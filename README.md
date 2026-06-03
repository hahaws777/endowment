# Endowment Guarantee Monte Carlo

This project reproduces the Monte Carlo valuation setup from Huang, Forsyth,
and Vetzal, "Valuing Guarantees on Spending Funded by Endowments." It starts
with the risk-neutral Monte Carlo implementation, not the PIDE.

## Main quantities

- `S` is endowment capital. In the base case it follows annual exact GBM steps
  under the risk-neutral drift `r`.
- `R` is the reserve fund. The base case invests it at the risk-free rate.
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

## Risk-neutral Monte Carlo

This is a no-arbitrage valuation calculation, not a real-world forecast. Under
the base-case risk-neutral measure, endowment capital evolves as:

```text
S_next = S_current * exp((r - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z)
```

The resulting discounted guarantee losses are averaged across simulated paths.

## Run

```bash
pip install -r requirements.txt
python run_reproduction.py --paths 1000000 --s0 100 --sigma 0.10
```

Useful options:

```bash
python run_reproduction.py --paths 25000 --s0 100 --sigma 0.10 --table
python run_reproduction.py --paths 25000 --plot
pytest
```

The plot command saves `figures/figure_5_1_mc.png`.

## Validation targets

- With `S0 = 0`, the guarantee value equals the negative present value of the
  promised 20-year academic-inflation-indexed annuity, about `-81.60`.
- With `S0 = 100`, `sigma = 0.10`, `T = 20`, and many paths, the target paper
  value is approximately `-38.89`.
- A 25,000-path run should be near the same value, with visible Monte Carlo
  error.
