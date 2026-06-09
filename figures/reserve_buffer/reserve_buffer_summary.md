# Reserve Buffer Experiment

Paths per point: 100,000. Base parameters otherwise follow Table 5.1.

Reserve buffer means the reserve fund must keep a minimum cash-flow cushion; only reserve above that cushion can be used to top up endowment capital.

## S0 = 100 Results

| case | liability PV | vs base | 95% loss CVaR | CVaR vs base | terminal capital mean |
|---|---:|---:|---:|---:|---:|
| base_no_buffer | 38.9156 | +0.0000 | 65.8574 | +0.0000 | 121.4175 |
| buffer_0_5y | 36.0398 | -2.8758 | 63.1880 | -2.6694 | 115.5362 |
| buffer_1y | 33.8320 | -5.0836 | 62.1947 | -3.6627 | 110.3026 |
| buffer_2y | 31.4689 | -7.4467 | 61.4081 | -4.4493 | 104.2219 |

## Interpretation

A reserve buffer improves the guarantee because reserve cash is not exhausted by the capital-preservation top-up before annual spending is funded. The tradeoff is that the endowment principal is less strictly protected year by year.
