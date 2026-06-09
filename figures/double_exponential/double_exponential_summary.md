# Double-Exponential Jump Experiment

Curve paths per point: 100,000. Parameter sweep paths per point: 50,000.

The double-exponential model uses log jumps with an exponential right tail and an exponential left tail. Risk-neutral drift is adjusted by `lambda * (E[exp(Y)] - 1)`.

## S0 = 100 Results

| case | liability PV | vs base | 95% loss CVaR | CVaR vs base | terminal mean |
|---|---:|---:|---:|---:|---:|
| base_gbm | 38.9156 | +0.0000 | 65.8574 | +0.0000 | 121.4175 |
| merton_lognormal_jump | 36.7532 | -2.1625 | 74.9899 | +9.1325 | 112.4727 |
| double_exponential_jump | 37.3709 | -1.5447 | 75.5466 | +9.6892 | 115.3282 |
| high_vol_diffusion | 52.0541 | +13.1385 | 77.2191 | +11.3617 | 147.9729 |

## Parameter Sweep Note

Best CVaR in the tested double-exponential grid was p_up=0.4, eta_down=2.0, with liability PV 39.5105 and CVaR 71.7015.

In this experiment, double-exponential jumps improve over the high-volatility diffusion approximation but do not dominate the base GBM or the paper's Merton jump case on tail risk.
