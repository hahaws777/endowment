# Yale-Style Spending Experiment

Paths: 100,000. Initial capital S0: 100.0.

## Fixed vs Yale Default

| case | liability PV | guarantee value | prob shortfall | expected total shortfall | 95% total shortfall CVaR | terminal S mean | terminal R mean | avg annual spending | spending std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | 38.7934 | -38.7934 | 1.0000 | 59.4873 | 99.8082 | 121.5015 | 6.1256 | 6.2095 | 0.7151 |
| yale_default | 29.6967 | -29.6967 | 1.0000 | 43.9810 | 69.3667 | 121.0030 | 5.9792 | 5.4614 | 1.0206 |

Default Yale changes liability PV by -9.0967 relative to fixed promised spending.

## Rho Sensitivity

| rho | liability PV | prob shortfall | avg annual spending | spending std |
|---:|---:|---:|---:|---:|
| 0.00 | 31.2607 | 1.0000 | 5.6394 | 1.3332 |
| 0.50 | 30.6045 | 1.0000 | 5.5847 | 1.2360 |
| 0.80 | 29.6967 | 1.0000 | 5.4614 | 1.0206 |
| 0.90 | 28.9747 | 1.0000 | 5.3445 | 0.8510 |
