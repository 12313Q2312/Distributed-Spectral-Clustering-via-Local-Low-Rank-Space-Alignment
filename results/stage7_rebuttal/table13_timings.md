# Table 13 · Dual stress (feature_shift, s=0.5)

Source [per-seed CSV](stage7_autoswitch_per_seed.csv), SHA-256 `51dcf009c4a67223036349a312c85ac448a10e94e0ae6ada69e28d5bb8beab35`.

Times are arithmetic means in ms. Savings = 100 × (1 − mean AutoSwitch / mean Always_A). Negative values indicate extra cost. Empty subsets have no estimate.

| Dataset | Subset | n | Always_B | AutoSwitch | Always_A | Savings |
|---|---|---:|---:|---:|---:|---:|
| Wine | all | 10 | 39.3 | 52.0 | 15.0 | -246.02% |
| Wine | alarm | 9 | 42.1 | 56.3 | 15.0 | -275.34% |
| Wine | no_alarm | 1 | 13.5 | 13.5 | 15.3 | 12.09% |
| Breast Cancer | all | 10 | 10.0 | 53.3 | 49.9 | -6.81% |
| Breast Cancer | alarm | 9 | 10.0 | 58.1 | 50.0 | -16.15% |
| Breast Cancer | no_alarm | 1 | 10.0 | 10.0 | 48.7 | 79.45% |
| Digits | all | 10 | 96.3 | 96.3 | 1362.8 | 92.94% |
| Digits | alarm | 0 | — | — | — | — |
| Digits | no_alarm | 10 | 96.3 | 96.3 | 1362.8 | 92.94% |
| USPS | all | 10 | 768.7 | 2841.9 | 3905.8 | 27.24% |
| USPS | alarm | 6 | 735.6 | 4191.0 | 3798.8 | -10.32% |
| USPS | no_alarm | 4 | 818.2 | 818.2 | 4066.4 | 79.88% |
