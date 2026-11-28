# Additive ACI on Positive-Demand Days (`rev6`)

Means ± population standard deviation (`ddof = 0`) over `15` rolling-origin runs (`3` origins × `5` seeds `42–46`, GPU `NVIDIA GeForce GTX 1650`).
`Additive ACI (positive days)` initializes from `Pooled additive CQR (positive days)` and runs `additive_aci_positive(..., alpha=0.20, gamma=0.02, warmup=5)`, applying shift `Q` to every test row while updating scores and `alpha_t` only on positive-demand rows (`y > 0`).
Format: `3` decimals for `SPL`, `MIS`, coverage, and `Shortfall(tail)`; `4` decimals for `final Q` and `final αₜ`.

## UCI Online Retail (`uci_online_retail_processed.csv`, N = 18,000/split)

| Model | SPL | MIS (αₘ = 0.20) | Cov(all) | Cov(occ) | Cov(tail) | Shortfall(tail) | final Q | final αₜ |
|---|---|---|---|---|---|---|---|---|
| Soft + ACI | 0.416 ± 0.036 | 226.766 ± 8.502 | 0.801 ± 0.000 | 0.627 ± 0.019 | 0.187 ± 0.093 | 329.904 ± 120.621 | — | — |
| Soft + AgACI | 0.408 ± 0.036 | 219.980 ± 8.481 | 0.853 ± 0.004 | 0.671 ± 0.019 | 0.220 ± 0.101 | 322.711 ± 121.303 | — | — |
| Hybrid + Pooled additive CQR (positive days) | 0.437 ± 0.033 | 242.434 ± 5.543 | 0.694 ± 0.041 | 0.475 ± 0.080 | 0.068 ± 0.031 | 362.072 ± 103.079 | 1.4283 ± 0.5725 (static) | — |
| Soft + Pooled additive CQR (positive days) | 0.419 ± 0.035 | 229.510 ± 7.944 | 0.804 ± 0.032 | 0.550 ± 0.049 | 0.019 ± 0.021 | 368.056 ± 107.253 | 5.7357 ± 3.4344 (static) | — |
| Hybrid + Additive ACI (positive days) | 0.421 ± 0.048 | 228.050 ± 17.577 | 0.917 ± 0.008 | 0.800 ± 0.000 | 0.247 ± 0.050 | 306.309 ± 109.726 | 44.3060 ± 4.1202 | 0.1847 ± 0.0161 |
| Soft + Additive ACI (positive days) | 0.411 ± 0.049 | 221.988 ± 18.871 | 0.918 ± 0.008 | 0.800 ± 0.000 | 0.192 ± 0.047 | 312.401 ± 110.886 | 40.0165 ± 2.3511 | 0.1780 ± 0.0118 |

## Car Parts (`carparts_snyder1046.csv`, N = 6,276/split)

| Model | SPL | MIS (αₘ = 0.20) | Cov(all) | Cov(occ) | Cov(tail) | Shortfall(tail) | final Q | final αₜ |
|---|---|---|---|---|---|---|---|---|
| Soft + ACI | 0.205 ± 0.011 | 2.765 ± 0.244 | 0.800 ± 0.000 | 0.656 ± 0.025 | 0.064 ± 0.033 | 2.857 ± 0.192 | — | — |
| Soft + AgACI | 0.205 ± 0.011 | 2.761 ± 0.244 | 0.807 ± 0.002 | 0.659 ± 0.024 | 0.065 ± 0.033 | 2.836 ± 0.188 | — | — |
| Hybrid + Pooled additive CQR (positive days) | 0.218 ± 0.022 | 3.369 ± 0.352 | 0.915 ± 0.064 | 0.826 ± 0.058 | 0.305 ± 0.094 | 2.142 ± 0.312 | 1.4710 ± 0.4588 (static) | — |
| Soft + Pooled additive CQR (positive days) | 0.208 ± 0.009 | 2.854 ± 0.161 | 0.925 ± 0.013 | 0.777 ± 0.023 | 0.042 ± 0.027 | 2.514 ± 0.238 | 0.9962 ± 0.0559 (static) | — |
| Hybrid + Additive ACI (positive days) | 0.219 ± 0.022 | 3.386 ± 0.344 | 0.920 ± 0.062 | 0.837 ± 0.050 | 0.310 ± 0.092 | 2.100 ± 0.269 | 0.0000 ± 0.0000 | 0.5967 ± 0.3073 |
| Soft + Additive ACI (positive days) | 0.208 ± 0.009 | 2.858 ± 0.163 | 0.934 ± 0.007 | 0.800 ± 0.004 | 0.063 ± 0.025 | 2.336 ± 0.080 | 0.4016 ± 0.4443 | 0.2073 ± 0.1441 |

*Notes:*
- `Soft + ACI` and `Soft + AgACI` use the normalized score over all test rows without saving `final Q` or `final αₜ` (`—`).
- `Pooled additive CQR (positive days)` rows report their fixed validation-calibrated additive shift `Qn` under `final Q` (`(static)`).
- `Additive ACI (positive days)` on **UCI** raises `Cov(occ)` from `0.475`/`0.550` (static pooled additive CQR) and `0.627`/`0.671` (normalized `ACI`/`AgACI`) cleanly to **`0.800 ± 0.000`** (`0.7997`/`0.7996`) on both backbones while improving `SPL` (`0.411` vs `0.416` Soft + ACI) and lowering tail shortfall (`306.3`–`312.4` vs `322.7`–`329.9`), at the cost of higher unconditional coverage (`Cov(all) = 0.917`–`0.918`).
- On **Car Parts**, `Hybrid + Pooled additive CQR (positive days)` already over-covers positive days (`0.826`), so `Additive ACI` raises `alpha_t` (`0.5967 ± 0.3073`) and keeps its floored `final Q = 0.0000 ± 0.0000` (`Cov(occ) = 0.837 ± 0.050`), while `Soft + Additive ACI` anchors `Cov(occ)` at **`0.800 ± 0.004`** (`final Q = 0.4016 ± 0.4443`, `SPL = 0.208`).
