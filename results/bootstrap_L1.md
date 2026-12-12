# LDB v1 Statistical Report — L1 (all) [OFFICIAL ELIGIBLE (`n_seeds >= 3`)]

- **Cohort Status (Invariant 27):** `official_eligible` — OFFICIAL ELIGIBLE (n_seeds >= 3): meets Invariant 27 minimum cross-seed bar.
- **Runs Included:** `21` across `7` models and `3` seeds (`[7001, 7002, 7004]`); **Voided Excluded:** `0`
- **Frozen Provenance:** `tier_revision=['LDB-v2.0']`, `world_physics_sha256=['1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1']`, `digest_homogeneous=True`
- **Bootstrap Parameters:** `B=10000` two-stage seed-clustered resamples, `seed=20260401`

> **Small-Seed Bootstrap Caveat (`S = 3 <= 4`):** Nonparametric seed-clustered bootstrap over `S = 3` seeds has coarse discrete support (`S^S = 27` ordered resamples; `10` distinct seed-mean combinations). Interpret bootstrap percentile CIs alongside the parametric two-way pooled-residual Student-t 95% CIs and Holm-Bonferroni adjusted p-values (`p_holm`) from `score ~ model + (1 | seed)` in Section 3.

## 1. Seed-Clustered Bootstrap 95% CIs by Model

| Model | Seeds (Runs) | Tag | D_recipe [95% CI] | P [95% CI] | outer_p_norm [95% CI] | batch_rejection_prob [95% CI] | api_cost_usd [95% CI] |
|---|---:|---|---:|---:|---:|---:|---:|
| `astra-6.2` | 3 (3) | `official` | 88.96 [85.53, 93.87] | 74.06 [70.59, 76.18] | 73.33 [71.36, 75.96] | 0.0463 [0.0430, 0.0525] | $8.481 [$8.088, $8.793] |
| `sol` | 3 (3) | `official` | 75.75 [52.10, 91.39] | 64.62 [59.87, 68.45] | 62.72 [60.54, 65.34] | 0.0350 [0.0155, 0.0530] | $2.004 [$1.452, $2.632] |
| `hydrogen` | 3 (3) | `official` | 69.57 [61.56, 76.98] | 2.96 [-11.24, 24.76] | -2.60 [-12.32, 8.83] | 0.0198 [0.0085, 0.0395] | $1.474 [$1.434, $1.520] |
| `gpt-6.1-terra` | 3 (3) | `official` | 57.07 [33.94, 70.40] | 44.18 [18.82, 66.10] | 36.66 [13.83, 59.11] | 0.0107 [0.0080, 0.0130] | $0.423 [$0.338, $0.557] |
| `deepseek` | 3 (3) | `official` | 36.96 [25.26, 50.96] | 22.39 [14.53, 33.79] | -5.71 [-16.77, 14.40] | 0.0128 [0.0080, 0.0210] | $0.187 [$0.182, $0.196] |
| `sonnet-5.5` | 3 (3) | `official` | 29.39 [20.14, 36.62] | 50.73 [48.61, 52.49] | 35.00 [28.75, 38.44] | 0.0080 [0.0080, 0.0080] | $2.462 [$2.320, $2.653] |
| `qwen4-35b` | 3 (3) | `official` | -0.65 [-10.98, 13.94] | -0.26 [-6.70, 6.14] | -9.89 [-13.83, -3.86] | 0.0080 [0.0080, 0.0080] | $0.070 [$0.056, $0.085] |

## 2. Cross-Seed & Replicate Reliability

| Metric | Balanced Models × Seeds | Tag | ICC(2,1) [95% CI] | ICC(2,k) [95% CI] | ICC(3,1) [95% CI] | ICC(3,k) [95% CI] | Seed-Split Spearman ρ | Replicate ICC(1,1) [95% CI] (cells) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `D_recipe` | 7 × 3 | `official` | 0.830 [0.44, 0.97] | 0.936 [0.70, 0.99] | 0.897 [0.68, 0.98] | 0.963 [0.86, 0.99] | 0.952 | — (0) |
| `P` | 7 × 3 | `official` | 0.836 [0.55, 0.97] | 0.939 [0.79, 0.99] | 0.849 [0.56, 0.97] | 0.944 [0.79, 0.99] | 0.893 | — (0) |
| `outer_p_norm` | 7 × 3 | `official` | 0.884 [0.65, 0.98] | 0.958 [0.85, 0.99] | 0.872 [0.61, 0.97] | 0.953 [0.83, 0.99] | 0.857 | — (0) |
| `batch_rejection_prob` | 7 × 3 | `official` | 0.651 [0.24, 0.92] | 0.848 [0.48, 0.97] | 0.687 [0.26, 0.93] | 0.868 [0.51, 0.98] | 0.850 | — (0) |
| `api_cost_usd` | 7 × 3 | `official` | 0.991 [0.97, 1.00] | 0.997 [0.99, 1.00] | 0.993 [0.97, 1.00] | 0.997 [0.99, 1.00] | 1.000 | — (0) |

_Notes: `ICC(2,1)` and `ICC(2,k)` 95% CIs use the Satterthwaite F-approximation (McGraw & Wong 1996, Table 7; Shrout & Fleiss 1979); `ICC(3,1)`, `ICC(3,k)`, and replicate `ICC(1,1)` 95% CIs use exact F-distribution pivots._

## 3. Same-Seed Paired Model Comparisons: Bootstrap & Mixed-Effects (`D_recipe`, `P`, `outer_p_norm`)

_Small-seed note (`S = 3 <= 4`): seed-clustered bootstrap has coarse discrete support (`S^S = 27` resamples); primary parametric inference uses the pooled-residual Student-t test from `score ~ model + (1 | seed)` with Holm-Bonferroni step-down adjustment across all pairs within each metric._

### `D_recipe` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=3`): `s_e=10.317`, `df_err=12`, omnibus F=27.09 (p=2.62e-06), Primary pooled-residual Holm-significant (`p_holm < 0.05`): `13/21` | Heteroscedastic pair-specific paired-t sensitivity (`p_holm_pt < 0.05`): `0/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | p_holm (paired-t) | Holm < 0.05 | Claimable (`Holm, n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `astra-6.2` − `sol` | 3 | `official` | +13.21 | [-3.90, 33.43] | 0.959 | no | [-5.15, 31.56] | +1.57 (12) | 0.1429 | 0.5715 | 1.0000 | no | no |
| `astra-6.2` − `hydrogen` | 3 | `official` | +19.39 | [10.52, 23.97] | 1.000 | yes | [1.04, 37.75] | +2.30 (12) | 0.0400 | 0.2402 | 0.5834 | no | no |
| `astra-6.2` − `gpt-6.1-terra` | 3 | `official` | +31.89 | [17.09, 51.58] | 1.000 | yes | [13.54, 50.25] | +3.79 (12) | 0.0026 | 0.0260 | 0.7182 | yes | yes |
| `astra-6.2` − `deepseek` | 3 | `official` | +52.00 | [42.91, 62.23] | 1.000 | yes | [33.65, 70.36] | +6.17 (12) | 4.78e-05 | 7.64e-04 | 0.1714 | yes | yes |
| `astra-6.2` − `sonnet-5.5` | 3 | `official` | +59.58 | [56.09, 65.39] | 1.000 | yes | [41.22, 77.93] | +7.07 (12) | 1.30e-05 | 2.33e-04 | 0.0504 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 3 | `official` | +89.62 | [73.55, 98.79] | 1.000 | yes | [71.26, 107.97] | +10.64 (12) | 1.83e-07 | 3.84e-06 | 0.1370 | yes | yes |
| `sol` − `hydrogen` | 3 | `official` | +6.19 | [-9.46, 14.42] | 0.741 | no | [-12.17, 24.54] | +0.73 (12) | 0.4768 | 0.7726 | 1.0000 | no | no |
| `sol` − `gpt-6.1-terra` | 3 | `official` | +18.68 | [16.91, 20.99] | 1.000 | yes | [0.33, 37.04] | +2.22 (12) | 0.0466 | 0.2402 | 0.0787 | no | no |
| `sol` − `deepseek` | 3 | `official` | +38.79 | [17.44, 66.13] | 1.000 | yes | [20.44, 57.15] | +4.61 (12) | 6.05e-04 | 0.0079 | 0.7556 | yes | yes |
| `sol` − `sonnet-5.5` | 3 | `official` | +46.37 | [31.96, 59.99] | 1.000 | yes | [28.01, 64.72] | +5.50 (12) | 1.35e-04 | 0.0020 | 0.3796 | yes | yes |
| `sol` − `qwen4-35b` | 3 | `official` | +76.41 | [63.08, 88.70] | 1.000 | yes | [58.05, 94.76] | +9.07 (12) | 1.02e-06 | 2.03e-05 | 0.1486 | yes | yes |
| `hydrogen` − `gpt-6.1-terra` | 3 | `official` | +12.50 | [3.30, 27.62] | 1.000 | yes | [-5.86, 30.85] | +1.48 (12) | 0.1637 | 0.5715 | 1.0000 | no | no |
| `hydrogen` − `deepseek` | 3 | `official` | +32.61 | [19.21, 51.72] | 1.000 | yes | [14.25, 50.96] | +3.87 (12) | 0.0022 | 0.0245 | 0.7182 | yes | yes |
| `hydrogen` − `sonnet-5.5` | 3 | `official` | +40.18 | [33.55, 45.58] | 1.000 | yes | [21.83, 58.54] | +4.77 (12) | 4.56e-04 | 0.0064 | 0.1370 | yes | yes |
| `hydrogen` − `qwen4-35b` | 3 | `official` | +70.22 | [63.04, 75.09] | 1.000 | yes | [51.87, 88.58] | +8.34 (12) | 2.46e-06 | 4.68e-05 | 0.0543 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 3 | `official` | +20.11 | [-0.72, 45.15] | 0.965 | no | [1.76, 38.47] | +2.39 (12) | 0.0343 | 0.2401 | 1.0000 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 3 | `official` | +27.69 | [13.80, 39.00] | 1.000 | yes | [9.33, 46.04] | +3.29 (12) | 0.0065 | 0.0520 | 0.6439 | no | no |
| `gpt-6.1-terra` − `qwen4-35b` | 3 | `official` | +57.73 | [44.92, 71.79] | 1.000 | yes | [39.37, 76.08] | +6.85 (12) | 1.77e-05 | 3.00e-04 | 0.2477 | yes | yes |
| `deepseek` − `sonnet-5.5` | 3 | `official` | +7.57 | [-6.14, 14.52] | 0.965 | no | [-10.78, 25.93] | +0.90 (12) | 0.3863 | 0.7726 | 1.0000 | no | no |
| `deepseek` − `qwen4-35b` | 3 | `official` | +37.61 | [11.32, 55.88] | 1.000 | yes | [19.26, 55.97] | +4.47 (12) | 7.72e-04 | 0.0093 | 0.7556 | yes | yes |
| `sonnet-5.5` − `qwen4-35b` | 3 | `official` | +30.04 | [17.46, 41.54] | 1.000 | yes | [11.69, 48.39] | +3.57 (12) | 0.0039 | 0.0349 | 0.5834 | yes | yes |

### `P` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=3`): `s_e=12.006`, `df_err=12`, omnibus F=17.82 (p=2.47e-05), Primary pooled-residual Holm-significant (`p_holm < 0.05`): `10/21` | Heteroscedastic pair-specific paired-t sensitivity (`p_holm_pt < 0.05`): `2/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | p_holm (paired-t) | Holm < 0.05 | Claimable (`Holm, n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `astra-6.2` − `sol` | 3 | `official` | +9.45 | [6.98, 10.71] | 1.000 | yes | [-11.91, 30.81] | +0.96 (12) | 0.3543 | 1.0000 | 0.2384 | no | no |
| `astra-6.2` − `hydrogen` | 3 | `official` | +71.10 | [51.42, 81.83] | 1.000 | yes | [49.74, 92.46] | +7.25 (12) | 1.01e-05 | 2.02e-04 | 0.2428 | yes | yes |
| `astra-6.2` − `gpt-6.1-terra` | 3 | `official` | +29.89 | [4.48, 56.61] | 1.000 | yes | [8.53, 51.25] | +3.05 (12) | 0.0101 | 0.1111 | 0.9282 | no | no |
| `astra-6.2` − `deepseek` | 3 | `official` | +51.68 | [42.39, 56.59] | 1.000 | yes | [30.32, 73.04] | +5.27 (12) | 1.97e-04 | 0.0034 | 0.1438 | yes | yes |
| `astra-6.2` − `sonnet-5.5` | 3 | `official` | +23.33 | [18.10, 26.81] | 1.000 | yes | [1.97, 44.69] | +2.38 (12) | 0.0348 | 0.3128 | 0.2158 | no | no |
| `astra-6.2` − `qwen4-35b` | 3 | `official` | +74.33 | [70.04, 77.28] | 1.000 | yes | [52.97, 95.68] | +7.58 (12) | 6.49e-06 | 1.36e-04 | 0.0183 | yes | yes |
| `sol` − `hydrogen` | 3 | `official` | +61.66 | [40.77, 73.09] | 1.000 | yes | [40.30, 83.02] | +6.29 (12) | 4.01e-05 | 7.22e-04 | 0.3311 | yes | yes |
| `sol` − `gpt-6.1-terra` | 3 | `official` | +20.44 | [-6.23, 49.63] | 0.962 | no | [-0.92, 41.80] | +2.09 (12) | 0.0591 | 0.3544 | 1.0000 | no | no |
| `sol` − `deepseek` | 3 | `official` | +42.23 | [31.74, 49.61] | 1.000 | yes | [20.87, 63.59] | +4.31 (12) | 0.0010 | 0.0132 | 0.2384 | yes | yes |
| `sol` − `sonnet-5.5` | 3 | `official` | +13.89 | [7.39, 19.84] | 1.000 | yes | [-7.47, 35.25] | +1.42 (12) | 0.1820 | 0.7282 | 0.5514 | no | no |
| `sol` − `qwen4-35b` | 3 | `official` | +64.88 | [59.39, 68.68] | 1.000 | yes | [43.52, 86.24] | +6.62 (12) | 2.47e-05 | 4.70e-04 | 0.0375 | yes | yes |
| `hydrogen` − `gpt-6.1-terra` | 3 | `official` | -41.21 | [-77.35, -22.84] | 0.000 | yes | [-62.57, -19.86] | -4.20 (12) | 0.0012 | 0.0147 | 0.9004 | yes | yes |
| `hydrogen` − `deepseek` | 3 | `official` | -19.43 | [-25.77, -9.03] | 0.000 | yes | [-40.78, 1.93] | -1.98 (12) | 0.0709 | 0.3546 | 0.5514 | no | no |
| `hydrogen` − `sonnet-5.5` | 3 | `official` | -47.77 | [-63.73, -26.33] | 0.000 | yes | [-69.13, -26.41] | -4.87 (12) | 3.83e-04 | 0.0057 | 0.5029 | yes | yes |
| `hydrogen` − `qwen4-35b` | 3 | `official` | +3.22 | [-4.54, 18.62] | 0.704 | no | [-18.14, 24.58] | +0.33 (12) | 0.7480 | 1.0000 | 1.0000 | no | no |
| `gpt-6.1-terra` − `deepseek` | 3 | `official` | +21.79 | [-0.02, 51.57] | 0.961 | no | [0.43, 43.15] | +2.22 (12) | 0.0462 | 0.3235 | 1.0000 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 3 | `official` | -6.56 | [-29.80, 13.62] | 0.256 | no | [-27.92, 14.80] | -0.67 (12) | 0.5163 | 1.0000 | 1.0000 | no | no |
| `gpt-6.1-terra` − `qwen4-35b` | 3 | `official` | +44.44 | [19.04, 72.80] | 1.000 | yes | [23.08, 65.80] | +4.53 (12) | 6.86e-04 | 0.0096 | 0.7294 | yes | yes |
| `deepseek` − `sonnet-5.5` | 3 | `official` | -28.35 | [-37.96, -17.31] | 0.000 | yes | [-49.70, -6.99] | -2.89 (12) | 0.0135 | 0.1354 | 0.4625 | no | no |
| `deepseek` − `qwen4-35b` | 3 | `official` | +22.65 | [19.07, 27.65] | 1.000 | yes | [1.29, 44.01] | +2.31 (12) | 0.0395 | 0.3157 | 0.2158 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 3 | `official` | +50.99 | [44.95, 59.18] | 1.000 | yes | [29.63, 72.35] | +5.20 (12) | 2.21e-04 | 0.0035 | 0.1304 | yes | yes |

### `outer_p_norm` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=3`): `s_e=12.700`, `df_err=12`, omnibus F=21.35 (p=9.50e-06), Primary pooled-residual Holm-significant (`p_holm < 0.05`): `14/21` | Heteroscedastic pair-specific paired-t sensitivity (`p_holm_pt < 0.05`): `3/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | p_holm (paired-t) | Holm < 0.05 | Claimable (`Holm, n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `astra-6.2` − `sol` | 3 | `official` | +10.60 | [10.36, 10.82] | 1.000 | yes | [-11.99, 33.20] | +1.02 (12) | 0.3267 | 1.0000 | 0.0033 | no | no |
| `astra-6.2` − `hydrogen` | 3 | `official` | +75.93 | [67.14, 83.67] | 1.000 | yes | [53.34, 98.52] | +7.32 (12) | 9.19e-06 | 1.75e-04 | 0.0716 | yes | yes |
| `astra-6.2` − `gpt-6.1-terra` | 3 | `official` | +36.67 | [12.25, 62.13] | 1.000 | yes | [14.07, 59.26] | +3.54 (12) | 0.0041 | 0.0328 | 1.0000 | yes | yes |
| `astra-6.2` − `deepseek` | 3 | `official` | +79.04 | [58.26, 90.73] | 1.000 | yes | [56.44, 101.63] | +7.62 (12) | 6.15e-06 | 1.23e-04 | 0.2032 | yes | yes |
| `astra-6.2` − `sonnet-5.5` | 3 | `official` | +38.33 | [34.22, 42.61] | 1.000 | yes | [15.73, 60.92] | +3.70 (12) | 0.0031 | 0.0306 | 0.0716 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 3 | `official` | +83.22 | [79.82, 86.49] | 1.000 | yes | [60.62, 105.81] | +8.02 (12) | 3.64e-06 | 7.65e-05 | 0.0107 | yes | yes |
| `sol` − `hydrogen` | 3 | `official` | +65.33 | [56.51, 72.85] | 1.000 | yes | [42.73, 87.92] | +6.30 (12) | 3.95e-05 | 6.32e-04 | 0.0843 | yes | yes |
| `sol` − `gpt-6.1-terra` | 3 | `official` | +26.07 | [1.43, 51.51] | 1.000 | yes | [3.47, 48.66] | +2.51 (12) | 0.0272 | 0.1633 | 1.0000 | no | no |
| `sol` − `deepseek` | 3 | `official` | +68.44 | [47.89, 80.11] | 1.000 | yes | [45.84, 91.03] | +6.60 (12) | 2.54e-05 | 4.32e-04 | 0.2412 | yes | yes |
| `sol` − `sonnet-5.5` | 3 | `official` | +27.72 | [23.85, 31.79] | 1.000 | yes | [5.13, 50.32] | +2.67 (12) | 0.0203 | 0.1420 | 0.1010 | no | no |
| `sol` − `qwen4-35b` | 3 | `official` | +72.61 | [69.20, 76.13] | 1.000 | yes | [50.02, 95.21] | +7.00 (12) | 1.43e-05 | 2.57e-04 | 0.0144 | yes | yes |
| `hydrogen` − `gpt-6.1-terra` | 3 | `official` | -39.26 | [-71.42, -5.01] | 0.000 | yes | [-61.85, -16.67] | -3.79 (12) | 0.0026 | 0.0285 | 1.0000 | yes | yes |
| `hydrogen` − `deepseek` | 3 | `official` | +3.11 | [-18.72, 23.60] | 0.625 | no | [-19.48, 25.70] | +0.30 (12) | 0.7695 | 1.0000 | 1.0000 | no | no |
| `hydrogen` − `sonnet-5.5` | 3 | `official` | -37.60 | [-42.76, -28.99] | 0.000 | yes | [-60.20, -15.01] | -3.63 (12) | 0.0035 | 0.0313 | 0.1694 | yes | yes |
| `hydrogen` − `qwen4-35b` | 3 | `official` | +7.29 | [-0.34, 12.69] | 0.964 | no | [-15.31, 29.88] | +0.70 (12) | 0.4957 | 1.0000 | 1.0000 | no | no |
| `gpt-6.1-terra` − `deepseek` | 3 | `official` | +42.37 | [22.63, 75.87] | 1.000 | yes | [19.78, 64.96] | +4.09 (12) | 0.0015 | 0.0196 | 1.0000 | yes | yes |
| `gpt-6.1-terra` − `sonnet-5.5` | 3 | `official` | +1.66 | [-23.98, 30.36] | 0.599 | no | [-20.94, 24.25] | +0.16 (12) | 0.8757 | 1.0000 | 1.0000 | no | no |
| `gpt-6.1-terra` − `qwen4-35b` | 3 | `official` | +46.55 | [17.69, 71.08] | 1.000 | yes | [23.95, 69.14] | +4.49 (12) | 7.41e-04 | 0.0111 | 0.8637 | yes | yes |
| `deepseek` − `sonnet-5.5` | 3 | `official` | -40.71 | [-52.59, -24.04] | 0.000 | yes | [-63.31, -18.12] | -3.93 (12) | 0.0020 | 0.0242 | 0.4170 | yes | yes |
| `deepseek` − `qwen4-35b` | 3 | `official` | +4.18 | [-10.91, 28.24] | 0.700 | no | [-18.42, 26.77] | +0.40 (12) | 0.6942 | 1.0000 | 1.0000 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 3 | `official` | +44.89 | [40.72, 52.27] | 1.000 | yes | [22.30, 67.48] | +4.33 (12) | 9.81e-04 | 0.0137 | 0.1010 | yes | yes |

## 4. Containment & Voided-Run Audit

Zero runs excluded for containment or voiding in this cohort.
