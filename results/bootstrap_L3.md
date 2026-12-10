# LDB v1 Statistical Report — L3 (sealed_leaderboard) [OFFICIAL ELIGIBLE (`n_seeds >= 3`)]

- **Cohort Status (Invariant 27):** `official_eligible` — OFFICIAL ELIGIBLE (n_seeds >= 3): meets Invariant 27 minimum cross-seed bar.
- **Runs Included:** `35` across `7` models and `4` seeds (`[7001, 7004, 7007, 7009]`); **Voided Excluded:** `0`
- **Frozen Provenance:** `tier_revision=['LDB-v2.0']`, `world_physics_sha256=['1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1']`, `digest_homogeneous=True`
- **Bootstrap Parameters:** `B=10000` two-stage seed-clustered resamples, `seed=20260401`

> **Small-Seed Bootstrap Caveat (`S = 4 <= 4`):** Nonparametric seed-clustered bootstrap over `S = 4` seeds has coarse discrete support (`S^S = 256` ordered resamples; `35` distinct seed-mean combinations). Interpret bootstrap percentile CIs alongside the parametric two-way pooled-residual Student-t 95% CIs and Holm-Bonferroni adjusted p-values (`p_holm`) from `score ~ model + (1 | seed)` in Section 3.

## 1. Seed-Clustered Bootstrap 95% CIs by Model

| Model | Seeds (Runs) | Tag | D_recipe [95% CI] | P [95% CI] | outer_p_norm [95% CI] | batch_rejection_prob [95% CI] | api_cost_usd [95% CI] |
|---|---:|---|---:|---:|---:|---:|---:|
| `gpt-6.1-terra` | 4 (5) | `official` | 54.45 [39.87, 68.49] | 30.91 [22.31, 40.30] | 25.17 [11.25, 40.67] | 0.1511 [0.0118, 0.3166] | $0.633 [$0.504, $0.754] |
| `astra-6.2` | 4 (5) | `official` | 50.84 [29.91, 71.77] | 59.75 [57.56, 61.53] | 60.61 [56.28, 63.71] | 0.2018 [0.0246, 0.3790] | $9.831 [$9.463, $10.342] |
| `sol` | 4 (5) | `official` | 41.80 [24.60, 59.36] | 47.19 [40.82, 52.98] | 39.74 [33.36, 43.90] | 0.1064 [0.0084, 0.2941] | $2.650 [$2.500, $2.798] |
| `sonnet-5.5` | 4 (5) | `official` | 39.15 [31.17, 47.80] | 14.60 [7.52, 28.57] | -5.13 [-20.80, 11.49] | 0.0120 [0.0080, 0.0240] | $2.950 [$2.717, $3.230] |
| `hydrogen` | 4 (5) | `official` | 7.02 [-17.68, 49.25] | 9.01 [-12.29, 32.10] | 3.21 [-23.66, 30.08] | 0.7489 [0.3374, 0.9970] | $1.934 [$1.828, $2.069] |
| `qwen4-35b` | 4 (5) | `official` | 5.68 [-7.99, 20.35] | -9.36 [-14.19, -2.78] | -18.47 [-31.24, -2.73] | 0.3957 [0.1254, 0.6661] | $0.085 [$0.073, $0.096] |
| `deepseek` | 4 (5) | `official` | 0.43 [-12.90, 13.75] | 4.24 [-2.80, 10.46] | -2.53 [-26.43, 13.08] | 0.3799 [0.0080, 0.8757] | $0.283 [$0.261, $0.305] |

## 2. Cross-Seed & Replicate Reliability

| Metric | Balanced Models × Seeds | Tag | ICC(2,1) [95% CI] | ICC(2,k) [95% CI] | ICC(3,1) [95% CI] | ICC(3,k) [95% CI] | Seed-Split Spearman ρ | Replicate ICC(1,1) [95% CI] (cells) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `D_recipe` | 7 × 4 | `official` | 0.429 [0.05, 0.83] | 0.750 [0.16, 0.95] | 0.404 [0.04, 0.82] | 0.731 [0.13, 0.95] | 0.714 | 0.703 [0.06, 0.94] (7) |
| `P` | 7 × 4 | `official` | 0.794 [0.50, 0.95] | 0.939 [0.80, 0.99] | 0.841 [0.59, 0.97] | 0.955 [0.85, 0.99] | 0.929 | 0.724 [0.10, 0.95] (7) |
| `outer_p_norm` | 7 × 4 | `official` | 0.681 [0.33, 0.92] | 0.895 [0.66, 0.98] | 0.762 [0.45, 0.95] | 0.928 [0.77, 0.99] | 0.833 | 0.561 [-0.18, 0.91] (7) |
| `batch_rejection_prob` | 7 × 4 | `official` | 0.312 [-0.04, 0.78] | 0.644 [-0.20, 0.93] | 0.295 [-0.04, 0.76] | 0.626 [-0.21, 0.93] | 0.608 | 0.211 [-0.54, 0.79] (7) |
| `api_cost_usd` | 7 × 4 | `official` | 0.996 [0.99, 1.00] | 0.999 [1.00, 1.00] | 0.997 [0.99, 1.00] | 0.999 [1.00, 1.00] | 1.000 | 0.988 [0.94, 1.00] (7) |

_Notes: `ICC(2,1)` and `ICC(2,k)` 95% CIs use the Satterthwaite F-approximation (McGraw & Wong 1996, Table 7; Shrout & Fleiss 1979); `ICC(3,1)`, `ICC(3,k)`, and replicate `ICC(1,1)` 95% CIs use exact F-distribution pivots._

## 3. Same-Seed Paired Model Comparisons: Bootstrap & Mixed-Effects (`D_recipe`, `P`, `outer_p_norm`)

_Small-seed note (`S = 4 <= 4`): seed-clustered bootstrap has coarse discrete support (`S^S = 256` resamples); primary parametric inference uses the pooled-residual Student-t test from `score ~ model + (1 | seed)` with Holm-Bonferroni step-down adjustment across all pairs within each metric._

### `D_recipe` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=4`): `s_e=24.093`, `df_err=18`, omnibus F=3.71 (p=0.0140), Holm-significant (`p_holm < 0.05`): `0/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | Holm < 0.05 | Claimable (`n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| `gpt-6.1-terra` − `astra-6.2` | 4 | `official` | +3.61 | [-20.76, 34.02] | 0.584 | no | [-32.18, 39.40] | +0.21 (18) | 0.8345 | 1.0000 | no | no |
| `gpt-6.1-terra` − `sol` | 4 | `official` | +12.65 | [-12.90, 36.53] | 0.818 | no | [-23.15, 48.44] | +0.74 (18) | 0.4675 | 1.0000 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 4 | `official` | +15.29 | [-2.20, 34.14] | 0.958 | no | [-20.50, 51.09] | +0.90 (18) | 0.3812 | 1.0000 | no | no |
| `gpt-6.1-terra` − `hydrogen` | 4 | `official` | +47.42 | [10.11, 78.10] | 0.996 | yes | [11.63, 83.22] | +2.78 (18) | 0.0123 | 0.2206 | no | yes |
| `gpt-6.1-terra` − `qwen4-35b` | 4 | `official` | +48.76 | [22.10, 72.74] | 1.000 | yes | [12.97, 84.56] | +2.86 (18) | 0.0104 | 0.1967 | no | yes |
| `gpt-6.1-terra` − `deepseek` | 4 | `official` | +54.02 | [40.17, 62.98] | 1.000 | yes | [18.23, 89.81] | +3.17 (18) | 0.0053 | 0.1111 | no | yes |
| `astra-6.2` − `sol` | 4 | `official` | +9.03 | [1.76, 17.13] | 0.997 | yes | [-26.76, 44.83] | +0.53 (18) | 0.6024 | 1.0000 | no | yes |
| `astra-6.2` − `sonnet-5.5` | 4 | `official` | +11.68 | [-16.65, 40.44] | 0.808 | no | [-24.11, 47.48] | +0.69 (18) | 0.5016 | 1.0000 | no | no |
| `astra-6.2` − `hydrogen` | 4 | `official` | +43.81 | [-18.96, 83.73] | 0.951 | no | [8.02, 79.61] | +2.57 (18) | 0.0192 | 0.3073 | no | no |
| `astra-6.2` − `qwen4-35b` | 4 | `official` | +45.15 | [20.81, 69.54] | 1.000 | yes | [9.36, 80.94] | +2.65 (18) | 0.0163 | 0.2767 | no | yes |
| `astra-6.2` − `deepseek` | 4 | `official` | +50.41 | [27.63, 69.77] | 1.000 | yes | [14.62, 86.20] | +2.96 (18) | 0.0084 | 0.1680 | no | yes |
| `sol` − `sonnet-5.5` | 4 | `official` | +2.65 | [-20.90, 26.04] | 0.586 | no | [-33.14, 38.44] | +0.16 (18) | 0.8782 | 1.0000 | no | no |
| `sol` − `hydrogen` | 4 | `official` | +34.78 | [-24.65, 69.94] | 0.950 | no | [-1.01, 70.57] | +2.04 (18) | 0.0561 | 0.6737 | no | no |
| `sol` − `qwen4-35b` | 4 | `official` | +36.12 | [17.77, 57.74] | 1.000 | yes | [0.33, 71.91] | +2.12 (18) | 0.0482 | 0.6261 | no | yes |
| `sol` − `deepseek` | 4 | `official` | +41.38 | [23.29, 60.77] | 1.000 | yes | [5.58, 77.17] | +2.43 (18) | 0.0259 | 0.3878 | no | yes |
| `sonnet-5.5` − `hydrogen` | 4 | `official` | +32.13 | [-3.74, 57.89] | 0.968 | no | [-3.66, 67.92] | +1.89 (18) | 0.0755 | 0.7555 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 4 | `official` | +33.47 | [17.63, 51.41] | 1.000 | yes | [-2.32, 69.26] | +1.96 (18) | 0.0651 | 0.7161 | no | yes |
| `sonnet-5.5` − `deepseek` | 4 | `official` | +38.73 | [19.90, 56.09] | 1.000 | yes | [2.93, 74.52] | +2.27 (18) | 0.0355 | 0.4970 | no | yes |
| `hydrogen` − `qwen4-35b` | 4 | `official` | +1.34 | [-38.56, 55.15] | 0.530 | no | [-34.45, 37.13] | +0.08 (18) | 0.9382 | 1.0000 | no | no |
| `hydrogen` − `deepseek` | 4 | `official` | +6.60 | [-24.43, 50.07] | 0.627 | no | [-29.19, 42.39] | +0.39 (18) | 0.7031 | 1.0000 | no | no |
| `qwen4-35b` − `deepseek` | 4 | `official` | +5.26 | [-15.52, 30.47] | 0.668 | no | [-30.53, 41.05] | +0.31 (18) | 0.7611 | 1.0000 | no | no |

### `P` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=4`): `s_e=10.510`, `df_err=18`, omnibus F=22.09 (p=2.19e-07), Holm-significant (`p_holm < 0.05`): `12/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | Holm < 0.05 | Claimable (`n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| `gpt-6.1-terra` − `astra-6.2` | 4 | `official` | -28.84 | [-37.03, -20.13] | 0.000 | yes | [-44.45, -13.23] | -3.88 (18) | 0.0011 | 0.0131 | yes | yes |
| `gpt-6.1-terra` − `sol` | 4 | `official` | -16.28 | [-26.56, -5.70] | 0.000 | yes | [-31.89, -0.67] | -2.19 (18) | 0.0419 | 0.2903 | no | yes |
| `gpt-6.1-terra` − `sonnet-5.5` | 4 | `official` | +16.32 | [6.40, 26.53] | 1.000 | yes | [0.70, 31.93] | +2.20 (18) | 0.0415 | 0.2903 | no | yes |
| `gpt-6.1-terra` − `hydrogen` | 4 | `official` | +21.90 | [3.65, 41.98] | 0.996 | yes | [6.28, 37.51] | +2.95 (18) | 0.0086 | 0.0777 | no | yes |
| `gpt-6.1-terra` − `qwen4-35b` | 4 | `official` | +40.27 | [33.86, 48.65] | 1.000 | yes | [24.66, 55.88] | +5.42 (18) | 3.78e-05 | 5.68e-04 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 4 | `official` | +26.67 | [16.81, 37.97] | 1.000 | yes | [11.06, 42.28] | +3.59 (18) | 0.0021 | 0.0231 | yes | yes |
| `astra-6.2` − `sol` | 4 | `official` | +12.56 | [8.20, 19.22] | 1.000 | yes | [-3.05, 28.18] | +1.69 (18) | 0.1082 | 0.4328 | no | yes |
| `astra-6.2` − `sonnet-5.5` | 4 | `official` | +45.16 | [31.78, 52.52] | 1.000 | yes | [29.54, 60.77] | +6.08 (18) | 9.64e-06 | 1.64e-04 | yes | yes |
| `astra-6.2` − `hydrogen` | 4 | `official` | +50.74 | [28.59, 72.68] | 1.000 | yes | [35.13, 66.35] | +6.83 (18) | 2.17e-06 | 3.90e-05 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 4 | `official` | +69.11 | [62.55, 75.13] | 1.000 | yes | [53.50, 84.73] | +9.30 (18) | 2.70e-08 | 5.66e-07 | yes | yes |
| `astra-6.2` − `deepseek` | 4 | `official` | +55.51 | [47.59, 64.26] | 1.000 | yes | [39.90, 71.12] | +7.47 (18) | 6.42e-07 | 1.22e-05 | yes | yes |
| `sol` − `sonnet-5.5` | 4 | `official` | +32.59 | [22.27, 39.09] | 1.000 | yes | [16.98, 48.21] | +4.39 (18) | 3.56e-04 | 0.0046 | yes | yes |
| `sol` − `hydrogen` | 4 | `official` | +38.18 | [18.57, 56.84] | 1.000 | yes | [22.56, 53.79] | +5.14 (18) | 6.91e-05 | 9.67e-04 | yes | yes |
| `sol` − `qwen4-35b` | 4 | `official` | +56.55 | [49.13, 64.80] | 1.000 | yes | [40.94, 72.16] | +7.61 (18) | 4.96e-07 | 9.93e-06 | yes | yes |
| `sol` − `deepseek` | 4 | `official` | +42.95 | [30.97, 55.44] | 1.000 | yes | [27.34, 58.56] | +5.78 (18) | 1.78e-05 | 2.84e-04 | yes | yes |
| `sonnet-5.5` − `hydrogen` | 4 | `official` | +5.58 | [-12.64, 21.78] | 0.736 | no | [-10.03, 21.19] | +0.75 (18) | 0.4623 | 0.9247 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 4 | `official` | +23.95 | [15.91, 35.90] | 1.000 | yes | [8.34, 39.57] | +3.22 (18) | 0.0047 | 0.0471 | yes | yes |
| `sonnet-5.5` − `deepseek` | 4 | `official` | +10.35 | [-2.79, 26.57] | 0.924 | no | [-5.26, 25.97] | +1.39 (18) | 0.1805 | 0.5416 | no | no |
| `hydrogen` − `qwen4-35b` | 4 | `official` | +18.37 | [0.87, 38.66] | 0.982 | yes | [2.76, 33.99] | +2.47 (18) | 0.0236 | 0.1890 | no | yes |
| `hydrogen` − `deepseek` | 4 | `official` | +4.77 | [-16.99, 28.00] | 0.640 | no | [-10.84, 20.39] | +0.64 (18) | 0.5289 | 0.9247 | no | no |
| `qwen4-35b` − `deepseek` | 4 | `official` | -13.60 | [-19.52, -5.69] | 0.001 | yes | [-29.21, 2.01] | -1.83 (18) | 0.0838 | 0.4192 | no | yes |

### `outer_p_norm` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=4`): `s_e=15.172`, `df_err=18`, omnibus F=13.81 (p=7.13e-06), Holm-significant (`p_holm < 0.05`): `10/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | Holm < 0.05 | Claimable (`n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| `gpt-6.1-terra` − `astra-6.2` | 4 | `official` | -35.45 | [-48.33, -20.68] | 0.000 | yes | [-57.99, -12.91] | -3.30 (18) | 0.0039 | 0.0473 | yes | yes |
| `gpt-6.1-terra` − `sol` | 4 | `official` | -14.57 | [-30.71, 1.57] | 0.054 | no | [-37.11, 7.97] | -1.36 (18) | 0.1912 | 0.9558 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 4 | `official` | +30.29 | [16.43, 43.71] | 1.000 | yes | [7.75, 52.83] | +2.82 (18) | 0.0113 | 0.1238 | no | yes |
| `gpt-6.1-terra` − `hydrogen` | 4 | `official` | +21.96 | [-2.28, 43.59] | 0.969 | no | [-0.58, 44.50] | +2.05 (18) | 0.0556 | 0.5001 | no | no |
| `gpt-6.1-terra` − `qwen4-35b` | 4 | `official` | +43.64 | [35.60, 56.45] | 1.000 | yes | [21.10, 66.18] | +4.07 (18) | 7.22e-04 | 0.0108 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 4 | `official` | +27.70 | [10.95, 45.64] | 1.000 | yes | [5.16, 50.23] | +2.58 (18) | 0.0188 | 0.1882 | no | yes |
| `astra-6.2` − `sol` | 4 | `official` | +20.88 | [14.27, 28.11] | 1.000 | yes | [-1.66, 43.41] | +1.95 (18) | 0.0675 | 0.5001 | no | yes |
| `astra-6.2` − `sonnet-5.5` | 4 | `official` | +65.74 | [49.26, 81.89] | 1.000 | yes | [43.20, 88.28] | +6.13 (18) | 8.68e-06 | 1.74e-04 | yes | yes |
| `astra-6.2` − `hydrogen` | 4 | `official` | +57.41 | [27.66, 86.48] | 1.000 | yes | [34.87, 79.95] | +5.35 (18) | 4.37e-05 | 7.43e-04 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 4 | `official` | +79.09 | [65.82, 92.47] | 1.000 | yes | [56.55, 101.63] | +7.37 (18) | 7.70e-07 | 1.62e-05 | yes | yes |
| `astra-6.2` − `deepseek` | 4 | `official` | +63.14 | [46.89, 88.46] | 1.000 | yes | [40.60, 85.68] | +5.89 (18) | 1.43e-05 | 2.71e-04 | yes | yes |
| `sol` − `sonnet-5.5` | 4 | `official` | +44.87 | [30.71, 59.64] | 1.000 | yes | [22.33, 67.40] | +4.18 (18) | 5.60e-04 | 0.0090 | yes | yes |
| `sol` − `hydrogen` | 4 | `official` | +36.53 | [12.31, 59.68] | 0.999 | yes | [13.99, 59.07] | +3.41 (18) | 0.0032 | 0.0410 | yes | yes |
| `sol` − `qwen4-35b` | 4 | `official` | +58.21 | [38.80, 73.21] | 1.000 | yes | [35.67, 80.75] | +5.43 (18) | 3.73e-05 | 6.71e-04 | yes | yes |
| `sol` − `deepseek` | 4 | `official` | +42.27 | [20.28, 68.84] | 1.000 | yes | [19.73, 64.81] | +3.94 (18) | 9.60e-04 | 0.0134 | yes | yes |
| `sonnet-5.5` − `hydrogen` | 4 | `official` | -8.33 | [-29.41, 7.50] | 0.190 | no | [-30.87, 14.20] | -0.78 (18) | 0.4473 | 1.0000 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 4 | `official` | +13.35 | [-1.86, 31.54] | 0.941 | no | [-9.19, 35.89] | +1.24 (18) | 0.2295 | 0.9558 | no | no |
| `sonnet-5.5` − `deepseek` | 4 | `official` | -2.60 | [-18.70, 12.30] | 0.352 | no | [-25.14, 19.94] | -0.24 (18) | 0.8114 | 1.0000 | no | no |
| `hydrogen` − `qwen4-35b` | 4 | `official` | +21.68 | [-6.20, 52.63] | 0.915 | no | [-0.86, 44.22] | +2.02 (18) | 0.0584 | 0.5001 | no | no |
| `hydrogen` − `deepseek` | 4 | `official` | +5.74 | [-23.84, 29.12] | 0.712 | no | [-16.80, 28.28] | +0.53 (18) | 0.5994 | 1.0000 | no | no |
| `qwen4-35b` − `deepseek` | 4 | `official` | -15.94 | [-31.99, 1.00] | 0.041 | no | [-38.48, 6.60] | -1.49 (18) | 0.1545 | 0.9273 | no | no |

## 4. Containment & Voided-Run Audit

Zero runs excluded for containment or voiding in this cohort.
