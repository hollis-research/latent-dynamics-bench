# LDB v1 Statistical Report — L2 (all) [OFFICIAL ELIGIBLE (`n_seeds >= 3`)]

- **Cohort Status (Invariant 27):** `official_eligible` — OFFICIAL ELIGIBLE (n_seeds >= 3): meets Invariant 27 minimum cross-seed bar.
- **Runs Included:** `28` across `7` models and `4` seeds (`[7001, 7002, 7004, 7009]`); **Voided Excluded:** `0`
- **Frozen Provenance:** `tier_revision=['LDB-v2.0']`, `world_physics_sha256=['1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1']`, `digest_homogeneous=True`
- **Bootstrap Parameters:** `B=10000` two-stage seed-clustered resamples, `seed=20260401`

> **Small-Seed Bootstrap Caveat (`S = 4 <= 4`):** Nonparametric seed-clustered bootstrap over `S = 4` seeds has coarse discrete support (`S^S = 256` ordered resamples; `35` distinct seed-mean combinations). Interpret bootstrap percentile CIs alongside the parametric two-way pooled-residual Student-t 95% CIs and Holm-Bonferroni adjusted p-values (`p_holm`) from `score ~ model + (1 | seed)` in Section 3.

## 1. Seed-Clustered Bootstrap 95% CIs by Model

| Model | Seeds (Runs) | Tag | D_recipe [95% CI] | P [95% CI] | outer_p_norm [95% CI] | batch_rejection_prob [95% CI] | api_cost_usd [95% CI] |
|---|---:|---|---:|---:|---:|---:|---:|
| `astra-6.2` | 4 (4) | `official` | 71.12 [64.03, 78.14] | 69.04 [66.59, 72.09] | 71.96 [66.35, 77.43] | 0.0147 [0.0101, 0.0181] | $9.294 [$9.140, $9.515] |
| `hydrogen` | 4 (4) | `official` | 67.33 [56.76, 73.98] | 5.98 [-4.91, 14.83] | 14.54 [-5.29, 28.24] | 0.0155 [0.0095, 0.0226] | $1.623 [$1.526, $1.752] |
| `gpt-6.1-terra` | 4 (4) | `official` | 61.35 [55.18, 67.85] | 40.12 [29.55, 53.19] | 31.43 [21.26, 41.61] | 0.0125 [0.0080, 0.0177] | $0.483 [$0.413, $0.552] |
| `sol` | 4 (4) | `official` | 43.15 [28.87, 57.42] | 53.64 [47.92, 58.29] | 45.09 [33.12, 58.09] | 0.0134 [0.0095, 0.0177] | $2.401 [$2.361, $2.437] |
| `sonnet-5.5` | 4 (4) | `official` | 29.31 [17.90, 43.54] | 13.41 [-12.26, 30.12] | -3.38 [-48.48, 30.58] | 0.0088 [0.0080, 0.0103] | $2.957 [$2.852, $3.021] |
| `deepseek` | 4 (4) | `official` | 18.81 [10.99, 24.93] | 12.78 [-0.91, 29.10] | -6.19 [-30.18, 17.80] | 0.0232 [0.0127, 0.0330] | $0.239 [$0.227, $0.248] |
| `qwen4-35b` | 4 (4) | `official` | 16.23 [9.58, 22.89] | -7.58 [-26.18, 11.02] | 1.60 [-18.70, 21.89] | 0.0220 [0.0105, 0.0362] | $0.071 [$0.059, $0.082] |

## 2. Cross-Seed & Replicate Reliability

| Metric | Balanced Models × Seeds | Tag | ICC(2,1) [95% CI] | ICC(2,k) [95% CI] | ICC(3,1) [95% CI] | ICC(3,k) [95% CI] | Seed-Split Spearman ρ | Replicate ICC(1,1) [95% CI] (cells) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `D_recipe` | 7 × 4 | `official` | 0.794 [0.52, 0.95] | 0.939 [0.81, 0.99] | 0.816 [0.55, 0.96] | 0.947 [0.83, 0.99] | 0.881 | — (0) |
| `P` | 7 × 4 | `official` | 0.727 [0.40, 0.94] | 0.914 [0.73, 0.98] | 0.780 [0.48, 0.95] | 0.934 [0.79, 0.99] | 0.869 | — (0) |
| `outer_p_norm` | 7 × 4 | `official` | 0.522 [0.15, 0.87] | 0.814 [0.42, 0.96] | 0.665 [0.31, 0.92] | 0.888 [0.64, 0.98] | 0.810 | — (0) |
| `batch_rejection_prob` | 7 × 4 | `official` | 0.138 [-0.07, 0.61] | 0.391 [-0.38, 0.86] | 0.184 [-0.11, 0.69] | 0.474 [-0.69, 0.90] | 0.433 | — (0) |
| `api_cost_usd` | 7 × 4 | `official` | 0.999 [1.00, 1.00] | 1.000 [1.00, 1.00] | 0.999 [1.00, 1.00] | 1.000 [1.00, 1.00] | 1.000 | — (0) |

_Notes: `ICC(2,1)` and `ICC(2,k)` 95% CIs use the Satterthwaite F-approximation (McGraw & Wong 1996, Table 7; Shrout & Fleiss 1979); `ICC(3,1)`, `ICC(3,k)`, and replicate `ICC(1,1)` 95% CIs use exact F-distribution pivots._

## 3. Same-Seed Paired Model Comparisons: Bootstrap & Mixed-Effects (`D_recipe`, `P`, `outer_p_norm`)

_Small-seed note (`S = 4 <= 4`): seed-clustered bootstrap has coarse discrete support (`S^S = 256` resamples); primary parametric inference uses the pooled-residual Student-t test from `score ~ model + (1 | seed)` with Holm-Bonferroni step-down adjustment across all pairs within each metric._

### `D_recipe` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=4`): `s_e=10.686`, `df_err=18`, omnibus F=18.70 (p=7.79e-07), Primary pooled-residual Holm-significant (`p_holm < 0.05`): `13/21` | Heteroscedastic pair-specific paired-t sensitivity (`p_holm_pt < 0.05`): `1/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | p_holm (paired-t) | Holm < 0.05 | Claimable (`Holm, n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `astra-6.2` − `hydrogen` | 4 | `official` | +3.78 | [-9.88, 17.45] | 0.682 | no | [-12.09, 19.66] | +0.50 (18) | 0.6225 | 1.0000 | 1.0000 | no | no |
| `astra-6.2` − `gpt-6.1-terra` | 4 | `official` | +9.77 | [-0.21, 19.63] | 0.967 | no | [-6.10, 25.65] | +1.29 (18) | 0.2123 | 0.9077 | 1.0000 | no | no |
| `astra-6.2` − `sol` | 4 | `official` | +27.97 | [14.30, 42.38] | 1.000 | yes | [12.09, 43.84] | +3.70 (18) | 0.0016 | 0.0196 | 0.4407 | yes | yes |
| `astra-6.2` − `sonnet-5.5` | 4 | `official` | +41.81 | [32.68, 55.14] | 1.000 | yes | [25.93, 57.68] | +5.53 (18) | 2.97e-05 | 4.46e-04 | 0.1409 | yes | yes |
| `astra-6.2` − `deepseek` | 4 | `official` | +52.31 | [44.93, 58.77] | 1.000 | yes | [36.43, 68.18] | +6.92 (18) | 1.80e-06 | 3.60e-05 | 0.0191 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 4 | `official` | +54.89 | [44.47, 67.45] | 1.000 | yes | [39.01, 70.76] | +7.26 (18) | 9.42e-07 | 1.98e-05 | 0.0816 | yes | yes |
| `hydrogen` − `gpt-6.1-terra` | 4 | `official` | +5.99 | [-1.09, 13.07] | 0.938 | no | [-9.89, 21.86] | +0.79 (18) | 0.4385 | 1.0000 | 1.0000 | no | no |
| `hydrogen` − `sol` | 4 | `official` | +24.18 | [14.79, 36.24] | 1.000 | yes | [8.31, 40.06] | +3.20 (18) | 0.0050 | 0.0474 | 0.4378 | yes | yes |
| `hydrogen` − `sonnet-5.5` | 4 | `official` | +38.02 | [26.24, 47.48] | 1.000 | yes | [22.15, 53.90] | +5.03 (18) | 8.66e-05 | 0.0012 | 0.1547 | yes | yes |
| `hydrogen` − `deepseek` | 4 | `official` | +48.52 | [35.02, 61.28] | 1.000 | yes | [32.65, 64.40] | +6.42 (18) | 4.81e-06 | 8.65e-05 | 0.1547 | yes | yes |
| `hydrogen` − `qwen4-35b` | 4 | `official` | +51.10 | [34.36, 62.63] | 1.000 | yes | [35.23, 66.98] | +6.76 (18) | 2.46e-06 | 4.67e-05 | 0.1547 | yes | yes |
| `gpt-6.1-terra` − `sol` | 4 | `official` | +18.20 | [5.74, 29.28] | 0.995 | yes | [2.32, 34.07] | +2.41 (18) | 0.0270 | 0.2157 | 0.8211 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 4 | `official` | +32.03 | [24.71, 39.36] | 1.000 | yes | [16.16, 47.91] | +4.24 (18) | 4.93e-04 | 0.0064 | 0.1039 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 4 | `official` | +42.54 | [33.55, 49.22] | 1.000 | yes | [26.66, 58.41] | +5.63 (18) | 2.43e-05 | 3.89e-04 | 0.0524 | yes | yes |
| `gpt-6.1-terra` − `qwen4-35b` | 4 | `official` | +45.11 | [31.33, 58.81] | 1.000 | yes | [29.24, 60.99] | +5.97 (18) | 1.20e-05 | 2.04e-04 | 0.1547 | yes | yes |
| `sol` − `sonnet-5.5` | 4 | `official` | +13.84 | [6.52, 23.72] | 1.000 | yes | [-2.04, 29.71] | +1.83 (18) | 0.0837 | 0.5857 | 0.8211 | no | no |
| `sol` − `deepseek` | 4 | `official` | +24.34 | [8.26, 41.84] | 1.000 | yes | [8.46, 40.21] | +3.22 (18) | 0.0047 | 0.0474 | 0.8246 | yes | yes |
| `sol` − `qwen4-35b` | 4 | `official` | +26.92 | [5.99, 47.84] | 1.000 | yes | [11.04, 42.79] | +3.56 (18) | 0.0022 | 0.0245 | 0.8246 | yes | yes |
| `sonnet-5.5` − `deepseek` | 4 | `official` | +10.50 | [-1.82, 22.83] | 0.924 | no | [-5.37, 26.38] | +1.39 (18) | 0.1815 | 0.9077 | 1.0000 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 4 | `official` | +13.08 | [-4.57, 33.02] | 0.878 | no | [-2.80, 28.95] | +1.73 (18) | 0.1006 | 0.6034 | 1.0000 | no | no |
| `deepseek` − `qwen4-35b` | 4 | `official` | +2.58 | [-3.93, 13.85] | 0.690 | no | [-13.30, 18.45] | +0.34 (18) | 0.7370 | 1.0000 | 1.0000 | no | no |

### `P` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=4`): `s_e=14.343`, `df_err=18`, omnibus F=15.15 (p=3.68e-06), Primary pooled-residual Holm-significant (`p_holm < 0.05`): `10/21` | Heteroscedastic pair-specific paired-t sensitivity (`p_holm_pt < 0.05`): `1/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | p_holm (paired-t) | Holm < 0.05 | Claimable (`Holm, n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `astra-6.2` − `hydrogen` | 4 | `official` | +63.07 | [53.27, 75.22] | 1.000 | yes | [41.76, 84.37] | +6.22 (18) | 7.23e-06 | 1.45e-04 | 0.0422 | yes | yes |
| `astra-6.2` − `gpt-6.1-terra` | 4 | `official` | +28.92 | [14.97, 39.25] | 1.000 | yes | [7.61, 50.23] | +2.85 (18) | 0.0106 | 0.1165 | 0.3303 | no | no |
| `astra-6.2` − `sol` | 4 | `official` | +15.41 | [9.57, 19.86] | 1.000 | yes | [-5.90, 36.71] | +1.52 (18) | 0.1461 | 0.8766 | 0.2166 | no | no |
| `astra-6.2` − `sonnet-5.5` | 4 | `official` | +55.63 | [36.47, 80.71] | 1.000 | yes | [34.33, 76.94] | +5.49 (18) | 3.29e-05 | 5.59e-04 | 0.3302 | yes | yes |
| `astra-6.2` − `deepseek` | 4 | `official` | +56.26 | [38.22, 68.70] | 1.000 | yes | [34.96, 77.57] | +5.55 (18) | 2.88e-05 | 5.19e-04 | 0.1516 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 4 | `official` | +76.62 | [59.15, 94.09] | 1.000 | yes | [55.32, 97.93] | +7.56 (18) | 5.48e-07 | 1.15e-05 | 0.0985 | yes | yes |
| `hydrogen` − `gpt-6.1-terra` | 4 | `official` | -34.15 | [-40.12, -27.98] | 0.000 | yes | [-55.45, -12.84] | -3.37 (18) | 0.0034 | 0.0412 | 0.0605 | yes | yes |
| `hydrogen` − `sol` | 4 | `official` | -47.66 | [-58.97, -40.89] | 0.000 | yes | [-68.97, -26.35] | -4.70 (18) | 1.79e-04 | 0.0028 | 0.0671 | yes | yes |
| `hydrogen` − `sonnet-5.5` | 4 | `official` | -7.43 | [-19.43, 7.24] | 0.167 | no | [-28.74, 13.87] | -0.73 (18) | 0.4731 | 1.0000 | 1.0000 | no | no |
| `hydrogen` − `deepseek` | 4 | `official` | -6.80 | [-18.12, 4.51] | 0.137 | no | [-28.11, 14.50] | -0.67 (18) | 0.5109 | 1.0000 | 1.0000 | no | no |
| `hydrogen` − `qwen4-35b` | 4 | `official` | +13.56 | [-3.49, 33.01] | 0.940 | no | [-7.75, 34.86] | +1.34 (18) | 0.1980 | 0.9898 | 1.0000 | no | no |
| `gpt-6.1-terra` − `sol` | 4 | `official` | -13.51 | [-22.23, -4.80] | 0.000 | yes | [-34.82, 7.79] | -1.33 (18) | 0.1993 | 0.9898 | 0.6508 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 4 | `official` | +26.71 | [12.95, 44.15] | 1.000 | yes | [5.40, 48.02] | +2.63 (18) | 0.0169 | 0.1517 | 0.5434 | no | no |
| `gpt-6.1-terra` − `deepseek` | 4 | `official` | +27.34 | [21.51, 37.54] | 1.000 | yes | [6.03, 48.65] | +2.70 (18) | 0.0148 | 0.1478 | 0.1842 | no | no |
| `gpt-6.1-terra` − `qwen4-35b` | 4 | `official` | +47.70 | [26.61, 71.09] | 1.000 | yes | [26.39, 69.01] | +4.70 (18) | 1.77e-04 | 0.0028 | 0.4124 | yes | yes |
| `sol` − `sonnet-5.5` | 4 | `official` | +40.23 | [21.58, 66.57] | 1.000 | yes | [18.92, 61.53] | +3.97 (18) | 9.05e-04 | 0.0118 | 0.5434 | yes | yes |
| `sol` − `deepseek` | 4 | `official` | +40.86 | [29.19, 50.22] | 1.000 | yes | [19.55, 62.16] | +4.03 (18) | 7.88e-04 | 0.0110 | 0.1429 | yes | yes |
| `sol` − `qwen4-35b` | 4 | `official` | +61.22 | [39.59, 82.84] | 1.000 | yes | [39.91, 82.52] | +6.04 (18) | 1.05e-05 | 1.99e-04 | 0.2420 | yes | yes |
| `sonnet-5.5` − `deepseek` | 4 | `official` | +0.63 | [-21.18, 24.10] | 0.541 | no | [-20.68, 21.94] | +0.06 (18) | 0.9512 | 1.0000 | 1.0000 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 4 | `official` | +20.99 | [3.95, 46.06] | 1.000 | yes | [-0.32, 42.30] | +2.07 (18) | 0.0532 | 0.4252 | 1.0000 | no | no |
| `deepseek` − `qwen4-35b` | 4 | `official` | +20.36 | [-7.90, 49.58] | 0.894 | no | [-0.95, 41.67] | +2.01 (18) | 0.0599 | 0.4252 | 1.0000 | no | no |

### `outer_p_norm` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=4`): `s_e=19.360`, `df_err=18`, omnibus F=8.94 (p=1.31e-04), Primary pooled-residual Holm-significant (`p_holm < 0.05`): `6/21` | Heteroscedastic pair-specific paired-t sensitivity (`p_holm_pt < 0.05`): `0/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | p_holm (paired-t) | Holm < 0.05 | Claimable (`Holm, n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `astra-6.2` − `hydrogen` | 4 | `official` | +57.42 | [46.92, 72.16] | 1.000 | yes | [28.66, 86.18] | +4.19 (18) | 5.45e-04 | 0.0098 | 0.0879 | yes | yes |
| `astra-6.2` − `gpt-6.1-terra` | 4 | `official` | +40.53 | [33.08, 48.89] | 1.000 | yes | [11.77, 69.29] | +2.96 (18) | 0.0084 | 0.1173 | 0.0654 | no | no |
| `astra-6.2` − `sol` | 4 | `official` | +26.87 | [15.75, 37.58] | 1.000 | yes | [-1.89, 55.63] | +1.96 (18) | 0.0653 | 0.5878 | 0.3602 | no | no |
| `astra-6.2` − `sonnet-5.5` | 4 | `official` | +75.34 | [46.85, 115.05] | 1.000 | yes | [46.58, 104.10] | +5.50 (18) | 3.17e-05 | 6.33e-04 | 0.5101 | yes | yes |
| `astra-6.2` − `deepseek` | 4 | `official` | +78.15 | [59.64, 96.67] | 1.000 | yes | [49.39, 106.91] | +5.71 (18) | 2.06e-05 | 4.32e-04 | 0.1166 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 4 | `official` | +70.36 | [52.51, 88.21] | 1.000 | yes | [41.60, 99.12] | +5.14 (18) | 6.87e-05 | 0.0013 | 0.1166 | yes | yes |
| `hydrogen` − `gpt-6.1-terra` | 4 | `official` | -16.90 | [-33.69, -3.63] | 0.000 | yes | [-45.66, 11.87] | -1.23 (18) | 0.2330 | 1.0000 | 1.0000 | no | no |
| `hydrogen` − `sol` | 4 | `official` | -30.55 | [-46.33, -16.50] | 0.000 | yes | [-59.31, -1.79] | -2.23 (18) | 0.0386 | 0.4244 | 0.5144 | no | no |
| `hydrogen` − `sonnet-5.5` | 4 | `official` | +17.92 | [-2.34, 44.66] | 0.927 | no | [-10.84, 46.68] | +1.31 (18) | 0.2071 | 1.0000 | 1.0000 | no | no |
| `hydrogen` − `deepseek` | 4 | `official` | +20.73 | [4.72, 41.36] | 0.997 | yes | [-8.03, 49.49] | +1.51 (18) | 0.1473 | 1.0000 | 1.0000 | no | no |
| `hydrogen` − `qwen4-35b` | 4 | `official` | +12.94 | [-0.67, 31.78] | 0.942 | no | [-15.82, 41.70] | +0.95 (18) | 0.3570 | 1.0000 | 1.0000 | no | no |
| `gpt-6.1-terra` − `sol` | 4 | `official` | -13.66 | [-17.33, -11.23] | 0.000 | yes | [-42.42, 15.10] | -1.00 (18) | 0.3317 | 1.0000 | 0.1065 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 4 | `official` | +34.81 | [8.85, 78.82] | 1.000 | yes | [6.05, 63.57] | +2.54 (18) | 0.0204 | 0.2448 | 1.0000 | no | no |
| `gpt-6.1-terra` − `deepseek` | 4 | `official` | +37.62 | [21.42, 51.44] | 1.000 | yes | [8.86, 66.39] | +2.75 (18) | 0.0132 | 0.1718 | 0.3939 | no | no |
| `gpt-6.1-terra` − `qwen4-35b` | 4 | `official` | +29.84 | [5.58, 54.09] | 0.996 | yes | [1.07, 58.60] | +2.18 (18) | 0.0428 | 0.4282 | 1.0000 | no | no |
| `sol` − `sonnet-5.5` | 4 | `official` | +48.47 | [22.08, 91.58] | 1.000 | yes | [19.71, 77.23] | +3.54 (18) | 0.0023 | 0.0374 | 1.0000 | yes | yes |
| `sol` − `deepseek` | 4 | `official` | +51.28 | [33.05, 63.30] | 1.000 | yes | [22.52, 80.04] | +3.75 (18) | 0.0015 | 0.0251 | 0.2021 | yes | yes |
| `sol` − `qwen4-35b` | 4 | `official` | +43.49 | [16.81, 70.18] | 1.000 | yes | [14.73, 72.25] | +3.18 (18) | 0.0052 | 0.0783 | 0.7852 | no | no |
| `sonnet-5.5` − `deepseek` | 4 | `official` | +2.81 | [-31.46, 27.17] | 0.576 | no | [-25.95, 31.57] | +0.21 (18) | 0.8395 | 1.0000 | 1.0000 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 4 | `official` | -4.98 | [-34.48, 25.69] | 0.402 | no | [-33.74, 23.78] | -0.36 (18) | 0.7204 | 1.0000 | 1.0000 | no | no |
| `deepseek` − `qwen4-35b` | 4 | `official` | -7.79 | [-39.64, 15.51] | 0.332 | no | [-36.55, 20.97] | -0.57 (18) | 0.5764 | 1.0000 | 1.0000 | no | no |

## 4. Containment & Voided-Run Audit

Zero runs excluded for containment or voiding in this cohort.
