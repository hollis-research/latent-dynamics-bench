# LDB v1 Statistical Report — L3 (all) [OFFICIAL ELIGIBLE (`n_seeds >= 3`)]

- **Cohort Status (Invariant 27):** `official_eligible` — OFFICIAL ELIGIBLE (n_seeds >= 3): meets Invariant 27 minimum cross-seed bar.
- **Runs Included:** `63` across `7` models and `8` seeds (`[7001, 7004, 7007, 7009, 7014, 7016, 7027, 7030]`); **Voided Excluded:** `0`
- **Frozen Provenance:** `tier_revision=['LDB-v2.0']`, `world_physics_sha256=['1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1']`, `digest_homogeneous=True`
- **Bootstrap Parameters:** `B=10000` two-stage seed-clustered resamples, `seed=20260401`

## 1. Seed-Clustered Bootstrap 95% CIs by Model

| Model | Seeds (Runs) | Tag | D_recipe [95% CI] | P [95% CI] | outer_p_norm [95% CI] | batch_rejection_prob [95% CI] | api_cost_usd [95% CI] |
|---|---:|---|---:|---:|---:|---:|---:|
| `astra-6.2` | 8 (9) | `official` | 62.26 [46.80, 74.20] | 62.74 [60.21, 65.27] | 60.71 [57.90, 63.46] | 0.1180 [0.0257, 0.2390] | $9.528 [$9.228, $9.881] |
| `gpt-6.1-terra` | 8 (9) | `official` | 53.88 [46.01, 61.42] | 34.33 [28.40, 39.96] | 26.23 [18.39, 34.43] | 0.1042 [0.0118, 0.2117] | $0.688 [$0.575, $0.832] |
| `sol` | 8 (9) | `official` | 46.89 [33.30, 60.42] | 50.80 [45.94, 55.03] | 42.85 [38.34, 47.00] | 0.1387 [0.0323, 0.2689] | $2.606 [$2.499, $2.717] |
| `sonnet-5.5` | 8 (9) | `official` | 34.05 [25.51, 41.88] | 15.04 [8.43, 23.11] | -5.23 [-24.24, 10.13] | 0.0116 [0.0080, 0.0176] | $3.000 [$2.820, $3.201] |
| `hydrogen` | 8 (9) | `official` | 14.76 [-8.99, 42.79] | -6.77 [-37.93, 18.54] | -12.60 [-44.02, 15.74] | 0.6634 [0.3822, 0.9009] | $1.987 [$1.909, $2.060] |
| `deepseek` | 8 (9) | `official` | 7.14 [-4.05, 18.71] | 10.67 [-0.23, 21.79] | 3.83 [-12.05, 18.32] | 0.2742 [0.0080, 0.5659] | $0.293 [$0.271, $0.316] |
| `qwen4-35b` | 8 (9) | `official` | 1.54 [-8.28, 12.18] | -11.83 [-21.89, -2.10] | -19.48 [-33.36, -5.44] | 0.5156 [0.2643, 0.7554] | $0.087 [$0.074, $0.101] |

## 2. Cross-Seed & Replicate Reliability

| Metric | Balanced Models × Seeds | Tag | ICC(2,1) [95% CI] | ICC(2,k) [95% CI] | ICC(3,1) [95% CI] | ICC(3,k) [95% CI] | Seed-Split Spearman ρ | Replicate ICC(1,1) [95% CI] (cells) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `D_recipe` | 7 × 8 | `official` | 0.512 [0.24, 0.85] | 0.894 [0.72, 0.98] | 0.515 [0.24, 0.85] | 0.895 [0.71, 0.98] | 0.842 | 0.703 [0.06, 0.94] (7) |
| `P` | 7 × 8 | `official` | 0.655 [0.39, 0.91] | 0.938 [0.83, 0.99] | 0.651 [0.38, 0.91] | 0.937 [0.83, 0.99] | 0.899 | 0.724 [0.10, 0.95] (7) |
| `outer_p_norm` | 7 × 8 | `official` | 0.594 [0.32, 0.89] | 0.921 [0.79, 0.98] | 0.598 [0.32, 0.89] | 0.922 [0.79, 0.98] | 0.848 | 0.561 [-0.18, 0.91] (7) |
| `batch_rejection_prob` | 7 × 8 | `official` | 0.386 [0.14, 0.78] | 0.834 [0.56, 0.97] | 0.399 [0.14, 0.79] | 0.842 [0.57, 0.97] | 0.734 | 0.211 [-0.54, 0.79] (7) |
| `api_cost_usd` | 7 × 8 | `official` | 0.995 [0.99, 1.00] | 0.999 [1.00, 1.00] | 0.995 [0.99, 1.00] | 0.999 [1.00, 1.00] | 1.000 | 0.988 [0.94, 1.00] (7) |

_Notes: `ICC(2,1)` and `ICC(2,k)` 95% CIs use the Satterthwaite F-approximation (McGraw & Wong 1996, Table 7; Shrout & Fleiss 1979); `ICC(3,1)`, `ICC(3,k)`, and replicate `ICC(1,1)` 95% CIs use exact F-distribution pivots._

## 3. Same-Seed Paired Model Comparisons: Bootstrap & Mixed-Effects (`D_recipe`, `P`, `outer_p_norm`)

### `D_recipe` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=8`): `s_e=22.052`, `df_err=42`, omnibus F=9.49 (p=1.37e-06), Primary pooled-residual Holm-significant (`p_holm < 0.05`): `8/21` | Heteroscedastic pair-specific paired-t sensitivity (`p_holm_pt < 0.05`): `6/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | p_holm (paired-t) | Holm < 0.05 | Claimable (`Holm, n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `astra-6.2` − `gpt-6.1-terra` | 8 | `official` | +8.38 | [-9.52, 22.33] | 0.843 | no | [-13.87, 30.63] | +0.76 (42) | 0.4515 | 1.0000 | 1.0000 | no | no |
| `astra-6.2` − `sol` | 8 | `official` | +15.38 | [5.65, 27.62] | 1.000 | yes | [-6.87, 37.63] | +1.39 (42) | 0.1705 | 1.0000 | 0.3940 | no | no |
| `astra-6.2` − `sonnet-5.5` | 8 | `official` | +28.21 | [6.48, 47.26] | 0.994 | yes | [5.96, 50.47] | +2.56 (42) | 0.0142 | 0.1561 | 0.3940 | no | no |
| `astra-6.2` − `hydrogen` | 8 | `official` | +47.50 | [11.38, 78.04] | 0.995 | yes | [25.25, 69.75] | +4.31 (42) | 9.70e-05 | 0.0017 | 0.3940 | yes | yes |
| `astra-6.2` − `deepseek` | 8 | `official` | +55.13 | [40.72, 68.27] | 1.000 | yes | [32.87, 77.38] | +5.00 (42) | 1.07e-05 | 2.13e-04 | 0.0023 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 8 | `official` | +60.72 | [42.72, 76.82] | 1.000 | yes | [38.47, 82.98] | +5.51 (42) | 2.02e-06 | 4.25e-05 | 0.0054 | yes | yes |
| `gpt-6.1-terra` − `sol` | 8 | `official` | +7.00 | [-10.51, 24.80] | 0.779 | no | [-15.25, 29.25] | +0.63 (42) | 0.5291 | 1.0000 | 1.0000 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 8 | `official` | +19.83 | [8.85, 30.24] | 1.000 | yes | [-2.42, 42.09] | +1.80 (42) | 0.0792 | 0.7130 | 0.1415 | no | no |
| `gpt-6.1-terra` − `hydrogen` | 8 | `official` | +39.12 | [11.70, 64.02] | 0.998 | yes | [16.87, 61.37] | +3.55 (42) | 9.70e-04 | 0.0136 | 0.3503 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 8 | `official` | +46.75 | [35.08, 57.52] | 1.000 | yes | [24.49, 69.00] | +4.24 (42) | 1.20e-04 | 0.0020 | 0.0018 | yes | yes |
| `gpt-6.1-terra` − `qwen4-35b` | 8 | `official` | +52.35 | [34.69, 67.42] | 1.000 | yes | [30.09, 74.60] | +4.75 (42) | 2.41e-05 | 4.57e-04 | 0.0085 | yes | yes |
| `sol` − `sonnet-5.5` | 8 | `official` | +12.84 | [-7.49, 34.12] | 0.882 | no | [-9.41, 35.09] | +1.16 (42) | 0.2509 | 1.0000 | 1.0000 | no | no |
| `sol` − `hydrogen` | 8 | `official` | +32.12 | [1.12, 57.53] | 0.978 | yes | [9.87, 54.38] | +2.91 (42) | 0.0057 | 0.0685 | 0.6178 | no | no |
| `sol` − `deepseek` | 8 | `official` | +39.75 | [29.10, 51.40] | 1.000 | yes | [17.50, 62.00] | +3.61 (42) | 8.21e-04 | 0.0123 | 0.0040 | yes | yes |
| `sol` − `qwen4-35b` | 8 | `official` | +45.35 | [29.99, 60.07] | 1.000 | yes | [23.10, 67.60] | +4.11 (42) | 1.78e-04 | 0.0028 | 0.0122 | yes | yes |
| `sonnet-5.5` − `hydrogen` | 8 | `official` | +19.29 | [-12.84, 47.54] | 0.885 | no | [-2.96, 41.54] | +1.75 (42) | 0.0876 | 0.7130 | 1.0000 | no | no |
| `sonnet-5.5` − `deepseek` | 8 | `official` | +26.91 | [9.24, 43.85] | 0.998 | yes | [4.66, 49.16] | +2.44 (42) | 0.0190 | 0.1896 | 0.3243 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 8 | `official` | +32.51 | [17.09, 47.47] | 1.000 | yes | [10.26, 54.76] | +2.95 (42) | 0.0052 | 0.0676 | 0.0672 | no | no |
| `hydrogen` − `deepseek` | 8 | `official` | +7.62 | [-13.03, 31.35] | 0.734 | no | [-14.63, 29.88] | +0.69 (42) | 0.4930 | 1.0000 | 1.0000 | no | no |
| `hydrogen` − `qwen4-35b` | 8 | `official` | +13.22 | [-15.59, 45.21] | 0.799 | no | [-9.03, 35.47] | +1.20 (42) | 0.2371 | 1.0000 | 1.0000 | no | no |
| `deepseek` − `qwen4-35b` | 8 | `official` | +5.60 | [-12.84, 22.33] | 0.738 | no | [-16.65, 27.85] | +0.51 (42) | 0.6143 | 1.0000 | 1.0000 | no | no |

### `P` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=8`): `s_e=20.038`, `df_err=42`, omnibus F=15.91 (p=1.95e-09), Primary pooled-residual Holm-significant (`p_holm < 0.05`): `10/21` | Heteroscedastic pair-specific paired-t sensitivity (`p_holm_pt < 0.05`): `13/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | p_holm (paired-t) | Holm < 0.05 | Claimable (`Holm, n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `astra-6.2` − `gpt-6.1-terra` | 8 | `official` | +28.41 | [23.18, 33.67] | 1.000 | yes | [8.19, 48.63] | +2.84 (42) | 0.0070 | 0.0770 | 4.12e-04 | no | no |
| `astra-6.2` − `sol` | 8 | `official` | +11.94 | [9.18, 15.47] | 1.000 | yes | [-8.28, 32.16] | +1.19 (42) | 0.2399 | 0.7198 | 0.0031 | no | no |
| `astra-6.2` − `sonnet-5.5` | 8 | `official` | +47.71 | [40.27, 53.66] | 1.000 | yes | [27.49, 67.92] | +4.76 (42) | 2.30e-05 | 3.68e-04 | 3.15e-05 | yes | yes |
| `astra-6.2` − `hydrogen` | 8 | `official` | +69.52 | [42.34, 102.46] | 1.000 | yes | [49.30, 89.73] | +6.94 (42) | 1.78e-08 | 3.56e-07 | 0.0368 | yes | yes |
| `astra-6.2` − `deepseek` | 8 | `official` | +52.08 | [41.97, 62.11] | 1.000 | yes | [31.86, 72.30] | +5.20 (42) | 5.58e-06 | 9.49e-05 | 5.01e-04 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 8 | `official` | +74.57 | [65.42, 85.11] | 1.000 | yes | [54.36, 94.79] | +7.44 (42) | 3.40e-09 | 7.13e-08 | 4.33e-05 | yes | yes |
| `gpt-6.1-terra` − `sol` | 8 | `official` | -16.47 | [-23.09, -9.85] | 0.000 | yes | [-36.69, 3.75] | -1.64 (42) | 0.1077 | 0.4455 | 0.0254 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 8 | `official` | +19.29 | [11.36, 27.71] | 1.000 | yes | [-0.92, 39.51] | +1.93 (42) | 0.0609 | 0.3655 | 0.0224 | no | no |
| `gpt-6.1-terra` − `hydrogen` | 8 | `official` | +41.10 | [16.55, 71.83] | 1.000 | yes | [20.89, 61.32] | +4.10 (42) | 1.84e-04 | 0.0026 | 0.1500 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 8 | `official` | +23.67 | [12.84, 35.81] | 1.000 | yes | [3.45, 43.89] | +2.36 (42) | 0.0229 | 0.2059 | 0.0616 | no | no |
| `gpt-6.1-terra` − `qwen4-35b` | 8 | `official` | +46.16 | [35.07, 58.81] | 1.000 | yes | [25.94, 66.38] | +4.61 (42) | 3.76e-05 | 5.65e-04 | 0.0021 | yes | yes |
| `sol` − `sonnet-5.5` | 8 | `official` | +35.76 | [28.96, 42.15] | 1.000 | yes | [15.54, 55.98] | +3.57 (42) | 9.11e-04 | 0.0109 | 1.15e-04 | yes | yes |
| `sol` − `hydrogen` | 8 | `official` | +57.57 | [31.65, 90.89] | 1.000 | yes | [37.35, 77.79] | +5.75 (42) | 9.20e-07 | 1.66e-05 | 0.0616 | yes | yes |
| `sol` − `deepseek` | 8 | `official` | +40.14 | [30.25, 50.12] | 1.000 | yes | [19.92, 60.35] | +4.01 (42) | 2.47e-04 | 0.0032 | 0.0021 | yes | yes |
| `sol` − `qwen4-35b` | 8 | `official` | +62.63 | [53.30, 73.86] | 1.000 | yes | [42.41, 82.85] | +6.25 (42) | 1.73e-07 | 3.28e-06 | 1.71e-04 | yes | yes |
| `sonnet-5.5` − `hydrogen` | 8 | `official` | +21.81 | [-6.85, 55.80] | 0.922 | no | [1.59, 42.03] | +2.18 (42) | 0.0352 | 0.2461 | 0.9803 | no | no |
| `sonnet-5.5` − `deepseek` | 8 | `official` | +4.37 | [-7.07, 16.54] | 0.760 | no | [-15.85, 24.59] | +0.44 (42) | 0.6648 | 1.0000 | 1.0000 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 8 | `official` | +26.87 | [19.92, 34.43] | 1.000 | yes | [6.65, 47.09] | +2.68 (42) | 0.0104 | 0.1042 | 0.0015 | no | no |
| `hydrogen` − `deepseek` | 8 | `official` | -17.44 | [-54.31, 12.86] | 0.152 | no | [-37.66, 2.78] | -1.74 (42) | 0.0891 | 0.4455 | 1.0000 | no | no |
| `hydrogen` − `qwen4-35b` | 8 | `official` | +5.06 | [-31.40, 36.88] | 0.624 | no | [-15.16, 25.28] | +0.50 (42) | 0.6162 | 1.0000 | 1.0000 | no | no |
| `deepseek` − `qwen4-35b` | 8 | `official` | +22.50 | [12.66, 35.39] | 1.000 | yes | [2.28, 42.72] | +2.25 (42) | 0.0301 | 0.2405 | 0.0616 | no | no |

### `outer_p_norm` Paired Differences (`model_a - model_b`)

_Mixed-effects `score ~ model + (1 | seed)` (balanced, `M=7` × `S=8`): `s_e=23.766`, `df_err=42`, omnibus F=12.90 (p=3.31e-08), Primary pooled-residual Holm-significant (`p_holm < 0.05`): `10/21` | Heteroscedastic pair-specific paired-t sensitivity (`p_holm_pt < 0.05`): `10/21`._

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | p_holm (paired-t) | Holm < 0.05 | Claimable (`Holm, n>=3`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `astra-6.2` − `gpt-6.1-terra` | 8 | `official` | +34.48 | [26.38, 42.33] | 1.000 | yes | [10.50, 58.46] | +2.90 (42) | 0.0059 | 0.0647 | 0.0018 | no | no |
| `astra-6.2` − `sol` | 8 | `official` | +17.86 | [13.95, 22.62] | 1.000 | yes | [-6.12, 41.84] | +1.50 (42) | 0.1403 | 0.9818 | 0.0023 | no | no |
| `astra-6.2` − `sonnet-5.5` | 8 | `official` | +65.94 | [51.27, 83.91] | 1.000 | yes | [41.96, 89.92] | +5.55 (42) | 1.76e-06 | 3.35e-05 | 0.0023 | yes | yes |
| `astra-6.2` − `hydrogen` | 8 | `official` | +73.31 | [44.00, 107.44] | 1.000 | yes | [49.33, 97.29] | +6.17 (42) | 2.27e-07 | 4.53e-06 | 0.0461 | yes | yes |
| `astra-6.2` − `deepseek` | 8 | `official` | +56.88 | [42.86, 72.93] | 1.000 | yes | [32.90, 80.86] | +4.79 (42) | 2.12e-05 | 3.61e-04 | 0.0037 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 8 | `official` | +80.19 | [68.35, 92.01] | 1.000 | yes | [56.21, 104.17] | +6.75 (42) | 3.33e-08 | 7.00e-07 | 8.33e-05 | yes | yes |
| `gpt-6.1-terra` − `sol` | 8 | `official` | -16.62 | [-25.22, -7.54] | 0.000 | yes | [-40.60, 7.36] | -1.40 (42) | 0.1693 | 1.0000 | 0.1200 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 8 | `official` | +31.46 | [16.16, 50.91] | 1.000 | yes | [7.48, 55.44] | +2.65 (42) | 0.0114 | 0.1138 | 0.1200 | no | no |
| `gpt-6.1-terra` − `hydrogen` | 8 | `official` | +38.83 | [12.80, 68.53] | 0.999 | yes | [14.85, 62.81] | +3.27 (42) | 0.0022 | 0.0269 | 0.2479 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 8 | `official` | +22.40 | [9.30, 36.15] | 1.000 | yes | [-1.58, 46.38] | +1.88 (42) | 0.0664 | 0.5310 | 0.1488 | no | no |
| `gpt-6.1-terra` − `qwen4-35b` | 8 | `official` | +45.71 | [32.86, 59.65] | 1.000 | yes | [21.73, 69.69] | +3.85 (42) | 4.01e-04 | 0.0056 | 0.0054 | yes | yes |
| `sol` − `sonnet-5.5` | 8 | `official` | +48.08 | [34.86, 64.88] | 1.000 | yes | [24.10, 72.06] | +4.05 (42) | 2.19e-04 | 0.0033 | 0.0076 | yes | yes |
| `sol` − `hydrogen` | 8 | `official` | +55.45 | [25.89, 89.48] | 1.000 | yes | [31.46, 79.43] | +4.67 (42) | 3.13e-05 | 5.00e-04 | 0.1378 | yes | yes |
| `sol` − `deepseek` | 8 | `official` | +39.02 | [24.04, 55.57] | 1.000 | yes | [15.04, 63.00] | +3.28 (42) | 0.0021 | 0.0269 | 0.0351 | yes | yes |
| `sol` − `qwen4-35b` | 8 | `official` | +62.33 | [49.16, 75.13] | 1.000 | yes | [38.35, 86.31] | +5.24 (42) | 4.79e-06 | 8.62e-05 | 8.31e-04 | yes | yes |
| `sonnet-5.5` − `hydrogen` | 8 | `official` | +7.37 | [-32.95, 48.08] | 0.622 | no | [-16.61, 31.35] | +0.62 (42) | 0.5385 | 1.0000 | 1.0000 | no | no |
| `sonnet-5.5` − `deepseek` | 8 | `official` | -9.06 | [-34.29, 10.68] | 0.239 | no | [-33.04, 14.92] | -0.76 (42) | 0.4501 | 1.0000 | 1.0000 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 8 | `official` | +14.25 | [2.46, 26.93] | 0.992 | yes | [-9.73, 38.23] | +1.20 (42) | 0.2372 | 1.0000 | 0.2520 | no | no |
| `hydrogen` − `deepseek` | 8 | `official` | -16.43 | [-50.37, 13.44] | 0.166 | no | [-40.41, 7.55] | -1.38 (42) | 0.1741 | 1.0000 | 1.0000 | no | no |
| `hydrogen` − `qwen4-35b` | 8 | `official` | +6.88 | [-34.19, 43.57] | 0.644 | no | [-17.10, 30.86] | +0.58 (42) | 0.5656 | 1.0000 | 1.0000 | no | no |
| `deepseek` − `qwen4-35b` | 8 | `official` | +23.31 | [7.89, 41.50] | 1.000 | yes | [-0.67, 47.29] | +1.96 (42) | 0.0565 | 0.5082 | 0.2479 | no | no |

## 4. Containment & Voided-Run Audit

Zero runs excluded for containment or voiding in this cohort.
