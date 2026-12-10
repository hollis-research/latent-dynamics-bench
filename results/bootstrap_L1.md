# LDB v1 Statistical Report — L1 (sealed_leaderboard) [OFFICIAL ELIGIBLE (`n_seeds >= 3`)]

- **Cohort Status (Invariant 27):** `official_eligible` — OFFICIAL ELIGIBLE (n_seeds >= 3): meets Invariant 27 minimum cross-seed bar.
- **Runs Included:** `21` across `7` models and `3` seeds (`[7001, 7002, 7004]`); **Voided Excluded:** `0`
- **Frozen Provenance:** `tier_revision=['LDB-v2.0']`, `world_physics_sha256=['1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1']`, `digest_homogeneous=True`
- **Bootstrap Parameters:** `B=10000` two-stage seed-clustered resamples, `seed=20260401`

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

| Metric | Balanced Models × Seeds | Tag | ICC(2,1) | ICC(2,k) | ICC(3,1) | ICC(3,k) | Seed-Split Spearman ρ | Replicate ICC(1,1) (cells) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `D_recipe` | 7 × 3 | `official` | 0.830 | 0.936 | 0.897 | 0.963 | 0.952 | — (0) |
| `P` | 7 × 3 | `official` | 0.836 | 0.939 | 0.849 | 0.944 | 0.893 | — (0) |
| `outer_p_norm` | 7 × 3 | `official` | 0.884 | 0.958 | 0.872 | 0.953 | 0.857 | — (0) |
| `batch_rejection_prob` | 7 × 3 | `official` | 0.651 | 0.848 | 0.687 | 0.868 | 0.850 | — (0) |
| `api_cost_usd` | 7 × 3 | `official` | 0.991 | 0.997 | 0.993 | 0.997 | 1.000 | — (0) |

## 3. Same-Seed Paired Model-Difference Bootstrap 95% CIs (`D_recipe` & `P`)

### `D_recipe` Paired Differences (`model_a - model_b`)

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | Claimable (`n>=3`) |
|---|---:|---|---:|---:|---:|---|---|
| `astra-6.2` − `sol` | 3 | `official` | +13.21 | [-3.90, 33.43] | 0.959 | no | no |
| `astra-6.2` − `hydrogen` | 3 | `official` | +19.39 | [10.52, 23.97] | 1.000 | yes | yes |
| `astra-6.2` − `gpt-6.1-terra` | 3 | `official` | +31.89 | [17.09, 51.58] | 1.000 | yes | yes |
| `astra-6.2` − `deepseek` | 3 | `official` | +52.00 | [42.91, 62.23] | 1.000 | yes | yes |
| `astra-6.2` − `sonnet-5.5` | 3 | `official` | +59.58 | [56.09, 65.39] | 1.000 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 3 | `official` | +89.62 | [73.55, 98.79] | 1.000 | yes | yes |
| `sol` − `hydrogen` | 3 | `official` | +6.19 | [-9.46, 14.42] | 0.741 | no | no |
| `sol` − `gpt-6.1-terra` | 3 | `official` | +18.68 | [16.91, 20.99] | 1.000 | yes | yes |
| `sol` − `deepseek` | 3 | `official` | +38.79 | [17.44, 66.13] | 1.000 | yes | yes |
| `sol` − `sonnet-5.5` | 3 | `official` | +46.37 | [31.96, 59.99] | 1.000 | yes | yes |
| `sol` − `qwen4-35b` | 3 | `official` | +76.41 | [63.08, 88.70] | 1.000 | yes | yes |
| `hydrogen` − `gpt-6.1-terra` | 3 | `official` | +12.50 | [3.30, 27.62] | 1.000 | yes | yes |
| `hydrogen` − `deepseek` | 3 | `official` | +32.61 | [19.21, 51.72] | 1.000 | yes | yes |
| `hydrogen` − `sonnet-5.5` | 3 | `official` | +40.18 | [33.55, 45.58] | 1.000 | yes | yes |
| `hydrogen` − `qwen4-35b` | 3 | `official` | +70.22 | [63.04, 75.09] | 1.000 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 3 | `official` | +20.11 | [-0.72, 45.15] | 0.965 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 3 | `official` | +27.69 | [13.80, 39.00] | 1.000 | yes | yes |
| `gpt-6.1-terra` − `qwen4-35b` | 3 | `official` | +57.73 | [44.92, 71.79] | 1.000 | yes | yes |
| `deepseek` − `sonnet-5.5` | 3 | `official` | +7.57 | [-6.14, 14.52] | 0.965 | no | no |
| `deepseek` − `qwen4-35b` | 3 | `official` | +37.61 | [11.32, 55.88] | 1.000 | yes | yes |
| `sonnet-5.5` − `qwen4-35b` | 3 | `official` | +30.04 | [17.46, 41.54] | 1.000 | yes | yes |

### `P` Paired Differences (`model_a - model_b`)

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | Claimable (`n>=3`) |
|---|---:|---|---:|---:|---:|---|---|
| `astra-6.2` − `sol` | 3 | `official` | +9.45 | [6.98, 10.71] | 1.000 | yes | yes |
| `astra-6.2` − `hydrogen` | 3 | `official` | +71.10 | [51.42, 81.83] | 1.000 | yes | yes |
| `astra-6.2` − `gpt-6.1-terra` | 3 | `official` | +29.89 | [4.48, 56.61] | 1.000 | yes | yes |
| `astra-6.2` − `deepseek` | 3 | `official` | +51.68 | [42.39, 56.59] | 1.000 | yes | yes |
| `astra-6.2` − `sonnet-5.5` | 3 | `official` | +23.33 | [18.10, 26.81] | 1.000 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 3 | `official` | +74.33 | [70.04, 77.28] | 1.000 | yes | yes |
| `sol` − `hydrogen` | 3 | `official` | +61.66 | [40.77, 73.09] | 1.000 | yes | yes |
| `sol` − `gpt-6.1-terra` | 3 | `official` | +20.44 | [-6.23, 49.63] | 0.962 | no | no |
| `sol` − `deepseek` | 3 | `official` | +42.23 | [31.74, 49.61] | 1.000 | yes | yes |
| `sol` − `sonnet-5.5` | 3 | `official` | +13.89 | [7.39, 19.84] | 1.000 | yes | yes |
| `sol` − `qwen4-35b` | 3 | `official` | +64.88 | [59.39, 68.68] | 1.000 | yes | yes |
| `hydrogen` − `gpt-6.1-terra` | 3 | `official` | -41.21 | [-77.35, -22.84] | 0.000 | yes | yes |
| `hydrogen` − `deepseek` | 3 | `official` | -19.43 | [-25.77, -9.03] | 0.000 | yes | yes |
| `hydrogen` − `sonnet-5.5` | 3 | `official` | -47.77 | [-63.73, -26.33] | 0.000 | yes | yes |
| `hydrogen` − `qwen4-35b` | 3 | `official` | +3.22 | [-4.54, 18.62] | 0.704 | no | no |
| `gpt-6.1-terra` − `deepseek` | 3 | `official` | +21.79 | [-0.02, 51.57] | 0.961 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 3 | `official` | -6.56 | [-29.80, 13.62] | 0.256 | no | no |
| `gpt-6.1-terra` − `qwen4-35b` | 3 | `official` | +44.44 | [19.04, 72.80] | 1.000 | yes | yes |
| `deepseek` − `sonnet-5.5` | 3 | `official` | -28.35 | [-37.96, -17.31] | 0.000 | yes | yes |
| `deepseek` − `qwen4-35b` | 3 | `official` | +22.65 | [19.07, 27.65] | 1.000 | yes | yes |
| `sonnet-5.5` − `qwen4-35b` | 3 | `official` | +50.99 | [44.95, 59.18] | 1.000 | yes | yes |

## 4. Containment & Voided-Run Audit

Zero runs excluded for containment or voiding in this cohort.
