# LDB v1 Statistical Report — L2 (sealed_leaderboard) [OFFICIAL ELIGIBLE (`n_seeds >= 3`)]

- **Cohort Status (Invariant 27):** `official_eligible` — OFFICIAL ELIGIBLE (n_seeds >= 3): meets Invariant 27 minimum cross-seed bar.
- **Runs Included:** `28` across `7` models and `4` seeds (`[7001, 7002, 7004, 7009]`); **Voided Excluded:** `0`
- **Frozen Provenance:** `tier_revision=['LDB-v2.0']`, `world_physics_sha256=['1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1']`, `digest_homogeneous=True`
- **Bootstrap Parameters:** `B=10000` two-stage seed-clustered resamples, `seed=20260401`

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

| Metric | Balanced Models × Seeds | Tag | ICC(2,1) | ICC(2,k) | ICC(3,1) | ICC(3,k) | Seed-Split Spearman ρ | Replicate ICC(1,1) (cells) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `D_recipe` | 7 × 4 | `official` | 0.794 | 0.939 | 0.816 | 0.947 | 0.881 | — (0) |
| `P` | 7 × 4 | `official` | 0.727 | 0.914 | 0.780 | 0.934 | 0.869 | — (0) |
| `outer_p_norm` | 7 × 4 | `official` | 0.522 | 0.814 | 0.665 | 0.888 | 0.810 | — (0) |
| `batch_rejection_prob` | 7 × 4 | `official` | 0.138 | 0.391 | 0.184 | 0.474 | 0.433 | — (0) |
| `api_cost_usd` | 7 × 4 | `official` | 0.999 | 1.000 | 0.999 | 1.000 | 1.000 | — (0) |

## 3. Same-Seed Paired Model-Difference Bootstrap 95% CIs (`D_recipe` & `P`)

### `D_recipe` Paired Differences (`model_a - model_b`)

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | Claimable (`n>=3`) |
|---|---:|---|---:|---:|---:|---|---|
| `astra-6.2` − `hydrogen` | 4 | `official` | +3.78 | [-9.88, 17.45] | 0.682 | no | no |
| `astra-6.2` − `gpt-6.1-terra` | 4 | `official` | +9.77 | [-0.21, 19.63] | 0.967 | no | no |
| `astra-6.2` − `sol` | 4 | `official` | +27.97 | [14.30, 42.38] | 1.000 | yes | yes |
| `astra-6.2` − `sonnet-5.5` | 4 | `official` | +41.81 | [32.68, 55.14] | 1.000 | yes | yes |
| `astra-6.2` − `deepseek` | 4 | `official` | +52.31 | [44.93, 58.77] | 1.000 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 4 | `official` | +54.89 | [44.47, 67.45] | 1.000 | yes | yes |
| `hydrogen` − `gpt-6.1-terra` | 4 | `official` | +5.99 | [-1.09, 13.07] | 0.938 | no | no |
| `hydrogen` − `sol` | 4 | `official` | +24.18 | [14.79, 36.24] | 1.000 | yes | yes |
| `hydrogen` − `sonnet-5.5` | 4 | `official` | +38.02 | [26.24, 47.48] | 1.000 | yes | yes |
| `hydrogen` − `deepseek` | 4 | `official` | +48.52 | [35.02, 61.28] | 1.000 | yes | yes |
| `hydrogen` − `qwen4-35b` | 4 | `official` | +51.10 | [34.36, 62.63] | 1.000 | yes | yes |
| `gpt-6.1-terra` − `sol` | 4 | `official` | +18.20 | [5.74, 29.28] | 0.995 | yes | yes |
| `gpt-6.1-terra` − `sonnet-5.5` | 4 | `official` | +32.03 | [24.71, 39.36] | 1.000 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 4 | `official` | +42.54 | [33.55, 49.22] | 1.000 | yes | yes |
| `gpt-6.1-terra` − `qwen4-35b` | 4 | `official` | +45.11 | [31.33, 58.81] | 1.000 | yes | yes |
| `sol` − `sonnet-5.5` | 4 | `official` | +13.84 | [6.52, 23.72] | 1.000 | yes | yes |
| `sol` − `deepseek` | 4 | `official` | +24.34 | [8.26, 41.84] | 1.000 | yes | yes |
| `sol` − `qwen4-35b` | 4 | `official` | +26.92 | [5.99, 47.84] | 1.000 | yes | yes |
| `sonnet-5.5` − `deepseek` | 4 | `official` | +10.50 | [-1.82, 22.83] | 0.924 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 4 | `official` | +13.08 | [-4.57, 33.02] | 0.878 | no | no |
| `deepseek` − `qwen4-35b` | 4 | `official` | +2.58 | [-3.93, 13.85] | 0.690 | no | no |

### `P` Paired Differences (`model_a - model_b`)

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | Claimable (`n>=3`) |
|---|---:|---|---:|---:|---:|---|---|
| `astra-6.2` − `hydrogen` | 4 | `official` | +63.07 | [53.27, 75.22] | 1.000 | yes | yes |
| `astra-6.2` − `gpt-6.1-terra` | 4 | `official` | +28.92 | [14.97, 39.25] | 1.000 | yes | yes |
| `astra-6.2` − `sol` | 4 | `official` | +15.41 | [9.57, 19.86] | 1.000 | yes | yes |
| `astra-6.2` − `sonnet-5.5` | 4 | `official` | +55.63 | [36.47, 80.71] | 1.000 | yes | yes |
| `astra-6.2` − `deepseek` | 4 | `official` | +56.26 | [38.22, 68.70] | 1.000 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 4 | `official` | +76.62 | [59.15, 94.09] | 1.000 | yes | yes |
| `hydrogen` − `gpt-6.1-terra` | 4 | `official` | -34.15 | [-40.12, -27.98] | 0.000 | yes | yes |
| `hydrogen` − `sol` | 4 | `official` | -47.66 | [-58.97, -40.89] | 0.000 | yes | yes |
| `hydrogen` − `sonnet-5.5` | 4 | `official` | -7.43 | [-19.43, 7.24] | 0.167 | no | no |
| `hydrogen` − `deepseek` | 4 | `official` | -6.80 | [-18.12, 4.51] | 0.137 | no | no |
| `hydrogen` − `qwen4-35b` | 4 | `official` | +13.56 | [-3.49, 33.01] | 0.940 | no | no |
| `gpt-6.1-terra` − `sol` | 4 | `official` | -13.51 | [-22.23, -4.80] | 0.000 | yes | yes |
| `gpt-6.1-terra` − `sonnet-5.5` | 4 | `official` | +26.71 | [12.95, 44.15] | 1.000 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 4 | `official` | +27.34 | [21.51, 37.54] | 1.000 | yes | yes |
| `gpt-6.1-terra` − `qwen4-35b` | 4 | `official` | +47.70 | [26.61, 71.09] | 1.000 | yes | yes |
| `sol` − `sonnet-5.5` | 4 | `official` | +40.23 | [21.58, 66.57] | 1.000 | yes | yes |
| `sol` − `deepseek` | 4 | `official` | +40.86 | [29.19, 50.22] | 1.000 | yes | yes |
| `sol` − `qwen4-35b` | 4 | `official` | +61.22 | [39.59, 82.84] | 1.000 | yes | yes |
| `sonnet-5.5` − `deepseek` | 4 | `official` | +0.63 | [-21.18, 24.10] | 0.541 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 4 | `official` | +20.99 | [3.95, 46.06] | 1.000 | yes | yes |
| `deepseek` − `qwen4-35b` | 4 | `official` | +20.36 | [-7.90, 49.58] | 0.894 | no | no |

## 4. Containment & Voided-Run Audit

Zero runs excluded for containment or voiding in this cohort.
