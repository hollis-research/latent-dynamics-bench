# LDB v1 Statistical Report — L3 (sealed_leaderboard) [OFFICIAL ELIGIBLE (`n_seeds >= 3`)]

- **Cohort Status (Invariant 27):** `official_eligible` — OFFICIAL ELIGIBLE (n_seeds >= 3): meets Invariant 27 minimum cross-seed bar.
- **Runs Included:** `35` across `7` models and `4` seeds (`[7001, 7004, 7007, 7009]`); **Voided Excluded:** `0`
- **Frozen Provenance:** `tier_revision=['LDB-v2.0']`, `world_physics_sha256=['1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1']`, `digest_homogeneous=True`
- **Bootstrap Parameters:** `B=10000` two-stage seed-clustered resamples, `seed=20260401`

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

| Metric | Balanced Models × Seeds | Tag | ICC(2,1) | ICC(2,k) | ICC(3,1) | ICC(3,k) | Seed-Split Spearman ρ | Replicate ICC(1,1) (cells) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `D_recipe` | 7 × 4 | `official` | 0.429 | 0.750 | 0.404 | 0.731 | 0.714 | 0.703 (7) |
| `P` | 7 × 4 | `official` | 0.794 | 0.939 | 0.841 | 0.955 | 0.929 | 0.724 (7) |
| `outer_p_norm` | 7 × 4 | `official` | 0.681 | 0.895 | 0.762 | 0.928 | 0.833 | 0.561 (7) |
| `batch_rejection_prob` | 7 × 4 | `official` | 0.312 | 0.644 | 0.295 | 0.626 | 0.608 | 0.211 (7) |
| `api_cost_usd` | 7 × 4 | `official` | 0.996 | 0.999 | 0.997 | 0.999 | 1.000 | 0.988 (7) |

## 3. Same-Seed Paired Model-Difference Bootstrap 95% CIs (`D_recipe` & `P`)

### `D_recipe` Paired Differences (`model_a - model_b`)

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | Claimable (`n>=3`) |
|---|---:|---|---:|---:|---:|---|---|
| `gpt-6.1-terra` − `astra-6.2` | 4 | `official` | +3.61 | [-20.76, 34.02] | 0.584 | no | no |
| `gpt-6.1-terra` − `sol` | 4 | `official` | +12.65 | [-12.90, 36.53] | 0.818 | no | no |
| `gpt-6.1-terra` − `sonnet-5.5` | 4 | `official` | +15.29 | [-2.20, 34.14] | 0.958 | no | no |
| `gpt-6.1-terra` − `hydrogen` | 4 | `official` | +47.42 | [10.11, 78.10] | 0.996 | yes | yes |
| `gpt-6.1-terra` − `qwen4-35b` | 4 | `official` | +48.76 | [22.10, 72.74] | 1.000 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 4 | `official` | +54.02 | [40.17, 62.98] | 1.000 | yes | yes |
| `astra-6.2` − `sol` | 4 | `official` | +9.03 | [1.76, 17.13] | 0.997 | yes | yes |
| `astra-6.2` − `sonnet-5.5` | 4 | `official` | +11.68 | [-16.65, 40.44] | 0.808 | no | no |
| `astra-6.2` − `hydrogen` | 4 | `official` | +43.81 | [-18.96, 83.73] | 0.951 | no | no |
| `astra-6.2` − `qwen4-35b` | 4 | `official` | +45.15 | [20.81, 69.54] | 1.000 | yes | yes |
| `astra-6.2` − `deepseek` | 4 | `official` | +50.41 | [27.63, 69.77] | 1.000 | yes | yes |
| `sol` − `sonnet-5.5` | 4 | `official` | +2.65 | [-20.90, 26.04] | 0.586 | no | no |
| `sol` − `hydrogen` | 4 | `official` | +34.78 | [-24.65, 69.94] | 0.950 | no | no |
| `sol` − `qwen4-35b` | 4 | `official` | +36.12 | [17.77, 57.74] | 1.000 | yes | yes |
| `sol` − `deepseek` | 4 | `official` | +41.38 | [23.29, 60.77] | 1.000 | yes | yes |
| `sonnet-5.5` − `hydrogen` | 4 | `official` | +32.13 | [-3.74, 57.89] | 0.968 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 4 | `official` | +33.47 | [17.63, 51.41] | 1.000 | yes | yes |
| `sonnet-5.5` − `deepseek` | 4 | `official` | +38.73 | [19.90, 56.09] | 1.000 | yes | yes |
| `hydrogen` − `qwen4-35b` | 4 | `official` | +1.34 | [-38.56, 55.15] | 0.530 | no | no |
| `hydrogen` − `deepseek` | 4 | `official` | +6.60 | [-24.43, 50.07] | 0.627 | no | no |
| `qwen4-35b` − `deepseek` | 4 | `official` | +5.26 | [-15.52, 30.47] | 0.668 | no | no |

### `P` Paired Differences (`model_a - model_b`)

| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | Claimable (`n>=3`) |
|---|---:|---|---:|---:|---:|---|---|
| `gpt-6.1-terra` − `astra-6.2` | 4 | `official` | -28.84 | [-37.03, -20.13] | 0.000 | yes | yes |
| `gpt-6.1-terra` − `sol` | 4 | `official` | -16.28 | [-26.56, -5.70] | 0.000 | yes | yes |
| `gpt-6.1-terra` − `sonnet-5.5` | 4 | `official` | +16.32 | [6.40, 26.53] | 1.000 | yes | yes |
| `gpt-6.1-terra` − `hydrogen` | 4 | `official` | +21.90 | [3.65, 41.98] | 0.996 | yes | yes |
| `gpt-6.1-terra` − `qwen4-35b` | 4 | `official` | +40.27 | [33.86, 48.65] | 1.000 | yes | yes |
| `gpt-6.1-terra` − `deepseek` | 4 | `official` | +26.67 | [16.81, 37.97] | 1.000 | yes | yes |
| `astra-6.2` − `sol` | 4 | `official` | +12.56 | [8.20, 19.22] | 1.000 | yes | yes |
| `astra-6.2` − `sonnet-5.5` | 4 | `official` | +45.16 | [31.78, 52.52] | 1.000 | yes | yes |
| `astra-6.2` − `hydrogen` | 4 | `official` | +50.74 | [28.59, 72.68] | 1.000 | yes | yes |
| `astra-6.2` − `qwen4-35b` | 4 | `official` | +69.11 | [62.55, 75.13] | 1.000 | yes | yes |
| `astra-6.2` − `deepseek` | 4 | `official` | +55.51 | [47.59, 64.26] | 1.000 | yes | yes |
| `sol` − `sonnet-5.5` | 4 | `official` | +32.59 | [22.27, 39.09] | 1.000 | yes | yes |
| `sol` − `hydrogen` | 4 | `official` | +38.18 | [18.57, 56.84] | 1.000 | yes | yes |
| `sol` − `qwen4-35b` | 4 | `official` | +56.55 | [49.13, 64.80] | 1.000 | yes | yes |
| `sol` − `deepseek` | 4 | `official` | +42.95 | [30.97, 55.44] | 1.000 | yes | yes |
| `sonnet-5.5` − `hydrogen` | 4 | `official` | +5.58 | [-12.64, 21.78] | 0.736 | no | no |
| `sonnet-5.5` − `qwen4-35b` | 4 | `official` | +23.95 | [15.91, 35.90] | 1.000 | yes | yes |
| `sonnet-5.5` − `deepseek` | 4 | `official` | +10.35 | [-2.79, 26.57] | 0.924 | no | no |
| `hydrogen` − `qwen4-35b` | 4 | `official` | +18.37 | [0.87, 38.66] | 0.982 | yes | yes |
| `hydrogen` − `deepseek` | 4 | `official` | +4.77 | [-16.99, 28.00] | 0.640 | no | no |
| `qwen4-35b` − `deepseek` | 4 | `official` | -13.60 | [-19.52, -5.69] | 0.001 | yes | yes |

## 4. Containment & Voided-Run Audit

Zero runs excluded for containment or voiding in this cohort.
