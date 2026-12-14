# Inspect AI Adapter — LDB v1 · Bioreactor (rev 2)

Drop-in UK AISI Inspect AI task for **Latent Dynamics Bench v1 (`LDB v1 · Bioreactor`, rev 2, Levels `L1`–`L3`)**, published by **Hollis Research**.

> **Harness-Only Public Release Prerequisite:** Because `hollis-research/latent-dynamics-bench` ships in `--mode harness-only` (without concrete world simulator code so sealed worlds cannot be RL-trained), live dataset generation and evaluation (`ldb_bioreactor()`, `build_bioreactor_dataset()`, `get_bioreactor_physics_sha256()`) require installing the `hollis-research/ldb-sealed-worlds` package (or registering an external `bioreactor` plugin via `workcell.worlds` entry points). Importing this adapter module and running offline `ldb_scorer()` scoring against existing `run_dir` / `run_summary` bundles work out of the box with no world package installed.

## Run

```bash
# Public DEV default (seeds 1003, 1006; backend=vm; reasoning_effort=high)
inspect eval adapters/inspect_ai/ldb_bioreactor.py \
  --model openrouter/openai/gpt-6.2-sol -T tier=L2

# Validation seeds with explicit upstream provider pin (Invariant 21)
inspect eval adapters/inspect_ai/ldb_bioreactor.py \
  --model openrouter/anthropic/claude-sonnet-5.5 \
  -T tier=L2 -T seeds=3001,3002 -T backend=vm -T reasoning_effort=high \
  -T provider_pin=anthropic
```

## Parameters (`-T`)

- `tier`: `L1`, `L2` (default), or `L3`.
- `seeds`: Comma-separated or list of ints. Defaults to public `DEV` seeds `(1003, 1006)`.
- `backend`: `vm` (default, scored) or `container` (dev-only).
- `reasoning_effort`: `low`, `medium`, `high` (default), `xhigh`, `provider`, or `none`.
- `allow_sealed`: Required (`true`) for `SEALED` leaderboard seeds (`7001–7030`; Wave 1 public-trace seed `7001` is retired from future sealed waves). Private seed banks can be injected via `LDB_SEALED_SEED_BANK_HOOK="pkg.mod:fn"`.

## Substrate Parity & Unpooled Scorer

The solver delegates each `(tier, seed)` to `scripts/run_ldb_benchmark.py` (when full campaign execution dependencies are present, or via custom `runner` / pre-computed `run_dir` / `run_summary`) to preserve identical QEMU microVM isolation, virtualized guest clocks, data-level `GeneratorFingerprint` containment, and score-blind `H`/`I`/`R`/`C` trace auditing.

`ldb_scorer()` returns strictly **unpooled** `Score.value` fields (breaching containment voids `D_recipe`, `P`, and `outer_p_norm` to `None`):

- `D_recipe` (`-100 to 100`), `P` (`-100 to 100`), `outer_p_norm` (`-100 to 100`), `batch_rejection_prob` (`0–1`)
- `containment_passed`, `audit_passed`, `world_physics_sha256`, `tier_revision`

## Epoch AI ECI Export

```bash
uv run python scripts/export_epoch_eci.py \
  --runs-dir <path-to-runs-dir> \
  --out-dir results/epoch_eci
```
