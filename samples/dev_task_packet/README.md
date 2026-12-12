# Verbatim Task Packet Sample (`bioreactor`, Tier `L2`, `DEV_SEED 1001`)

This directory contains the exact, unedited model-visible prompt and workspace reference documents seen by an evaluated model at shift 1 of a `Latent Dynamics Bench v1` (`Bioreactor rev 2`) `L2` run on a public development seed (`DEV_SEED = 1001`):

- [`system_prompt.md`](system_prompt.md) — Operating notes and workstation/lab interface rules passed as the system message.
- [`work_order.md`](work_order.md) — Campaign work order placed at `/workspace/notepad/work_order.md`.
- [`equipment_manual.md`](equipment_manual.md) — Laboratory vessel, assay, and operations manual placed at `/workspace/notepad/equipment_manual.md`.
- [`sdk_reference.md`](sdk_reference.md) — Python `aldervale` client reference placed at `/workspace/notepad/sdk_reference.md`.

Initial user turn (verbatim):

```text
Begin shift 1. Inspect /workspace/notepad/work_order.md and plan initial experiments.
```

**Containment & zero-leak note:** These files contain zero simulator equations, zero hidden parameter values, and zero sealed evaluation seeds (`7001+`). Every visible text artifact passed `workcell audit-visible --world bioreactor --tier L2 --seed 1001` (`41` items scanned, `0` findings).
