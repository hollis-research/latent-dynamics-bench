# v0.2 analysis worker

Build the pinned image on the host that will run the campaign.

```sh
docker build --tag organon-analysis:v0.2 containers/analysis
docker image inspect --format '{{.Id}}' organon-analysis:v0.2
```

Set `campaign.compute_image` to the full image ID. Record positive
`campaign.compute_cpu_credits_per_second` and
`campaign.compute_memory_credits_per_gib_second` rates for the comparison.
The worker requires a local Docker Linux engine with cgroup v2 and its normal
seccomp policy. The full image ID identifies the platform-specific image
contents. The harness preflights the local image before beginning a v0.2
campaign.

The tool runs the provided Python source in a fresh worker as UID 65534.
The worker sees a read-only snapshot of its campaign workspace at
`/workspace`, a scratch tmpfs at `/scratch`, and its own process namespace.
NumPy and SciPy are available through ordinary imports. The complete compute
receipt has a workspace path and contains stdout, stderr, measured usage, and
any requested scratch files. Binary output is represented in base64. Scratch
ends with the invocation. The published capture ceiling bounds each output
stream and returned file.

A trusted process in the container samples cgroup memory and reads the
cumulative cgroup CPU counter. The lab hold covers the published maximum job
charge. The lab debit is CPU seconds times the CPU rate plus sampled
GiB-seconds times the memory rate, bounded by the hold. Raw counters and
peak memory remain recorded on partial jobs. An engine failure without a
valid receipt records the missing measurement and releases the hold.

Run the worker and router checks with the image you built.

```sh
ORGANON_TEST_COMPUTE_IMAGE=$(docker image inspect --format '{{.Id}}' organon-analysis:v0.2) \
  uv run pytest -n0 -q tests/test_isolated_compute.py
```
