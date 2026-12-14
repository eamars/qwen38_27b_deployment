# Benchmark results

Curated results are grouped by model and capture date. `qwen38_flash_next/` holds the live deployment's record: each
Strata upgrade's curated JSON and the config it ran with, listed per update in the
[Strata runbook](../docs/qwen38-flash-next-strata.md#benchmarks-per-update). Its 2026-09 folders are FreeToken
results.

```text
qwen38_flash_next/2026-09-02 ... 2026-09-30   FreeToken (retired 2026-10-10)
qwen38_flash_next/2026-10-03 ...              Strata, one folder per upgrade or check
qwen27b/2026-08-21/   initial dual-GPU baseline (llama.cpp, retired 2026-12-14)
qwen27b/2026-08-26/   5090 DFlash2 n-max comparison (retired)
gemma4/2026-08-25/    Gemma 4 / Google MTP experiment (retired)
```

JSON files contain request and summary metrics. CSV files contain the sampled
GPU memory/utilization series used for the VRAM decisions. Generated `.log`
files are kept beside each profile for local investigation but remain ignored
by Git.

The conclusions for the retired llama.cpp and FreeToken results are in
[the archived benchmarks page](../docs/archive/benchmarks-2026-09-14.md). New runs should use the same
model/date layout and include the runtime commit, model hashes, configuration,
prompt size, cache state, throughput, wall time, acceptance, VRAM minimum, and
correctness result.
