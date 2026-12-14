# Qwen3.8-Flash-Next on Strata

This workspace runs one model on one Windows host: Qwen3.8-Flash-Next uncensored (OrcaRouter's ModelOpt NVFP4
checkpoint) on the RTX 5090, through the [strata-nvfp4](https://github.com/sergqwer/strata-nvfp4) fork of Strata.
It serves an OpenAI- and Anthropic-compatible API on port `1919` to the LAN, with pictures, MTP drafting and a host RAM
conversation cache for agents that switch between long histories. Asuna and DeepSeek Harness (DSH) are its clients.

Everything about running it, from the configuration in force and the pinned runtime to upgrades, benchmarks and open
items, is in the [Strata runbook](docs/qwen38-flash-next-strata.md).

## Quick start

From the repository root in PowerShell:

```powershell
.\scripts\setup-strata-runtime.ps1
.\runtime\strata-nvfp4\.venv-convert\Scripts\python.exe .\scripts\stage-qwen38-strata.py
python .\scripts\prepare-qwen38-strata.py
.\scripts\start-qwen38-flash-next-uncensored-strata-vision.ps1
```

Install the pinned runtime, download and verify the checkpoint, convert it into the engine's assets (allow about
340 GB of disk), then start the server. Stop it with the launcher's `-Stop`.

## Repository guide

- [docs/README.md](docs/README.md) — documentation index.
- [docs/qwen38-flash-next-strata.md](docs/qwen38-flash-next-strata.md) — the runbook for port 1919.
- [docs/dsh-qwen38-flash-next-vision.md](docs/dsh-qwen38-flash-next-vision.md) — the DSH catalog entry.
- [docs/history.md](docs/history.md) — chronological history and decision log, from the first llama.cpp profiles on.
- [scripts/README.md](scripts/README.md) — what each script is for.
- [benchmarks/README.md](benchmarks/README.md) — result layout.

## Repository layout

```text
docs/       the runbook, the DSH page, history; docs/archive keeps retired deployments and earlier stages
models/     the checkpoint and the engine's model assets; ignored by Git
runtime/    the pinned Strata release, its rollback zips and a fork checkout; ignored by Git
scripts/    launcher, installer, model preparation, patches, benchmarks and probes
benchmarks/ curated JSON results by model and date; benchmarks/raw is ignored by Git
```

Earlier deployments on this host (Qwen3.8-27B with DFlash2 and Gemma 4 on llama.cpp, Flash-Next on FreeToken) are
retired. Their records are in [docs/archive](docs/archive/) and [history](docs/history.md); their curated benchmark
results stay under `benchmarks/`.
