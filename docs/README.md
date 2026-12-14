# Documentation index

1. [Strata runbook](qwen38-flash-next-strata.md) — the live port 1919: configuration in force, pins, local patches,
   the upgrade procedure, benchmarks per update, decisions and open items.
2. [DSH vision integration](dsh-qwen38-flash-next-vision.md) — the DSH catalog entry for the model, and the public-RPC
   procedure to change it.
3. [History](history.md) — every deployment stage and decision on this host, from 2026-08.
4. [Host inventory](host-inventory.md) — the hardware and toolchain snapshot of 2026-08-26
   (`scripts/collect-host-inventory.ps1` refreshes it).
5. [Strata checkpoint manifest](qwen38-strata-checkpoint-manifest.json) — the checkpoint's files and hashes at its
   pinned revision.

[archive/](archive/) keeps what is no longer operated: the Qwen3.8-27B and Gemma 4 llama.cpp deployments and their
benchmarks, the FreeToken Flash-Next deployments and investigations, the closed MTP-on-RTX-4090 experiment, the
Strata per-upgrade record to 2026-11-23, and the upstream issue drafts once posted. Commands and paths there may no
longer exist. See [archive/README.md](archive/README.md).
