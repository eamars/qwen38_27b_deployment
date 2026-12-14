# Scripts

Everything here serves the one deployment: Qwen3.8-Flash-Next uncensored on Strata, port `1919`, RTX 5090. The
[Strata runbook](../docs/qwen38-flash-next-strata.md) says when each one is used.

| Purpose | Script |
|---|---|
| Start or stop the server on 1919 (`-Stop`, `-DryRun`, `-BindAddress 127.0.0.1` for local only) | `start-qwen38-flash-next-uncensored-strata-vision.ps1` |
| Install, upgrade in place, or stage (`-Stage`) the pinned Strata runtime, apply the local patches | `setup-strata-runtime.ps1` |
| Packages for the converters `prepare-qwen38-strata.py` runs (read by the installer) | `strata-requirements-convert.txt` |
| Download and verify the ModelOpt NVFP4 checkpoint | `stage-qwen38-strata.py` |
| Convert the checkpoint into the engine's model assets | `prepare-qwen38-strata.py` |
| Server patch: a quoted `</think>` stays out of the answer (applied by the installer) | `patches/strata-think-echo.py` |
| Replay the recorded `</think>` leak shapes through a runtime's parser (every upgrade) | `patches/test-strata-think-echo.py` |
| Replay the recorded slipped tool-call tags (fork #24, fixed in 0.2.15-nvfp4.1) through a runtime's parser | `patches/test-strata-tool-tags.py` |
| Upgrade benchmark and A/B: production's runtime against a staged candidate, on `127.0.0.1:1921` | `benchmark-qwen38-strata-ab.py` |
| Cold prefill, long output, queuing and VRAM measurements (used by the A/B harness) | `benchmark-qwen38-strata.py` |
| Real API, image, tool and retrieval checks | `probe-qwen38-strata.py` |
| Alternating agent histories and the host RAM conversation cache | `probe-qwen38-strata-cache.py` |
| Asuna's DSH adapter, reasoning replay and cache reuse | `probe-asuna-strata-cache.mjs` |
| One request against two at once | `probe-qwen38-strata-concurrency.py` |
| MTP draft acceptance and decode speed, Chinese against English | `probe-qwen38-strata-draft-lang.py` |
| Quoted `</think>` handling on a live server (12 requests) | `probe-qwen38-strata-think-tags.py` |
| Long-thinking loops and 12 exact answers | `probe-qwen38-strata-quality.py` |
| ARP capture from the 10-03 LAN reachability check | `capture-strata-lan.ps1` |
| Refresh `docs/host-inventory.md` | `collect-host-inventory.ps1` |

The llama.cpp launchers (Qwen3.8-27B with DFlash2, Gemma 4 31B and the Qwen3.8-27B fine-tunes) and their staging,
download, preflight and profiling scripts were retired on 2026-12-14; see
[history](../docs/history.md#2026-12-14--llamacpp-retired-workspace-cleanup). They remain in Git history.
