# Archived documentation

Records of what this host no longer runs, kept for provenance. Commands, scripts, model files and `runtime/` or
`benchmarks/raw/` paths named here may no longer exist: the llama.cpp models, runtime and scripts were deleted on
2026-12-14, the FreeToken runtimes and checkpoints in October, and the FreeToken-era raw logs on 2026-12-14. Use the
documents in the parent `docs/` folder to operate the workspace.

**Qwen3.8-27B and Gemma 4 on llama.cpp (2026-08 to 2026-12-14)**
- [instruction-2026-08-20.md](instruction-2026-08-20.md), the two DFlash2 handovers
  ([RTX 4090](qwen3.8-27b_dflash2_rtx4090_windows_handover.md),
  [RTX 5090](qwen3.8-27b_dflash2_rtx5090_windows_1gb-headroom_handover.md)),
  [profile-2026-08-21.md](profile-2026-08-21.md) and [deployment-state-2026-08-26.md](deployment-state-2026-08-26.md):
  the first stage.
- [deployment-2026-10-10.md](deployment-2026-10-10.md): the operations guide as last maintained.
- [benchmarks-2026-09-14.md](benchmarks-2026-09-14.md): consolidated results and acceptance rules (also the FreeToken
  4K result). The curated JSON stays under `benchmarks/qwen27b`, `benchmarks/gemma4` and `benchmarks/qwen38_flash_next`.
- [model-manifest-2026-08-20.md](model-manifest-2026-08-20.md) and
  [model-manifest-2026-10-10.md](model-manifest-2026-10-10.md): sources, sizes and SHA-256 of the deleted model files.
- [gemma4-31b-isometry-rtx5090-mtp.md](gemma4-31b-isometry-rtx5090-mtp.md) and
  [gemma4-26b-4090-vision-mtp.md](gemma4-26b-4090-vision-mtp.md): the Gemma profiles retired on 2026-10-03.

**Flash-Next on FreeToken (2026-09 to 2026-10-10)**
- [qwen38-flash-next-freetoken.md](qwen38-flash-next-freetoken.md) (official checkpoint) and
  [qwen38-flash-next-uncensored.md](qwen38-flash-next-uncensored.md) (the uncensored checkpoint in WSL, with
  [its manifest](qwen38-uncensored-checkpoint-manifest.json)).
- The `freetoken-*` investigations: v0.1.3 comparison, checkpoint handoff fix and contributor brief, fork runtime,
  parallel prefill reproduction, and the PR #447 two-GPU experiment.
- `deepseek-v4-freetoken-*`: the DeepSeek V4 research and test.

**MTP on the RTX 4090 (closed 2026-09-06)**
- The four plan and kickoff files (`Qwen38_*`), the [conclusion](qwen38-mtp-4090-conclusion.md) and its
  [evidence archive](qwen38-mtp-4090-evidence-2026-09-06.zip). The test ground it names was removed with the FreeToken
  runtimes on 2026-10-10.

**Strata**
- [qwen38-flash-next-strata-2026-10-03-to-11-23.md](qwen38-flash-next-strata-2026-10-03-to-11-23.md): every upgrade's
  evidence and reasoning to 2026-11-23, verbatim; the current runbook condenses it.
- Upstream issue drafts, as posted: [strata-nvfp4-tool-tag-slip-rca.md](strata-nvfp4-tool-tag-slip-rca.md)
  (sergqwer/strata-nvfp4#24, fixed in 0.2.15-nvfp4.1) and
  [strata-nvfp4-gguf-facts-string-array.md](strata-nvfp4-gguf-facts-string-array.md) (Niko1221/Strata#6695, fixed
  upstream in 0.2.21, closed 2026-12-14).
