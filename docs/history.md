# Project history and decision log

This record separates historical stages from the current operating guide.
Dates are local host dates (Pacific/Auckland; UTC+12 or UTC+13 according to daylight saving).

## Timeline

### 2026-08-20 — baseline workspace

- Created the Windows dual-GPU DFlash2 workspace and recorded the host,
  runtime, model inventory, and handover requirements.
- Pinned llama.cpp DFlash2 commit
  `5ecbe1ac17ec0484c5b44af0bd580cdc9c428ed4`.
- Recorded UUID/PCI mappings for the RTX 5090 and RTX 4090.
- Downloaded the Qwen target/fallback set and DFlash2 drafter; the current
  hashes are regenerated in [models.md](archive/model-manifest-2026-10-10.md).
- The original implementation instruction and per-GPU handovers are retained
  in [archive](archive/).

### 2026-08-21 — first dual-GPU load and profiling

- Loaded both Qwen backends and verified `/health`, `/v1/models`, and
  speculative slots.
- Rejected RTX 5090 Q6_K_M at 131072 after a 640 MiB minimum-free-VRAM sample.
- Reduced the 5090 default to 126976; the deep 118K run measured 1272 MiB free
  and passed retrieval.
- Established the provisional RTX 4090 Q4_K_XL / 110000 profile with 1103 MiB
  minimum free VRAM in both recorded deep runs.
- Preserved the raw JSON/CSV evidence under
  [benchmarks/qwen27b/2026-08-21](../benchmarks/qwen27b/2026-08-21/).

### 2026-08-25 — Gemma 4 experiment

- Staged the exact Gemma 4 persona targets and Google MTP sidecar.
- Added dedicated Gemma launchers and dry-run/matrix profilers.
- Recorded a short 4090 MTP comparison. It remains an experiment because the
  result does not include long-context or production acceptance gates.

### 2026-08-26 — Qwen DFlash2 comparison

- Ran matching 5090 deep-context tests for DFlash2 `n-max=5` and `n-max=7`.
- Both runs retained retrieval correctness and the 1024 MiB reserve in the
  captured RTX 5090 VRAM samples.
- Kept `n-max=5` as the provisional default because its 2048-token deep run
  completed in 103.30 s versus 110.56 s for `n-max=7`.
- Grouped raw results by model/date and archived stage-specific documentation.

### Cleanup stage — 2026-08-26

- Removed the unvalidated two-slot `start-qwen27b-4090-2x52k.ps1` experiment.
- Removed the old Kazusa multi-model launcher and standalone preset while
  consolidating the scripts and documentation.
- Replaced the stage-specific `verify-preload.ps1` with the maintained
  `check-runtime.ps1` and made its Gemma checks optional.
- Rewrote the active documentation around deployment, measurements, models,
  and history. Original source notes remain archived rather than being mixed
  into the current instructions.

### Follow-up — 2026-08-26 shared Kazusa router

- Restored `start-kazusa-models.ps1` on request so the Qwen RTX 5090 and Gemma
  RTX 4090 profiles can run from one `llama-server` endpoint.
- Kept the two model profiles inside the launcher as a hard-coded temporary
  preset. The preset is written under the system temporary directory only for
  the lifetime of the process and is removed during shutdown; no Kazusa `.ini`
  file is tracked.

### 2026-09-02 — Flash-Next consolidated on FreeToken

- Selected the RTX 5090 FreeToken NVFP4 path with disk-backed PLE and explicit
  `--moe-cpu-layers 0`.
- Retained the three-run 4K winner, prompt, and final server log.
- Set the retained Flash-Next wrapper default to two concurrent requests; the
  retained benchmark remains a one-request-at-a-time record.
- Fixed FreeToken responses that emit a Qwen tool call before `</think>` in
  parser commit `593aac7`; the parser boundary and client expectations are
  recorded in the FreeToken compatibility note (`docs/models.md` of the FreeToken checkout, removed 2026-10-10).
- Removed the Flash-Next GGUF/MTP assets, Qwen4Exp llama.cpp runtimes,
  alternative launchers, and intermediate benchmark probes.

### 2026-09-12 — Flash-Next runtime refresh and uncensored parity

- Fast-forwarded the shared FreeToken runtime to upstream commit
  `953565667f3141c90d0f0eb469bb2655d2407140`.
- Integrated compressed-tensors NVFP4 expert mapping, FP8 dense channel-scale
  handling, and BF16/FP8 disk-backed PLE support into that shared runtime.
- Updated both Flash-Next launchers to the current `--moe-strategy` CLI and
  identical `--moe-cpu-layers auto` placement. Official Short4K loading was
  checked first; the uncensored checkpoint then passed through the same source,
  environment, and launcher path.
- Retired the copied uncensored runtime and the unused DeepSeek experiment
  checkout. Both were moved to recoverable local temporary directories.

### 2026-09-14 — Flash-Next vision runtime and four-way matrix

- Fast-forwarded the shared FreeToken runtime to upstream `f7dbab7`, including
  Qwen3.8 Flash-Next vision tower/mRoPE support and the ModelOpt input-scale
  fix; preserved the local uncensored BF16/FP8 and compressed-tensors patches.
- Added separate official and uncensored vision launchers on the same DSH port,
  plus the 262K-context/4K-input four-way benchmark matrix.
- Passed official and uncensored text-only and vision-enabled cases with no
  image input; all four cases resolved to 262,144 context and passed three
  measured requests each.

### 2026-09-14 — DSH vision catalog integration

- Added separate official and uncensored vision model IDs to the DSH
  `local-qwen38-flash` catalog through the public settings RPC; both use the
  existing `http://192.168.2.13:1919/v1` provider and are deployed one at a
  time on port `1919`.
- Added the explicit DSH metadata that auto-discovery cannot infer:
  `input=[text,image]`, `contextWindow=262144`, and the `low`, `medium`, and
  `xhigh` reasoning-effort map.
- Set `compat.supportsDeveloperRole=false` for both Qwen vision entries and
  the Gemma4 entries. FreeToken/Gemma reject an OpenAI `developer` role; the
  explicit compatibility flag makes DSH adapt the request before forwarding
  it.
- Verified both vision IDs and their reasoning selectors through
  `session/modelCatalog`; the complete operational procedure is in the
  [DSH vision runbook](dsh-qwen38-flash-next-vision.md).

### 2026-09-17 - FreeToken v0.1.3 upgrade

- Updated the shared Qwen FreeToken source from `f7dbab7` to upstream
  `cac247a860e316e06580d05aeb05f2e647bde214` (v0.1.3).
- Preserved both local uncensored checkpoint adaptations in `weight.py` and
  `ple_disk.py`. They handle compressed-tensors NVFP4 expert layouts, FP8
  channel scales, and BF16 PLE storage; upstream still needs these patches.
- Retained the pre-upgrade patch under `artifacts/freetoken/` and a backup
  stash in the runtime repository. Refreshed the editable package registration
  in the existing WSL venv without changing dependencies or launcher settings.
- Limited upgrade verification to source, package/version, and dependency
  checks. No benchmark, model loading, inference, or server startup was run.
  Earlier load and performance results do not validate v0.1.3.

### 2026-09-17 - FreeToken rollback for slowdown investigation

- The user reported slower performance after upgrading and requested the old
  version for comparison; the slowdown was not independently benchmarked.
- Restored the exact pre-upgrade commit
  `f7dbab7f151df353d70b325a8ac09ce0f7f1c456` (reports v0.1.2), preserving both
  uncensored checkpoint patches. Verified both patched files exactly match
  the original pre-upgrade stash.
- Rebuilt/reinstalled the editable package in the existing WSL venv, without
  changing dependencies, launcher settings, or model files. Retained v0.1.3
  in Git and a second stash of its local patches for later investigation.
- No model loading, inference, server startup, or benchmarks were run.

### 2026-09-18 - FreeToken checkpoint tuning and v0.1.3 comparison

- Selected one request and 24 GDN checkpoint slots for the uncensored vision
  launcher; after moving the Windows display off the RTX 5090, retained
  4,600 GPU expert slots, 262K context, 8K prefill and memory ratio 0.90.
- Restored v0.1.3 commit `cac247a860e316e06580d05aeb05f2e647bde214` with
  the two uncensored loader patches and the local checkpoint-capacity CLI.
  Reinstalled the editable package without dependency changes and verified
  successful real-model loading and inference.
- Reused the recorded v0.1.2 baseline and repeated the identical 36,927-token
  cold/warm probe: 32.656/4.234 seconds became 29.219/3.859 seconds, with
  the same 36,864-token warm hit. This is a single pair per version.
- Reproduced the short-final-chunk checkpoint miss on v0.1.3. The user's
  observation of increased DSH miss frequency remains unverified by a
  matched DSH request trace. See the
  [comparison report](archive/freetoken-v013-comparison-2026-09-18.md).

### 2026-09-18 - FreeToken checkpoint fix and fork runtime

The 2026-09-18 checkpoint handoff fix was subsequently committed and pushed
to `eamars/FreeToken` main as `ae8b3cfaef74bb3b687dce8e761f6355171c6137`.
The shared Qwen3.8 venv was rebuilt from `runtime/freetoken-eamars`, preserving
the local loader/CLI overlay and launcher settings. The old checkout remains
available for recovery. See the [fork runtime record](archive/freetoken-fork-runtime-2026-09-18.md).

### 2026-09-30 - FreeToken PR #447 heterogeneous TP2+EP2 experiment

- Continued PR commit `81d034d4a2c0f9f4024b8ba820a1cbe65db6d1d5` on
  RTX 4090 + RTX 5090, retaining the inherited minimum-VRAM budgeting patch.
  The original uncensored model could not use this branch's BF16 dense TP
  path, so the run used RadixArk BF16 dense/GDN/attention with NVFP4 experts.
  No non-NVFP4 expert checkpoint was tested; CPU expert layers were disabled.
- After a 4,096-input/127-output warmup, completed a cold 131,072-input request
  with 1,023 output tokens on the same resident instance. Average decode was
  **31.1556 token/s**, TTFT 66.0663 s, and input/TTFT 1,983.95 token/s.
  The latter includes request handling and first-token latency. The 4K
  warmup has no complete client timing and is not a formal 4K average.
- Corrected the initial single-window stop rule: the user's 40 token/s gate
  means the completed request's average decode, excluding TTFT. The 128K
  request finished normally; its -22.11% result ended further experiments.
  Model weights remained resident; no vision validation was performed.
- Recorded equal 256/256 experts per layer, 3,759 expert cache slots per
  rank and 262,144-token KV pools. Discussed 192/320 expert ownership and
  placing full attention plus KV on the 5090; neither proposal was
  implemented or benchmarked. The run does not isolate the 4090 as the
  primary bottleneck.
- At the user's request, closed the experiment and archived its history,
  curated result, scripts, actual launch metadata and inherited patch.
  Final script lifecycle corrections received syntax checks only; no new
  inference or model restart accompanied this archival commit. Full raw
  logs and streams remain local under the ignored `benchmarks/raw/` tree.
  Before committing, the user requested unloading without checks, overriding
  the earlier residency requirement. Sent SIGTERM directly to the known WSL
  server process group 60429 (command exit 0); did not inspect health,
  processes or VRAM afterward. Result health/residency fields remain
  historical snapshots from the completed benchmark.
  See the [experiment record](archive/freetoken-pr447-local-experiment-2026-09-29.md)
  and [curated result](../benchmarks/qwen38_flash_next/2026-09-30/pr447-128k-cold-resident.json).

## 2026-10-03 — Deployment cleanup

- Removed the seven requested launchers and the Kazusa launcher, plus their
  dedicated download, probe, profiling and benchmark scripts: 34 scripts total.
  Persona is no longer configured by any maintained launcher or preflight.
- Removed the official Flash-Next NVFP4 and DeepSeek IQ3_XXS checkpoints in
  WSL, the dedicated DeepSeek MTP source shards and quantized banks, and their
  model-specific download metadata: 267,392,821,637 bytes of files.
- Preserved benchmark results and raw experiment evidence. Nine reports and
  provenance files from the deleted official Qwen checkpoint were copied to
  `artifacts/freetoken/retired-radixark-2026-10-03/` with a SHA-256 manifest.
- Kept the uncensored FreeToken and Strata models, remaining Qwen and Gemma
  models, shared FreeToken environment and runtime checkouts. The root Gemma
  31B MTP drafter remains required by Fable-5 Distill; its staging helper now
  stages only that shared sidecar. The shared FreeToken benchmark helpers
  now select the retained uncensored checkpoint and write to dated raw output.
- Windows model deletion remains pending. Automatic approval review rejected
  both the guarded batch operation and the explicit file deletion with
  `blocked by policy`. The remaining dedicated files total 71,850,739,903 bytes:
  the workspace Persona Q4_K_M, Q4_K_S and projector; the Gemma 26B model
  directory; and the Persona Q4_K_M copy under
  `D:\lm_models\mradermacher\Gemma-4-31B-Isometry-Fabled-Persona-i1-GGUF`.
  A validated, explicit-path PowerShell cleanup script was prepared for manual
  execution outside this session. The separate Isometry-RP model is unaffected.

## 2026-10-06 — Strata upgrade and tuning

- Analysed moving only the MTP head to the RTX 4090: drafting needs the verify
  pass's final residuals, so it cannot overlap the 5090's work, and the freed
  VRAM is worth about 0.2 ms a round. Not pursued; LayerSplit already ran MTP
  on the 4090 without a decode gain.
- Upgraded Strata to 0.1.39-nvfp4.3 in place, reusing the prepared assets;
  decode rounds about 4% shorter on the same requests.
- Added CJK to the MTP draft vocabulary: Chinese decode 110 -> 138 tok/s,
  English unchanged.
- Raised the conversation cache to 16 slots / 24 GiB after the live log showed
  291 slot-limited evictions.
- See [the Strata runbook](archive/qwen38-flash-next-strata-2026-10-03-to-11-23.md#upgrade-and-tuning-2026-10-06)
  and [curated results](../benchmarks/qwen38_flash_next/2026-10-06/strata-upgrade-tuning.json).

### 2026-10-07 — Strata quoted `</think>` patch

- Reproduced the stray `</think>` and repeated replies seen from Asuna: a user
  message quoting `</think>` leaked reasoning and the reply written twice into
  `content` on 8/8 turns (6/6 single requests). Quoting `</next_thinking>`
  did not (0/13). Upstream knows the cause (Niko1221/Strata #537, #1053): the
  parser switches to the answer at the first `</think>` token, quoted or not.
- Added `scripts/patches/strata-think-echo.py`, applied by the installer: a
  `</think>` that does not follow a newline stays reasoning, and one on its own
  line early in the answer moves the text before it to the reasoning. Its
  first version also split at a tag quoted mid-sentence in the answer and cut
  such replies in half on the live check; the current version passed 12/12.
- Not covered: tags other than `</think>` (Asuna's own guard), and why the
  first leaks in long agent contexts start at all. See
  [the Strata runbook](archive/qwen38-flash-next-strata-2026-10-03-to-11-23.md#locations).
- v3, same night: v2 moved the answer to the reasoning whenever a `</think>`
  on its own line followed it, so an answer followed by a stray tag and a tool
  call (`answer\n</think>\n\n<tool_call>`) or by the end of the reply reached
  the client with no text, and Asuna's turn ended silent. The tag now decides
  by what follows: more answer moves the text before it to the reasoning, a
  tool call or the end keeps it as the answer. Replayed through the parser,
  streamed and whole: 8/8 (this case, a stray tag at the end, one and five
  repeats, plain answers with and without a call, a tag quoted in the answer
  and in the reasoning). The installer passes the release archive, so an
  earlier version of the patch is replaced from the release.

### 2026-10-08 — Strata 0.1.40.2-nvfp4.1

- Upstream answered #1053 with an opt-in `reasoning_close_retry` (0.1.40.2):
  a reply that stops inside its thinking with no answer is closed once and
  continued. It does not change the quoted-`</think>` parsing, so
  strata-think-echo stays.
- Upgraded the runtime 0.1.39-nvfp4.3 → 0.1.40.2-nvfp4.1 in place, reusing the
  prepared assets. The launcher turns `reasoning_close_retry` on. Same-day A/B on
  a private port: prompt reads +11–17%, decode +7–10% except the 128K run
  (+1%), draft acceptance unchanged, all retrieval and smoke checks passed.
- The 0.1.39 check found a strata-think-echo v3 bug: a quote that started a
  line in the answer cut it in half (11/12 live, reproduced offline). Ported
  the patch to the new parser as v4, which decides by whole lines: 12/12 live,
  720 recorded replies replayed clean, and the fork's 546 tests differ from
  unpatched only by the patch's documented costs.
- See [the Strata runbook](archive/qwen38-flash-next-strata-2026-10-03-to-11-23.md#upgrade-2026-10-08)
  and [curated results](../benchmarks/qwen38_flash_next/2026-10-08/strata-0140-upgrade.json).

## 2026-10-10 — FreeToken retired

- Strata replaced the uncensored Flash-Next FreeToken path. Removed its two
  launchers, the WSL wrapper, the 4K benchmark, the vision matrix, and the
  staging, header-verification and loader-probe helpers: 8 scripts. Benchmark
  results, patches under `artifacts/` and the FreeToken notes in `docs/`
  remain as historical evidence. Strata still accepts the
  `qwen38-next-uncensored-freetoken-vision` model ID that Asuna's DSH
  profiles request.
- Disk check: the WSL disk file `ext4.vhdx` was 450.2 GiB, but the distro held
  only 199 GiB. The 267 GB deleted on 2026-10-03 was never returned to Windows
  because the VHDX does not shrink on its own. Of the remaining 199 GiB,
  171 GiB is the uncensored NVFP4 checkpoint, 20 GiB is the uv package cache
  behind the FreeToken environments, and the rest is the Ubuntu system plus
  small leftovers.
- The user deleted the WSL checkpoint, FreeToken environments, uv cache and
  kernel caches, ran `fstrim`, compacted the VHDX with `diskpart`, and removed
  the ignored `runtime/freetoken-*` checkouts. Result: the distro holds
  7.6 GiB, `ext4.vhdx` went from 450.2 GiB to 9.3 GiB (440.9 GiB returned to
  C:), and Ubuntu is kept.

### 2026-10-10 — Strata 0.1.41-nvfp4.4, GPTQ pack rejected

- A/B after a reboot, every arm from the production launcher's config: 0.1.40.2
  vs 0.1.41 with the ModelOpt pack, and 0.1.41 with the fork's GPTQ pack of the
  same OrcaRouter model. 0.1.41 gave +7% Chinese and +11% English decode, +4–6%
  at 128K, every correctness check passing.
- The GPTQ pack added 1–2% on chat and failed 2 of 3 long-thinking prompts, one
  by collapsing into a repeated token. Not taken. The fork's `--spec 6
  --spec-min-p 0.7` was within noise, so the launcher keeps 4 / 0.5.
- Upgraded production in place (assets reused); the installer now adds psutil
  for 0.1.41's frozen-engine watchdog. The page file is a fixed 64,000 MB, as
  the fork requires.
- See [the Strata runbook](archive/qwen38-flash-next-strata-2026-10-03-to-11-23.md#upgrade-2026-10-10) and
  [curated results](../benchmarks/qwen38_flash_next/2026-10-10/strata-0141-ab.json).

### 2026-10-15 — Strata 0.1.44.1-nvfp4.1; the layer split rejected again

- Upstream fixed only a narrow case of the quoted `</think>` (#1526, 0.1.42):
  a tag right after a quote mark or backtick. This model quotes it after a
  space, so strata-think-echo stays; v4 applies unchanged to the new parser.
- Upgraded in place (assets reused; the converters' requirements now live in
  `scripts/`). Against the 0.1.41 record: chat and 4K level, 128K +4%, every
  check passing. Taken for the conversation-cache and watchdog fixes.
- 5090 + 4090 auto layer split with `parallel` 2, against the 5090 alone in
  the same session: C1 −21%, C2 total −18%, 4K prompt −40%, 128K −8 to −12%.
  The fork's per-card pinning made both cards report no free VRAM on this PC;
  the split only ran with `STRATA_ARENA_PIN_PER_STAGE=0`. Production stays on
  the 5090 alone at `parallel` 1; the launcher gained `-Parallel`.
- See [the Strata runbook](archive/qwen38-flash-next-strata-2026-10-03-to-11-23.md#upgrade-2026-10-15) and
  [curated results](../benchmarks/qwen38_flash_next/2026-10-15/strata-04411-upgrade-split.json).

### 2026-10-22 — Strata 0.2.0-beta-nvfp4.3

- Staged beside production (`setup-strata-runtime.ps1 -Stage`), measured
  alone, then upgraded in place. Against the 0.1.44.1 record: chat decode and
  C1 +4%, prompts and long decode level to +2%, every check passing, long
  thinking 2/3 as before. The engine reports 0.1.45.3; 0.2.0 names the bundle.
- New server behaviour: the model card's sampling when a request names none
  (was greedy), and `answer_room` closes thinking at ¾ of `max_tokens`. The
  quality probe now fails a long-thinking reply the server wrapped up. The
  launcher turns off the fork's update check, whose `update.cmd` would drop
  the local patches. Both patches apply unchanged.
- See [the Strata runbook](archive/qwen38-flash-next-strata-2026-10-03-to-11-23.md#upgrade-2026-10-22) and
  [curated results](../benchmarks/qwen38_flash_next/2026-10-22/strata-020beta3-upgrade.json).

### 2026-11-12 — Strata 0.2.13-nvfp4.1

- Staged, measured alone, then upgraded in place. Against the 0.2.0 record
  every speed is within ±3% and every check passes. Long thinking scored 1/3
  (was 2/3), but neither miss looped; both thought past the wrap-up line. The
  owner accepted that reading. The engine reports 0.1.59.
- strata-think-echo ported to v5: it keeps upstream's new fence reset at a
  repeated `</think>` (switching it off lost tool calls in 10 of the fork's
  tests). The LAN-bind patch is gone (0.2.13 only warns). The replay corpus
  had been lost with a temporary folder; its leak shapes are now
  `scripts/patches/test-strata-think-echo.py`.
- The launcher sets `"undeclared_tool_calls": "call"` to keep 0.2.0's
  behaviour for agents.
- Xiaoman's four broken tool-call JSONs (11-07 to 11-11) were replayed through
  both releases: the model drops a `>` from its own markup and upstream's
  streaming parser passes that on as JSON no one can parse. Neither the
  upgrade nor strata-think-echo changes it. A new local patch,
  strata-tool-tags, reads such a slipped parameter tag as the tag and repairs
  three of the four; the fourth (a reply written into the `think` argument)
  still fails at the client, which owns a retry.
- See [the Strata runbook](archive/qwen38-flash-next-strata-2026-10-03-to-11-23.md#upgrade-2026-11-12) and
  [curated results](../benchmarks/qwen38_flash_next/2026-11-12/strata-0213-upgrade.json).

### 2026-11-23 — Strata 0.2.15-nvfp4.7 and the MTP with Basalt's drafting

- Upgraded in place from 0.2.13-nvfp4.1 after four drafter arms on
  127.0.0.1:1921. Production now drafts with the MTP, Basalt's two-stage head
  and cumulative window over Basalt's self-distilled draft layer
  (`mtp/rt-tuned`): Chinese / English chat 215 / 219 tok/s (was 171 / 175),
  128K decode 219 (was 161), 128K prompt +31%, every check passing.
- The upgrade alone gave most of it (RTX 50 kernels, KV streaming on by
  default); Basalt's drafting added 3–9%, its layer another 4% on Chinese.
  DFlash2 was the slowest drafter on this model (Chinese 170).
- strata-tool-tags dropped: the fork fixed #24 and the stock parser gets no
  recorded case wrong. strata-think-echo v5 and the budget alias stay.
- The launcher writes `"drafting": "mtp"`, because the fork's drafting policy
  misreads this model's GGUF header (an upstream bug, reported as [Niko1221/Strata#6695](https://github.com/Niko1221/Strata/issues/6695)).
  `prepare-qwen38-strata.py` takes the checked releases again and fetches the
  draft layer.
- See [the Strata runbook](archive/qwen38-flash-next-strata-2026-10-03-to-11-23.md#upgrade-and-drafter-choice-2026-11-23) and
  [curated results](../benchmarks/qwen38_flash_next/2026-11-23/strata-0215-drafters.json).

### 2026-11-23 — Strata runbook condensed

- `docs/qwen38-flash-next-strata.md` now holds only what operates 1919 today:
  the configuration in force, pins, local patches with their exit rules, the
  upgrade procedure, one benchmark row per update, the decisions that hold and
  the open items (1,455 → 259 lines). The previous text is kept verbatim as
  [the archived runbook](archive/qwen38-flash-next-strata-2026-10-03-to-11-23.md),
  where the links above now point.
- The configuration of the 11-23 start is saved beside its results
  ([strata-0215-config-1919.json](../benchmarks/qwen38_flash_next/2026-11-23/strata-0215-config-1919.json));
  the upgrade procedure now saves one with every update.

## 2026-12-14 — llama.cpp retired, workspace cleanup

- Release check: the fork's 0.2.15-nvfp4.8 and .9 (12-06) add Qwen4-35B-A3B and a Qwen4-only thinking fix. Flash-Next
  gives the same tokens and first-token logits as .7, and the `serve/` changes from .7 to .9 are gated on Qwen4 apart
  from two that do not reach this setup (Claude Code's prompt rewrite; pictures with batch slots). No upgrade.
  Upstream reached 0.2.30; the fork is still on upstream 0.2.15.
- [Niko1221/Strata#6695](https://github.com/Niko1221/Strata/issues/6695): v0.2.30's reader reads all four files of the
  report and the Flash-Next file `fits`. Confirmed on the issue and closed as its author.
- The workspace now serves only Flash-Next on Strata. The owner retired the llama.cpp deployments (Qwen3.8-27B with
  DFlash2 on both GPUs, Gemma 4 31B, the 27B Humanlike Chat and Turbo Fable Cold Fusion fine-tunes); no run of them
  is on record since September, and Strata holds the 5090. Deleted permanently (the Recycle Bin on C: holds 188 GB, too little),
  256.6 GiB in all:
  - every llama.cpp model under `models/`, the Persona and Gemma 26B files pending since
    [10-03](#2026-10-03--deployment-cleanup), and the Persona copy under `D:\lm_models\mradermacher\`;
  - `runtime/llama.cpp-dflash2` and the Strata release zips 0.1.37 to 0.2.0-beta (0.2.13 and 0.2.15 kept);
  - the FreeToken-era raw logs in `benchmarks/raw/`, `llama.log` and caches.
- Removed 17 scripts: the 7 llama.cpp launchers, their 4 staging scripts, `download-models.ps1`, `check-runtime.ps1`,
  `profile-api.py`, `profile-deep-context.py`, `profile-vram.ps1` and `record-model-manifest.ps1`.
- Moved 21 retired docs to [archive/](archive/README.md), among them the llama.cpp deployment guide, benchmarks and
  model manifest, the FreeToken and DeepSeek notes, and the two posted issue drafts. `README.md`, `docs/README.md`,
  `scripts/README.md` and the DSH page now describe the Strata deployment only. The curated llama.cpp benchmark JSON
  stays under `benchmarks/`.

## Decisions retained

Items 1–5 below describe the Qwen27B/DFlash2 deployment, retired on 2026-12-14. The PR #447
experiment instead followed the user's speed-first, completed-request-average
requirements documented above; these historical deployment rules do not
override that experiment's scope.

1. Prefer correctness and full GPU residency over a headline throughput number.
2. Keep target KV at `Q8_0/q8_0` or better and draft KV at `f16/f16` for Qwen.
3. Use one process/slot per GPU and bind by UUID, not assumed CUDA index.
4. Treat 1024 MiB minimum free VRAM as a hard acceptance floor.
5. Choose DFlash2 `n-max` by wall-clock completion time under the same workload.
6. Keep historical measurements and source notes, but mark them as archived so
   they cannot be mistaken for current commands or sign-off.
