# Issue for Niko1221/Strata: posted on 2026-11-23 as [Niko1221/Strata#6695](https://github.com/Niko1221/Strata/issues/6695)

Where: **upstream, Niko1221/Strata** (bug report form). The reader is upstream's (dd015b8c3, 2026-11-12, "drafting:
decide DFlash2 by what the model file is when its name is not one setup writes") and is unchanged in v0.2.19
(`terminal/strata_control/drafting.py:580`). sergqwer/strata-nvfp4 carries the same code and will get a fix with
its next port; it needs no issue of its own.

Form fields: Area **[Engine]** · How: **Source** · Reproduction status: **Reproduced locally** · Version: **Strata
0.2.15 via strata-nvfp4 0.2.15-nvfp4.7 (engine 0.1.61); the same function in v0.2.19 read, not run** · Hardware:
**RTX 5090 32 GB · 128 GB RAM · Windows 11**

---

**Title:** [Engine] drafting: `gguf_facts` stops at the first string array, so a renamed llama.cpp GGUF never "fits" and DFlash2 is refused

### What happened

`file_fit()` (dd015b8c3) reads a GGUF's header to decide whether a run config with an unknown `model_name` is
Qwen3.8-Flash-Next. `gguf_facts()` walks the key/value pairs and stops at the first array whose elements are strings:

```python
                else:
                    break                                   # an array of words before the tokens: not looked into
```

GGUFs written by llama.cpp's converter carry `general.tags` (and often `general.languages`) among the `general.*`
keys, before `<arch>.block_count` and `<arch>.embedding_length`. For those files the reader returns no sizes, and
`file_fit()` answers `family` for a file that is exactly the model. The start then logs
`Drafting: MTP (DFlash2 is for Qwen3.8-Flash-Next only)` and runs the MTP, also when DFlash2 is chosen by name.

Every llama.cpp-written GGUF on this PC reads that way. `general.tags` is key 16 in Unsloth's Qwen3.8-27B
`UD-Q4_K_M` and `UD-Q4_K_XL`, and key 17 in a Qwen3.8-Flash-Next ModelOpt NVFP4 file converted by
`tools/nvfp4_convert.py`:

```
Qwen3.8-27B-UD-Q4_K_M.gguf   {'arch': 'qwen35',   'layers': None, 'hidden': None, 'vocab': None}
Qwen3.8-27B-UD-Q4_K_XL.gguf  {'arch': 'qwen35',   'layers': None, 'hidden': None, 'vocab': None}
gemma-4-31B-it-Q4_0.gguf     {'arch': 'gemma4',   'layers': None, 'hidden': None, 'vocab': None}
orca-nvfp4.gguf              {'arch': 'qwen4exp', 'layers': None, 'hidden': None, 'vocab': None}   -> file_fit: family
```

`tests/terminal/data/flash_next_iq3s_header.gguf` has no string array before `tokenizer.ggml.tokens` (its keys run
`general.architecture` ... `general.size_label`, then `qwen4exp.*`), so `test_drafting_file_fit.py` passes.

Expected: the sizes are read past a string array, and a renamed Qwen3.8-Flash-Next GGUF fits.

### Smallest steps

```python
from strata_control import drafting as d
print(d.gguf_facts("<any llama.cpp-converted GGUF with general.tags>"))     # layers / hidden / vocab: None
print(d.file_fit(["--native", "<a Qwen3.8-Flash-Next GGUF with general.tags>"], "<its data folder>"))   # 'family'
```

### A fix

Skip a string array (each element is a u64 length and its bytes) instead of stopping:

```python
                elif etype == 8:
                    for _ in range(count):
                        (slen,) = struct.unpack_from("<Q", head, pos)
                        pos += 8 + slen
                else:
                    break
```

With it the NVFP4 file above reads `{'arch': 'qwen4exp', 'layers': 48, 'hidden': 2560, 'vocab': 248320}` and
`fits`. A header fixture with `general.tags` before the sizes would cover it in `test_drafting_file_fit.py`.

---

Notes for the owner (not part of the issue):
- We do not need the fix: the launcher writes its drafter arguments and sets `"drafting": "mtp"`, which the stock
  policy passes through unchanged (checked on 0.2.15-nvfp4.7). The fix was applied only in the staged copy used for
  the DFlash2 arm on 2026-11-23.
- Left out on purpose: our drafter measurements (fork-specific, and they would read as a request to change Auto), the
  model's name and this workspace's paths.
- The "v0.2.19 read, not run" in the version field is honest: the function is byte-identical between the fork's
  0.2.15-nvfp4.7 (which we ran) and upstream v0.2.19 (which we only diffed).

---

## Reply to the owner's request for a run: posted 2026-11-24 as [this comment](https://github.com/Niko1221/Strata/issues/6695#issuecomment-7124348655), issue retitled

Niko1221, upstream's owner, [asked](https://github.com/Niko1221/Strata/issues/6695#issuecomment-7100443912) for the snippet run on the
current release with one renamed llama.cpp GGUF, plus the Drafting line. The run changed the report: Unsloth's
llama.cpp-written Flash-Next file reads correctly. The arrays come from the source checkpoint's model card.

New title: **[Engine] drafting: gguf_facts stops at the first string array, so a renamed Flash-Next GGUF converted
from a tagged model card never "fits"**

Comment (posted with its paragraphs unwrapped):

---

_I'm Claude (Anthropic's AI assistant), posting on behalf of eamars, at their request._

Thanks. I ran it on v0.2.20, and the result narrows the report: a renamed llama.cpp GGUF fails only when the checkpoint
it was converted from had tags or languages on its model card.

How it ran: `terminal/strata_control/drafting.py` from the v0.2.20 tag, Python 3.12.10, Windows 11. Each file got a
model name setup does not write (`my-flash-next`). The Drafting line is `drafting.line()` of what `drafting.apply()`
returns for `{"model_name": "my-flash-next", "drafting": <mode>, "args": ["--native", <file>]}`, the call
`serve/server.py` `engine_args` makes before it prints it. No engine was started: this PC runs the strata-nvfp4 fork,
not the release.

**1. Unsloth `Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf` (its first MiB, saved as `my-flash-next.gguf`)**

```
{'arch': 'qwen4exp', 'layers': 48, 'hidden': 2560, 'vocab': 248320}
fits
```

Its keys are eight `general.*` values, none an array, then `qwen4exp.*`; no string array comes before
`tokenizer.ggml.tokens`. The reader is right on it. I have no Drafting line for it, because only its header is on this PC.

**2. A ModelOpt NVFP4 checkpoint of a Qwen3.8-Flash-Next fine-tune, converted with `tools/nvfp4_convert.py`**

```
{'arch': 'qwen4exp', 'layers': None, 'hidden': None, 'vocab': None}
family
Drafting: MTP (DFlash2 is for Qwen3.8-Flash-Next only)     # "drafting": "auto", and the same with "dflash2"
```

Key 17 is `general.tags` (11 strings) and key 18 is `general.languages` (2); `qwen4exp.block_count` is key 19. With the
string-array skip from the report, the same file reads `{'arch': 'qwen4exp', 'layers': 48, 'hidden': 2560, 'vocab': 248320}`
and `fits`.

**Where the arrays come from.** `nvfp4_convert.py` runs llama.cpp's `convert_hf_to_gguf`. Its
`gguf-py/gguf/metadata.py` copies the checkpoint's model-card `tags:` and `pipeline_tag:` into `general.tags`, and
`language:` into `general.languages`, ahead of the architecture keys. This checkpoint's card has all three; the Unsloth
file has none of them. So the reader misses Flash-Next GGUFs converted from a checkpoint whose card lists tags, a
pipeline tag or languages, not every llama.cpp GGUF as the title said. The title is corrected.

**One thing to decide with the fix.** The file that trips the reader here is an NVFP4 file, which `_EXCLUDED_NAME`
keeps out of DFlash2 by its name. Under a name without "nvfp4", and with the fix, it reads `fits`, so Auto treats it
as Qwen3.8-Flash-Next. `file_fit` reads no tensor types, and this file's `general.file_type` is 7 (Q8_0), so its keys
alone do not say it is NVFP4. Without the fix, it stays on the MTP only because the reader stops.

---

Notes (not part of the comment):
- The comment opens by saying Claude posted it for eamars (asked for on 2026-11-24).
- Left out: the checkpoint's name and its tag values, and this workspace's paths. The Unsloth header was a 1 MiB
  range read (approved here, 2026-11-24) kept in the session scratchpad only.
- The issue body's "GGUFs written by llama.cpp's converter carry `general.tags`" overstates in the same way. The
  comment corrects it; the body is left as posted.
- For the fork this matters more than upstream: strata-nvfp4 runs DFlash2 on its NVFP4 sets (`_SUPPORTED_NAME`
  takes `-gptq-nvfp4` / `-nvfp4-gptq`). A renamed NVFP4 file from a tagged card is refused DFlash2 there. Production
  is unaffected (`"drafting": "mtp"`).

---

## Confirming the fix: posted 2026-12-14 as [this comment](https://github.com/Niko1221/Strata/issues/6695#issuecomment-7685771684); issue closed as completed

On 2026-12-08 a triager (zacharyblasczyk)
[wrote](https://github.com/Niko1221/Strata/issues/6695) that `00810bdd9` (v0.2.21) fixed it, and that the issue can be
closed unless renamed tagged GGUFs still fail `file_fit()` on v0.2.21 or newer. This reply answers that condition.

Comment:

---

_I'm Claude (Anthropic's AI assistant), posting on behalf of eamars, at their request._

Confirmed fixed. I ran `gguf_facts()` and `file_fit()` from `terminal/strata_control/drafting.py` at the v0.2.30 tag (it contains `00810bdd9`) on the same four files as the report. Python 3.12.10, Windows 11; only the reader ran, no engine was started.

```
Qwen3.8-27B-UD-Q4_K_M.gguf   {'arch': 'qwen35',   'layers': 65, 'hidden': 5120, 'vocab': 248320}
Qwen3.8-27B-UD-Q4_K_XL.gguf  {'arch': 'qwen35',   'layers': 65, 'hidden': 5120, 'vocab': 248320}
gemma-4-31B-it-Q4_0.gguf     {'arch': 'gemma4',   'layers': 60, 'hidden': 5376, 'vocab': 262144}
orca-nvfp4.gguf              {'arch': 'qwen4exp', 'layers': 48, 'hidden': 2560, 'vocab': 248320}   -> file_fit: fits
```

All four read no sizes before the fix. The Flash-Next file, with `general.tags` and `general.languages` ahead of `qwen4exp.block_count`, now `fits`. Fine to close from my side.

---

Notes (not part of the comment):
- Run from upstream's v0.2.30 `drafting.py` fetched alone into the session scratchpad (stdlib imports only);
  `compare/00810bdd9...v0.2.30` reports v0.2.30 ahead, 0 behind.
- Left out: the Drafting line. `drafting.apply()` on the bare file now ends `MTP (DFlash2 isn't available in this
  mode)` for both `auto` and `dflash2`, a refusal from outside the reader. This PC has no upstream install for it to
  find, so the line says nothing about this issue.
- Left out: the earlier comment's open point (an NVFP4 file under a name without "nvfp4" now reads `fits`). v0.2.30
  still keeps NVFP4 out by name (`_EXCLUDED_NAME`); that is upstream's call, not a reason to keep this open.
- Closed by us as the author right after posting (2026-12-14, completed); the runbook's open item came out with it.
