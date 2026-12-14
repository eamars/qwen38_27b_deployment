# DSH: Qwen3.8 Flash-Next vision integration

How DeepSeek Harness (DSH) is set up to use the Strata server on port `1919` with pictures and thinking efforts. The
server side is in the [Strata runbook](qwen38-flash-next-strata.md); this page covers the DSH catalog, which DSH
cannot fill in by discovery.

## Current topology

| Component | Value |
|---|---|
| DSH host | `192.168.2.10` |
| DSH public RPC | `https://192.168.2.10/api/<channel>/<endpoint>` |
| Strata host | `192.168.2.13` |
| Strata API | `http://192.168.2.13:1919/v1` |
| DSH provider | `local-qwen38-flash` |
| provider API | `openai-completions` |
| provider settings namespace | `llm-pi-ai` |
| context | `262144` |

The public DSH RPC is used for catalog changes; SSH is not required.

## The model entry

Strata serves `qwen38-next-uncensored-strata-vision`. The DSH entry still carries the ID from the FreeToken days,
`qwen38-next-uncensored-freetoken-vision`; Strata does not check the requested model name, so the entry kept working
when Strata replaced FreeToken on 2026-10-10. The entry's effective values:

```json
{
  "id": "qwen38-next-uncensored-freetoken-vision",
  "name": "qwen38-next-uncensored-freetoken-vision",
  "contextWindow": 262144,
  "input": ["text", "image"],
  "reasoningEfforts": {
    "low": "low",
    "medium": "medium",
    "xhigh": "xhigh"
  },
  "compat": {
    "supportsDeveloperRole": false,
    "chatTemplateKwargs": {},
    "chatTemplateArgs": {}
  }
}
```

The `reasoningEfforts` map is what makes the DSH thinking-effort selector render. `supportsDeveloperRole: false` was
required by FreeToken, which answered an OpenAI `developer` message with HTTP 400. Strata reads a `developer` message
as a system message (`serve/frontend.py`), so the flag is no longer needed there; it is harmless and left in place. A
missing flag is not the same as an explicit `false` for DSH's request adaptation.

## Why the catalog is edited by hand

DSH's automatic discovery, as checked against FreeToken on 2026-09-14, took only the model ID and context from
`/v1/models`: a discovered entry had no picture control and no effort selector. Strata's `/v1/models` also lists
`input_modalities`; whether DSH reads that has not been checked, so the entry stays written by hand.

| Missing catalog field | Observable symptom |
|---|---|
| `input: ["text", "image"]` | Image attachment/control is unavailable for the model |
| `reasoningEfforts` | Thinking-effort selector is missing |
| `contextWindow: 262144` | DSH uses an incorrect context limit |

Keep the provider-level `defaultInput: ["text"]` unchanged if text-only models also use the provider. Vision support
is declared per model in the `input` field.

## DSH public-RPC procedure

### 1. Read the current settings revision

The settings namespace is read first so the mutation can be fenced against a
concurrent change:

```text
POST https://192.168.2.10/api/settings/describe
Content-Type: application/json

{
  "type": "client-request",
  "rpcId": "<new UUID>",
  "method": "settings/describe",
  "payload": { "args": {} }
}
```

Select the namespace `llm-pi-ai`, then inspect:

```text
value.providers.local-qwen38-flash.models
revision
```

Before changing anything, preserve every existing model entry and every
provider field. Add or update only the intended model metadata.

### 2. Build the model entry

When the ID is already present, update its `name`, `contextWindow`, `input`,
`reasoningEfforts`, and `compat` fields. When adding a new ID, clone the
corresponding text entry so its runtime compatibility settings are preserved:

- clone `qwen38-next-uncensored-freetoken` for the uncensored vision entry.

Then apply the vision values from the model-entry example above.

### 3. Write the catalog atomically

DSH accepts a settings mutation through the same public RPC transport:

```text
POST https://192.168.2.10/api/settings/mutate
Content-Type: application/json

{
  "type": "client-request",
  "rpcId": "<new UUID>",
  "method": "settings/mutate",
  "payload": {
    "args": {
      "ns": "llm-pi-ai",
      "ops": [
        {
          "op": "set",
          "path": ["providers", "local-qwen38-flash", "models"],
          "value": "<complete read-modify-write model array>"
        }
      ],
      "expectedRevision": "<revision returned by describe>"
    }
  }
}
```

The model list is an array. Use a complete read-modify-write of the provider's
`models` array and the `expectedRevision` fence. Do not rely on an array-index
path such as `models/3/input`; DSH rejects that form for this settings schema.

### 4. Verify the catalog projection

Query the live model catalog after the mutation:

```text
POST https://192.168.2.10/api/session/modelCatalog
Content-Type: application/json

{
  "type": "client-request",
  "rpcId": "<new UUID>",
  "method": "session/modelCatalog",
  "payload": { "args": {} }
}
```

The `local-qwen38-flash` group must expose the uncensored vision ID with:

```text
reasoning.efforts = low, medium, xhigh
```

The default model is independent of the catalog entries. Do not change the
default just to add a model; the harness can select the ID explicitly.

## Verification checklist

Run these checks in order after a catalog change.

### DSH settings

- [ ] `input` is exactly `text,image` for the uncensored vision ID.
- [ ] `contextWindow` is `262144` for the uncensored vision ID.
- [ ] `reasoningEfforts` contains `low`, `medium`, and `xhigh`.
- [ ] `compat.supportsDeveloperRole` is explicitly `false`.
- [ ] The settings revision advanced exactly once for the intended mutation.

### Live backend

```powershell
curl.exe http://192.168.2.13:1919/v1/models
```

It lists `qwen38-next-uncensored-strata-vision` with `"n_ctx": 262144` and `input_modalities` text and image.

### Text and image requests

Send a normal text request with `reasoning_effort` set to one of the catalog
values. For a vision probe, send an OpenAI-compatible content array containing
one text block and one `image_url` data URL or uploaded image. A successful
HTTP response proves that the runtime accepts the image payload; it does not
replace the DSH catalog checks.


### Harness selection

- [ ] Refresh the DSH model selector after catalog changes if the browser holds
  a stale projection.

## Last verified state

As of 2026-09-14, verified through the public RPC on FreeToken (settings revision `15`): the uncensored vision entry
had input text and image, context 262144, efforts low, medium and xhigh, and the developer role disabled. The
official-checkpoint entry `qwen38-next-freetoken-vision` from the same check belongs to a model removed on 2026-10-03.
