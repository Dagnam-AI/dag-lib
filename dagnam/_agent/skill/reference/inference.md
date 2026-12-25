# Inference reference

Send inputs to a running deployment. A single prediction needs no approval; batch and streaming
inference do (**[guardrail: costly]**). All of them consume the deployment's compute.

## Credentials
Every call to a deployment (`run`, `batch`, `schema`, `stream`, and the SDK's `inference`,
`inference_batch`, `inference_stream`, `deployment_health` and `inference_schema`) authenticates
with the **deployment's own key**: the `api_key` returned once by `deploy_model_version` (or by
rotating it). `dagnam inference health` reads the deployment with your account key. Never print or
log a deployment key.

## CLI (`dagnam inference ...`)
- `DAGNAM_API_KEY=<deployment key> dagnam inference run <deployment_id> (--input '<json>' | --input-file PATH) [--timeout SECONDS] [--json] [--output]`: one request. `--input`/`--input-file` are mutually exclusive and one is required.
- `DAGNAM_API_KEY=<deployment key> dagnam inference batch <deployment_id> (--inputs '<json-array>' | --inputs-file PATH) [--timeout SECONDS] [--json] [--output]`: many requests in one call.
- `dagnam inference health <deployment_id> [--json] [--output]`: deployment health/readiness.
- `DAGNAM_API_KEY=<deployment key> dagnam inference stream <deployment_id> (--input '<json>' | --input-file PATH) [--json]`: tokens as they are generated; the input is at most 65536 bytes.

- `dagnam inference rates --tokens`: what shared serving costs by the token, per open offer (account key; free).

`--timeout` is whole seconds (default 1110). A first call after idle can take several minutes
while the deployment starts, so do not lower it: a call given up on is still billed. Retry
on a 503 with `Retry-After`. Do not retry a timed-out call blindly: the platform may still
answer, and bill, the first one.

## SDK (`import dagnam`)
Pass the model input itself (for example `{"text": "..."}`); the SDK sends it as `{"input": ...}`.
- `dagnam.inference(deployment_id, inputs, api_key=deployment_key, timeout=1110) -> dict`: single prediction.
- `dagnam.inference_batch(deployment_id, inputs, api_key=deployment_key, timeout=1110) -> dict`: `{predictions, latency_ms}`.
- `dagnam.inference_stream(deployment_id, inputs, api_key=deployment_key)`: streamed events.
- `dagnam.deployment_health(deployment_id, api_key=deployment_key) -> dict`: readiness/health snapshot.
- `dagnam.resources.inference.token_rates() -> dict`: one page of shared offers, each with `model`, `class`, `tokens_in`, `tokens_out` (credits per million tokens), `wake_fee_credits_max` and `idle_window_seconds`.

A deployment on shared serving takes chat, Messages and Responses calls only (the client of the
last section), not `predict`. Its calls are billed by the token; see Shared serving in
`reference/deployments.md`.

## Recipe
```python
import dagnam
# deployment_key: the api_key deploy_model_version returned, from the user's secret store
out = dagnam.inference(dep_id, {"text": "Classify this sentence."}, api_key=deployment_key)
```

## Use a deployed model from your own client
`dagnam.resources.inference.openai_base_url()` is `<api>/v1`; point an OpenAI-compatible client
there with the deployment key, using the deployment id as the model. For Claude Code or Codex use
`dagnam deployments harness-config` (see `reference/deployments.md`).
