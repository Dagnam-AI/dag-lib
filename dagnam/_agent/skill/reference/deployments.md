# Deployments reference

Serve a model version from the registry (**My models** in the web app) as an inference
endpoint. Fine-tuned models and curated base models can be deployed. A design you trained is
first saved as a version (`dagnam training save-model <job_id>`); it is served on CPU, and only
if it takes one input. Deploying a version spends money and `delete` is
irreversible; `update` renames, or changes the credit limit.

## CLI (`dagnam deployments ...`)
- `dagnam deployments list [--status] [--platform] [--project-id] [--search] [--limit 20] [--cursor C | --all]` (+ `--json/--verbose/--output`): one page of deployments.
- `dagnam deployments get <deployment_id>`: deployment detail.
- `dagnam deployments options <version_id> [--context-window N] [--weight-form F] [--kv-cache fp8] [--json]`: what a model version can be served on, with price, window and how long a cold start takes (it is billed). Free; run it before deploying.
- `dagnam deployments deploy-version <version_id> --name NAME --project-id ID [--gpu CLASS[:COUNT]] [--context-window N] [--warm] [--kv-cache fp8] [--max-credits N] [--idempotency-key K] [--json] [--output PATH]`: deploy a model version in one call. `--max-credits` limits what it may be charged: it pauses before billing would pass the limit, so it can stop short of it (a pooled or shared deployment takes no limit). It prints the deployment key once; never echo or log it. Each run without the same `--idempotency-key` (it lasts 24 hours) is another deployment, and so is a re-run with it once the first is deleted, so do not re-run after an unclear failure without checking `list` first. A refused key (`idempotency_mismatch`, the price or a flag moved) means the deployment exists: find it in `list`. **[guardrail: costly]**
- `dagnam deployments create-revision <deployment_id> <version_id> [--gpu CLASS[:COUNT]] [--context-window N] [--kv-cache fp8] [--idle-window-seconds N] [--replaces REVISION_ID] [--idempotency-key K]`: roll a deployment to a model version. `--replaces` names the newest revision you read: it is refused if another was made since. The idle window (60 to 900, language models only, default 300) is billed. The current revision's GPU, window and KV cache are not kept: repeat the flags (`revisions` shows what it has), or the GPU and price may change. With no answer the error names the idempotency key: re-run with it within 24 hours. A refused key (`idempotency_mismatch`) means the revision exists: find it in `revisions`. **[guardrail: costly]**
- `dagnam deployments rollback <deployment_id> [--idempotency-key K]`: serve the version that served before, as a new revision in a container of the deployment's own (billed), also for a pooled deployment. Refused when nothing served before, when the newest revision has not served yet, or when the deployment is failed or stopped. **[guardrail: costly]**
- `dagnam deployments pool list`: the workspace's serving pools (one engine of a base model shared by several deployments).
- `dagnam deployments pool attach <deployment_id> [--rate-id ID]`: serve from the workspace's pool of that base (`--rate-id`: only at the price you were shown). A pooled deployment takes chat, Messages and Responses calls only and cannot be kept warm. **[guardrail: costly]**
- `dagnam deployments pool detach <deployment_id>` / `dagnam deployments pool delete <pool_id>`: give the deployment(s) their own container again, which is billed. A detach is sent once: with no answer, read `deployments get` before trying again. **[guardrail: costly]**
- `dagnam deployments shared <deployment_id> --accept VERSION --offer OFFER --tokens-in N --tokens-out N --wake-fee-max N`: serve a running deployment from the shared pool, billed by the token (see Shared serving). **[guardrail: costly]**
- `dagnam deployments shared <deployment_id> --off`: back to a container of its own, billed by GPU time from when it starts; the pool serves it until then. **[guardrail: costly]**
- `dagnam deployments pause <deployment_id>` / `dagnam deployments resume <deployment_id>`: wait until the platform has done it. Resume is **[guardrail: costly]**.
- `dagnam deployments update <deployment_id> [--name NAME] [--max-credits N | --no-max-credits]`: rename a deployment, or set or remove the most it may be charged. Changing the limit is **[guardrail: costly]**: the guard asks for any update that is not plainly a rename.
- `dagnam deployments rotate-key <deployment_id> [--revoke-previous] [--json]`: make a new key and print it once; never echo or log it. The previous key keeps working for 24 hours; `--revoke-previous` (a leaked key) ends it at once, so apps still using it fail. Only one previous key is kept: a second rotation ends the one before at once, so after a lost answer check `key_prefix` (`deployments get`) before rotating again. **[guardrail: costly]**
- `dagnam deployments delete <deployment_id>`: **[guardrail: irreversible]**.
- `dagnam deployments warm <deployment_id> (--on | --off)`: `--on` keeps one container running; it costs for as long as it is on, so confirm with the user first. 409 if the deployment is not serving yet, 404 if it is not the user's.
- `dagnam deployments logs <deployment_id> [--level] [--search] [--limit 100] [--cursor C | --all]`.
- `dagnam deployments metrics <deployment_id> [--time-range 24h]`.
- `dagnam deployments revisions <deployment_id> [--limit 20] [--cursor C | --all]`: newest first, each with what it serves (`capabilities`).
- `dagnam deployments harness-config <deployment_id> --tool claude-code|codex [--out DIR] [--overwrite]`: the settings that point a coding tool at a deployment. The files name `DAGNAM_DEPLOYMENT_KEY`; the key is never written. A model without tool calling is refused. For Codex the installed `codex` supplies the model catalog entry.

## SDK (`import dagnam`)
- `dagnam.deployments.compute_options(model_version_id, context_window=None, weight_form=None, kv_cache=None)`.
- `dagnam.deployments.deploy_model_version(model_version_id, name=..., project_id=..., gpu=None, context_window=None, warm=False, kv_cache=None, max_credits=None, idempotency_key=None) -> dict`: **[guardrail]** returns the deployment with its one-time `api_key` and its provision `operation`. It serves once the newest revision reports `is_active`.
- `dagnam.deployments.list(...)`, `get(id)`, `health(id)`, `metrics(id, ...)`, `logs(id, ...)`, `revisions(id, limit=None, cursor=None)`, `platforms()`. Lists are one page, `{items, next_cursor}`; walk them with `dagnam.iter_items`.
- `dagnam.deployments.create_revision(id, model_version_id=..., capacity_mode="serverless", capacity_policy=None, gpu=None, idle_window_seconds=None, kv_cache=None, replaces=None, ...)`: without a `capacity_policy` the platform keeps the current one (including a warm pin); without `idle_window_seconds` the window is 300. `context_window`, `kv_cache` and `gpu` are not inherited either.
- `dagnam.deployments.list_pools()`, `attach_pool(id, rate_id=None)`, `detach_pool(id)`, `delete_pool(pool_id)`: serving pools; all but the list are **[guardrail]**.
- `dagnam.deployments.rollback(id, idempotency_key=None)`: **[guardrail]** the new revision, as `deployments rollback`.
- `dagnam.deployments.share(id, accept=..., offer=..., tokens_in=..., tokens_out=..., wake_fee_credits_max=...)` and `unshare(id)`: shared serving; both **[guardrail]**.
- `pause(id)`, `resume(id)`, `delete(id)` and `dagnam.set_warm(id, warm)` return an operation: `op.wait(timeout=300).result()` is the deployment afterwards (for a delete, the finished operation). `result()` raises when the operation failed. None of them is retried for you.
- `dagnam.deployments.update(id, name=None, max_credits=None, clear_max_credits=False)`: renames, or sets or removes the credit limit; anything but a plain rename is **[guardrail]**.
- `dagnam.deployments.rotate_key(id, revoke_previous=False)`: **[guardrail]** returns the new key once. Only one previous key is kept (see `rotate-key` above).

## Shared serving (pay by the token)
A LoRA or QLoRA fine-tune of a base that has an open shared offer can be served from a GPU that
Dagnam shares between customers, billed by the token instead of by GPU time. It is never the
default: deploy first, then switch the running deployment.

- **Is it offered?** `deployments options <version_id> --context-window N` (N: the window the
  deployment serves; without it an offer for a smaller window is not listed) prints it under its
  row (`shared` in `--json`), only while an offer takes that version, and also on a row that is
  unavailable because the workspace is at its GPU cap. `dagnam inference rates --tokens` lists
  the open offers.
- **Price:** credits per million input tokens and per million output tokens. Token use is charged
  in whole credits. A call that finds the model asleep (after `idle_window_seconds` without one)
  pays for the start, at most `wake_fee_credits_max`, even if that first call has to be sent again.
- **Isolation, to be accepted:** other customers' fine-tunes run in the same process. Prompts,
  answers and fine-tunes are kept apart, but their traffic can slow yours. Dedicated is the choice
  for a GPU of one's own.
- **Switching:** show the user the price, the wake fee and the isolation statement, and switch only
  when they accept them. The arguments are exactly what was shown (`sentence_version` is `accept`);
  never fill them in without showing them. If they moved, the call is refused as `price_changed`,
  naming the ones in force: show those and ask again. It is accepted at once, and the
  deployment's own container serves it, and is billed, until the pool does. Where the options
  print no `--accept` line, this release cannot show the statement: upgrade it first.
- **No answer?** An error whose note says the switch may have been made leaves it open: read
  `serving_mode`, `serving_switching` and `serving_leaving` of `deployments get` before anything
  else, and tell the user what they say.
- **Calls:** chat, Messages and Responses only. With no credits left a call is refused (402). An
  offer can close: the deployment is kept, and `--off` gives it a container again.
- Shared serving cannot be paid from an agent's budget.

## Playground sessions
Sessions saved in the web Playground against a deployment, readable inside the workspace by
whoever their `visibility` names.
- `dagnam playground list [--deployment-id ID] [--mine] [--limit 20] [--cursor C | --all]` (+ `--json/--verbose/--output`): a summary without the saved state. `dagnam playground get <session_id>` shows one whole.
- `dagnam playground delete <session_id>`: **[guardrail: irreversible]**.
- SDK: `dagnam.playground.contract(deployment_id)`, `list_sessions(...)`, `get_session(id)`, `create_session(deployment_id, title=..., state=..., renderer_key=..., contract_version=..., visibility=None)` (the key and version come from `contract`), `update_session(id, title=None, state=None, visibility=None)`, `delete_session(id)` (**[guardrail]**).

> The platform manages serving capacity, so there is no scale or retry: to serve a different
> model, deploy that version; `rollback` goes back to the one that served before.

## Recipe
```python
import time

import dagnam

# preview/confirm first, THEN:
dep = dagnam.deployments.deploy_model_version(version_id, name="support-bot", project_id=project_id)
key = dep["api_key"]  # shown once: hand it to the user's secret store, never print it
while True:
    newest = dagnam.deployments.revisions(dep["id"], limit=1)["items"][0]
    if newest["is_active"] or newest["status"] == "failed":
        break  # a failed revision carries its failure_reason
    time.sleep(10)
if newest["is_active"]:
    out = dagnam.inference(dep["id"], {"text": "hello"}, api_key=key)  # the deployment's key
```
