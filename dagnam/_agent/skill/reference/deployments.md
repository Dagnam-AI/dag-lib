# Deployments reference

Serve a model version from the registry (**My models** in the web app) as an inference
endpoint. Fine-tuned models and curated base models can be deployed. A design you trained is
first saved as a version (`dagnam training save-model <job_id>`); it is served on CPU, and only
if it takes one input. Deploying a version spends money and `delete` is
irreversible; `update` only renames.

## CLI (`dagnam deployments ...`)
- `dagnam deployments list [--status] [--platform] [--project-id] [--search] [--limit 20] [--cursor C | --all]` (+ `--json/--verbose/--output`): one page of deployments.
- `dagnam deployments get <deployment_id>`: deployment detail.
- `dagnam deployments options <version_id> [--context-window N] [--weight-form F] [--json]`: what a model version can be served on, with price, window and how long a cold start takes (it is billed). Free; run it before deploying.
- `dagnam deployments deploy-version <version_id> --name NAME --project-id ID [--gpu CLASS[:COUNT]] [--context-window N] [--warm] [--idempotency-key K] [--json] [--output PATH]`: deploy a model version in one call. It prints the deployment key once; never echo or log it. Each run without the same `--idempotency-key` is another deployment, and so is a re-run with it once the first is deleted, so do not re-run after an unclear failure without checking `list` first. **[guardrail: costly]**
- `dagnam deployments pause <deployment_id>` / `dagnam deployments resume <deployment_id>`: wait until the platform has done it. Resume is **[guardrail: costly]**.
- `dagnam deployments update <deployment_id> --name NAME`: rename a deployment.
- `dagnam deployments delete <deployment_id>`: **[guardrail: irreversible]**.
- `dagnam deployments warm <deployment_id> (--on | --off)`: `--on` keeps one container running; it costs for as long as it is on, so confirm with the user first. 409 if the deployment is not serving yet, 404 if it is not the user's.
- `dagnam deployments logs <deployment_id> [--level] [--search] [--limit 100] [--cursor C | --all]`.
- `dagnam deployments metrics <deployment_id> [--time-range 24h]`.
- `dagnam deployments revisions <deployment_id> [--limit 20] [--cursor C | --all]`: newest first, each with what it serves (`capabilities`).
- `dagnam deployments harness-config <deployment_id> --tool claude-code|codex [--out DIR] [--overwrite]`: the settings that point a coding tool at a deployment. The files name `DAGNAM_DEPLOYMENT_KEY`; the key is never written. A model without tool calling is refused. For Codex the installed `codex` supplies the model catalog entry.

## SDK (`import dagnam`)
- `dagnam.deployments.compute_options(model_version_id, context_window=None, weight_form=None)`.
- `dagnam.deployments.deploy_model_version(model_version_id, name=..., project_id=..., gpu=None, context_window=None, warm=False, idempotency_key=None) -> dict`: **[guardrail]** returns the deployment with its one-time `api_key` and its provision `operation`. It serves once the newest revision reports `is_active`.
- `dagnam.deployments.list(...)`, `get(id)`, `health(id)`, `metrics(id, ...)`, `logs(id, ...)`, `revisions(id, limit=None, cursor=None)`, `platforms()`. Lists are one page, `{items, next_cursor}`; walk them with `dagnam.iter_items`.
- `dagnam.deployments.create_revision(id, model_version_id=..., capacity_mode="serverless", capacity_policy=None, gpu=None, ...)`: without a `capacity_policy` the platform keeps the current one (including a warm pin).
- `pause(id)`, `resume(id)`, `delete(id)` and `dagnam.set_warm(id, warm)` return an operation: `op.wait(timeout=300).result()` is the deployment afterwards (for a delete, the finished operation). `result()` raises when the operation failed. None of them is retried for you.
- `dagnam.deployments.update(id, name=...)` renames.

> The platform manages serving capacity, so there is no scale, rollback or retry: to serve a
> different model, deploy that version.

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
