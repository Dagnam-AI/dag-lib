# Migrating from dagnam 0.25 to 0.26

dagnam 0.26 speaks API v2 only. The examples marked `# after` run in the test suite.

## Who needs to do anything

- **Everyone using 0.25 or older**, once the platform you use serves API v2. Such a platform no
  longer has the old routes, so 0.25 and older get **"not found" errors** (a "dataset not found"
  for a dataset that is there, for example), with nothing that says to upgrade. From 0.26 on, a
  library that falls behind is told so (`dagnam.ClientTooOldError`).
- **Anyone whose platform does not serve API v2** (a private deployment not upgraded yet) stays on
  0.25. 0.26 raises `dagnam.PlatformTooOldError` against it.
- Scripts that read lists, parse error messages, deploy, train, upload weights or saved object ids
  need code changes. Read the sections below.

## Before you upgrade

To stay on the old API:

```bash
pip install 'dagnam<0.26'
```

Before upgrading, finish or delete any `dagnam audit` that is still running (see
[Saved ids](#saved-ids)).

## Saved ids

Object ids changed with API v2. An id saved from 0.x (a dataset, project, job, deployment, model
or audit) is not found, and you get the matching `*NotFoundError` (for an audit, `APIError` with
status 404). List your objects again and
store the new ids. This includes ids written into config files, scripts and audit directories.

## Signing in

- `dagnam login` signs you in through the browser, on every plan. With `--no-browser`, open the
  printed URL yourself. `dagnam login --key` keeps the API key path, and `DAGNAM_API_KEY` still
  overrides a saved login.
- The login is stored in the system keychain where the optional `keyring` package finds one, else
  in `~/.dagnam/credentials.json` (mode 0600), not in `config.json`. A key already in `config.json`
  works until your next login.
- `dagnam logout` revokes the session; `dagnam logout --local` only forgets it.
- `register` creates the account and no longer mints an API key. `login_for_bootstrap` and the
  calls that create or change API keys are removed; use Settings in the web app. Verify your email,
  then run `dagnam login`.
- `register` needs the person's confirmation that they are 16 or older: `age_16_or_older=True` in
  Python; `dagnam register` asks, or takes `--age-16-or-older` where it cannot ask.
- A key reads a domain only with that domain's read scope, and works in the workspace that issued
  it.

```python
# after
dagnam.account.register("you@example.com", "a long password", age_16_or_older=True)
```

## Lists are pages

Lists return `{"items": [...], "next_cursor": ...}`. `page`, `--page` and `pages` are gone; pass
`cursor=` (CLI `--cursor`, or `--all` for every page). `dagnam.iter_items` walks all pages. This
covers projects, datasets, deployments, revisions, logs, training jobs, metrics, hub, registry
artifacts, base models and account history.

```python
# before
for project in dagnam.projects.list(page=1, limit=20)["items"]:
    print(project["id"])
for dataset in dagnam.datasets.list():
    print(dataset["id"])
```

```python
# after
for project in dagnam.iter_items(lambda cursor: dagnam.projects.list(cursor=cursor)):
    print(project["id"])
for dataset in dagnam.datasets.list(scope="all")["items"]:
    print(dataset["id"])
```

## Errors

Errors are matched on the platform's error code, not on the message, and messages changed.
`APIError` has `.code` and `.request_id` (quote the latter to support). Stop parsing message text.

| What happened | What you get |
| --- | --- |
| Not signed in, or the key is invalid or expired | `AuthError` |
| You are signed in but may not do this | `PermissionDeniedError` (`.reason`) |
| The object does not exist, is deleted, or is not yours | the matching `*NotFoundError` (an audit: `APIError` with `status_code` 404) |
| The action does not fit the object's state (409) | `TrainingStateError`, `DeploymentStateError` or `HubRuleError` |
| A plan or storage limit | `QuotaExceededError` (`.limit`, `.required_plan`) |
| Not enough credits | `InsufficientCreditsError` |
| The compute choice cannot be made | `ComputeNotSelectableError` (`.suggestion`) |
| The price moved since you looked | `PriceChangedError`: look again, nothing was charged |
| The platform does not serve API v2 | `PlatformTooOldError` |
| This library is too old for the platform | `ClientTooOldError` (`.minimum_version`) |

```python
# after
try:
    dagnam.projects.get("missing")
except dagnam.ProjectNotFoundError as error:
    print(error)
```

## Projects

`update` sends only what you give it, so an empty description no longer clears it. The `status`
filter of `list` is gone. `bulk_delete` returns `{"deleted", "refused"}`. A thumbnail upload
returns `{"upload": ...}` and is processed afterwards.

```python
# before
dagnam.projects.update("project-id", description="")
```

```python
# after
dagnam.projects.update("project-id", clear_description=True)
```

## Code generation

Code generation is one synchronous read, `{"files", "metadata", "ir"}`. `async_mode`, `--async`,
`codegen.status`, `show_progress` and `--no-progress` are removed. The directory or ZIP, with
`dag.json`, is written on your machine. `validate` answers `is_valid`.

```python
# before
dagnam.codegen.download("project-id", dest="code.zip", show_progress=False)
```

```python
# after
dagnam.codegen.download("project-id", dest="code.zip")
ready = dagnam.codegen.validate("project-id")["is_valid"]
```

A training job's code is read the same way. `dagnam.download_code` and `dagnam.download_dag` are
unchanged. On the client, `download_training_code` and `download_dag` are replaced by
`get_training_code(job_id)`, which returns `{"files", "ir"}`. The client methods
`download_code`, `download_code_zip` and `get_code_status` are gone: use `dagnam.codegen.generate` or
`dagnam.codegen.download`.

## Datasets

- `datasets.upload` now returns a `LongRunningOperation`: call `.wait().result()` for the analysed
  dataset. The CLI waits unless you pass `--no-wait`.
- `datasets.list_system()` is gone: use `datasets.list(scope="all", source_type="system")`. Task
  polling (`get_dataset_task_status`) is gone; wait on the returned operation.
- Uploads go straight to storage through URLs the platform reserves, in parts above 64 MiB. A proxy
  or firewall must allow the storage host as well as the API.
- Downloads follow one redirect to storage without your credential. A `download_url` you supply is
  not followed through redirects, and plain `http` to another host is refused.
- A dataset without a checksum downloads unverified and logs a warning.

```python
# before
system = dagnam.datasets.list_system()
```

```python
# after
system = dagnam.datasets.list(scope="all", source_type="system")["items"]
```

## Training

- A run takes a compute choice. Look at the options, then pass the chosen `compute` and `rate_id`;
  a class that does not fit is refused with a suggestion and never replaced for you.
- Training settings are optional and default to the saved design.
- `estimate_resources` now takes the project id first. The CLI `training estimate` takes it too.
- `pause_training_job` (on the client and in `dagnam.resources.training`) is accepted at once and
  finishes later. `resume`, `restart` and `restore_checkpoint`
  return a **new** job: follow its id.
- A TensorFlow run holds no optimizer state in its checkpoints, so `resume` and
  `restore_checkpoint` need `optimizer_state="weights_only"` (CLI `--optimizer-state weights_only`).
- Stream events are `job`, `metrics`, `logs` and `end`; `metrics` and `logs` carry a list of rows.
  `mint_training_stream_token` is gone: streams authenticate in a header.

```python
# before
dagnam.estimate_resources(
    epochs=3,
    batch_size=32,
    learning_rate=0.001,
    optimizer="adam",
    loss_function="cross_entropy",
    training_dataset_id="dataset-id",
)
```

```python
# after
dagnam.estimate_resources("project-id", epochs=3)
job = dagnam.resume("job-id")
print(job["id"])
```

## Deployments and inference

- `deployments.create`, `validate` and `stream_events` are removed. Deploy a registry model version
  with `deploy_model_version`; it takes `gpu="CLASS[:COUNT]"` from `compute_options`.
- `pause`, `resume`, `delete` and `set_warm` are accepted at once and return an operation;
  `.wait().result()` blocks until it is done.
- The stream-token methods are gone.
- `TaskNotFoundError` is removed: nothing raised it.
- `inference` waits up to 1110 seconds, because a first call after idle waits for the deployment to
  start and is billed. A model that is not ready is an `APIError`, never a made-up answer.

```python
# before
dagnam.deployments.pause("deployment-id")
```

```python
# after
paused = dagnam.deployments.pause("deployment-id").wait(timeout=300).result()
```

## Hub and model registry

- Registry weights are `.safetensors` or `.onnx`; the Hub also takes `.gguf`, its JSON sidecars,
  `NOTICE` and `LICENSE`. Other formats are refused before any request. Convert a PyTorch checkpoint on your machine:

  ```bash
  pip install 'dagnam[convert]'
  dagnam convert-to-safetensors model.pt --out model.safetensors
  ```

  A checkpoint saved before torch 1.6 (not zip-format) is refused: if you trust where it came
  from, re-save it with a current torch version first.
  The checkpoint is read in a separate Python process, so a frozen application cannot convert.

- `hub.fork` is gone: use `hub.use_in_studio`. The "download all" archive is gone:
  `hub.download` saves each file.
- On `AsyncDagnamClient` and `DagnamClient`, `initiate_model_artifact`,
  `complete_model_artifact` and `upload_model_artifact_direct` are replaced by
  `upload_model_artifact`.

```python
# before
results = dagnam.hub.search(search="resnet", page=1)
```

```python
# after
results = dagnam.hub.search(search="resnet")["items"]
```

## Audits

`dagnam audit cancel` and `delete` are accepted and finish later. The command waits for the
platform's receipt, for up to ten minutes. If it times out, run it again.
