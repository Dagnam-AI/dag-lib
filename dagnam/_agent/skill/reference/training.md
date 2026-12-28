# Training reference

## CLI (`dagnam training ...`, add `--json` where supported)
- `dagnam training options <project_id>` lists compute choices and prices. Pass the same settings to `training create <project_id>`. Use `--gpu CLASS[:COUNT]` to select a row. Check the rate and estimated credits with the user before paid creation. Add `--rate-id <rate_id>` (from `training options --json`) to create only at the price the user agreed to, and `--max-credits N` to stop the run once it has been charged that much. If prices change, run options again.
- Settings such as `--epochs`, `--batch-size`, `--learning-rate`, `--optimizer`, `--loss-function` and `--config @overrides.json` are optional. Repeat `--dataset-id ID[:ROLE]`, pin with `--dataset-version ID=VERSION`, or specify `--seed`, `--train-split`, `--val-split` and `--test-split`. Omitted values come from the saved design.
- A platform run of your design ends with a priced pass over the test split; `--no-final-evaluation` on `training options`, `estimate` and `create` (SDK: `final_evaluation=False`) turns it off.
- `dagnam training save-model <job_id>` saves the model of a completed PyTorch platform run of your design as a registry version and waits until its files are checked. Free and safe to repeat. `training create <project_id> --init-from <version_id>` starts a run from a saved version's weights.
- `dagnam training pause <job_id>` requests a pause. Wait for paused status before resuming.
- `dagnam training list [--status s] [--project-id id] [--cursor CURSOR] [--limit 20]` (+ `--json/--verbose/--output`) — list jobs.
- `dagnam training get <job_id>` (+ `--json/--verbose/--output`) — job detail.
- `dagnam stream <job_id> [--heartbeats] [--json]` — stream live SSE events (this is a top-level command, not `training stream`).
- `dagnam training cancel <job_id>` — cancel a non-terminal job.
- `dagnam training resume <job_id>` — continue a **paused** job from its last saved checkpoint, as a new job. Follow its returned ID. The next stretch is charged up front. **[guardrail: costly]** Exit 1 with the reason if the balance cannot cover it, the job is not paused, its checkpoint cannot be read, or the previous run is still stopping. `dagnam training get <job_id>` shows `Status: paused` and why. A TensorFlow run continues only with `--optimizer-state weights_only` (a fresh optimizer); `dagnam training restore <job_id> <checkpoint_id>` takes the same flag.
- `--max-credits N` / `--no-max-credits` on `training restart` and `training resume` set or remove the new run's credit limit; left out, it keeps the old run's. `training restore` and `checkpoint export` take them too. From Python: `max_credits=` and `clear_max_credits=True` on `dagnam.restart`, `resume`, `restore_checkpoint` and `export_checkpoint`. Raising or removing a limit is **[guardrail: costly]**.
- A lost answer to a restart, resume, restore or export: the run may have started. The error names an idempotency key; run the same command with `--idempotency-key K` (from Python `idempotency_key=`). Never just run it again: that starts and bills a second run. The key lasts 24 hours; after that it starts a new run, so look in `dagnam training list` first. `checkpoint export` refusing the key (`idempotency_mismatch`, the price or a flag moved) means a run already exists: find it there.
- `dagnam checkpoint export <job_id> <checkpoint_id> [--max-duration-seconds N]`: start a run that trains nothing and only turns that checkpoint into a final model. It prints the GPU class and credits per hour and asks; without a terminal it needs `--yes`, which you add only after the user agreed to that price. Billed for the seconds it takes (time limit 900 s by default). Then `training save-model <new_job_id>`. Only the run's starter can. **[guardrail: costly]**
- `dagnam training archive <job_id> [--parts PART ...]`: ask for a ZIP of a finished run's files: any of `checkpoints`, `model` (of a fine-tuning run), `code`, `design`, `metrics` and `logs`; left out, `checkpoints` and `model`. A record of the run's settings and results is always in it. The code of a run that is not PyTorch needs `exports.advanced`. The ZIP is made later and kept 7 days from when you ask, but deleting the run deletes its ZIP too. One can be in the making at a time, 3 asks a day. `dagnam training archive-status <job_id>` says when it is ready, and `dagnam training archive-download <job_id> [--output-dir DIR]` saves it.
- `dagnam training delete <job_ids...>` — delete 1–100 jobs. **[guardrail: irreversible]**
- `dagnam training logs <job_id> [--log-level debug|info|warning|error|critical] [--source stdout] [--cursor CURSOR] [--limit 100] [--output]`.
- `dagnam training metrics <job_id> [--metric-type] [--epoch-start] [--epoch-end] [--epoch-summary] [--cursor CURSOR] [--limit 100] [--output]`.
- `dagnam training metrics-summary <job_id> [--output]`.
- `dagnam training attach <job_id> [--metrics-path p] [--replay] -- python train.py` — attach a local run's JSONL metrics to its open job (a run token is minted for it; a job the platform runs takes no reports from here).

## SDK (`import dagnam`)
- Use `dagnam.resources.training.compute_options(project_id, framework, config)` and pass `compute={"class": row["class"], "gpu_count": row["gpu_count"]}` and `rate_id=row["rate_id"]` to `dagnam.create_training_job`. Confirm resource warnings only with user approval.
- `dagnam.stream_training(job_id)` receives job updates, metric and log batches and an end event. A reconnect sends the last event ID. Checkpoint downloads follow one redirect without credentials and check SHA-256 when supplied. Set `require_checkpoint_checksum=true` to refuse missing checksums.
- `dagnam.save_model(job_id, *, wait=True, timeout=300) -> {version_id, status}` — save a design run's model; `status` is `verifying` until the files are checked. `dagnam.create_training_job(..., init_from_version_id=version_id)` continues from it.
- `dagnam.resume(job_id, optimizer_state=None) -> dict` — continue a paused job; `optimizer_state="weights_only"` for a TensorFlow run, also on `dagnam.restore_checkpoint(job_id, checkpoint_id)` (raises `InsufficientCreditsError`, or `TrainingStateError` with `.reason` a `resume_*` code or `checkpoint_gone`). **[guardrail: costly]**
- `dagnam.continue_quote(job_id)` (free) and `dagnam.export_checkpoint(job_id, checkpoint_id, rate_id=None, max_duration_seconds=None)` **[guardrail: costly]**: show the quote, then pass its `rate_id`. `dagnam.request_run_archive(job_id, parts=None)` (`dagnam training archive <job_id> [--parts PART ...]`) asks for the run ZIP, holding any of `checkpoints`, `model`, `code`, `design`, `metrics` and `logs` (left out: `checkpoints` and `model`), `dagnam.get_run_archive(job_id)` says where it is, and `dagnam.download_run_archive(job_id, out=".")` saves it.
- `dagnam.get_training_job(job_id)`, `dagnam.list_training_jobs(cursor=None, limit=20, status=None, project_id=None)`, `dagnam.cancel_training_job(job_id)`, `dagnam.delete_training_jobs(job_ids)`, `dagnam.training_logs(job_id, ...)`, `dagnam.training_metrics(job_id, ...)`, `dagnam.training_metrics_summary(job_id)`.
- `dagnam.download_checkpoint(job_id, checkpoint_id=None, *, cache_dir=None, prefer_best=False) -> Path`: the latest checkpoint by default; `prefer_best=True` picks the best one (falling back to the latest).

## Instrumenting a training script (generated / authored code)
A run reports back to the platform with the top-level instrumentation API:
`dagnam.init(project_id, framework, name=..., mode=...)`, `dagnam.report_metric(epoch, step, metrics)`,
`dagnam.report_progress(epoch, total_epochs, step, total_steps)`, `dagnam.report_log(level, message)`,
`dagnam.report_system(...)`, `dagnam.report_error(category, technical_summary, ...)`,
`dagnam.write_training_state(epoch, step, latest_checkpoint_path, ...)`,
`dagnam.training.push_checkpoint(path, epoch=..., step=...)` (sends a checkpoint file, or a directory as a tar, to the platform during a run on its compute; best-effort, never raises, a no-op elsewhere).
For local runs that should appear in the platform UI: `dagnam training attach <job_id> -- python train.py`. Reports, checkpoints and artifacts are sent with that run token, never the account key.

## Recipe — train and watch (with guardrail)
```python
import dagnam
# 1) preview impact (confirm_resource_warning=False) + confirm with the user, THEN:
job = dagnam.create_training_job("proj_1", epochs=5, batch_size=32, learning_rate=1e-3,
                                 optimizer="adam", loss_function="cross_entropy",
                                 training_dataset_id="ds_1")
# 2) long run -> delegate streaming to the dagnam-runner subagent / scripts/watch_training.py
ckpt = dagnam.download_checkpoint(job["id"])  # after `complete`
```
