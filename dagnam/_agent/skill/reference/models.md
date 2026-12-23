# Models, base models and evaluations

## Registry (your model versions)

- `dagnam.models.push(name=..., slug=..., description=..., files=[...]) -> dict` — new entry and draft version, upload, wait for the platform to verify each file (`inspection_timeout`, default 600 s), finalize. A verification failure raises `ChecksumError`. **[guardrail: uploads data]**
- `dagnam.models.continue_push(version_id, files=[...]) -> dict`: finish the draft a failed `push` left (its error names it); give the same files: a verified one is not sent again, and a draft holding any other file is refused. **[guardrail: uploads data]**
- Weights must be `.safetensors` or `.onnx`; pickle and HDF5 files raise `ValueError` before any request.
- `dagnam.models.resolve(version_id)`, `get_lineage(version_id)`, `list_artifacts(version_id)["items"]`, `download(version_id, artifact_id)` (checksum-verified, cached), `get_task_contract(key, version)`.
- CLI: `dagnam models push|get|list|artifacts|download|lineage|task-contract`. `dagnam models list` answers one page; continue with `--cursor`, or walk all with `--all`.

## Fine-tuning a base model

1. `dagnam.foundation.list_bases()["items"]` and `dagnam.foundation.list_recipes()["items"]`; each recipe lists its `hyperparameters` with bounds and defaults.
2. `dagnam.foundation.compute_options(project_id=..., base_catalog_entry_id=..., dataset_version_id=..., recipe_key=...)` starts nothing and prices the run: show the user the selectable `options` rows with `credits_per_hour` and `credits_min`-`credits_max`. CLI: `dagnam training options PROJECT_ID --base ID --dataset-version ID --recipe KEY`.
3. **[guardrail: costly]** After the user approves a row, `dagnam.foundation.submit(<the same arguments>, compute={"class": row["class"], "gpu_count": row["gpu_count"]}, rate_id=row["rate_id"])`. `PriceChangedError` means the price moved: price again and ask again. A model that does not fit raises `ComputeNotSelectableError`; show its `suggestion` to the user and do not change the compute on your own.
4. `dagnam.foundation.wait_run(run_id)`.

## Evaluations

The model is one of `VersionRef(version_id)` (registry), `CatalogueRef(catalogue_id)` (a base model) or `RunRef(training_job_id)` (a completed run of a design), each reached as `dagnam.foundation.VersionRef` and so on.

1. `dagnam.foundation.list_scorers(subject, dataset_version_id, dataset_split="test")` starts nothing: `offered` are the scorers that apply, `not_offered` says what the data lacks. CLI: `dagnam evaluate --version ID --dataset-version ID` with no `--scorer`.
2. `dagnam.foundation.evaluation_compute_options(project_id=..., subject=..., dataset_version_id=..., dataset_split=..., scorer_keys=[...])` starts nothing and prices the run: show the user the selectable rows.
3. **[guardrail: costly]** After the user approves a row, `dagnam.foundation.evaluate(<the same arguments>, compute={"class": row["class"], "gpu_count": row["gpu_count"]}, rate_id=row["rate_id"])`. Add `baseline=` to compare two models, `max_examples=` to score a fixed random sample of that many rows. CLI: `dagnam evaluate --version ID --dataset-version ID --project ID --scorer KEY` asks before it starts; `--yes` skips the question, so use it only after the user approved.
4. `dagnam.foundation.get_evaluation(run_id)` or `dagnam evaluations show RUN_ID`: each result has a `value`, and a `role`, 95% interval and `detail` where recorded.

- `dagnam.foundation.list_evaluations(version_id)["items"]`: evaluation runs that score a version.
- To score predictions you already hold, with no account or cost: `dagnam.evaluation.score("accuracy@1", predictions, references)`.

`dagnam.foundation.download_predictions(run_id, out)` (CLI: `dagnam evaluations predictions <run_id> [--output-dir DIR]`) saves a finished run's first predictions as JSON lines, checked against their SHA-256. Free.
