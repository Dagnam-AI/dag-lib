# Models, base models and evaluations

## Registry (your model versions)

- `dagnam.models.push(name=..., slug=..., description=..., files=[...]) -> dict` — new entry and draft version, upload, wait for the platform to verify each file (`inspection_timeout`, default 600 s), finalize. A verification failure raises `ChecksumError`. **[guardrail: uploads data]**
- Weights must be `.safetensors` or `.onnx`; pickle and HDF5 files raise `ValueError` before any request.
- `dagnam.models.resolve(version_id)`, `get_lineage(version_id)`, `list_artifacts(version_id)["items"]`, `download(version_id, artifact_id)` (checksum-verified, cached), `get_task_contract(key, version)`.
- CLI: `dagnam models push|get|list|artifacts|download|lineage|task-contract`. `dagnam models list` answers one page; continue with `--cursor`, or walk all with `--all`.

## Fine-tuning a base model

1. `dagnam.foundation.list_bases()["items"]` and `dagnam.foundation.list_recipes()["items"]`; each recipe lists its `hyperparameters` with bounds and defaults.
2. **[guardrail: costly]** `dagnam.foundation.submit(project_id=..., base_catalog_entry_id=..., dataset_version_id=..., recipe_key=..., compute={"class": ..., "gpu_count": ...}, rate_id=...)`. A model that does not fit raises `ComputeNotSelectableError`; show its `suggestion` to the user and do not change the compute on your own.
3. `dagnam.foundation.wait_run(run_id)`.

## Evaluations

- **[guardrail: costly]** `dagnam.foundation.evaluate(project_id=..., subject_version_id=..., dataset_version_id=..., scorer_keys=[...])`, then `get_evaluation(run_id)`.
- `dagnam.foundation.list_evaluations(version_id)["items"]` — results recorded against a version.
