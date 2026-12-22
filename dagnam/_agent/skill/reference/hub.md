# Hub reference

The model hub is how you discover and **publish/share** models. Publishing makes a
model visible per its `visibility` — treat it as a public, irreversible-ish action.

## CLI (`dagnam hub ...`)
- `dagnam hub search [--search TEXT] [--task-type T] [--framework F] [--sort-by popular] [--cursor C | --all] [--limit 20]` (+ `--json/--verbose/--output`) — search models.
- `dagnam hub get <model_id>` — model detail.
- `dagnam hub featured` / `dagnam hub drafts` `[--cursor C | --all] [--limit N]` (+ `--json/--verbose/--output`) — curated models / your drafts.
- `dagnam hub trending [--days 7]` (+ `--json/--verbose/--output`) — trending models.
- `dagnam hub star <model_id>` / `dagnam hub unstar <model_id>` — (un)star a model.
- `dagnam hub add-from-training <model_id> <job_id> [--artifact final|best_checkpoint|checkpoint] [--checkpoint-id ID] [--version-id V]`: add a training checkpoint to a draft, with no download or upload.
- `dagnam hub report <model_id> --reason malicious|licence|impersonation|illegal|spam|other [--details T]` — needs a signed-in session, not an API key.
- `dagnam hub download <model_id> [--file-id ID] [--out DIR]`: save a model's files into a directory (prints one path per line).
- `dagnam hub publish --name N --description D --task-type T --framework F [--stage S] [--file model.safetensors ...] [--architecture @design.json | --project P [--architecture-version V]] [--base ID_OR_NAME] [--registry-version R] [--license mit] [--license-name N --license-url U] [--metadata @card.json] [--version V --changelog C] [--visibility public|private|unlisted] [--tags a,b] [--model-id ID] [--json]`: **[guardrail: publishing / public]** create the page with its first version, upload and publish in one go; `--model-id` resumes a draft a halted run left behind. Stages: design, pretrained, finetuned, adapter, quantized, merged, distilled (`pre-trained` and `fine-tuned` are accepted). With no `--file` and no `--registry-version` the stage is `design` and needs `--architecture` (a Studio design or a codegen `dag.json`) or `--project`; `--file` needs `--stage`; `--registry-version` publishes a ready registry version as a card and takes no stage, design or file. `--base` is a Hub model id or a plain name (a post-trained stage needs one, and a design takes no files). Files: `.safetensors`, `.onnx`, and the sidecars `config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `special_tokens_map.json` (convert other weights with `dagnam convert-to-safetensors`); the platform inspects every file before the model is published (publish waits, removes a refused file and halts naming it). Task types: classification, detection, segmentation, generation, nlp, audio, multimodal, other. Licences: mit, apache2, gpl, proprietary, custom, bsd-3-clause, gpl-3.0, agpl-3.0, lgpl-3.0, mpl-2.0, cc0-1.0, cc-by-4.0, cc-by-sa-4.0, cc-by-nc-4.0, cc-by-nc-sa-4.0, openrail-m, llama-community, gemma (`custom` on a public or unlisted page needs `--license-url`).
- `dagnam hub version create <model_id> --version V [--changelog C] [--file PATH ...] [--architecture @design.json | --project P [--architecture-version V]]`: **[guardrail: publishing]** publish a new version of a page you manage; a published version never changes.
- `dagnam hub derivatives <model_id> [--stage S ...] [--cursor C | --all] [--limit 20]`: public models made from this one. `dagnam hub search --stage S` (repeatable) filters by stage; `dagnam hub update <model_id> [--base X] [--license L --license-name N --license-url U]` edits lineage and licence; `dagnam hub upload-file <model_id> <file> [--version-id V]` adds a file to a draft version.
- `dagnam hub files <model_id> [--json]`: one line per file with its state (`pending`, `clean` or `rejected` with the code and reason). `dagnam hub delete-file <model_id> <file_id>` removes a refused file, or any file of a draft version. `dagnam hub link-design <model_id> --version-id V (--project P [--architecture-version A] | --architecture @design.json)` gives a weights-only version its design, once; the design must need between half of and all the floating point values the weights hold.

- `dagnam convert-to-safetensors SRC [--out DEST] [--overwrite] [--json]`: rewrite a `.pt`, `.pth`, `.bin` or `.ckpt` state dict as `.safetensors` on this machine (no upload; needs `pip install 'dagnam[convert]'`, torch 2.15 or newer). Of a training checkpoint only `model_state_dict`, `state_dict` or `model` is written. `.pkl`, `.h5`, a checkpoint saved before torch 1.6 (not zip-format) and any file the weights-only loader refuses are not converted: tell the user, do not load them another way.

## SDK (`import dagnam`)
- `dagnam.hub.search(search=None, task_type=None, framework=None, license=None, tags=None, sort_by="popular", cursor=None, limit=20) -> dict`. Lists are pages `{items, next_cursor}`; `dagnam.iter_items` walks them.
- `dagnam.hub.get(model_id)`, `dagnam.hub.featured()`, `dagnam.hub.trending(days=7)`, `dagnam.hub.categories()`, `dagnam.hub.drafts()`, `dagnam.hub.report(model_id, reason, details=None)`, `dagnam.hub.add_file_from_training(model_id, job_id, artifact=None, checkpoint_id=None, version_id=None)`.
- `dagnam.hub.create(name, description=None, task_type=None, framework=None, license=None, visibility="private", tags=None, metadata=None) -> dict` — **[guardrail: publishing / public]** this is how you publish/share a model.
- `dagnam.hub.update(model_id, ...)`, `dagnam.hub.delete(model_id) -> None` — **[guardrail: delete is irreversible]**.
- `dagnam.hub.list_files(model_id)`, `dagnam.hub.list_versions(model_id)`.
- `dagnam.hub.download(model_id, dest_dir, file_id=None, version_id=None) -> list[str]` (saves the files, returns their paths; without `file_id` a version with a design also gets it saved as `<slug>-<version>.dag.json`).
- `dagnam.hub.publish(name, description, task_type, framework, files=(), stage=None, base=None, architecture=None, project_id=None, architecture_version_id=None, registry_version_id=None, version="1.0.0", changelog=None, license="mit", license_name=None, license_url=None, visibility="public", tags=None, metadata=None, model_id=None) -> dict`: **[guardrail: publishing / public]** create, upload and publish in one call (the CLI `hub publish`); a `ValueError` is raised before any call for a bad stage or licence, a post-trained stage without `base`, a design with files, or a `custom` licence without `license_url` on a public or unlisted page. A refused finalize raises `HubError` naming the draft; `model_id=` resumes it.
- `dagnam.hub.create_version(model_id, version, changelog=None) -> dict` starts a DRAFT version, not a published one: a draft blocks every later version (`draft_version_exists`) until you add files with `upload_file(..., version_id=)` and call `finalize_version`, or call `delete_version`. Prefer `publish_version`.
- `dagnam.hub.publish_version(model_id, version, changelog=None, files=(), architecture=None, project_id=None, architecture_version_id=None) -> dict`: **[guardrail: publishing]** create a draft, upload and publish it; a failure names the draft version id.
- `dagnam.hub.finalize_version(model_id, version_id)` publishes a draft version (a published one never changes); `dagnam.hub.delete_version(model_id, version_id)` removes a draft only.
- `dagnam.hub.upload_file(model_id, file_path, version_id=None)` adds a file to a draft model or draft version. Uploads are inspected by the platform: `dagnam.hub.wait_for_inspection(model_id, version_id=None, timeout=600.0, poll=3.0) -> list[dict]` polls until no file is pending (raises `InspectionTimeoutError`); `dagnam.hub.delete_file(model_id, file_id)` removes a file; `dagnam.hub.link_design(model_id, version_id, project_id=None, architecture_version_id=None, architecture=None) -> dict` links a design to a weights-only version (exactly one of `project_id`/`architecture`). A refused action carries a code: `HubRuleError.code` (for example `files_pending`, `files_rejected`).
- `dagnam.hub.derivatives(model_id, stage=None, cursor=None, limit=20)` lists public models made from this one; `dagnam.hub.search(..., stage=[...])` filters by stage.
- `dagnam.hub.get_architecture(model_id, version_id)` returns a version's design snapshot.
- `dagnam.hub.use_in_studio(model_id, visibility=None, version_id=None)` opens a model's design as a Studio project (`visibility` public or private; default the latest published version).

## Recipe — publish (with guardrail)
```python
import dagnam
# confirm with the user that this should be public, THEN:
model = dagnam.hub.create(name="my-cnn", description="...", task_type="classification",
                          framework="pytorch", license="apache2", visibility="public")
```
