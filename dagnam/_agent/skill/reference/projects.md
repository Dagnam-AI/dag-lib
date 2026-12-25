# Projects reference

A project holds a model architecture (a DAG) and its version history; you generate code and train against it.

## CLI (`dagnam projects ...`)
- `dagnam projects list [--framework f] [--search t] [--limit 20] [--cursor C | --all]` (+ `--json/--verbose/--output`) — list your projects, one page at a time.
- `dagnam projects deleted [--limit 20] [--cursor C | --all]` — list deleted projects.
- `dagnam projects undelete <project_id> [--revoke-share-links | --keep-share-links]` — restore one. A project with live share links needs one of the two flags.
- `dagnam projects versions list <project_id> [--limit 20] [--cursor C | --all]`; also `versions get|latest|compare|restore|delete`.
- `dagnam projects update <project_id> [--title T] [--description D | --clear-description] [--framework f] [--visibility v] [--tags a,b]`.
- `dagnam projects shares list <project_id>`: the project's public share links.
- `dagnam projects shares revoke <project_id> <share_id>`: the link stops working, for good. **[guardrail: ask first]**
- `dagnam projects get <project_id>` (+ `--json/--verbose/--output`) — project detail.
- `dagnam projects create --title TEXT [--framework pytorch] [--description TEXT] [--visibility private] [--json] [--output]` — create a project. Required: `--title`.
- `dagnam projects delete <project_id>` — delete (can be undone with `undelete`). **[guardrail: ask first]**
- `dagnam projects duplicate <project_id> [--title TEXT] [--json] [--output]` — clone a project.
- `dagnam projects architecture <project_id> --diagram @diagram.json --config @config.json [--message TEXT] [--json] [--output PATH]` — save a new architecture version (diagram state + config). Required: `--diagram --config`. Now accepts the uniform `--json`/`--output` output flags (was previously JSON-only with no `--json`).

## SDK (`import dagnam`)
- `dagnam.projects.list(limit=20, cursor=None, ...)` (returns `{items, total, next_cursor}`; walk with `dagnam.iter_items`), `list_deleted(...)`, `restore(project_id, revoke_share_links=None)`, `dagnam.projects.get(project_id)`, `dagnam.projects.create(title, framework="pytorch", description=None, visibility="private", tags=None) -> dict`.
- `dagnam.projects.update(project_id, clear_description=False, **fields)` (a `None` field stays), `dagnam.projects.duplicate(project_id, title=None)`.
- `dagnam.projects.list_shares(project_id)`, `revoke_share(project_id, share_id)` (**[guardrail: ask first]**).
- `dagnam.projects.delete(project_id) -> None` — **[guardrail: ask first]**.
- `dagnam.projects.save_architecture(project_id, diagram_state, architecture_config, *, commit_message=None)` — `commit_message` is **keyword-only** (note the bare `*`); pass it as `commit_message="..."`, never positionally.
- `dagnam.projects.import_dag(ir, title, framework=..., ...)` / `dagnam.projects.import_dag_existing(project_id, ir, commit_message=None)` — create/update a project from an IR DAG.

## Dataset linking (SDK only — no CLI subcommand)
- `dagnam.projects.link_dataset(project_id, dataset_id, role) -> dict` — associate a dataset with a project under a role (e.g. `role="training"`).
- `dagnam.projects.unlink_dataset(project_id, dataset_id) -> None` — remove the association.
- `dagnam.projects.get_datasets(project_id) -> dict` — datasets by role (`training`, `validation`, `testing`) and `unavailable` ids.

> Linking associates datasets with the project; a training job *also* takes explicit
> `training_dataset_id` / `validation_dataset_id` / `test_dataset_id` at creation time
> (see `reference/training.md`).

## Recipe
```python
import dagnam
proj = dagnam.projects.create(title="My CNN", framework="pytorch")
dagnam.projects.link_dataset(proj["id"], dataset_id="ds_1", role="training")
# build/import the architecture, then -> reference/codegen.md
```
