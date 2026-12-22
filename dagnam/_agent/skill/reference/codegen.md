# Codegen reference

Turn a project's architecture into runnable framework code. `validate` is the dry run; generating
is a read that stores nothing on the platform.

## CLI (`dagnam codegen ...`)

Human-readable summary by default; `--json` prints the JSON result to stdout; `--output PATH` writes it to a file. (`--dest` is the artifact destination, not JSON.)

- `dagnam codegen validate <project_id> [--version-id id] [--json]` — check the project can generate code.
- `dagnam codegen preview <project_id> [--framework pytorch] [--version-id id] [--json]` — the generated file names.
- `dagnam codegen generate <project_id> [--framework pytorch] [--version-id id] [--json] [--output PATH]` — the package: files, metadata and IR.
- `dagnam codegen download <project_id> [--framework pytorch] [--version-id id] [--dest PATH]` — a **directory** gets the files and `dag.json`; any other path becomes a ZIP of the same members.

## SDK (`import dagnam`)
- `dagnam.codegen.validate(project_id, version_id=None) -> dict` — `{is_valid, errors, warnings, infos}`.
- `dagnam.codegen.generate(project_id, framework="pytorch", version_id=None) -> dict` — `{files, metadata, ir}`; `preview` is the same read.
- `dagnam.codegen.download(project_id, framework="pytorch", version_id=None, dest=None) -> Path | bytes` — `dest=None` returns the ZIP bytes.

## Recipe
```python
import dagnam
dagnam.codegen.validate("proj_1")  # fix any errors it reports
out_dir = dagnam.codegen.download("proj_1", dest="samples/")  # an existing directory
zip_path = dagnam.codegen.download("proj_1", dest="code.zip")
```
