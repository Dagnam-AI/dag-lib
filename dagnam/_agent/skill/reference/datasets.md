# Datasets reference

## CLI (`dagnam dataset ...`)
- `dagnam dataset list [--scope mine|workspace|all] [--type TYPE] [--cursor TOKEN | --all] [--search TEXT]` (+ `--json/--verbose/--output`) — list available datasets.
- `dagnam dataset info <dataset_id> [--show-download-url] [--json] [--output]` — metadata for one dataset.
- `dagnam dataset download <dataset_id> [--output-dir .] [--no-progress]` — download a dataset locally.

- `dagnam dataset upload FILE --type tabular --format csv` and `dagnam dataset import-url URL --name NAME --type tabular --format csv` wait for analysis by default. Use `--no-wait` to return early. The upload output is always JSON; `upload` also accepts `--json`.
- `dagnam dataset runs ID [--cursor TOKEN | --all]` (SDK: `dagnam.datasets.runs(ID)`) lists your workspace's training runs that read a dataset.
- `dagnam dataset preview ID` shows samples. Use `versions ID` to find a version for `reports ID VERSION`, `scan-pii ID VERSION`, `split-explicit ID VERSION '{"train":[0],"test":[1]}'` or `split-by-ratio ID VERSION '{"train":0.8,"test":0.2}'`.
- `dagnam dataset delete <dataset_id>`: it can be restored for 7 days, and counts toward storage until then. **[guardrail]**
- `dagnam dataset deleted [--limit N] [--cursor C | --all]` lists what can still be restored; `dagnam dataset restore <dataset_id>` brings one back.
- `dagnam dataset delete-version <dataset_id> <version_id>`: a version in use is refused, with the reason (`current`, `pinned`, `has_children`, `named_by_run`, `under_operation`, `audit_candidate`). **[guardrail: irreversible]**
- `dagnam dataset cancel-operation <dataset_id> <operation_id>`: stop a split, scan or other operation that has not finished. **[guardrail]**
- SDK: `dagnam.datasets.list_deleted(limit=None, cursor=None)`, `restore(id)`, `delete_version(id, version_id)` (**[guardrail]**) and `cancel_operation(id, operation_id)` (**[guardrail]**).

Lists return `items` and `next_cursor`. Use `dagnam.datasets.list(scope="all", source_type="system")` for built-ins. The SDK also exposes `scan_pii`, `create_explicit_splits`, `split_by_ratio` and `list_version_reports` on `dagnam.datasets`. Wait for scans and explicit splits with `.wait().result()` and read the operation’s `result` field.

## SDK (`import dagnam`)
- `dagnam.datasets.upload(path, name, dataset_type, format, description=None, visibility="private", license=None, progress_cb=None) -> LongRunningOperation` — upload a local file as a dataset.
- `dagnam.datasets.upload_from_url(url, name, dataset_type, format, ...) -> LongRunningOperation` — server-side ingest; poll with `op.wait().result()`.
- `dagnam.load_dataset(dataset_id) -> DagnamDataset` — download (cached) + open. Convert into a framework loader:
  - `.to_pytorch_loader(batch_size=..., shuffle=...)`
  - `.to_tensorflow_dataset(...)`
  - `.to_flax_dataset(...)`
  - `.to_polars()` — a Polars DataFrame for inspection / feature work.

## Recipe — upload then use
```python
import dagnam
ds = dagnam.datasets.upload("iris.csv", name="iris", dataset_type="tabular", format="csv").wait().result()
loader = dagnam.load_dataset(ds["id"]).to_pytorch_loader(batch_size=32, shuffle=True)
```

See `reference/cache.md` for where downloads are stored and how to manage them.
