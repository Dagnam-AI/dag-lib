# Troubleshooting reference

## Exceptions (`from dagnam._core.exceptions import ...`)
All inherit from `DagnamError`:
- `AuthError` — no API key or a 401. Fix: tell the user to run `dagnam login`.
- `APIError` — a non-2xx API response (`.status_code`, `.message`).
- `*NotFoundError` — `DatasetNotFoundError`, `ProjectNotFoundError`, `TrainingJobNotFoundError`,
  `DeploymentNotFoundError`, `CheckpointNotFoundError`, `HubModelNotFoundError`,
  `ArchitectureVersionNotFoundError`, `ModelNotFoundError`, `FoundationRunNotFoundError` (404 on that
  resource).
- `QuotaExceededError` — over a plan/storage limit (check `dagnam.account.entitlements()`).
  `InsufficientCreditsError` (a subclass) means the credits do not cover the work: `.message` is
  the platform's sentence, `.required_credits`, `.available_credits` (`None` when the platform
  does not disclose the balance) and `.next_steps` say what to do. `.promo_credits_cpu_only` is true
  when promotional credits, which pay for training and evaluation runs on a CPU only, could not pay.
- `DeploymentValidationError` / `DeploymentStateError`, `CodegenError` / `CodegenValidationError`,
  `HubError`, `UploadError`, `CheckpointError`, `ChecksumError`, `StreamError`.
- `ComputeNotSelectableError` (`.suggestion`: show it, do not change the compute yourself) and
  `PriceChangedError` (price again and ask the user again).
- `PlatformTooOldError` (the platform does not serve API v2) and `ClientTooOldError`
  (`pip install -U dagnam`).
- `LROTimeoutError` / `LROFailedError` — a long-running op timed out or reached a failure state
  (`.state`, `.detail`). Catch these around `op.wait()` / `op.result()`.
- `EmailNotVerifiedError` (`.verification_url`), `AccountSuspendedError`,
  `AccountPendingDeletionError`, `PermissionDeniedError` (`.reason`), `AccountLockedError`
  (all `APIError` subclasses, so `.status_code` is set: 403/403/403/403/423),
  `PayloadTooLargeError` (a `QuotaExceededError`), `InvalidURLError` (an `UploadError`) — see
  `account.md`'s Security model for what triggers each.

Catch the base when you just want "any Dagnam error":
```python
from dagnam._core.exceptions import DagnamError
try:
    ...
except DagnamError as exc:
    ...
```

## Config & files
- Settings: `~/.dagnam/config.json`. The login is in the system keychain or
  `~/.dagnam/credentials.json`. Never read either.
- Cache root: `~/.dagnam`; relocate a download with `cache_dir=` (see `reference/cache.md`).

## Security config keys (`~/.dagnam/config.json`)
- `max_download_bytes` (int, default 100 GiB) — caps every on-disk download; an oversized body raises `DownloadTooLargeError` and the partial is deleted.
- `require_checkpoint_checksum` (bool, default `false`) — when `true`, a checkpoint that arrives without a server checksum raises `ChecksumError` (and the unverified file is removed) instead of downloading with a warning. Turn this on when you only ever pull checkpoints that carry a server-side SHA-256, since checkpoints are `torch.load`'d downstream.

## Optional extras
Some features need extras: `pip install 'dagnam[streaming]'` (SSE training streams),
`'dagnam[pytorch]'`, `'dagnam[tensorflow]'`, `'dagnam[flax]'`, `'dagnam[audio]'`, `'dagnam[aio]'`
(async client), or `'dagnam[all]'`. If `dagnam.stream_training` raises an ImportError, install
`dagnam[streaming]`.

## General
- **Always pass `--json`** when you intend to parse CLI output — the default tables are for humans.
- For long training/deploy loops, use the `dagnam-runner` subagent / `scripts/watch_training.py`
  so the SSE metric stream stays off the main context.
