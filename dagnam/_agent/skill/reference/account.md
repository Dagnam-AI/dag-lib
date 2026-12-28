# Account reference

Identity, plan, usage, quota, and local config.

## CLI
- `dagnam login [--key | --no-browser | --device] [--api-url URL] [--training-metrics-path PATH]` — interactive: authenticate and save credentials; `--device` is for a machine with no browser. (Tell the user to run this themselves; never fabricate a key.)
- `dagnam register [--age-16-or-older]` creates an account. It asks whether the person is 16 or older; without a terminal it needs the flag. Pass the flag only when the user has said so. Verify your email and run `dagnam login`.
- `dagnam whoami [--json]` shows your plan, workspace, credential kind and email when available.
- `dagnam workspace list [--json]` lists memberships. A key sees its own workspace.
- `dagnam plans [--json]` lists public plans without credentials.
- `dagnam profile show HANDLE` reads a profile. Change handles and manage keys in Settings.
- `dagnam version [--json]` — dagnam version, Python version, platform.
- `dagnam usage [--history [--limit N] [--cursor C | --all]] [--json] [--output PATH]` — plan and real-time usage against limits, or the credit history.
- `dagnam logout [--local]` — revoke a session and clear the saved login; `--local` only forgets it.
- `dagnam config list` — print all config values (api_key masked).
- `dagnam config get <key>` — print one config value.
- `dagnam config set <key> <value>` — set a supported config value (e.g. `training_metrics_path`).
- `dagnam config unset <key>` — unset a supported config value.

## SDK (`import dagnam`)
- `dagnam.account.register(email, password, age_16_or_older=True)` creates an account. `age_16_or_older` has no default: pass `True` only when the person has confirmed it.
- `dagnam.account.entitlements() -> dict` — plan (`plan.display_name` / `plan.code`) and `limits` (a list of `{key, current, limit}`). Use this to surface cost/quota impact in the guardrail.
- `dagnam.account.credits()` returns available, balance, held, included and purchased credits, plus `promo` (`{balance, expires_at}` or `None`: promotional credits, for training and evaluation runs on a CPU only, in none of the other numbers except `held`, so do not rule out a CPU run on `available` alone) and `promo_denial` (`already_granted`, `budget_spent` or `None`: why none were added). Use `credit_history(cursor=None, limit=None)` for the ledger and `usage(from_=None, to=None, meter=None, cursor=None, limit=None)` for metered use; both return `{items, next_cursor}`.
- `dagnam.account.workspaces()` and `dagnam.account.plans()` return pages.
- `dagnam.account.storage_quota() -> dict` — storage usage vs. limit.
- `dagnam.account.api_key_usage(key_id) -> dict` — per-key usage.
- `dagnam.configure(api_key=..., api_url=...)`, `dagnam.get_api_key()`, `dagnam.get_api_url()`, `dagnam.get_config_value(key)`.

## What one credit purchase opens

An account on the Free plan that has not bought Usage credits has the Free features, plus 2 API
keys. One credit purchase opens more for good:

- `deployments.create` (1 deployment), `hub.private_models` (1 private Hub model),
  `hub.publish_trained_model` and `projects.private` (5 private projects);
- `studio.advanced_nodes`, `exports.advanced` and `agent_cloud_spend`;
- `compute.pytorch.ddp`, `compute.pytorch.fsdp`, `compute.pytorch.accelerate`,
  `compute.tensorflow.mirrored` and `compute.flax.pmap`.

Granted and promotional credits are not a purchase. A fully refunded purchase closes these again,
unless another purchase stands. When a purchase would lift a refusal, `.opens_with_purchase` is true
on the `QuotaExceededError` or `PermissionDeniedError` and the message says so. Tell the user; whether
to buy is their decision.

## Sign-in

Run `dagnam login` to open a browser. With `--no-browser`, open the printed URL yourself.
Over SSH, forward the callback port in the URL with `ssh -L PORT:127.0.0.1:PORT HOST`.
Use `DAGNAM_WEB_URL` or `dagnam.configure(web_url=...)` to select a trusted consent site.
For automation use `DAGNAM_API_KEY` or enter a key from Settings with `dagnam login --key`.

Explicit credentials and inline configuration take precedence over the environment.
The environment key overrides the saved login. With a usable `keyring` backend the
credential is in the system keychain, otherwise in `~/.dagnam/credentials.json`.
A legacy config key still works until your next login. Run `dagnam login --key` and press Enter at the migration prompt to move it. Never print
the result of `get_api_key()`, which can also be a session access token.

## Security model

- **Expensive actions require a verified email.** Creating a training job,
  uploading a dataset, and creating a deployment require the API key's owning
  account to have a **verified email address**. If it is not verified, these
  calls raise `dagnam.EmailNotVerifiedError` (an actionable message plus the
  verification link, surfaced only when the server returns an `https` URL);
  verify the email in the web app, then retry. Browsing,
  reading, and designing are unaffected.
- **Upload guards.** An upload larger than the server's per-request size cap
  raises `dagnam.PayloadTooLargeError` (a `QuotaExceededError` subclass).
- **A rejected source URL surfaces on one of two paths.** `upload_from_url`
  starts a server-side ingest job, so a bad URL can be caught either before or
  after the job is accepted:
  - **Synchronously**, if the server rejects the URL up front, the call raises
    `dagnam.InvalidURLError` (an `UploadError` subclass) and no job is created.
  - **Asynchronously**, if the URL is only found to be unusable once the ingest
    job runs (unreachable host, wrong content, a download that fails), the call
    still returns a `LongRunningOperation`; the rejection appears as the job's
    terminal failure state, so `op.wait(...).result()` raises
    `dagnam.LROFailedError` with the server's message as `.detail`.

  Handle both: supply a publicly reachable `https` URL to a real dataset file,
  and check the operation's result rather than assuming the return of
  `upload_from_url` means the dataset landed.
- **Account-status rejections.** If the API key's owning account is
  administratively suspended, calls raise `dagnam.AccountSuspendedError`. It is
  not self-clearing; contact support. If the account is scheduled for deletion,
  calls raise `dagnam.AccountPendingDeletionError`; the owner can cancel the
  deletion in the web app, after which calls work again (not one that Dagnam staff
  scheduled). Both are `APIError`
  subclasses with `.status_code == 403`, as is `EmailNotVerifiedError`, so an
  existing `except dagnam.APIError` handler still catches them. A request from
  a blocked IP address raises `dagnam.AuthError` (no dedicated type, since an
  SDK caller has no different remedy for it); `AuthError` is not an `APIError`.
- **Permission refusals.** When the server knows who is calling and still says
  no, calls raise `dagnam.PermissionDeniedError` (an `APIError`, `.status_code
  == 403`). Its `.reason` says what would help: `insufficient_scope` (use a key
  with one of the scopes in `.required_scopes`), `api_key_not_allowed` (the
  route accepts only a web-app session), or `feature_gated`,
  `remote_gpu_not_entitled`, `compute_strategy_not_in_tier` (the plan does not
  include it). A new key or a retry does not change the answer. A 401 always means the key is missing,
  invalid or expired.
- **Credits.** A job the credit balance cannot cover raises
  `dagnam.InsufficientCreditsError` (a `QuotaExceededError`) with
  `.required_credits` and `.available_credits` set. `.promo_credits_cpu_only` is true when the
  account holds promotional credits, which pay for training and evaluation runs on a CPU only and so not for this job.
