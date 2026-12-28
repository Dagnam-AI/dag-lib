"""CLI reports for the refusals a server sends about the caller or its plan.

A plan limit or credit shortfall (402), a deployment state or capacity
conflict or a stale save (409), and the account-state and permission 403s: each report says
why the call was refused and what to do next. :mod:`dagnam.cli.errors`
dispatches to these by exception type.
"""

from __future__ import annotations

from collections.abc import Callable
import shlex
from typing import TYPE_CHECKING, cast

from dagnam.cli.presentation import ErrorReport

if TYPE_CHECKING:
    from dagnam._core.exceptions import (
        APIError,
        DeploymentStateError,
        InsufficientCreditsError,
        PermissionDeniedError,
        QuotaExceededError,
    )
    from dagnam._core.exceptions_platform import (
        LicenseAcceptanceRequiredError,
        RolesChangedError,
    )


def roles_changed_report(exc: BaseException) -> ErrorReport:
    """Somebody else saved the column roles: say so and show theirs."""
    refused = cast("RolesChangedError", exc)
    fields = [("Detail", refused.message)]
    roles = refused.current.get("column_roles")
    if isinstance(roles, dict) and roles:
        fields.append(("Current roles", ", ".join(f"{key}={roles[key]}" for key in roles)))
    again = "run the command again"
    version = refused.current.get("roles_version")
    if isinstance(version, int):
        again += f" (--roles-version {version})"
    return ErrorReport(
        title="the column roles changed",
        fields=fields,
        tries=[("", f"Check the current roles, then {again}.")],
    )


_PURCHASE_HINT = ("", "Or buy Usage credits once in the web app to open it.")


def quota_report(exc: BaseException) -> ErrorReport:
    tries = [
        ("dagnam usage", "see your current usage and limits"),
        ("", "Free up resources or upgrade your plan to raise the limit."),
    ]
    if cast("QuotaExceededError", exc).opens_with_purchase:
        tries.append(_PURCHASE_HINT)
    return ErrorReport(title="plan limit reached", fields=[("Detail", str(exc))], tries=tries)


SUPPORT_URL = "https://dagnam.ai/support"
_REQUEST_HINT = f"Ask for more credits at {SUPPORT_URL}"
_SMALLER_HINT = "Or make the run smaller and try again"


def _credit_hints(exc: InsufficientCreditsError) -> list[str]:
    """Hints for the platform's ``next_steps`` that its message does not already give.

    Only steps whose destination exists are translated: the support page for ``request_credits``
    (not for a caller who is not the account's owner, whose refusal carries no balance and says
    the owner must act), and the smaller-run sentence for ``reduce_job_size``. Any other token,
    and any advice the message already contains, is skipped.
    """
    said = exc.message.lower()
    hints: list[str] = []
    if (
        "request_credits" in exc.next_steps
        and exc.available_credits is not None
        and SUPPORT_URL not in said
    ):
        hints.append(_REQUEST_HINT)
    if "reduce_job_size" in exc.next_steps and "smaller" not in said:
        hints.append(_SMALLER_HINT)
    return hints


def credits_report(exc: BaseException) -> ErrorReport:
    credits = cast("InsufficientCreditsError", exc)
    fields = [("Detail", str(exc))]
    if credits.promo_credits_cpu_only:
        fields.append(
            ("Note", "Promotional credits pay for training and evaluation runs on a CPU only.")
        )
    return ErrorReport(
        title="not enough credits",
        fields=fields,
        tries=[("", hint) for hint in _credit_hints(credits)],
    )


def state_report(exc: BaseException) -> ErrorReport:
    # The registry dispatches by isinstance, so exc IS a DeploymentStateError.
    if cast("DeploymentStateError", exc).reason == "deployment_limit_reached":
        return ErrorReport(
            title="active deployment limit reached",
            fields=[("Detail", str(exc))],
            tries=[
                ("dagnam deployments list", "see your deployments; paused ones still count"),
                ("dagnam deployments delete <id>", "delete one you no longer need, then retry"),
            ],
        )
    return ErrorReport(
        title="action not allowed in the deployment's current state",
        fields=[("Detail", str(exc))],
        tries=[("dagnam deployments get <id>", "check the current lifecycle state")],
    )


def _detail(exc: BaseException) -> list[tuple[str, str]]:
    message = cast("APIError", exc).message
    return [("Detail", message)] if message else []


def _refusal_report(title: str, hint: str) -> Callable[[BaseException], ErrorReport]:
    """A fixed title and next step for an account-state refusal, plus its detail."""

    def build(exc: BaseException) -> ErrorReport:
        return ErrorReport(title=title, fields=_detail(exc), tries=[("", hint)])

    return build


email_report = _refusal_report(
    "your email address is not verified",
    "Open the verification email we sent you, then retry.",
)
suspended_report = _refusal_report(
    "this account is suspended",
    "Retrying will not help. Contact support to restore access.",
)
pending_deletion_report = _refusal_report(
    "this account is scheduled for deletion",
    "Sign in to the web app and cancel the deletion, then retry.",
)


def license_file_hint(model_id: str) -> str:
    """Where terms that have no link are read."""
    return (
        "no link. They are the LICENSE and NOTICE files of the model, or of the base model they "
        "come from: "
        f"find it with `{shlex.join(['dagnam', 'hub', 'files', model_id])}`"
    )


def license_report(exc: BaseException) -> ErrorReport:
    owed = cast("LicenseAcceptanceRequiredError", exc)
    page = owed.model_id
    # A term of a base with no public page: this page's LICENSE is another text.
    hidden = bool(page) and owed.inherited and not owed.base_model_id and not owed.terms_url
    # The LICENSE of an inherited term is on the base model's page.
    holder = (owed.base_model_id or page) if page and not hidden else None
    if hidden:
        terms = "cannot be shown: they come from a base model that has no public page"
    elif owed.terms_url:
        terms = owed.terms_url
    elif holder:
        terms = license_file_hint(holder)
    else:
        terms = "no link; the accept command below shows what the platform has"
    fields = [*_detail(exc), ("License", owed.license or "-"), ("Terms", terms)]
    tries = [] if hidden else [("", "Read the terms. Accept them only if you agree, then retry.")]
    if holder and not owed.terms_url:
        words = ["dagnam", "hub", "download", holder, "--file-id"]
        tries.append((f"{shlex.join(words)} <file-id>", "download the LICENSE file and read it"))
    if page:
        on = [page]
    elif owed.catalog_entry_id:
        on = ["--catalog-entry-id", owed.catalog_entry_id]
    elif owed.version_id:
        on = ["--version-id", owed.version_id]
    else:
        on = []
    if on and owed.license and not hidden:
        words = ["dagnam", "hub", "accept-license", *on, "--license", owed.license]
        if page and owed.terms_sha256:
            words += ["--terms-sha256", owed.terms_sha256]
        tries.append((shlex.join(words), "shows the terms again and asks you to confirm"))
    return ErrorReport(title="accept the model's license first", fields=fields, tries=tries)


_PLAN_GATE_REPORT = (
    "your plan does not include this",
    [
        ("dagnam usage", "see your plan and what it includes"),
        ("", "Upgrade your plan, or choose an option your plan includes."),
    ],
)
_PERMISSION_REPORTS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "insufficient_scope": (
        "your API key does not have the scope this action needs",
        [("dagnam whoami", "see which key is configured")],
    ),
    "api_key_not_allowed": (
        "this action needs a web session; API keys are not accepted",
        [("", "Do this in the web app instead.")],
    ),
}


def permission_report(exc: BaseException) -> ErrorReport:
    # The registry dispatches by isinstance, so exc IS a PermissionDeniedError.
    denied = cast("PermissionDeniedError", exc)
    title, tries = _PERMISSION_REPORTS.get(denied.reason, _PLAN_GATE_REPORT)
    if denied.reason == "insufficient_scope":
        tries = [*tries, ("", scope_hint(denied.required_scopes))]
    if denied.opens_with_purchase:
        tries = [*tries, _PURCHASE_HINT]
    return ErrorReport(title=title, fields=_detail(exc), tries=tries)


def scope_hint(scopes: list[str] | None) -> str:
    """Say which scope the new key needs; the server accepts any one of them."""
    if not scopes:
        needed = "that scope"
    elif len(scopes) == 1:
        needed = f"the `{scopes[0]}` scope"
    else:
        needed = "one of the scopes " + ", ".join(f"`{scope}`" for scope in scopes)
    return f"Create a key with {needed} in the web app, then run `dagnam login` with it."
