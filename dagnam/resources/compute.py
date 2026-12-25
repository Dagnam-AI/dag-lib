"""Choose a platform-provided compute option without substituting another class."""

from dagnam._core.exceptions_platform import ComputeNotSelectableError
from dagnam._types import JsonObject, ensure_json_array, ensure_json_object

ISOLATION_SENTENCES = {
    "shared-isolation-1": (
        "Other customers' fine-tunes run in the same process. Dagnam keeps your prompts, answers "
        "and fine-tune apart from theirs, but their traffic can slow your answers. Choose "
        "Dedicated if you need a GPU of your own."
    ),
}
"""The isolation statement a switch to shared serving accepts, by ``sentence_version``."""


def _format_shared(shared: JsonObject) -> str:
    """The terms of shared serving, and the flags that accept exactly them.

    No flags for an isolation statement this release cannot show: nobody accepts unread.
    """
    version = str(shared["sentence_version"])
    statement = ISOLATION_SENTENCES.get(version)
    terms = (
        f"  or shared, pay per token (offer {shared['offer']}):"
        f" {shared['tokens_in']} credits per million input tokens and"
        f" {shared['tokens_out']} credits per million output tokens, charged in whole credits;"
        f" a call after {shared['idle_window_seconds']} seconds idle wakes it and pays for the"
        f" start, at most {shared['wake_fee_credits_max']} credits, even if that first call has"
        " to be sent again\n"
    )
    if statement is None:
        return (
            f"{terms}  This release cannot show isolation statement {version}: upgrade it"
            " (pip install --upgrade dagnam) to read and accept it."
        )
    return (
        f"{terms}  {statement}\n"
        f"  to accept: --accept {version} --offer {shared['offer']}"
        f" --tokens-in {shared['tokens_in']} --tokens-out {shared['tokens_out']}"
        f" --wake-fee-max {shared['wake_fee_credits_max']}"
    )


def format_option(row: JsonObject) -> str:
    """One compute row; a shared serving offer follows on its own lines.

    The offer is printed on a row that cannot be chosen too: a workspace at its GPU cap has no
    free GPU and can still switch a running deployment to shared serving.
    """
    label = f"{row['class']}:{row['gpu_count']}"
    if not row["selectable"]:
        said = f"{label} unavailable: {row.get('reason')}"
        suggestion = row.get("suggestion")
        if suggestion:
            said += f" (suggestion: {suggestion})"
    else:
        said = f"{label} {row['credits_per_hour']} credits/hour"
        if row.get("credits_min") is not None:
            said += f", {row['credits_min']}-{row['credits_max']} credits estimated"
    shared = row.get("shared")
    return f"{said}\n{_format_shared(shared)}" if isinstance(shared, dict) else said


def _no_default(options: JsonObject) -> ComputeNotSelectableError:
    """Why there is no default: the platform's sentence for the whole list, else a row's."""
    said = options.get("nothing_fits")
    if said:
        return ComputeNotSelectableError(str(said), code="no_gpu_tier_fits")
    for item in ensure_json_array(options.get("options", [])):
        row = ensure_json_object(item)
        if row.get("reason"):
            reason = row.get("reason_code")
            return ComputeNotSelectableError(
                str(row["reason"]),
                code="compute_not_selectable",
                reason_code=reason if isinstance(reason, str) else None,
            )
    return ComputeNotSelectableError(
        "No GPU is offered by default. Check the available options and name one.",
        code="no_gpu_tier_fits",
    )


def pick(options: JsonObject, gpu: str | None) -> JsonObject:
    """Return the exact row, or the first listed count of a named class."""
    if gpu is None:
        default = options.get("default")
        if not isinstance(default, dict):
            raise _no_default(options)
        gpu = f"{default['class']}:{default['gpu_count']}"
    name, sep, count = gpu.partition(":")
    for item in ensure_json_array(options["options"]):
        row = ensure_json_object(item)
        if row["class"] != name or (sep and str(row["gpu_count"]) != count):
            continue
        if row["selectable"]:
            return row
        suggestion = row.get("suggestion")
        reason = row.get("reason_code")
        needed, have = row.get("needed_bytes"), row.get("have_bytes")
        raise ComputeNotSelectableError(
            str(row.get("reason")),
            code="compute_not_selectable",
            reason_code=reason if isinstance(reason, str) else None,
            suggestion=suggestion if isinstance(suggestion, dict) else None,
            needed_bytes=needed if isinstance(needed, int) else None,
            have_bytes=have if isinstance(have, int) else None,
        )
    raise ValueError(f"Unknown GPU choice {gpu!r}. Check the available options.")
