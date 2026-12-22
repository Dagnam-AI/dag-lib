"""Choose a platform-provided compute option without substituting another class."""

from dagnam._core.exceptions_platform import ComputeNotSelectableError
from dagnam._types import JsonObject, ensure_json_array, ensure_json_object


def format_option(row: JsonObject) -> str:
    label = f"{row['class']}:{row['gpu_count']}"
    if not row["selectable"]:
        return f"{label} unavailable: {row.get('reason')} (suggestion: {row.get('suggestion')})"
    price = f"{row['credits_per_hour']} credits/hour"
    if row.get("credits_min") is not None:
        price += f", {row['credits_min']}-{row['credits_max']} credits estimated"
    return f"{label} {price}"


def pick(options: JsonObject, gpu: str | None) -> JsonObject:
    """Return the exact row, or the first listed count of a named class."""
    if gpu is None:
        default = options.get("default")
        if not isinstance(default, dict):
            raise ComputeNotSelectableError(
                str(options.get("nothing_fits")), code="no_gpu_tier_fits"
            )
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
