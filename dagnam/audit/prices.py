"""Vendor price tables: what a teacher model costs per million tokens.

A price table is a versioned JSON file under ``prices/`` copied from the
vendors' public price pages on its ``as_of`` date (URLs in its ``_sources``
key); the newest bundled one is the default. A model without a row prices to
``None`` — never a guess. The student serving rates are not here: they belong
to the contract (``dagnam_contracts.audit.serving``), which the platform reads
too, and ``load_serving_rates()`` there carries their basis and assumptions.

A trace export names the same model many ways -- routers and gateways prefix
the vendor (``anthropic/claude-sonnet-5``, ``models/gemini-2.5-flash``,
``us.anthropic.claude-...``), pin a release date (``gpt-4o-2024-08-06``) or
float one (``mistral-medium-latest``). :func:`canonical_model_id` reduces an
id to the table's key so one row prices all of its spellings.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re
import sys
from typing import Any

from dagnam._core.exceptions import DagnamError

PRICES_DIR = Path(__file__).parent / "prices"
_ONE_MILLION = 1_000_000
_ROW_FIELDS = ("input_per_m", "output_per_m", "cached_input_per_m", "cheaper_variant")
# Vendor/gateway namespaces (``anthropic/``, ``anthropic.``, ``anthropic:``) and the
# Bedrock inference-profile regions, none of which are part of the model's identity.
_PROVIDER_PREFIXES = frozenset(
    {
        "openai",
        "anthropic",
        "google",
        "models",
        "vertex_ai",
        "bedrock",
        "azure",
        "mistral",
        "deepseek",
        "xai",
        "cohere",
        "meta",
        "together",
        "groq",
        "openrouter",
        "us",
        "eu",
        "global",
        "apac",
        "jp",
        "au",
        "ca",
    }
)
_PREFIX_RE = re.compile(r"^([a-z_]+)[/:.]")
# A trailing release date, a Gemini stable version and/or a Bedrock version
# suffix: ``-20250929``, ``-2024-08-06``, ``-001``, ``-v1:0``, ``:0``. Every part
# is optional, so an id without one is left alone.
_DATED_SUFFIX_RE = re.compile(r"(?:-\d{8}|-\d{4}-\d{2}-\d{2}|-\d{3})?(?:-v\d+)?(?::\d+)?$")
_RESOURCE_PATH = "/models/"
"""Vertex ``projects/…/publishers/google/models/X`` and Fireworks ``accounts/…/models/X``."""


class PriceTableError(DagnamError):
    """A price table file is missing or does not have the documented shape."""

    def __init__(self, path: Path, why: str) -> None:
        self.path = path
        super().__init__(f"price table {path}: {why}")


@dataclass(frozen=True, slots=True)
class PriceRow:
    """One model's list prices in USD per million tokens."""

    model: str
    input_per_m: float
    output_per_m: float
    cached_input_per_m: float | None
    cheaper_variant: str | None


@dataclass(frozen=True, slots=True)
class PriceTable:
    """A versioned set of :class:`PriceRow` values keyed by model id."""

    version: str
    as_of: date
    rows: Mapping[str, PriceRow]

    @classmethod
    def load(cls, path: Path | None) -> PriceTable:
        """Read ``path``, or the newest bundled ``<yyyy-mm>.json`` when ``None``."""
        if path is None:
            path = sorted(PRICES_DIR.glob("????-??.json"))[-1]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise PriceTableError(path, "no such file") from None
        except ValueError as exc:
            raise PriceTableError(path, f"not valid JSON ({exc})") from None
        if not isinstance(data, dict):
            raise PriceTableError(path, "the top level must be a JSON object")
        version, as_of, rows = data.get("version"), data.get("as_of"), data.get("rows")
        if not isinstance(version, str):
            raise PriceTableError(path, "'version' must be a string")
        try:
            as_of_date = date.fromisoformat(as_of if isinstance(as_of, str) else "")
        except ValueError:
            raise PriceTableError(path, "'as_of' must be an ISO date") from None
        if not isinstance(rows, dict):
            raise PriceTableError(path, "'rows' must be an object keyed by model id")
        return cls(version, as_of_date, {m: _row(path, m, raw) for m, raw in rows.items()})

    def row(self, model: str) -> PriceRow | None:
        """The row ``model`` is priced by, or ``None`` when it has none.

        The id is looked up exactly first, then as its :func:`canonical_model_id`
        form, then with a trailing release date or Bedrock version suffix dropped
        -- so a dated variant the vendor prices separately keeps its own row and
        only an unlisted one falls back to the undated model.
        """
        canonical = canonical_model_id(model)
        return (
            self.rows.get(model)
            or self.rows.get(canonical)
            or self.rows.get(_DATED_SUFFIX_RE.sub("", canonical, count=1))
        )

    def cost(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_prompt_tokens: int = 0,
    ) -> float | None:
        """USD for the given token counts, or ``None`` when ``model`` has no :meth:`row`.

        The ``cached_prompt_tokens`` among the prompt tokens are priced at the
        row's cached-input rate (its input rate when it has none).
        """
        row = self.row(model)
        if row is None:
            return None
        cached = min(cached_prompt_tokens, prompt_tokens)
        cached_rate = row.input_per_m if row.cached_input_per_m is None else row.cached_input_per_m
        return (
            (prompt_tokens - cached) * row.input_per_m
            + cached * cached_rate
            + completion_tokens * row.output_per_m
        ) / _ONE_MILLION

    def age_days(self, today: date) -> int:
        """Days since the table's ``as_of`` date."""
        return (today - self.as_of).days


def canonical_model_id(model: str) -> str:
    """Reduce a model id to the price table's key.

    Lowercases, keeps the model of a resource path (``…/models/X``), strips any
    run of provider/region namespaces (``openrouter:``, ``vertex_ai/``,
    ``global.anthropic.``), reads Vertex's ``@`` release date as a dated
    suffix and drops a floating ``-latest``. An id that is already a table key
    is returned unchanged.
    """
    model = model.strip().lower().rpartition(_RESOURCE_PATH)[2].replace("@", "-")
    while (match := _PREFIX_RE.match(model)) and match.group(1) in _PROVIDER_PREFIXES:
        model = model[match.end() :]
    return model.removesuffix("-latest")


def _row(path: Path, model: str, raw: Any) -> PriceRow:
    if not isinstance(raw, dict) or set(raw) != set(_ROW_FIELDS):
        raise PriceTableError(path, f"row {model} must have exactly the fields {list(_ROW_FIELDS)}")
    values = [raw[f] for f in _ROW_FIELDS]
    prices_ok = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values[:2])
    cached_ok = values[2] is None or isinstance(values[2], (int, float))
    variant_ok = values[3] is None or isinstance(values[3], str)
    if not (prices_ok and cached_ok and variant_ok):
        raise PriceTableError(path, f"row {model} has a mistyped field")
    # JSON as Python reads it also holds NaN, Infinity and integers no float can hold.
    if not all(v is None or 0 <= v <= sys.float_info.max for v in values[:3]):
        raise PriceTableError(path, f"row {model} has a price that is not a finite number >= 0")
    cached = None if values[2] is None else float(values[2])
    return PriceRow(model, float(values[0]), float(values[1]), cached, values[3])
