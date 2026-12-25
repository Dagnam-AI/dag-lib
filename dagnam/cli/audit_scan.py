"""``dagnam audit scan``: read the export, discover and price workloads, derive the rows.

``scan`` never opens a socket: it reads the export, discovers and prices the
workloads, derives the redacted rows for the ones worth auditing, and writes
``scan-report.{json,md}`` plus ``workloads/<id>/`` under ``--out``. The
``dagnam.audit`` package is imported inside each handler so ``dagnam --help``
stays import-light.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from gzip import BadGzipFile
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any
import zlib

from dagnam.cli.audit_run import fail, resolve_audit_dir
from dagnam.cli.common import print_next_step
from dagnam.cli.presentation import Column, emit_result, render_table

if TYPE_CHECKING:
    from dagnam.audit.state import AuditState


def parse_window(value: str) -> int:
    """``30d`` or ``30`` -> 30; anything else is a usage error."""
    digits = value[:-1] if value.endswith("d") else value
    if not (digits.isascii() and digits.isdigit()) or int(digits) < 1:
        raise argparse.ArgumentTypeError(
            f"--window expects a number of days like 30d, not {value!r}"
        )
    return int(digits)


def parse_sample_rate(value: str) -> float:
    """The share of the traffic the export holds, ``0.1`` or ``10%``: in ``(0, 1]``."""
    try:
        rate = float(value[:-1]) / 100 if value.endswith("%") else float(value)
    except ValueError:
        rate = float("nan")
    if not 0 < rate <= 1:
        raise argparse.ArgumentTypeError(
            f"--sample-rate expects the share of traffic the export holds, like 0.1 or 10%,"
            f" not {value!r}"
        )
    return rate


def parse_map(
    pairs: Sequence[str] | None, expects: str = "--map expects field=column"
) -> dict[str, str] | None:
    """``["field=column", ...]`` -> ``{"field": "column"}``; ``None`` when no pair was given."""
    if not pairs:
        return None
    mapping: dict[str, str] = {}
    for pair in pairs:
        field, sep, column = pair.partition("=")
        if not sep or not field or not column:
            raise argparse.ArgumentTypeError(f"{expects}, not {pair!r}")
        mapping[field] = column
    return mapping


def parse_map_pair(value: str) -> str:
    """One ``--map`` pair as argparse sees it: ``field=column`` is kept as typed, else a usage error."""
    parse_map([value])
    return value


WHERE_EXPECTS = "--where expects path=value"


def parse_where_pair(value: str) -> str:
    """One ``--where`` pair as argparse sees it, checked as a ``--map`` pair is."""
    parse_map([value], WHERE_EXPECTS)
    return value


UNANSWERED = "unanswered_create"
"""The kind of a retired endpoint whose create got no answer: its "id" is the name it asked for."""
UNANSWERED_RUN = "unanswered_run"
"""The kind of a retired run whose create got no answer: its "id" is its dataset version."""


def retired_live(state: AuditState) -> list[tuple[str, str]]:
    """``(kind, id)`` of every run and endpoint a forced rescan retired while it was still going.

    Retiring a candidate takes it out of the audit, not off the platform: a
    run among them trains -- and bills -- to its recipe's time bound, and an
    endpoint stays up, until ``dagnam audit cancel`` stops them. An endpoint whose create got no
    answer is listed too (:data:`UNANSWERED`), by name.
    """
    from dagnam.audit.cleanup import live
    from dagnam.audit.cleanup_local import unanswered_name
    from dagnam.audit.lost_run import is_lost

    pairs = [pair for step in state.retired for pair in live(step)]
    pairs += [(UNANSWERED_RUN, str(step.version_id)) for step in state.retired if is_lost(step)]
    pairs += [(UNANSWERED, name) for step in state.retired if (name := unanswered_name(step))]
    return list(dict.fromkeys(pairs))


def retired_notice(pairs: Sequence[tuple[str, str]], audit_dir: Path) -> list[str]:
    """What is still going among the retired candidates, and the command that stops it."""
    if not pairs:
        return []
    unsure = any(kind in (UNANSWERED, UNANSWERED_RUN) for kind, _ in pairs)
    state = "may be live and billed" if unsure else "are still live and still billed"
    return [
        f"warning: {len(pairs)} retired run(s) or endpoint(s) {state}:",
        *(
            f"  {kind}{' of dataset version' if kind == UNANSWERED_RUN else ''} {item_id}"
            for kind, item_id in pairs
        ),
        f"Stop them: dagnam audit cancel {audit_dir}",
        *(
            ["An unanswered create has no id here: that cancel says how to find and delete it."]
            if any(kind == UNANSWERED for kind, _ in pairs)
            else []
        ),
    ]


def _render_scan(result: object) -> str:
    js: Mapping[str, Any] = result if isinstance(result, dict) else {}
    verdicts = Counter(str(w["verdict"]["status"]) for w in js["workloads"])
    rows = [
        {
            "id": w["id"],
            "class": w["structure_class"],
            "calls_per_day": f"{w['calls_per_day']:,.1f}",
            "cost": "unknown" if w["cost_usd_month"] is None else f"{w['cost_usd_month']:,.2f}",
            "verdict": w["verdict"]["status"],
        }
        for w in js["workloads"]
    ]
    table = render_table(
        (
            Column("Workload", "id", 20),
            Column("Class", "class", 12),
            Column("Calls/day", "calls_per_day", 12, "right"),
            Column("$/month", "cost", 12, "right"),
            Column("Verdict", "verdict", 16),
        ),
        rows,
    )
    summary = ", ".join(f"{n} {status}" for status, n in sorted(verdicts.items()))
    lines = [table, "", f"{len(rows)} workloads: {summary or 'none'}"]
    lines.extend(f"warning: {w}" for w in js["warnings"])
    return "\n".join(lines)


def cmd_audit_scan(args: argparse.Namespace) -> None:
    """Read the export, discover and price workloads, derive rows; no network.

    The export is streamed, never held whole: once to discover the workloads,
    then twice more to plan and derive the rows of the ones worth auditing.

    A forced rescan retires the candidates of the workloads it rewrites; any
    run or endpoint among them that is still going is named on stderr with the
    command that stops it. A scan never opens a socket, so it cannot stop them
    itself.
    """
    from dagnam.audit import NoTracesError, scan_export
    from dagnam.audit.readers import MAPPABLE_SOURCES, ExportInputError
    from dagnam.audit.scan_report import SupersededRunError, write_scan
    from dagnam.audit.state import AuditBusyError, AuditDeletedError, load_state, lock_audit
    from dagnam.audit.workspace import UnsafeWorkloadsError

    # An audit directory named through a link (a temp or home directory often is one) is the
    # user's own choice: it is resolved once here and the real path is used from then on, while
    # a link INSIDE it (in a workload folder, at a file a scan writes) is still refused.
    out, export, column_map = resolve_audit_dir(args.out), Path(args.export), parse_map(args.map)
    if column_map and args.source not in MAPPABLE_SOURCES:
        fail(args, "--map applies to the jsonl and csv sources only")
    where = parse_map(args.where, WHERE_EXPECTS)
    if where and args.source not in MAPPABLE_SOURCES:
        fail(args, "--where applies to the jsonl and csv sources only")
    if where and len(where) < len(args.where):
        fail(args, "--where names a path twice: a row holds one value there")
    if export.is_dir() and args.source != "dagnam":  # the recorder's folder of day files
        fail(args, f"{args.export} is a directory: name the export file")
    if export.exists() and not os.access(export, os.R_OK):
        fail(args, f"{args.export} cannot be read: permission denied")

    try:
        # The reads are lazy, so a mistake in the export or the map surfaces anywhere in here:
        # it is the user's to fix, and says what it is (the catch-all hides the message).
        scan = scan_export(
            export,
            source=args.source,
            column_map=column_map,
            where=where,
            window_days=args.window,
            sample_rate=args.sample_rate,
            price_table=Path(args.price_table) if args.price_table else None,
        )
    except NoTracesError:
        hint = "; --where kept no row" if where else ""
        fail(args, f"{args.export}: no traces to audit{hint}")
    except (ExportInputError, FileNotFoundError) as exc:
        fail(args, str(exc))
    except (BadGzipFile, EOFError, zlib.error):
        # Their messages can quote the file's own bytes: say only what is wrong with it.
        if export.suffix != ".gz":
            raise
        fail(args, f"{args.export} is not a complete gzip file: re-export it")
    out.mkdir(parents=True, exist_ok=True)
    try:
        # Not under a live run: a workload it has not reached yet is in no
        # `state.json` to protect, and its rows would change mid-run.
        with lock_audit(out):
            report = write_scan(
                out,
                scan.workloads,
                scan.datasets,
                source=scan.source,
                window=scan.window,
                price_table=scan.table,
                force=args.force,
            )
    except (AuditBusyError, AuditDeletedError, SupersededRunError, UnsafeWorkloadsError) as exc:
        fail(args, str(exc))
    emit_result(report.to_json(), output=None, json_stdout=args.json, render_human=_render_scan)
    for line in retired_notice(retired_live(load_state(out)), out):
        print(line, file=sys.stderr)
    if scan.datasets:
        print_next_step(f"dagnam audit run {out}")


__all__ = [
    "cmd_audit_scan",
    "parse_map",
    "parse_map_pair",
    "parse_sample_rate",
    "parse_where_pair",
    "parse_window",
    "retired_live",
    "retired_notice",
]
