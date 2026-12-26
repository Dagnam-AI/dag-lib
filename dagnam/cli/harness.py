"""``dagnam deployments harness-config``: a coding tool's settings for a deployed model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from dagnam._core.pagination import iter_items
from dagnam._types import ensure_json_object
from dagnam.cli.common import error
from dagnam.resources import harness

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction


def cmd_harness_config(args: argparse.Namespace) -> None:
    import dagnam

    # The one being served, on whichever page; while none is (first rollout), the newest.
    served = None
    for revision in iter_items(
        lambda cursor: dagnam.deployments.revisions(args.deployment_id, cursor=cursor)
    ):
        if served is None or revision.get("is_active"):
            served = revision
        if revision.get("is_active"):
            break
    if served is None:
        error(f"Deployment {args.deployment_id} has no revision yet.")
    capabilities = ensure_json_object(served.get("capabilities", {}))
    out = Path(args.out).expanduser().resolve() if args.out else None
    files = harness.config(
        args.deployment_id,
        args.tool,
        capabilities=capabilities,
        catalog_path=str(out / harness.CATALOG_FILE) if out else harness.CATALOG_FILE,
    )
    if out is None:
        for name, text in files.items():
            print(f"# --- {name}\n{text}")
    else:
        taken = [name for name in files if (out / name).exists()]
        if taken and not args.overwrite:
            error(f"{out} already holds {', '.join(taken)}.", hint="Pass --overwrite to replace.")
        out.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (out / name).write_text(text, encoding="utf-8")
            print(f"Wrote {out / name}")
    print(
        f"Set {harness.KEY_VARIABLE} to the deployment's key before starting the tool"
        " (before sourcing claude-code.env: it copies the value)."
    )
    if args.tool == "codex":
        print(f"Start Codex with CODEX_HOME={out or '<the directory holding these files>'}.")


def register_harness(deployment_sub: SubParsersAction) -> None:
    """Add ``harness-config`` to the ``deployments`` command group."""
    command = deployment_sub.add_parser(
        "harness-config",
        help="Write a coding tool's settings for a deployed model.",
        description=(
            "Print, or write, the settings that point Claude Code or Codex at a deployment. "
            "The deployment key is never printed or written."
        ),
    )
    command.add_argument("deployment_id", help="ID of the deployment.")
    command.add_argument("--tool", required=True, choices=harness.TOOLS, help="The coding tool.")
    command.add_argument("--out", metavar="DIR", help="Write the files into this directory.")
    command.add_argument("--overwrite", action="store_true", help="Replace existing files.")
    command.set_defaults(func=cmd_harness_config)
