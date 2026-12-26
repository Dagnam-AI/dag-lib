"""What ``audit cancel`` and ``audit delete`` print about a receipt: its rows and the notes after it."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import sys
from typing import Any

from dagnam.cli.common import mask_key


def asked() -> str:
    """The host and masked key this command asked as, so another account's key is seen at once."""
    from dagnam._core.auth import get_api_key, get_api_url
    from dagnam._core.exceptions import DagnamError

    try:
        key = mask_key(get_api_key())
    except DagnamError:
        key = "none stored"
    return f"{get_api_url()} (key {key})"


def wrong_account_note(*, clearing: bool = False) -> None:
    """Say which account a 404 was asked of, so a key from another account is seen at once.

    ``clearing`` is ``--already-deleted``: the person said it is gone, so this directory's rows
    and keys ARE removed, and the note says that instead of saying nothing changed.
    """
    seen = (
        f"The platform at {asked()} says it has no such"
        " audit for this key: the key may belong to another account, or the host be another one"
        " (see `dagnam whoami`), or the audit may be deleted."
    )
    after = (
        " As you said it is deleted, this directory's rows and deployment keys are removed now;"
        " that cannot be undone."
        if clearing
        else " Nothing was changed on the platform or on this machine: the rows, the deployment"
        " keys and state.json are all kept. Once you know it is deleted,"
        " `dagnam audit delete <dir> --already-deleted` clears this directory (irreversibly)."
    )
    print(seen + after, file=sys.stderr)


def render_receipt(receipt: Mapping[str, Any], path: Path) -> str:
    """One line per artifact the receipt names, then where it was written.

    Every field is read with a default: a row the platform spells differently from this client
    is worth showing as ``?``, never worth a ``KeyError`` that hides the whole receipt. A
    ``code`` that says something the status does not is shown beside it, as sent.
    """
    from dagnam.audit.cleanup import receipt_rows
    from dagnam.audit.receipt_rows import DEPLOYMENT_ADOPTED, KEPT

    def line(row: Mapping[str, Any]) -> str:
        code = row.get("code")
        tag = f" [{code}]" if code and code != row.get("status") else ""
        # A plain sentence for the one code worth it; every other row shows the reason as sent.
        chosen = row.get("status") == KEPT and code == DEPLOYMENT_ADOPTED
        said = "you chose to keep this endpoint" if chosen else row.get("reason")
        reason = f" ({said})" if said else ""
        served = " (was serving)" if row.get("was_serving") is True else ""
        return (
            f"{row.get('kind', '?')} {row.get('id', '?')}: {row.get('status', '?')}{tag}"
            f"{served}{reason}"
        )

    return "\n".join([*map(line, receipt_rows(receipt)), f"Receipt: {path}"])


def finish(receipt: Mapping[str, Any], verb: str) -> tuple[int, int, int, int]:
    """``(exit status, left, kept, unreadable)`` of a receipt, the status from the one deciding function."""
    from dagnam.audit.cleanup import receipt_rows
    from dagnam.audit.receipt_rows import Verdict, decide, exit_status

    rows = receipt_rows(receipt)
    verdicts = [decide(row).verdict for row in rows]
    status = exit_status(rows, receipt.get("audit_status"), verb=verb)
    unanswered = sum(
        1 for row in rows if row.get("kind") == "audit" and row.get("status") == "blocked"
    )
    return (
        status,
        verdicts.count(Verdict.LEFT) - unanswered,  # a missing answer is not an artifact left
        verdicts.count(Verdict.KEPT),
        verdicts.count(Verdict.UNKNOWN),
    )


def gone_hint(receipt: Mapping[str, Any], audit_dir: Path) -> str:
    """For a walk that found none of the recorded ids: the one way to say they are gone."""
    from dagnam.audit.cleanup import receipt_rows

    if any(r.get("kind") == "audit" and r.get("id") is None for r in receipt_rows(receipt)):
        return (
            f"; the platform at {asked()} can see none of the recorded ids (another account or"
            f" host? see `dagnam whoami`); if you know they are all deleted, `dagnam audit delete"
            f" {audit_dir} --already-deleted` clears this directory (irreversibly)"
        )
    return ""


def unknown_note(unknown: int) -> None:
    """Say, on stderr, that some rows used a status this version does not know."""
    if unknown:
        print(
            f"{unknown} receipt {'row has' if unknown == 1 else 'rows have'} a status this"
            " version of dagnam does not know (shown above); nothing was done to"
            f" {'it' if unknown == 1 else 'them'}, and it counts as not finished.",
            file=sys.stderr,
        )


def kept_untagged_note(audit_dir: Path, receipt: Mapping[str, Any]) -> None:
    """Say plainly which of this directory's own resources the platform kept as not created by the audit."""
    from dagnam.audit.cleanup import receipt_rows
    from dagnam.audit.receipt_rows import NOT_CREATED_HERE
    from dagnam.audit.state import load_state

    own = {
        i
        for step in load_state(audit_dir).all_steps()
        for i in (step.dataset_id, step.training_job_id, step.deployment_id)
        if i
    }
    named = [
        f"{row.get('kind')} {row.get('id')}"
        for row in receipt_rows(receipt)
        if row.get("code") == NOT_CREATED_HERE and str(row.get("id")) in own
    ]
    if named:
        print(
            f"The platform kept {', '.join(named)}: this directory recorded "
            f"{'it' if len(named) == 1 else 'them'}, but the platform cannot prove the audit "
            "created "
            f"{'it' if len(named) == 1 else 'them'} (an audit published before it recorded "
            "provenance). They are yours: a claim makes them the audit's while it exists, and "
            "now that it is deleted they have to be removed in the Studio.",
            file=sys.stderr,
        )


def retained_keys_note(audit_dir: Path) -> None:
    """Say, on stderr, where a kept endpoint's key stays on this machine (no command removes it)."""
    from dagnam.audit.secrets import SECRETS_FILE, SecretStore
    from dagnam.audit.state import load_state

    state = load_state(audit_dir)
    refs = sorted(
        {
            step.key_ref
            for step in state.all_steps()
            if step.key_ref is not None and step.deployment_id in state.kept_ids
        }
    )
    if refs:
        many = len(refs) > 1
        accounts = ", ".join(f'"{SecretStore(audit_dir).account(ref)}"' for ref in refs)
        print(
            f"The deployment {'keys' if many else 'key'} for {len(refs)} kept"
            f" {'endpoints' if many else 'endpoint'} {'stay' if many else 'stays'} on this machine,"
            f" in your system keyring (service dagnam-audit, {'accounts' if many else 'account'}"
            f" {accounts}) or in {SECRETS_FILE} in {audit_dir},"
            f" whichever dagnam stored {'them' if many else 'it'} in."
            f" No dagnam command removes {'them' if many else 'it'}: delete"
            f" {'them' if many else 'it'} yourself once {'they are' if many else 'it is'}"
            " no longer needed.",
            file=sys.stderr,
        )


__all__ = [
    "finish",
    "gone_hint",
    "kept_untagged_note",
    "render_receipt",
    "retained_keys_note",
    "unknown_note",
    "wrong_account_note",
]
