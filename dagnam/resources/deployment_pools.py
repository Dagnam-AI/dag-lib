"""Sharing an engine: your workspace's serving pools, and the platform's shared pool.

``dagnam.deployments`` offers all of these under the same names.
"""

from __future__ import annotations

from typing import Optional

from dagnam._core.client import DagnamClient
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject


def attach_pool(
    deployment_id: str,
    *,
    rate_id: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Serve a deployment from your workspace's pool of its base model. **This costs credits.**

    The pool is made if there is none, and the deployment keeps its own container
    until the pool serves. A pooled deployment takes chat, Messages and Responses
    calls only, and cannot be kept warm. One that cannot be pooled is a
    :class:`~dagnam.DeploymentStateError` saying why. ``rate_id`` is the price you were shown:
    if another is in force the call is refused with a :class:`~dagnam.PriceChangedError`.
    Answers the pool.
    """
    return resolve_client(client, api_key, api_url).attach_deployment_pool(
        deployment_id, rate_id=rate_id
    )


def detach_pool(
    deployment_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Give a pooled deployment its own container again. **That container costs credits.**

    Accepted at once; the pool serves it until its own container does. It is sent once: after a
    lost answer the error carries a note that the switch may have been made, as for
    :func:`share`.
    """
    resolve_client(client, api_key, api_url).detach_deployment_pool(deployment_id)


def list_pools(
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Your workspace's serving pools, oldest first, as one page."""
    return resolve_client(client, api_key, api_url).list_serving_pools()


def delete_pool(
    pool_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Delete a pool: each of its deployments gets its own container again.

    Accepted at once; the pool goes once they serve on their own.
    """
    resolve_client(client, api_key, api_url).delete_serving_pool(pool_id)


def share(
    deployment_id: str,
    *,
    accept: str,
    offer: str,
    tokens_in: int,
    tokens_out: int,
    wake_fee_credits_max: int,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Serve a running deployment from the shared pool, by the token. **This costs credits.**

    Other customers' fine-tunes run in the same process; the whole isolation statement is
    ``dagnam.resources.compute.ISOLATION_SENTENCES[sentence_version]``. The arguments are what
    you read and accept in the ``shared`` member of a row of
    :func:`~dagnam.resources.deployments.compute_options`: ``accept`` is its
    ``sentence_version``, the rest carry the same names. Prices are credits per million
    tokens, and a call that wakes the model pays at most ``wake_fee_credits_max`` for the
    start. Ask for the options with the ``context_window`` the deployment serves: without it an
    offer for a smaller window is not listed.

    Accepted at once; the deployment keeps its own container, which is billed, until the pool
    serves it. Terms that moved since you read them are a :class:`~dagnam.PriceChangedError`
    naming those in force. A deployment that cannot be shared is a
    :class:`~dagnam.DeploymentStateError` saying why. After a lost answer the error carries a
    note that the switch may have been made: read ``serving_mode``, ``serving_switching`` and
    ``serving_leaving`` of :func:`~dagnam.resources.deployments.get` before trying again.

    >>> from dagnam.resources.compute import format_option
    >>> options = dagnam.deployments.compute_options("mv_123", context_window=8192)["options"]
    >>> row = next(row for row in options if "shared" in row)
    >>> print(format_option(row))  # the prices and the isolation statement: read them
    >>> if input("Accept these terms? [y/N] ") == "y":
    ...     terms = row["shared"]
    ...     dagnam.deployments.share(
    ...         "dep_1",
    ...         accept=terms["sentence_version"],
    ...         offer=terms["offer"],
    ...         tokens_in=terms["tokens_in"],
    ...         tokens_out=terms["tokens_out"],
    ...         wake_fee_credits_max=terms["wake_fee_credits_max"],
    ...     )
    """
    resolve_client(client, api_key, api_url).set_deployment_shared(
        deployment_id,
        accept=accept,
        offer=offer,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        wake_fee_credits_max=wake_fee_credits_max,
    )


def unshare(
    deployment_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Give a shared deployment its own container again. **That container costs credits.**

    Accepted at once; the shared pool serves it until its own container does. It is sent once:
    after a lost answer the error carries a note that the switch may have been made, as for
    :func:`share`.
    """
    resolve_client(client, api_key, api_url).unset_deployment_shared(deployment_id)
