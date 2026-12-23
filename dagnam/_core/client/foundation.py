"""Synchronous foundation fine-tuning client methods.

The discovery-and-submit surface for fine-tuning a curated base model with a
shipped training recipe: list the bases, list the recipes, submit a run, read
it back.

Every method returns the decoded response body **as it arrived**. That is a
deliberate design constraint rather than laziness: a recipe publishes its
hyperparameters as a JSON Schema document, and that document is the single
source both the API validates against and a caller renders a form from. An SDK
that re-declared a field, or narrowed the payload to the keys this release
happens to know, would let a client advertise a bound the server does not
enforce -- and would hide any hyperparameter added after this release. So no
response model is declared here, and none should be.
"""

from __future__ import annotations

from collections.abc import Callable

from dagnam._core._resume import confirmed_by, created_body, gone
from dagnam._core.client.base import BaseDagnamClient, requests
from dagnam._core.client.common import (
    raise_for_generic,
    raise_for_model,
    requests_query_params,
    response_json_object,
)
from dagnam._core.exceptions import EvaluationRunNotFoundError, FoundationRunNotFoundError
from dagnam._core.pagination import page_params
from dagnam._core.wire import v2
from dagnam._types import JsonObject, QueryParams, ResponseLike

_CATALOG_PATH = v2("/registry/foundation-catalog")
_RECIPES_PATH = v2("/training/recipes")
_RUNS_PATH = v2("/training/foundation-runs")
_EVALUATIONS_PATH = v2("/training/evaluations")
_SCORERS_PATH = v2("/training/evaluations/scorers")


def raise_for_foundation_run(resp: ResponseLike, run_id: str | None = None) -> None:
    """Map a response to a typed error; 404 names a run only when one exists.

    Shared by the sync and async mixins so both answer a 404 identically.
    ``run_id`` is set only when the request addressed one particular run, so a
    404 from the submit route -- where the API answers one uniform "not found"
    for whichever id in the body did not resolve -- stays an :class:`APIError`
    carrying the server's message, instead of naming a run that was never
    created.
    """
    raise_for_generic(resp, FoundationRunNotFoundError if run_id else None, run_id)


def raise_for_evaluation_run(resp: ResponseLike, run_id: str | None = None) -> None:
    """Map a response to a typed error; 404 names a run only when one exists.

    Same "uniform 404, name only what could exist" rule as
    ``raise_for_foundation_run``: the submit route's 404 means some id in the
    request body did not resolve, never the run itself (none was created), so
    the submit path calls this with ``run_id=None`` and a 404 there stays a
    generic :class:`~dagnam._core.exceptions.APIError`.
    """
    raise_for_generic(resp, EvaluationRunNotFoundError if run_id else None, run_id)


class FoundationClientMixin(BaseDagnamClient):
    """Foundation fine-tuning resource methods for DagnamClient."""

    def _foundation_request(
        self,
        method: str,
        path: str,
        *,
        run_id: str | None = None,
        params: QueryParams | None = None,
        json_body: JsonObject | None = None,
        idempotent: bool = False,
        resumable: bool = False,
        confirm: Callable[[requests.Response], bool] | None = None,
        read_back: Callable[[str], JsonObject] | None = None,
    ) -> JsonObject:
        """Issue an authenticated foundation request and decode its JSON object.

        Every route here answers a JSON object on success, so a body that will not
        decode raises :class:`ResponseError` -- a gateway's HTML error page is not
        an empty recipe list.
        """
        resp = self._request(
            method,
            path,
            raise_for=lambda r: raise_for_foundation_run(r, run_id),
            params=requests_query_params(params),
            json=json_body,
            allow_redirects=False,
            idempotent=idempotent,
            resumable=resumable,
            confirm=confirm,
        )
        value = response_json_object(resp)
        if read_back is not None:
            # A replay that dropped its body points at the run it made: read it.
            return self._expect_object(created_body(resp, value, read_back, "run_id"))
        return value

    def list_foundation_catalog(
        self, *, cursor: str | None = None, limit: int | None = None
    ) -> JsonObject:
        """One page of the curated base models, each row as served."""
        return self._foundation_request("GET", _CATALOG_PATH, params=page_params(limit, cursor))

    def list_training_recipes(self) -> JsonObject:
        """The page of shipped training recipes, each with its hyperparameters as served."""
        return self._foundation_request("GET", _RECIPES_PATH)

    def create_foundation_run(self, payload: JsonObject) -> JsonObject:
        """Submit a fine-tuning run. ``POST /v2/training/foundation-runs``.

        Sends an ``Idempotency-Key``: this call reserves GPU credits, so a
        transient failure must retry into a server-side replay rather than
        start a second run. Resumable (``resume_creates``), so a process that
        died after the submit landed finds that run instead of paying for a
        second: the body names the project and the dataset version. Within the
        server's 24 h replay window the answer is the first run's, even if it has
        been deleted since: the server does not mark a replay, so it is not
        read back.
        """
        return self._foundation_request(
            "POST",
            _RUNS_PATH,
            json_body=payload,
            idempotent=True,
            resumable=True,
            read_back=self.get_foundation_run,
            confirm=confirmed_by(
                self.get_foundation_run, gone(FoundationRunNotFoundError), "run_id"
            ),
        )

    def get_foundation_run(self, run_id: str) -> JsonObject:
        """Read one run's frozen specification and its job's live status."""
        return self._foundation_request(
            "GET", v2("/training/foundation-runs/{r}", r=run_id), run_id=run_id
        )

    def _evaluation_request(
        self,
        method: str,
        path: str,
        *,
        run_id: str | None = None,
        params: QueryParams | None = None,
        json_body: JsonObject | None = None,
        idempotent: bool = False,
    ) -> JsonObject:
        """Like ``_foundation_request``, but a 404 names an evaluation run."""
        resp = self._request(
            method,
            path,
            raise_for=lambda r: raise_for_evaluation_run(r, run_id),
            params=requests_query_params(params),
            json=json_body,
            allow_redirects=False,
            idempotent=idempotent,
        )
        return response_json_object(resp)

    def list_evaluation_scorers(self, params: QueryParams) -> JsonObject:
        """What can score one subject on one split. ``GET /v2/training/evaluations/scorers``."""
        return self._evaluation_request("GET", _SCORERS_PATH, params=params)

    def create_evaluation(self, payload: JsonObject) -> JsonObject:
        """Submit an evaluation run. ``POST /v2/training/evaluations``.

        Sends an ``Idempotency-Key``: like a fine-tuning run, this reserves a
        job slot and starts dispatch. The payload is forwarded exactly as given
        and the response exactly as served.
        """
        return self._evaluation_request(
            "POST", _EVALUATIONS_PATH, json_body=payload, idempotent=True
        )

    def get_evaluation(self, run_id: str) -> JsonObject:
        """Read one evaluation run's frozen specification."""
        return self._evaluation_request(
            "GET", v2("/training/evaluations/{r}", r=run_id), run_id=run_id
        )

    def list_version_evaluations(self, version_id: str) -> JsonObject:
        """The page of scorer results recorded against this model version, from any run."""
        resp = self._request(
            "GET",
            v2("/registry/versions/{v}/evaluations", v=version_id),
            raise_for=lambda r: raise_for_model(r, version_id),
            allow_redirects=False,
        )
        return response_json_object(resp)
