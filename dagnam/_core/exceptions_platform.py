"""Errors the platform raises about its version, a price or compute it refuses, or a stale save."""

from dagnam._core.exceptions import APIError, DagnamError, PermissionDeniedError
from dagnam._types import JsonObject


class PlatformTooOldError(APIError):
    """The platform does not serve API v2 (a 404 that is not a problem document)."""

    def __init__(self) -> None:
        super().__init__(
            404,
            "This platform does not serve API v2 yet. Install 'dagnam<0.26', "
            "or set DAGNAM_API_URL to a platform that does.",
        )


class DeploymentKeyError(APIError):
    """A deployment was created, but its one-time key could not be re-issued.

    ``deployment_id`` names the deployment: rotate its key; deploying again makes a second one.
    """

    def __init__(self, deployment_id: str, cause: DagnamError) -> None:
        self.deployment_id = deployment_id
        super().__init__(
            cause.status_code if isinstance(cause, APIError) else 0,
            f"Deployment {deployment_id} was created, but its key could not be re-issued ({cause})."
            f" Do not deploy again; rotate its key (in the web app, or with "
            "`DagnamClient.rotate_deployment_key`).",
            code=cause.code if isinstance(cause, APIError) else None,
        )


class ClientTooOldError(APIError):
    """The platform refuses this version of the library (``426 client_too_old``).

    ``minimum_version`` is the oldest version the platform accepts, ``None`` when it did not say.
    """

    def __init__(self, *, minimum_version: str | None = None) -> None:
        self.minimum_version = minimum_version
        needs = f" It needs dagnam {minimum_version} or newer." if minimum_version else ""
        super().__init__(
            426,
            f"This version of dagnam is too old for the platform.{needs} "
            "Upgrade with: pip install -U dagnam",
            code="client_too_old",
        )


class PriceChangedError(APIError):
    """The price moved between looking at the options and asking for it (``409 price_changed``).

    For GPU time, ``rate_id`` is the rate now in force and ``credits_per_hour`` what the whole row
    costs an hour at it. For shared serving, ``offer``, ``tokens_in`` and ``tokens_out`` (credits
    per million tokens) and ``wake_fee_credits_max`` are the terms in force. Look at the options
    again and confirm. This refusal started and charged nothing; on a shared switch, a note on the
    error says when an earlier send of the same request may have switched.
    """

    def __init__(
        self,
        message: str,
        *,
        rate_id: str | None = None,
        credits_per_hour: int | None = None,
        offer: str | None = None,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        wake_fee_credits_max: int | None = None,
        request_id: str | None = None,
    ) -> None:
        self.rate_id = rate_id
        self.credits_per_hour = credits_per_hour
        self.offer = offer
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.wake_fee_credits_max = wake_fee_credits_max
        super().__init__(409, message, code="price_changed", request_id=request_id)


class RolesChangedError(APIError):
    """The column roles were saved since they were read (``409 roles_changed``); nothing was saved.

    ``current`` holds the roles as they are now (``column_roles``, ``roles_version``, ...). Look at
    them, then save again.
    """

    def __init__(self, message: str, *, current: JsonObject, request_id: str | None = None) -> None:
        self.current = current
        super().__init__(409, message, code="roles_changed", request_id=request_id)


class ComputeNotSelectableError(APIError):
    """The compute choice cannot be made (``422 compute_not_selectable`` and its siblings).

    ``reason_code`` says why (``weights_do_not_fit``, ``training_does_not_fit``, ...), the byte
    figures are what the fit needs and what each GPU offers, and ``suggestion`` is the platform's
    one change that would fit, passed through untouched (``None`` when no change would).
    """

    def __init__(
        self,
        message: str,
        *,
        code: str,
        reason_code: str | None = None,
        needed_bytes: int | None = None,
        have_bytes: int | None = None,
        suggestion: JsonObject | None = None,
        request_id: str | None = None,
    ) -> None:
        self.reason_code = reason_code
        self.needed_bytes = needed_bytes
        self.have_bytes = have_bytes
        self.suggestion = suggestion
        super().__init__(422, message, code=code, request_id=request_id)


class LicenseAcceptanceRequiredError(PermissionDeniedError):
    """A model's license is accepted before the model is given out (``403 licence_acceptance_required``).

    Exactly one of three ids says what to accept on: ``model_id`` (a Hub page, accepted with
    ``dagnam.hub.accept_license``), or ``catalog_entry_id`` (a catalogue base model) or
    ``version_id`` (a registry model version), both accepted with
    ``dagnam.hub.accept_recorded_license``. ``license`` is the license that asks, ``terms_url``
    where its terms are (``None`` when the platform gave no https link) and ``terms_sha256`` the
    digest of the terms that an acceptance names (empty for a license with one canonical page).
    ``base_model_id`` is the public page of the base model the license is inherited from, the one
    holding its ``LICENSE`` file. ``inherited`` says the license comes from a base model; with no
    ``base_model_id`` that base has no public page. Accept only after reading the terms. A model with
    several licenses asks for one at a time.
    """

    def __init__(
        self,
        message: str,
        *,
        model_id: str | None = None,
        license: str | None = None,
        terms_url: str | None = None,
        terms_sha256: str = "",
        catalog_entry_id: str | None = None,
        version_id: str | None = None,
        base_model_id: str | None = None,
        inherited: bool = False,
    ) -> None:
        self.model_id = model_id
        self.catalog_entry_id = catalog_entry_id
        self.version_id = version_id
        self.base_model_id = base_model_id
        self.inherited = inherited
        self.license = license
        self.terms_url = terms_url
        self.terms_sha256 = terms_sha256
        super().__init__(message, reason="licence_acceptance_required")
