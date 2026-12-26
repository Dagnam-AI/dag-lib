import base64
import json

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils
import pytest

from dagnam._core import dpop


def decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "==")


def test_proof_matches_the_rfc_9449_shape() -> None:
    key = dpop.new_key()
    url = "https://api.test/v2/oauth/token"
    h, p, s = dpop.proof(key, method="POST", url=url + "?x=y#fragment", iat=42, jti="unique").split(
        "."
    )
    assert json.loads(decode(h)) == {
        "typ": "dpop+jwt",
        "alg": "ES256",
        "jwk": dpop.jwk(key.public_key()),
    }
    assert json.loads(decode(p)) == {"htm": "POST", "htu": url, "iat": 42, "jti": "unique"}
    sig = decode(s)
    assert len(sig) == 64
    key.public_key().verify(
        utils.encode_dss_signature(int.from_bytes(sig[:32]), int.from_bytes(sig[32:])),
        f"{h}.{p}".encode(),
        ec.ECDSA(hashes.SHA256()),
    )
    assert dpop.thumbprint(dpop.restore(dpop.export(key))) == dpop.thumbprint(key)
    with pytest.raises(ValueError):
        dpop.restore(dpop.export(ec.generate_private_key(ec.SECP384R1())))


def test_thumbprint_matches_the_rfc_7638_vector() -> None:
    x = decode("l8tFrhx-34tV3hRICRDY9zCkDlpBhF42UQUfWVAWBFs")
    y = decode("9VE4jf_Ok_o64zbTTlcuNJajHmt6v9TDVrU0CdvGRDA")
    key = ec.EllipticCurvePublicNumbers(
        int.from_bytes(x), int.from_bytes(y), ec.SECP256R1()
    ).public_key()
    assert dpop.thumbprint(key) == "0ZcOCORZNYy-DWpqq30jZyJGHTN0d2HglBV3uiguA4I"
