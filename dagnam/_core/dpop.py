"""P-256 device keys and RFC 9449 token endpoint proofs."""

import base64
import hashlib
import json
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, utils
from cryptography.hazmat.primitives.asymmetric.ec import EllipticCurvePrivateKey as PrivateKey


def new_key() -> PrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


def export(key: PrivateKey) -> str:
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ).decode("ascii")


def restore(pem: str) -> PrivateKey:
    key = serialization.load_pem_private_key(pem.encode("ascii"), password=None)
    if not isinstance(key, PrivateKey) or not isinstance(key.curve, ec.SECP256R1):
        raise ValueError("Expected a P-256 device key")
    return key


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def jwk(key: ec.EllipticCurvePublicKey) -> dict[str, str]:
    point = key.public_numbers()
    return {
        "crv": "P-256",
        "kty": "EC",
        "x": b64(point.x.to_bytes(32)),
        "y": b64(point.y.to_bytes(32)),
    }


def _json(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def thumbprint(key: PrivateKey | ec.EllipticCurvePublicKey) -> str:
    public = key.public_key() if isinstance(key, PrivateKey) else key
    return b64(hashlib.sha256(_json(jwk(public))).digest())


def proof(key: PrivateKey, *, method: str, url: str, jti: str, iat: int) -> str:
    header = b64(_json({"typ": "dpop+jwt", "alg": "ES256", "jwk": jwk(key.public_key())}))
    target = urlsplit(url)._replace(query="", fragment="").geturl()
    claims = b64(_json({"htm": method, "htu": target, "iat": iat, "jti": jti}))
    message = f"{header}.{claims}"
    der = key.sign(message.encode("ascii"), ec.ECDSA(hashes.SHA256()))
    r, s = utils.decode_dss_signature(der)
    return message + "." + b64(r.to_bytes(32) + s.to_bytes(32))
