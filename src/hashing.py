"""SHA-256 para artefatos textuais e binarios."""

from hashlib import sha256


TEXT_HASH_CONVENTION = "sha256-crlf-to-lf"


def sha256_digest(data: bytes, *, text: bool = False) -> str:
    """Calcule o SHA-256 dos bytes, convertendo CRLF em LF para texto."""
    if text:
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()
