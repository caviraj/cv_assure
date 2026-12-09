"""Offline Ed25519 inference provenance.

Every inference is represented by an :class:`~cv_assure.core.schemas.InferenceEnvelope`
whose canonical JSON body is signed with a local Ed25519 key.  Records are linked into a
hash chain (``prev_record_hash``) so that edits, deletions, reorderings and replays are all
detectable **provided the verifier pins the expected public key**.

Design notes
------------
* All signed/hashed material goes through ``schemas.canonical_json`` and
  ``schemas.digest_bytes``.  No direct ``json.dumps`` is used here.
* ``generate_keypair`` only writes PEM files to the local filesystem; there is no
  network, KMS or hardware-token dependency.
* Verification never raises on a malformed/tampered record: every problem becomes a
  ``CRITICAL``/``QUARANTINE`` :class:`Finding`.
* A chain with no external head anchor cannot prove that its *newest* record was not
  deleted.  That residual limitation is stated in ``governance.CoverageStatement``.
"""

from __future__ import annotations

import base64
import binascii
import secrets
from pathlib import Path
from typing import Any, Sequence

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from ..core.schemas import (
    GENESIS_HASH,
    Disposition,
    Finding,
    InferenceEnvelope,
    Severity,
    canonical_json,
    digest_bytes,
    utcnow,
)

__all__ = [
    "generate_keypair",
    "load_private_key",
    "load_public_key",
    "public_key_b64",
    "public_key_bytes",
    "sign_inference_record",
    "verify_inference_chain",
]

_CRITICAL = Severity.CRITICAL
_QUARANTINE = Disposition.QUARANTINE
_MODULE = "provenance"


# ---------------------------------------------------------------------------
# base64 helpers (standard alphabet, padding tolerated on input)
# ---------------------------------------------------------------------------
def _b64encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64decode(text: str | bytes) -> bytes:
    if isinstance(text, bytes):
        text = text.decode("ascii")
    compact = "".join(text.split())
    padding = (-len(compact)) % 4
    return base64.b64decode(compact + ("=" * padding), validate=True)


def _raw_public(public_key: Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


# ---------------------------------------------------------------------------
# key handling
# ---------------------------------------------------------------------------
def _read_key_material(source: str | bytes | Path) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, Path):
        return source.read_bytes()
    # A str is normally a filesystem path, but callers sometimes hand us PEM text.
    try:
        candidate = Path(source)
        if candidate.is_file():
            return candidate.read_bytes()
    except OSError:
        # Too long / illegal filename characters -> treat as key text, not a path.
        pass
    return source.encode("utf-8")


def load_private_key(source: str | bytes | Path | Ed25519PrivateKey) -> Ed25519PrivateKey:
    """Load an Ed25519 private key from a PEM/DER path, PEM/DER bytes or key object."""

    if isinstance(source, Ed25519PrivateKey):
        return source
    data = _read_key_material(source)
    errors: list[str] = []
    for loader in (
        lambda d: serialization.load_pem_private_key(d, password=None),
        lambda d: serialization.load_der_private_key(d, password=None),
    ):
        try:
            key = loader(data)
        except (ValueError, TypeError) as exc:  # wrong format / encrypted / bad data
            errors.append(str(exc))
            continue
        if not isinstance(key, Ed25519PrivateKey):
            raise TypeError("key material is not an Ed25519 private key")
        return key
    raise ValueError("could not load Ed25519 private key: " + "; ".join(errors))


def load_public_key(
    source: str | bytes | Path | Ed25519PublicKey | Ed25519PrivateKey,
) -> Ed25519PublicKey:
    """Load an Ed25519 public key from a path, PEM/DER/base64/raw bytes, or key object."""

    if isinstance(source, Ed25519PublicKey):
        return source
    if isinstance(source, Ed25519PrivateKey):
        return source.public_key()
    data = _read_key_material(source).strip()
    if data.startswith(b"-----BEGIN"):
        key = serialization.load_pem_public_key(data)
        if not isinstance(key, Ed25519PublicKey):
            raise TypeError("key material is not an Ed25519 public key")
        return key

    # Raw 32-byte keys are accepted directly.
    if len(data) == 32 and b"\n" not in data:
        return Ed25519PublicKey.from_public_bytes(data)

    # 44-char standard base64 encoding of a raw 32-byte key.
    try:
        raw = _b64decode(data)
    except (binascii.Error, ValueError, UnicodeDecodeError):
        raw = None
    if raw is not None and len(raw) == 32:
        return Ed25519PublicKey.from_public_bytes(raw)

    # Last resort: DER SubjectPublicKeyInfo.
    key = serialization.load_der_public_key(data)
    if not isinstance(key, Ed25519PublicKey):
        raise TypeError("key material is not an Ed25519 public key")
    return key


def public_key_bytes(public_key: Ed25519PublicKey | Ed25519PrivateKey | str | bytes) -> bytes:
    """Return the raw 32-byte Ed25519 public key."""

    return _raw_public(load_public_key(public_key))


def public_key_b64(public_key: Ed25519PublicKey | Ed25519PrivateKey | str | bytes) -> str:
    """Return the raw 32-byte public key as standard base64."""

    return _b64encode(public_key_bytes(public_key))


def generate_keypair(
    private_path: str | Path,
    public_path: str | Path | None = None,
) -> tuple[bytes, str]:
    """Create an Ed25519 keypair, write the private PEM locally, and return its data.

    Returns ``(private_pem_bytes, public_key_b64)``.  ``public_path`` is optional but
    recommended: writing the public key to disk lets a separate team pin it out of band.
    The private key is written WITHOUT encryption; the caller is responsible for file
    permissions and offline storage.
    """

    private_key = Ed25519PrivateKey.generate()
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    private_file = Path(private_path)
    private_file.parent.mkdir(parents=True, exist_ok=True)
    private_file.write_bytes(private_pem)

    public_key = private_key.public_key()
    if public_path is not None:
        public_pem = public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        public_file = Path(public_path)
        public_file.parent.mkdir(parents=True, exist_ok=True)
        public_file.write_bytes(public_pem)

    return private_pem, public_key_b64(public_key)


# ---------------------------------------------------------------------------
# signing
# ---------------------------------------------------------------------------
def _coerce_private_key(private_key: Any) -> Ed25519PrivateKey:
    if isinstance(private_key, Ed25519PrivateKey):
        return private_key
    return load_private_key(private_key)


def sign_inference_record(
    image_bytes: bytes,
    model_sha256: str,
    config_dict: dict[str, Any],
    output_payload: Any,
    sequence_id: int,
    prev_record_hash: str,
    private_key: Ed25519PrivateKey | str | bytes | Path,
) -> InferenceEnvelope:
    """Build and sign one inference envelope.

    ``payload`` carries the JSON-safe model output under ``"output"`` and the run
    configuration under ``"config"``.  Both are covered by ``payload`` inside the signed
    body; the independent ``output_sha256``/``config_sha256`` fields let a verifier relate
    the envelope to the same artifacts without trusting the payload copy.
    """

    key = _coerce_private_key(private_key)
    if not isinstance(image_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("image_bytes must be bytes-like")
    if not isinstance(config_dict, dict):
        raise TypeError("config_dict must be a dict")
    if sequence_id < 0:
        raise ValueError("sequence_id must be >= 0")

    envelope = InferenceEnvelope(
        sequence_id=int(sequence_id),
        timestamp=utcnow(),
        image_sha256=digest_bytes(bytes(image_bytes)),
        model_sha256=str(model_sha256),
        config_sha256=digest_bytes(canonical_json(config_dict)),
        output_sha256=digest_bytes(canonical_json(output_payload)),
        nonce=secrets.token_hex(16),
        prev_record_hash=prev_record_hash or GENESIS_HASH,
        payload={"output": output_payload, "config": config_dict},
    )
    envelope.signature = _b64encode(key.sign(envelope.signable_bytes()))
    envelope.public_key = public_key_b64(key.public_key())
    return envelope


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------
def _finding(
    asset_id: str,
    category: str,
    reason: str,
    *,
    evidence: dict[str, Any] | None = None,
    confidence: float = 1.0,
    module: str = _MODULE,
) -> Finding:
    return Finding(
        asset_id=asset_id,
        category=category,
        severity=_CRITICAL,
        confidence=confidence,
        reason=reason,
        evidence=evidence or {},
        recommended_disposition=_QUARANTINE,
        module=module,
    )


def _coerce_envelope(record: Any) -> InferenceEnvelope:
    if isinstance(record, InferenceEnvelope):
        return record
    if isinstance(record, dict):
        return InferenceEnvelope.model_validate(record)
    if isinstance(record, (str, bytes, bytearray)):
        return InferenceEnvelope.model_validate_json(record)
    raise TypeError(f"unsupported record type: {type(record)!r}")


def _sequence_label(index: int, sequence_id: Any) -> str:
    if isinstance(sequence_id, int):
        return f"inference:{sequence_id}"
    return f"inference:index-{index}"


def verify_inference_chain(
    records: Sequence[InferenceEnvelope | dict[str, Any] | str | bytes],
    public_key: (
        Ed25519PublicKey
        | Ed25519PrivateKey
        | str
        | bytes
        | Path
        | None
    ) = None,
) -> list[Finding]:
    """Verify signatures, ordering, hash chaining and nonce uniqueness.

    The verifier should pass the *pinned* public key obtained out of band.  If it is
    omitted, the key embedded in the first record is trusted for the remainder of the
    chain, which detects corruption but not a fully re-signed forgery.

    A clean chain returns ``[]``.  Any tampering returns one or more ``CRITICAL`` /
    ``QUARANTINE`` findings whose ``asset_id`` names the failing ``sequence_id``.
    """

    findings: list[Finding] = []

    chain_key: Ed25519PublicKey | None = None
    if public_key is not None and not (isinstance(public_key, str) and public_key == ""):
        try:
            chain_key = load_public_key(public_key)
        except (ValueError, TypeError, OSError) as exc:
            findings.append(
                _finding(
                    "inference:chain",
                    "public_key_unparseable",
                    f"the verification public key could not be loaded: {exc}",
                    evidence={"error": str(exc)},
                )
            )

    prev_hash = GENESIS_HASH
    prev_seq: int | None = None
    seen_nonces: dict[str, int] = {}

    for index, raw in enumerate(records):
        try:
            record = _coerce_envelope(raw)
        except Exception as exc:  # noqa: BLE001 - malformed input is a finding, not a crash
            findings.append(
                _finding(
                    f"inference:index-{index}",
                    "record_unparseable",
                    f"record {index} is not a valid InferenceEnvelope: {exc}",
                    evidence={"index": index, "error": str(exc)},
                )
            )
            continue

        seq = record.sequence_id
        asset = _sequence_label(index, seq)
        base_evidence = {"index": index, "sequence_id": seq}

        # -- signer key consistency ------------------------------------------------
        record_key: Ed25519PublicKey | None = None
        if record.public_key:
            try:
                record_key = load_public_key(record.public_key)
            except (ValueError, TypeError, OSError) as exc:
                findings.append(
                    _finding(
                        asset,
                        "public_key_unparseable",
                        f"record {seq} carries an unreadable public key: {exc}",
                        evidence={**base_evidence, "error": str(exc)},
                    )
                )

        if chain_key is None and record_key is not None:
            chain_key = record_key

        key_mismatch = False
        if (
            chain_key is not None
            and record_key is not None
            and _raw_public(chain_key) != _raw_public(record_key)
        ):
            key_mismatch = True
            findings.append(
                _finding(
                    asset,
                    "public_key_mismatch",
                    f"record {seq} was signed by a different key than the pinned chain key",
                    evidence={**base_evidence, "record_public_key": record.public_key},
                )
            )

        # -- Ed25519 signature -----------------------------------------------------
        verify_key = chain_key or record_key
        if not record.signature:
            findings.append(
                _finding(
                    asset,
                    "signature_missing",
                    f"record {seq} has no Ed25519 signature",
                    evidence=base_evidence,
                )
            )
        elif verify_key is None:
            findings.append(
                _finding(
                    asset,
                    "public_key_missing",
                    f"record {seq} has no public key and the verifier was not given one",
                    evidence=base_evidence,
                )
            )
        elif not key_mismatch:
            try:
                verify_key.verify(
                    _b64decode(record.signature), record.signable_bytes()
                )
            except (InvalidSignature, binascii.Error, ValueError, TypeError) as exc:
                findings.append(
                    _finding(
                        asset,
                        "signature_invalid",
                        f"record {seq} signature does not match its canonical content "
                        f"({type(exc).__name__})",
                        evidence={**base_evidence, "error": str(exc)},
                    )
                )

        # -- strictly increasing sequence ------------------------------------------
        if prev_seq is not None and seq <= prev_seq:
            findings.append(
                _finding(
                    asset,
                    "sequence_not_increasing",
                    f"record {seq} breaks monotonic sequence_id ordering "
                    f"(previous was {prev_seq})",
                    evidence={**base_evidence, "previous_sequence_id": prev_seq},
                )
            )

        # -- prev_record_hash chain ------------------------------------------------
        expected_prev = GENESIS_HASH if index == 0 else prev_hash
        if record.prev_record_hash != expected_prev:
            findings.append(
                _finding(
                    asset,
                    "chain_break",
                    f"record {seq} points at the wrong predecessor "
                    f"(expected {expected_prev[:12]}..., got "
                    f"{str(record.prev_record_hash)[:12]}...)",
                    evidence={
                        **base_evidence,
                        "expected_prev_record_hash": expected_prev,
                        "actual_prev_record_hash": record.prev_record_hash,
                    },
                )
            )

        # -- replay / duplicate nonce ---------------------------------------------
        if not record.nonce:
            findings.append(
                _finding(
                    asset,
                    "nonce_missing",
                    f"record {seq} has an empty nonce and cannot be replay-checked",
                    evidence=base_evidence,
                )
            )
        elif record.nonce in seen_nonces:
            findings.append(
                _finding(
                    asset,
                    "duplicate_nonce",
                    f"record {seq} replays nonce already used by record "
                    f"{seen_nonces[record.nonce]}",
                    evidence={
                        **base_evidence,
                        "nonce": record.nonce,
                        "first_sequence_id": seen_nonces[record.nonce],
                    },
                )
            )
        else:
            seen_nonces[record.nonce] = seq

        # -- internal hash consistency with the stored payload ---------------------
        payload = record.payload if isinstance(record.payload, dict) else {}
        if "output" in payload:
            try:
                actual_output = digest_bytes(canonical_json(payload["output"]))
            except (TypeError, ValueError) as exc:
                findings.append(
                    _finding(
                        asset,
                        "payload_unserialisable",
                        f"record {seq} payload output cannot be canonicalised: {exc}",
                        evidence={**base_evidence, "error": str(exc)},
                    )
                )
            else:
                if actual_output != record.output_sha256:
                    findings.append(
                        _finding(
                            asset,
                            "output_hash_mismatch",
                            f"record {seq} payload output does not match output_sha256",
                            evidence={
                                **base_evidence,
                                "expected_output_sha256": record.output_sha256,
                                "actual_output_sha256": actual_output,
                            },
                        )
                    )
        if "config" in payload:
            try:
                actual_config = digest_bytes(canonical_json(payload["config"]))
            except (TypeError, ValueError) as exc:
                findings.append(
                    _finding(
                        asset,
                        "payload_unserialisable",
                        f"record {seq} payload config cannot be canonicalised: {exc}",
                        evidence={**base_evidence, "error": str(exc)},
                    )
                )
            else:
                if actual_config != record.config_sha256:
                    findings.append(
                        _finding(
                            asset,
                            "config_hash_mismatch",
                            f"record {seq} payload config does not match config_sha256",
                            evidence={
                                **base_evidence,
                                "expected_config_sha256": record.config_sha256,
                                "actual_config_sha256": actual_config,
                            },
                        )
                    )

        # Advance the chain even when a finding was raised so later records are still
        # attributed to their own sequence ids instead of producing one giant cascade.
        try:
            prev_hash = record.record_hash()
        except (TypeError, ValueError) as exc:
            findings.append(
                _finding(
                    asset,
                    "record_hash_uncomputable",
                    f"record {seq} cannot be hashed: {exc}",
                    evidence={**base_evidence, "error": str(exc)},
                )
            )
            prev_hash = ""
        prev_seq = seq

    return findings
