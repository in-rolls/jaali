"""Shared helpers: paths, GCS client, logging, base64-MD5 -> hex."""

from __future__ import annotations

import base64
import binascii
import logging
import os
from pathlib import Path

LOG = logging.getLogger("jaali")


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def out_dir(base: str | os.PathLike) -> Path:
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    (p / "thumbs").mkdir(exist_ok=True)
    return p


def md5_b64_to_hex(b64: str | None) -> str | None:
    """GCS stores md5Hash as base64. Convert to lowercase hex for readability."""
    if not b64:
        return None
    try:
        return binascii.hexlify(base64.b64decode(b64)).decode("ascii")
    except (binascii.Error, ValueError):
        return None


def card_id_from_name(name: str) -> str:
    """Object name -> bare filename stem (the printed ration card number)."""
    return Path(name).stem


def get_bucket(bucket_name: str, project: str | None = None, pool_maxsize: int = 64):
    from google.cloud import storage  # imported lazily so --help works without deps

    client = storage.Client(project=project) if project else storage.Client()
    # widen the underlying requests connection pool so many parallel download
    # workers don't thrash (avoids "Connection pool is full" warnings)
    try:
        from requests.adapters import HTTPAdapter

        adapter = HTTPAdapter(pool_connections=pool_maxsize, pool_maxsize=pool_maxsize)
        client._http.mount("https://", adapter)
        client._http.mount("http://", adapter)
    except Exception:  # pragma: no cover - best effort tuning only
        pass
    # gs://ration is requester-pays: a non-owner identity (e.g. a VM service
    # account) must name a billing project via user_project. Owners are exempt,
    # so this is harmless when set on the laptop too.
    return client.bucket(bucket_name, user_project=project)
