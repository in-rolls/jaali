"""Stage 0 - build the object manifest from GCS listing (no downloads).

Captures name, size, content_type, md5 (hex), crc32c, updated for every object
under the prefix. At ~16M objects we cannot hold the whole listing in memory, so
rows are streamed to a parquet file in fixed-size batches via a pyarrow
ParquetWriter. Returns the row count; downstream stages read the parquet
(with DuckDB) rather than a DataFrame.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .common import LOG, card_id_from_name, get_bucket, md5_b64_to_hex

_SCHEMA = pa.schema(
    [
        ("name", pa.string()),
        ("card_id", pa.string()),
        ("size", pa.int64()),
        ("content_type", pa.string()),
        ("md5", pa.string()),
        ("crc32c", pa.string()),
        ("updated", pa.string()),
    ]
)

BATCH = 250_000


def _flush(writer: pq.ParquetWriter, batch: list[dict]) -> None:
    cols = {f.name: [r[f.name] for r in batch] for f in _SCHEMA}
    writer.write_table(pa.table(cols, schema=_SCHEMA))


def build_manifest(
    bucket_name: str,
    prefix: str,
    out: Path,
    project: str | None = None,
    max_images: int | None = None,
) -> int:
    bucket = get_bucket(bucket_name, project)
    path = out / "manifest.parquet"
    batch: list[dict] = []
    n = 0
    writer = pq.ParquetWriter(path, _SCHEMA, compression="zstd")
    try:
        for blob in bucket.list_blobs(prefix=prefix):
            if blob.name.endswith("/"):  # skip the "directory" placeholder object
                continue
            batch.append(
                {
                    "name": blob.name,
                    "card_id": card_id_from_name(blob.name),
                    "size": blob.size,
                    "content_type": blob.content_type,
                    "md5": md5_b64_to_hex(blob.md5_hash),
                    "crc32c": blob.crc32c,
                    "updated": blob.updated.isoformat() if blob.updated else None,
                }
            )
            n += 1
            if len(batch) >= BATCH:
                _flush(writer, batch)
                batch.clear()
                LOG.info("listed %s objects...", f"{n:,}")
            if max_images is not None and n >= max_images:
                LOG.info("reached --max-images=%s, stopping listing", max_images)
                break
        if batch:
            _flush(writer, batch)
    finally:
        writer.close()

    LOG.info("manifest: %s objects -> %s", f"{n:,}", path)
    return n


def manifest_path(out: Path) -> Path:
    path = out / "manifest.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run stage 0 (manifest) first")
    return path
