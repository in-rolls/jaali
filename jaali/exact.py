"""Stage 1 - exact byte-identical duplicates from stored MD5 (no downloads).

Two objects with the same md5 are byte-identical (cross-checked against crc32c).
Runs as a DuckDB aggregation over the manifest parquet so it scales to tens of
millions of rows in low memory. Only the (small) set of duplicate groups is
pulled into Python to build edge/group CSVs.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .common import LOG


def find_exact(parquet_path: Path, out: Path) -> tuple[int, int, pd.DataFrame]:
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    groups = con.execute(
        """
        SELECT md5,
               count(*)                  AS member_count,
               count(DISTINCT crc32c)    AS crc_n,
               sum(size)                 AS total_bytes,
               min(name)                 AS keeper,
               list(name ORDER BY name)  AS members
        FROM read_parquet(?)
        WHERE md5 IS NOT NULL
        GROUP BY md5
        HAVING count(*) > 1
        ORDER BY member_count DESC
        """,
        [str(parquet_path)],
    ).fetchdf()
    con.close()

    edge_rows = []
    grp_rows = []
    for i, r in enumerate(groups.itertuples(index=False), 1):
        gid = f"exact_{i}"
        members = list(r.members)
        keeper = r.keeper
        crc_ok = r.crc_n <= 1
        grp_rows.append(
            {
                "group_id": gid,
                "md5": r.md5,
                "member_count": r.member_count,
                "crc32c_consistent": crc_ok,
                "total_bytes": int(r.total_bytes),
                "members": "; ".join(members),
            }
        )
        for m in members:
            if m == keeper:
                continue
            edge_rows.append(
                {
                    "group_id": gid,
                    "method": "exact",
                    "file": m,
                    "similar_to": keeper,
                    "score": 0,
                    "reason": f"identical bytes (MD5 {r.md5[:12]}…) to {Path(keeper).name}"
                    + ("" if crc_ok else " [WARN: crc32c mismatch]"),
                }
            )

    edges = pd.DataFrame(
        edge_rows, columns=["group_id", "method", "file", "similar_to", "score", "reason"]
    )
    grp = pd.DataFrame(
        grp_rows,
        columns=["group_id", "md5", "member_count", "crc32c_consistent", "total_bytes", "members"],
    )
    edges.to_csv(out / "exact_edges.csv", index=False)
    grp.to_csv(out / "exact_groups.csv", index=False)
    LOG.info("exact: %s duplicate groups, %s redundant files", f"{len(grp):,}", f"{len(edges):,}")
    return len(grp), len(edges), grp
