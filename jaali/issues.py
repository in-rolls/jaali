"""Data-quality issues report (DuckDB aggregations over the manifest parquet).

Surfaces problems worth a human's attention, separate from clean duplicate
pairs: zero-byte / non-jpeg files, anomalous filenames (the filename is the
ration card number, so a malformed one is suspicious), unreadable images (from
the perceptual stage, sample runs), and suspiciously large duplicate clusters.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .common import LOG

LARGE_CLUSTER = 10


def build_issues(
    out: Path,
    parquet_path: Path,
    hashes: pd.DataFrame | None = None,
    exact_groups: pd.DataFrame | None = None,
    near_groups: pd.DataFrame | None = None,
) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    p = [str(parquet_path)]

    modal_len = con.execute(
        """SELECT length(card_id) AS l FROM read_parquet(?)
           GROUP BY l ORDER BY count(*) DESC LIMIT 1""",
        p,
    ).fetchone()[0]

    zero = con.execute(
        """SELECT name AS file, 'zero_byte' AS issue, 'size=0' AS detail
           FROM read_parquet(?) WHERE size IS NULL OR size = 0""",
        p,
    ).fetchdf()

    nonjpeg = con.execute(
        """SELECT name AS file, 'non_jpeg_content_type' AS issue, content_type AS detail
           FROM read_parquet(?)
           WHERE content_type IS NOT NULL
             AND lower(content_type) NOT LIKE '%jpeg%'
             AND lower(content_type) NOT LIKE '%jpg%'""",
        p,
    ).fetchdf()

    nonnum = con.execute(
        """SELECT name AS file, 'non_numeric_filename' AS issue, card_id AS detail
           FROM read_parquet(?) WHERE NOT regexp_matches(card_id, '^[0-9]+$')""",
        p,
    ).fetchdf()

    badlen = con.execute(
        """SELECT name AS file, 'unusual_filename_length' AS issue,
                  'len=' || length(card_id) || ' (typical=' || ? || ')' AS detail
           FROM read_parquet(?)
           WHERE regexp_matches(card_id, '^[0-9]+$') AND length(card_id) <> ?""",
        [modal_len, str(parquet_path), modal_len],
    ).fetchdf()
    con.close()

    frames = [zero, nonjpeg, nonnum, badlen]

    if hashes is not None and not hashes.empty:
        unreadable = hashes[hashes["error"].notna()][["name", "error"]].rename(
            columns={"name": "file", "error": "detail"}
        )
        unreadable["issue"] = "unreadable_image"
        frames.append(unreadable[["file", "issue", "detail"]])

    for label, groups in (("exact", exact_groups), ("near", near_groups)):
        if groups is None or groups.empty:
            continue
        big = groups[groups["member_count"] >= LARGE_CLUSTER]
        for _, g in big.iterrows():
            frames.append(
                pd.DataFrame(
                    [
                        {
                            "file": g["group_id"],
                            "issue": f"large_{label}_cluster",
                            "detail": f"{g['member_count']} files share one image "
                            f"(e.g. {g['members'].split('; ')[0]})",
                        }
                    ]
                )
            )

    df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["file", "issue", "detail"])
    )
    df = df[["file", "issue", "detail"]]
    df.to_csv(out / "issues.csv", index=False)
    if not df.empty:
        LOG.info("issues: %s rows -> %s", f"{len(df):,}", out / "issues.csv")
        for issue, n in df["issue"].value_counts().items():
            LOG.info("  %s: %s", issue, f"{n:,}")
    else:
        LOG.info("issues: none found")
    return df
