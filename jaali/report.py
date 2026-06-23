"""Write out/summary.md - a human-readable roll-up of every stage."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .common import LOG


def _read(out: Path, name: str) -> pd.DataFrame:
    p = out / name
    if p.exists() and p.stat().st_size > 0:
        try:
            return pd.read_csv(p)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    return pd.DataFrame()


def _manifest_count(out: Path) -> int:
    p = out / "manifest.parquet"
    if not p.exists():
        return 0
    return duckdb.connect().execute("SELECT count(*) FROM read_parquet(?)", [str(p)]).fetchone()[0]


def write_summary(out: Path, cost: dict | None = None) -> Path:
    n_manifest = _manifest_count(out)
    hashes = (
        pd.read_parquet(out / "phashes.parquet")
        if (out / "phashes.parquet").exists()
        else pd.DataFrame()
    )
    ex_e, ex_g = _read(out, "exact_edges.csv"), _read(out, "exact_groups.csv")
    nr_e, nr_g = _read(out, "near_edges.csv"), _read(out, "near_groups.csv")
    issues = _read(out, "issues.csv")

    L = []
    L.append("# Ration card duplicate report\n")
    L.append(f"- Total objects in manifest: **{n_manifest:,}**")
    if not hashes.empty:
        n_err = int(hashes["error"].notna().sum())
        L.append(f"- Images hashed: **{len(hashes):,}** ({n_err:,} unreadable)")
    L.append("")

    L.append("## Exact (byte-identical) duplicates")
    L.append(f"- Duplicate groups: **{len(ex_g):,}**")
    L.append(f"- Redundant files (could be removed, keeping 1 per group): **{len(ex_e):,}**")
    if not ex_g.empty:
        top = ex_g.sort_values("member_count", ascending=False).head(5)
        L.append("- Largest groups:")
        for _, r in top.iterrows():
            L.append(f"  - {r['member_count']} files share MD5 `{str(r['md5'])[:12]}…`")
    L.append("")

    L.append("## Near-duplicates (perceptual)")
    L.append(f"- Near-duplicate groups: **{len(nr_g):,}**")
    L.append(f"- Near-duplicate pairs: **{len(nr_e):,}**")
    if not nr_e.empty and "also_exact" in nr_e:
        overlap = int(nr_e["also_exact"].sum())
        L.append(f"- Of those pairs, **{overlap:,}** are also byte-identical (exact ⊂ near)")
    if not nr_g.empty:
        top = nr_g.sort_values("member_count", ascending=False).head(5)
        L.append("- Largest groups:")
        for _, r in top.iterrows():
            L.append(f"  - {r['member_count']} visually-identical files ({r['group_id']})")
    L.append("")

    L.append("## Issues")
    if issues.empty:
        L.append("- None found.")
    else:
        for issue, n in issues["issue"].value_counts().items():
            L.append(f"- {issue}: **{n:,}**")
    L.append("")

    if cost:
        L.append("## Cost (this run)")
        for k, v in cost.items():
            L.append(f"- {k}: {v}")
        L.append("")

    L.append("## Review")
    L.append("- Open `viewer/index.html` to manually annotate a sample of flagged pairs.")
    L.append("- Edge CSVs (`*_edges.csv`) list every flagged file, what it is similar to, and why.")

    path = out / "summary.md"
    path.write_text("\n".join(L) + "\n")
    LOG.info("summary -> %s", path)
    return path
