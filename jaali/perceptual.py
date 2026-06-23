"""Stage 2 - near-duplicate detection via perceptual hashing.

Downloads pixels (cheap: ~6 KB/image), computes dhash + phash, caches them, then
finds visually-similar pairs within a Hamming-distance threshold using a BK-tree
(so it does not need O(n^2) comparisons). Emits edge-level rows (each flagged
file points at a similar file with a reason) and group-level clusters.
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import imagehash
import pandas as pd
import pybktree
from PIL import Image

from .common import LOG, card_id_from_name, get_bucket

HASH_SIZE = 16  # 16x16 = 256-bit hashes (finer than the default 8)


# ---------- hashing ----------


def _hash_one(blob) -> dict:
    rec = {
        "name": blob.name,
        "card_id": card_id_from_name(blob.name),
        "dhash": None,
        "phash": None,
        "width": None,
        "height": None,
        "error": None,
    }
    try:
        data = blob.download_as_bytes()
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            rec["width"], rec["height"] = img.size
            rgb = img.convert("RGB")
        rec["dhash"] = str(imagehash.dhash(rgb, hash_size=HASH_SIZE))
        rec["phash"] = str(imagehash.phash(rgb, hash_size=HASH_SIZE))
    except Exception as e:  # corrupt / unreadable / not an image
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def compute_hashes(
    df: pd.DataFrame,
    out: Path,
    bucket_name: str,
    project: str | None = None,
    workers: int = 32,
) -> pd.DataFrame:
    """Download + hash every object in df, caching to phashes.parquet.

    Resumable: already-hashed names are skipped on rerun.
    """
    cache = out / "phashes.parquet"
    done: set[str] = set()
    existing = None
    if cache.exists():
        existing = pd.read_parquet(cache)
        done = set(existing["name"])
        LOG.info("resuming: %s already hashed", f"{len(done):,}")

    todo = [n for n in df["name"].tolist() if n not in done]
    if not todo:
        LOG.info("all %s objects already hashed", f"{len(df):,}")
        return existing if existing is not None else pd.read_parquet(cache)

    bucket = get_bucket(bucket_name, project)
    records: list[dict] = []
    LOG.info("hashing %s images with %s workers...", f"{len(todo):,}", workers)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_hash_one, bucket.blob(n)): n for n in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            records.append(fut.result())
            if i % 10_000 == 0:
                LOG.info("hashed %s/%s", f"{i:,}", f"{len(todo):,}")

    new = pd.DataFrame(records)
    combined = pd.concat([existing, new], ignore_index=True) if existing is not None else new
    combined.to_parquet(cache, index=False)
    n_err = int(combined["error"].notna().sum())
    LOG.info("hashes cached -> %s (%s errors)", cache, f"{n_err:,}")
    return combined


# ---------- clustering ----------


def _popcount_distance(a: tuple[int, str], b: tuple[int, str]) -> int:
    """Hamming distance between two (hash_int, name) items."""
    return bin(a[0] ^ b[0]).count("1")


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _build_tree(items: list[tuple[int, str]]) -> pybktree.BKTree:
    tree = pybktree.BKTree(_popcount_distance)
    for it in items:
        tree.add(it)
    return tree


def cluster_near(
    hashes: pd.DataFrame,
    out: Path,
    dhash_max: int = 6,
    phash_max: int = 8,
    exclude_md5: set[str] | None = None,
    manifest: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find near-duplicate pairs.

    A pair is a near-duplicate if dhash distance <= dhash_max OR phash distance
    <= phash_max. exclude: nothing here (exact dupes are a strict subset and are
    reported separately; we annotate overlap in the report).
    """
    ok = hashes[hashes["error"].isna() & hashes["dhash"].notna()].copy()
    LOG.info(
        "clustering %s hashed images (dhash<=%s or phash<=%s)", f"{len(ok):,}", dhash_max, phash_max
    )

    names = ok["name"].tolist()
    dhash_items = [(int(h, 16), n) for h, n in zip(ok["dhash"], names)]
    phash_items = [(int(h, 16), n) for h, n in zip(ok["phash"], names)]
    dmap = dict(zip(names, dhash_items))
    pmap = dict(zip(names, phash_items))

    dtree = _build_tree(dhash_items)
    ptree = _build_tree(phash_items)

    uf = _UnionFind()
    # pair_key -> (best_dhash, best_phash)
    pairs: dict[tuple[str, str], tuple[int, int]] = {}

    for name in names:
        neigh: dict[str, list[int | None]] = {}
        for dist, (_, other) in dtree.find(dmap[name], dhash_max):
            if other != name:
                neigh.setdefault(other, [None, None])[0] = dist
        for dist, (_, other) in ptree.find(pmap[name], phash_max):
            if other != name:
                neigh.setdefault(other, [None, None])[1] = dist
        for other, (dd, pp) in neigh.items():
            key = (name, other) if name < other else (other, name)
            dd_v = dd if dd is not None else _popcount_distance(dmap[name], dmap[other])
            pp_v = pp if pp is not None else _popcount_distance(pmap[name], pmap[other])
            prev = pairs.get(key)
            if prev is None or (dd_v + pp_v) < (prev[0] + prev[1]):
                pairs[key] = (dd_v, pp_v)
            uf.union(name, other)

    # group membership
    comp: dict[str, list[str]] = {}
    for name in names:
        if name in uf.parent:
            comp.setdefault(uf.find(name), []).append(name)
    comp = {r: m for r, m in comp.items() if len(m) > 1}

    md5_by_name = {}
    if manifest is not None:
        md5_by_name = dict(zip(manifest["name"], manifest["md5"]))

    # edges
    edge_rows = []
    root_to_gid = {r: f"near_{i+1}" for i, r in enumerate(sorted(comp))}
    for (a, b), (dd, pp) in sorted(pairs.items()):
        gid = root_to_gid.get(uf.find(a), "near_?")
        exact = (
            exclude_md5 is not None
            and md5_by_name.get(a) == md5_by_name.get(b)
            and md5_by_name.get(a) is not None
        )
        edge_rows.append(
            {
                "group_id": gid,
                "method": "near",
                "file": a,
                "similar_to": b,
                "dhash_dist": dd,
                "phash_dist": pp,
                "score": min(dd, pp),
                "also_exact": exact,
                "reason": f"perceptual near-duplicate of {Path(b).name} "
                f"(dhash={dd}, phash={pp})" + (" [also byte-identical]" if exact else ""),
            }
        )

    group_rows = []
    for r, members in sorted(comp.items(), key=lambda kv: -len(kv[1])):
        members = sorted(members)
        group_rows.append(
            {
                "group_id": root_to_gid[r],
                "member_count": len(members),
                "members": "; ".join(members),
            }
        )

    edges = pd.DataFrame(edge_rows)
    groups = pd.DataFrame(group_rows)
    edges.to_csv(out / "near_edges.csv", index=False)
    groups.to_csv(out / "near_groups.csv", index=False)
    LOG.info("near: %s groups, %s pairs", f"{len(groups):,}", f"{len(edges):,}")
    return edges, groups
