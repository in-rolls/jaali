"""Command-line entry point for the jaali Phase-1 pipeline.

Examples:
    # cheap stages first, just see what byte-identical re-uploads exist
    python -m jaali --stages 0,1

    # full phase 1 on a small sample to sanity-check before scaling
    python -m jaali --stages all --max-images 500

    # estimate cost without doing anything
    python -m jaali --dry-run
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from .common import LOG, out_dir, setup_logging

# GCS Standard pricing (US), approximate - verify against current pricing page.
PRICE_CLASS_A_PER_1K = 0.005  # list/insert
PRICE_CLASS_B_PER_1K = 0.0004  # get/download
PRICE_EGRESS_PER_GB = 0.12  # worst-case internet egress; $0 if run in-region
AVG_IMG_BYTES = 6500

ALL_STAGES = ["0", "1", "2", "issues", "viewer", "report"]


def parse_stages(s: str) -> list[str]:
    if s.strip().lower() == "all":
        return ALL_STAGES
    return [x.strip() for x in s.split(",") if x.strip()]


def estimate_cost(n: int) -> dict:
    list_ops = math.ceil(n / 1000)
    get_ops = n
    egress_gb = n * AVG_IMG_BYTES / 1e9
    list_cost = list_ops / 1000 * PRICE_CLASS_A_PER_1K
    get_cost = get_ops / 1000 * PRICE_CLASS_B_PER_1K
    egress_cost = egress_gb * PRICE_EGRESS_PER_GB
    return {
        "images": f"{n:,}",
        "stage0_1 (list ops)": f"${list_cost:,.4f}",
        "stage2 (get ops)": f"${get_cost:,.4f}",
        "stage2 egress (internet)": f"${egress_cost:,.2f}  (=$0 if run in-region)",
        "phase1 total (in-region)": f"${list_cost + get_cost:,.2f}",
        "phase1 total (laptop/internet)": f"${list_cost + get_cost + egress_cost:,.2f}",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="jaali", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bucket", default="ration")
    ap.add_argument("--prefix", default="rural/jpg/")
    ap.add_argument("--project", default=None)
    ap.add_argument("--out", default="out")
    ap.add_argument(
        "--stages", default="all", help='comma list of 0,1,2,issues,viewer,report or "all"'
    )
    ap.add_argument("--max-images", type=int, default=None, help="cap objects (testing/scoping)")
    ap.add_argument("--sample", type=int, default=300, help="pairs to put in the HTML viewer")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--dhash-max", type=int, default=6)
    ap.add_argument("--phash-max", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print cost estimate and exit")
    ap.add_argument(
        "--budget",
        type=float,
        default=None,
        help="abort stage 2 if estimated internet egress+ops exceeds this $",
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    setup_logging(args.verbose)
    out = out_dir(args.out)
    stages = parse_stages(args.stages)

    import duckdb
    import pandas as pd

    from .manifest import manifest_path

    def _count(pq: Path) -> int:
        return (
            duckdb.connect()
            .execute("SELECT count(*) FROM read_parquet(?)", [str(pq)])
            .fetchone()[0]
        )

    # ---- dry run / budget gate ----
    if args.dry_run:
        try:
            total = _count(manifest_path(out))
            n = total if args.max_images is None else min(args.max_images, total)
            LOG.info("using existing manifest for estimate")
        except FileNotFoundError:
            n = args.max_images or 0
            if n == 0:
                LOG.info(
                    "No manifest yet. Run stage 0 first (cheap), or pass --max-images to estimate."
                )
                LOG.info(
                    "Per-image rates: list $%.5f/1k, get $%.5f/1k, egress $%.2f/GB @ %d B/img",
                    PRICE_CLASS_A_PER_1K,
                    PRICE_CLASS_B_PER_1K,
                    PRICE_EGRESS_PER_GB,
                    AVG_IMG_BYTES,
                )
                return 0
        for k, v in estimate_cost(n).items():
            LOG.info("  %-32s %s", k, v)
        return 0

    hashes = None
    exact_g = near_g = None

    # ---- stage 0 ----
    if "0" in stages:
        from .manifest import build_manifest

        build_manifest(args.bucket, args.prefix, out, args.project, args.max_images)
    pq = manifest_path(out)  # raises clearly if stage 0 was skipped and none cached
    n_total = _count(pq)

    # ---- stage 1 ----
    if "1" in stages:
        from .exact import find_exact

        _, _, exact_g = find_exact(pq, out)

    # ---- stage 2 (perceptual; sample-scale - loads manifest into memory) ----
    if "2" in stages:
        est = (
            n_total * AVG_IMG_BYTES / 1e9 * PRICE_EGRESS_PER_GB
            + n_total / 1000 * PRICE_CLASS_B_PER_1K
        )
        if args.budget is not None and est > args.budget:
            LOG.error(
                "estimated stage-2 cost $%.2f exceeds --budget $%.2f; aborting", est, args.budget
            )
            return 2
        from .perceptual import cluster_near, compute_hashes

        manifest = pd.read_parquet(pq)
        hashes = compute_hashes(manifest, out, args.bucket, args.project, args.workers)
        exclude = set(manifest["md5"].dropna())
        cluster_near(hashes, out, args.dhash_max, args.phash_max, exclude, manifest)

    def _csv(name):
        p = out / name
        if p.exists() and p.stat().st_size > 0:
            try:
                return pd.read_csv(p)
            except pd.errors.EmptyDataError:
                return pd.DataFrame()
        return pd.DataFrame()

    if exact_g is None:
        exact_g = _csv("exact_groups.csv")
    if near_g is None:
        near_g = _csv("near_groups.csv")
    if hashes is None and (out / "phashes.parquet").exists():
        hashes = pd.read_parquet(out / "phashes.parquet")

    # ---- issues ----
    if "issues" in stages:
        from .issues import build_issues

        build_issues(out, pq, hashes, exact_g, near_g)

    # ---- viewer ----
    if "viewer" in stages:
        from .viewer import build_viewer

        build_viewer(out, args.bucket, args.project, args.sample, args.seed, args.workers)

    # ---- report ----
    if "report" in stages:
        from .report import write_summary

        write_summary(out, cost=estimate_cost(n_total))

    LOG.info("done. outputs in %s/", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
