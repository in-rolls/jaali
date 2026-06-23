"""jaali: find duplicate and suspicious ration card images in a GCS bucket.

Phase 1 stages:
    0  manifest   - list objects + metadata (no downloads)
    1  exact      - byte-identical duplicates via stored MD5 (no downloads)
    2  near       - perceptual-hash near-duplicates (downloads pixels)
    issues        - data-quality problems
    viewer        - static HTML annotation viewer over a sample of flagged items
    report        - summary.md

Everything is keyed off the manifest and cached, so reruns never redo work.
"""

__version__ = "0.1.0"
