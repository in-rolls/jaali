"""Forensic enrichment + detector suite over Rajasthan PDS card metadata
(Dataverse FIFZEX), joined to the duplicate-photo clusters from image dedup.

Detectors ("fires"):
  1. photo_reuse   one byte-identical photo (MD5) shared by many cards, enriched
                   with card type / names / shops / geography. Strongest when one
                   photo spans MANY DISTINCT names and shops on subsidised cards.
  2. dup_identity  the same person (Applicant_Name + Father_Name) on >1 card
                   within the same village - duplicate-beneficiary enrolment.
  3. cross signal  cards that trip BOTH (a photo cluster AND a duplicate identity).

Data facts that shaped this:
  - Card_Type codes: APL (above poverty line) vs subsidised BPL/SB/AN/AP/AS/LS.
  - Mobile_Number is only "Available/Not Available" (no real number) -> not usable.
  - Photo_Path is just ./html/rural/<own card>.jpg -> 1:1 with the card, so it
    carries no independent photo-reuse signal; MD5 bytes are the truth.

Join key: image filename = Ration_Card_Number zero-padded to 12 digits.
All heavy work is DuckDB over the gzipped CSVs - memory-safe on a laptop.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .common import LOG

RC = "rural_rationcard.csv.gz"
# normalise a Devanagari name: trim + collapse internal whitespace
_NORM = "trim(regexp_replace({c}, '\\s+', ' ', 'g'))"


def run(out: Path, data_dir: Path) -> dict:
    groups_csv = out / "exact_groups.csv"
    card_path = data_dir / RC
    if not card_path.exists():
        raise FileNotFoundError(card_path)

    con = duckdb.connect()
    con.execute("PRAGMA threads=4")

    # ---- base card table (16M rows), normalised ----
    con.execute(
        f"""
        CREATE TABLE cards AS
        SELECT lpad(CAST(Ration_Card_Number AS VARCHAR), 12, '0') AS card_id12,
               upper(trim(CAST(Card_Type AS VARCHAR)))            AS card_type,
               (upper(trim(CAST(Card_Type AS VARCHAR))) NOT IN ('APL'))
                                                                  AS subsidised,
               {_NORM.format(c='CAST(Applicant_Name AS VARCHAR)')} AS applicant,
               {_NORM.format(c='CAST(Father_Name AS VARCHAR)')}    AS father,
               CAST(FPS_Code AS VARCHAR)      AS fps,
               CAST(Village_Code AS VARCHAR)  AS village,
               CAST(District_Code AS VARCHAR) AS district
        FROM read_csv_auto(?, header=true, ignore_errors=true)
        WHERE Ration_Card_Number IS NOT NULL
        """,
        [str(card_path)],
    )
    n_cards = con.execute("SELECT count(*) FROM cards").fetchone()[0]

    # ---- explode photo clusters -> (group_id, card_id12) ----
    con.execute(
        """
        CREATE TABLE members AS
        SELECT group_id, md5, member_count,
               lpad(replace(regexp_replace(m, '.*/', ''), '.jpg', ''), 12, '0') AS card_id12
        FROM (
            SELECT group_id, md5, member_count,
                   unnest(string_split(members, '; ')) AS m
            FROM read_csv_auto(?, header=true)
        )
        """,
        [str(groups_csv)],
    )

    # ===== Fire 1: photo reuse, enriched =====
    photo = con.execute("""
        WITH j AS (
            SELECT m.group_id, m.md5, m.member_count, m.card_id12,
                   c.card_type, c.subsidised, c.applicant, c.father, c.fps, c.village, c.district
            FROM members m LEFT JOIN cards c USING (card_id12)
        )
        SELECT group_id, any_value(md5) md5, any_value(member_count) member_count,
               count(card_type) matched_cards,
               count(DISTINCT applicant) n_distinct_names,
               count(DISTINCT father)    n_distinct_fathers,
               count(DISTINCT fps)       n_distinct_fps,
               count(DISTINCT village)   n_distinct_village,
               count(DISTINCT district)  n_distinct_district,
               sum(CASE WHEN subsidised THEN 1 ELSE 0 END) n_subsidised,
               list(DISTINCT card_type)  card_types,
               list(DISTINCT applicant)[1:6] sample_names
        FROM j GROUP BY group_id
        """).fetchdf()
    photo["flag_many_names"] = photo["n_distinct_names"] > 1
    photo["flag_multi_shop"] = photo["n_distinct_fps"] > 1
    photo["flag_subsidised"] = photo["n_subsidised"] > 0
    photo["suspicion"] = (
        photo["n_distinct_names"].clip(lower=1)
        * photo["n_distinct_fps"].clip(lower=1)
        * (1 + photo["flag_subsidised"].astype(int))
    )
    photo = photo.sort_values(["suspicion", "member_count"], ascending=False, ignore_index=True)
    photo.to_csv(out / "fire1_photo_reuse.csv", index=False)

    # ===== Fire 2: duplicate identity (same name+father+village, >1 card) =====
    dupid = con.execute("""
        SELECT applicant, father, village,
               count(*)                 n_cards,
               count(DISTINCT fps)       n_fps,
               sum(CASE WHEN subsidised THEN 1 ELSE 0 END) n_subsidised,
               list(DISTINCT card_type)  card_types,
               list(card_id12)[1:8]      sample_cards
        FROM cards
        WHERE applicant IS NOT NULL AND applicant <> '' AND applicant <> '-'
          AND father IS NOT NULL AND father <> '' AND father <> '-'
        GROUP BY applicant, father, village
        HAVING count(*) > 1
        ORDER BY n_cards DESC
        """).fetchdf()
    dupid.to_csv(out / "fire2_duplicate_identity.csv", index=False)

    # ===== Fire 3: cards tripping BOTH a photo cluster and a duplicate identity =====
    con.execute("""
        CREATE TABLE dupid_cards AS
        SELECT c.card_id12
        FROM cards c
        JOIN (
            SELECT applicant, father, village
            FROM cards
            WHERE applicant NOT IN ('','-') AND father NOT IN ('','-')
            GROUP BY applicant, father, village HAVING count(*) > 1
        ) d ON c.applicant=d.applicant AND c.father=d.father AND c.village=d.village
        """)
    both = con.execute(
        "SELECT count(DISTINCT card_id12) FROM members "
        "WHERE card_id12 IN (SELECT card_id12 FROM dupid_cards)"
    ).fetchone()[0]
    con.close()

    summary = {
        "pds_cards_total": int(n_cards),
        "photo_clusters": int(len(photo)),
        "photo_dup_cards_matched": int(photo["matched_cards"].sum()),
        "photo_clusters_many_names": int(photo["flag_many_names"].sum()),
        "photo_clusters_multi_shop": int(photo["flag_multi_shop"].sum()),
        "photo_dup_cards_subsidised": int(photo["n_subsidised"].sum()),
        "dup_identity_groups": int(len(dupid)),
        "dup_identity_cards": int(dupid["n_cards"].sum()),
        "dup_identity_subsidised_cards": int(dupid["n_subsidised"].sum()),
        "cards_in_both_photo_and_identity": int(both),
    }
    LOG.info("FORENSIC SUMMARY")
    for k, v in summary.items():
        LOG.info("  %-34s %s", k, f"{v:,}")
    pd.Series(summary).to_csv(out / "forensic_summary.csv")
    LOG.info("outputs: fire1_photo_reuse.csv, fire2_duplicate_identity.csv, forensic_summary.csv")
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .common import setup_logging

    ap = argparse.ArgumentParser(
        prog="jaali.forensics", description="Forensic detector suite over PDS card metadata."
    )
    ap.add_argument("--out", default="out_full")
    ap.add_argument("--data", default="data")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    setup_logging(args.verbose)
    run(Path(args.out), Path(args.data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
