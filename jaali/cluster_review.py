"""Cluster review: annotate exact-duplicate clusters, surface the concerning
ones, and build a reproducible weighted-sample HTML viewer for eyeballing.

For exact (byte-identical) duplicates every member of a cluster IS the same
image, so the viewer shows ONE image per cluster plus the card numbers it is
attached to and why it is flagged.

Concern model (heuristic, card number = filename):
  - is_empty       md5 of an empty file / total_bytes == 0  (excluded from viewer)
  - corrupt_tiny   avg bytes < MIN_REAL_BYTES (e.g. the 20-byte "images")
  - large_reuse    >= ALWAYS_MIN copies of one image (e.g. 1,078x a single face)
  - cross_area     members span more than one area prefix (first N digits) -> the
                   same photo on cards from different areas: most suspicious
  - consecutive    a 2-card group with adjacent numbers: likely same household
  - other          a plain 2+ card duplicate

Sampling: every large_reuse cluster is ALWAYS included; the rest are drawn by a
seeded WEIGHTED random sample with weight proportional to copy count, so heavily
duplicated images are far more likely to appear. Same seed -> same sample.
"""

from __future__ import annotations

import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .common import LOG, get_bucket

EMPTY_MD5 = "d41d8cd98f00b204e9800998ecf8427e"
MIN_REAL_BYTES = 100  # below this, an "image" is effectively corrupt/empty
ALWAYS_MIN = 10  # clusters with >= this many copies are always shown
AREA_PREFIX = 6  # leading digits of the card number treated as "area"
THUMB_MAX = 320


def _num(name: str) -> int | None:
    m = re.search(r"(\d+)\.jpg$", name)
    return int(m.group(1)) if m else None


def annotate(groups: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in groups.itertuples(index=False):
        members = r.members.split("; ")
        ids = [Path(m).stem for m in members]
        nums = [_num(m) for m in members]
        areas = {i[:AREA_PREFIX] for i in ids if i.isdigit()}
        avg_bytes = int(r.total_bytes) // int(r.member_count)
        is_empty = (r.md5 == EMPTY_MD5) or (r.total_bytes == 0)
        cross_area = len(areas) > 1
        consecutive = r.member_count == 2 and None not in nums and abs(nums[0] - nums[1]) == 1
        if is_empty:
            cat = "empty"
        elif avg_bytes < MIN_REAL_BYTES:
            cat = "corrupt_tiny"
        elif r.member_count >= ALWAYS_MIN:
            cat = "large_reuse"
        elif cross_area:
            cat = "cross_area"
        elif consecutive:
            cat = "consecutive"
        else:
            cat = "other"
        rows.append(
            {
                "group_id": r.group_id,
                "md5": r.md5,
                "member_count": int(r.member_count),
                "avg_bytes": avg_bytes,
                "n_areas": len(areas),
                "cross_area": cross_area,
                "consecutive": consecutive,
                "is_empty": is_empty,
                "category": cat,
                "rep": members[0],
                "members": r.members,
            }
        )
    return pd.DataFrame(rows)


def weighted_sample(ann: pd.DataFrame, n: int, seed: int, always_min: int) -> pd.DataFrame:
    """Always include clusters with >= always_min copies; weighted-sample the
    rest by copy count. Deterministic for a given seed."""
    pool = ann[~ann["is_empty"]].copy()
    always = pool[pool["member_count"] >= always_min]
    rest = pool[pool["member_count"] < always_min]

    take = max(0, n - len(always))
    if take and len(rest):
        rng = np.random.default_rng(seed)
        w = rest["member_count"].to_numpy(dtype=float)
        w = w / w.sum()
        k = min(take, len(rest))
        idx = rng.choice(len(rest), size=k, replace=False, p=w)
        sampled = rest.iloc[np.sort(idx)]
        out = pd.concat([always, sampled], ignore_index=True)
    else:
        out = always.copy()
    # concern-first ordering: cross-area, then size
    out["concern"] = out["member_count"] * np.where(out["cross_area"], 3, 1)
    return out.sort_values(["concern", "member_count"], ascending=False, ignore_index=True)


def _safe(name: str) -> str:
    return name.replace("/", "__")


def _thumb(blob, dest: Path) -> bool:
    try:
        data = blob.download_as_bytes()
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            rgb = img.convert("RGB")
            rgb.thumbnail((THUMB_MAX, THUMB_MAX))
            rgb.save(dest, "JPEG", quality=85)
        return True
    except Exception as e:  # noqa: BLE001
        LOG.debug("thumb failed %s: %s", blob.name, e)
        return False


def build(
    out: Path,
    bucket_name: str,
    project: str | None = None,
    sample_size: int = 300,
    seed: int = 42,
    always_min: int = ALWAYS_MIN,
    workers: int = 32,
) -> Path:
    groups_csv = out / "exact_groups.csv"
    groups = pd.read_csv(groups_csv)
    ann = annotate(groups)
    ann.to_csv(out / "clusters_annotated.csv", index=False)

    # concerning slices for direct inspection (no sampling)
    real = ann[~ann["is_empty"]]
    cross = real[real["cross_area"]].sort_values("member_count", ascending=False)
    cross.to_csv(out / "concerning_cross_area.csv", index=False)
    nonconsec_pairs = real[(real["member_count"] == 2) & (~real["consecutive"])]
    nonconsec_pairs.to_csv(out / "nonconsecutive_pairs.csv", index=False)
    LOG.info(
        "clusters: %s real | cross-area %s | non-consecutive pairs %s | large(>=%s) %s",
        f"{len(real):,}",
        f"{len(cross):,}",
        f"{len(nonconsec_pairs):,}",
        always_min,
        f"{int((real['member_count'] >= always_min).sum()):,}",
    )

    sample = weighted_sample(ann, sample_size, seed, always_min)
    LOG.info("viewer sample: %s clusters (seed=%s), downloading thumbnails", len(sample), seed)

    viewer = out / "viewer_clusters"
    (viewer / "thumbs").mkdir(parents=True, exist_ok=True)
    bucket = get_bucket(bucket_name, project)

    def work(rep: str):
        rel = f"thumbs/{_safe(rep)}.jpg"
        ok = _thumb(bucket.blob(rep), viewer / rel)
        return rep, (rel if ok else None)

    thumb_ok: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rep, rel in ex.map(work, sample["rep"].tolist()):
            if rel:
                thumb_ok[rep] = rel

    entries = []
    for r in sample.itertuples(index=False):
        members = r.members.split("; ")
        entries.append(
            {
                "group_id": r.group_id,
                "category": r.category,
                "member_count": r.member_count,
                "avg_bytes": r.avg_bytes,
                "n_areas": r.n_areas,
                "cross_area": bool(r.cross_area),
                "consecutive": bool(r.consecutive),
                "thumb": thumb_ok.get(r.rep),
                "rep": r.rep,
                "sample_members": [Path(m).stem for m in members[:12]],
            }
        )

    data = {
        "bucket": bucket_name,
        "seed": seed,
        "sampled": len(entries),
        "total_real_clusters": int(len(real)),
        "entries": entries,
    }
    (viewer / "data.js").write_text("window.RD_DATA = " + json.dumps(data) + ";\n")
    (viewer / "index.html").write_text(_HTML)
    LOG.info("cluster viewer -> %s (open index.html)", viewer / "index.html")
    return viewer


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .common import setup_logging

    ap = argparse.ArgumentParser(
        prog="jaali.cluster_review",
        description="Annotate exact-dup clusters and build a seeded weighted-sample HTML viewer.",
    )
    ap.add_argument("--out", default="out_full", help="dir containing exact_groups.csv")
    ap.add_argument("--bucket", default="ration")
    ap.add_argument("--project", default="sawasdee-189716")
    ap.add_argument(
        "--mode",
        choices=["clusters", "impersonation"],
        default="impersonation",
        help="clusters = all dup clusters; impersonation = Fire-1 ranked by distinct names",
    )
    ap.add_argument("--sample", type=int, default=300, help="clusters in the viewer")
    ap.add_argument("--seed", type=int, default=42, help="reproducible sample seed")
    ap.add_argument(
        "--always-min",
        type=int,
        default=ALWAYS_MIN,
        help="always include clusters with >= this many copies (clusters mode)",
    )
    ap.add_argument(
        "--always-names",
        type=int,
        default=20,
        help="always include clusters with >= this many distinct names (impersonation mode)",
    )
    ap.add_argument("--data", default="data", help="dir with rural_rationcard.csv.gz (for names)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    setup_logging(args.verbose)
    if args.mode == "impersonation":
        build_impersonation(
            Path(args.out),
            args.bucket,
            args.project,
            args.sample,
            args.seed,
            args.always_names,
            args.workers,
            Path(args.data),
        )
    else:
        build(
            Path(args.out),
            args.bucket,
            args.project,
            args.sample,
            args.seed,
            args.always_min,
            args.workers,
        )
    return 0


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Ration card duplicate-cluster review</title>
<style>
 body{font-family:-apple-system,system-ui,sans-serif;margin:0;background:#f4f4f6;color:#1a1a1a}
 header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:12px 20px;z-index:10}
 header h1{font-size:16px;margin:0 0 6px} .stats{font-size:13px;color:#555}
 .filters{margin-top:8px;font-size:13px} .filters label{margin-right:12px}
 main{padding:16px 20px 90px;max-width:1000px;margin:0 auto}
 .card{background:#fff;border:1px solid #e2e2e6;border-radius:10px;padding:14px;margin-bottom:14px;display:flex;gap:16px}
 .imgwrap{flex:0 0 auto;text-align:center}
 .imgwrap img{width:160px;border:1px solid #ccc;background:#fafafa}
 .missing{display:inline-block;width:140px;padding:50px 10px;color:#a00;font-size:12px;border:1px dashed #c99}
 .meta{flex:1}
 .badge{display:inline-block;font-size:11px;padding:2px 7px;border-radius:10px;color:#fff;margin:0 6px 4px 0}
 .b-large{background:#b00020}.b-cross{background:#d35400}.b-corrupt{background:#555}
 .b-consec{background:#1565c0}.b-other{background:#777}
 .count{font-size:22px;font-weight:700} .ids{font-size:12px;color:#444;word-break:break-all;margin-top:6px}
 .actions{margin-top:8px} .actions button{font-size:12px;padding:5px 10px;margin:0 6px 6px 0;border:1px solid #bbb;border-radius:6px;background:#fafafa;cursor:pointer}
 .actions button.sel{background:#2e7d32;color:#fff;border-color:#2e7d32}
 .note{width:100%;margin-top:6px;font-size:13px;padding:6px;box-sizing:border-box}
 .bar{position:fixed;bottom:0;left:0;right:0;background:#fff;border-top:1px solid #ddd;padding:10px 20px;display:flex;gap:12px;align-items:center}
 .bar button{font-size:14px;padding:8px 16px;border-radius:6px;border:1px solid #1565c0;background:#1565c0;color:#fff;cursor:pointer}
 .prog{font-size:13px;color:#555}
</style></head><body>
<header>
 <h1>Ration card duplicate-cluster review</h1>
 <div class="stats" id="stats"></div>
 <div class="filters" id="filters"></div>
</header>
<main id="list"></main>
<div class="bar">
 <span class="prog" id="prog"></span>
 <button onclick="exportJSON()">Export annotations.json</button>
 <button onclick="resetAll()" style="background:#888;border-color:#888">Reset</button>
</div>
<script src="data.js"></script>
<script>
const D=window.RD_DATA||{entries:[]};
const KEY="rd_clusters_"+(D.bucket||"")+"_"+(D.seed||0);
let ANN=JSON.parse(localStorage.getItem(KEY)||"{}");
const LABELS=["real_person","blank","corrupt","suspicious","benign"];
const CATS=["large_reuse","cross_area","corrupt_tiny","consecutive","other"];
let active=new Set(CATS);
function save(){localStorage.setItem(KEY,JSON.stringify(ANN));render();}
function setV(id,v){ANN[id]=Object.assign(ANN[id]||{},{verdict:v});save();}
function setNote(id,t){ANN[id]=Object.assign(ANN[id]||{},{note:t});localStorage.setItem(KEY,JSON.stringify(ANN));updateProg();}
function resetAll(){if(confirm("Clear all annotations?")){ANN={};save();}}
function exportJSON(){
 const rows=D.entries.map(e=>({group_id:e.group_id,category:e.category,member_count:e.member_count,
   rep:e.rep,cross_area:e.cross_area,verdict:(ANN[e.group_id]||{}).verdict||null,note:(ANN[e.group_id]||{}).note||""}));
 const b=new Blob([JSON.stringify(rows,null,2)],{type:"application/json"});
 const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="annotations.json";a.click();
}
function badge(e){
 let h="";
 if(e.category==="large_reuse")h+=`<span class="badge b-large">REUSED ${e.member_count}×</span>`;
 if(e.cross_area)h+=`<span class="badge b-cross">CROSS-AREA (${e.n_areas} areas)</span>`;
 if(e.category==="corrupt_tiny")h+=`<span class="badge b-corrupt">CORRUPT ${e.avg_bytes}B</span>`;
 if(e.consecutive)h+=`<span class="badge b-consec">CONSECUTIVE</span>`;
 if(e.category==="other")h+=`<span class="badge b-other">dup ×${e.member_count}</span>`;
 return h;
}
function updateProg(){const n=D.entries.length,done=Object.values(ANN).filter(a=>a.verdict).length;
 document.getElementById("prog").textContent=`${done} / ${n} annotated`;}
function render(){
 document.getElementById("stats").innerHTML=
  `<b>${D.sampled}</b> clusters sampled (weighted by copy count, seed <b>${D.seed}</b>) from <b>${D.total_real_clusters.toLocaleString()}</b> real duplicate clusters · bucket <b>${D.bucket}</b>`;
 const fil=document.getElementById("filters");if(!fil.dataset.init){
  fil.innerHTML=CATS.map(c=>`<label><input type="checkbox" class="cf" value="${c}" checked> ${c}</label>`).join("");
  fil.querySelectorAll(".cf").forEach(c=>c.addEventListener("change",()=>{active=new Set([...document.querySelectorAll(".cf:checked")].map(x=>x.value));render();}));
  fil.dataset.init="1";}
 const list=document.getElementById("list");list.innerHTML="";
 D.entries.filter(e=>active.has(e.category)).forEach(e=>{
  const a=ANN[e.group_id]||{};
  const img=e.thumb?`<img src="${e.thumb}">`:`<span class="missing">no thumbnail</span>`;
  const div=document.createElement("div");div.className="card";
  div.innerHTML=`
   <div class="imgwrap">${img}<div style="font-size:11px;color:#666">${e.avg_bytes}B</div></div>
   <div class="meta">
     <div>${badge(e)}</div>
     <div class="count">${e.member_count.toLocaleString()} cards share this image</div>
     <div class="ids">on cards: ${e.sample_members.join(", ")}${e.member_count>e.sample_members.length?" …":""}</div>
     <div class="actions">${LABELS.map(l=>`<button class="${a.verdict===l?'sel':''}" onclick="setV('${e.group_id}','${l}')">${l}</button>`).join("")}</div>
     <input class="note" placeholder="note..." value="${(a.note||'').replace(/"/g,'&quot;')}" oninput="setNote('${e.group_id}',this.value)">
   </div>`;
  list.appendChild(div);
 });
 updateProg();
}
render();
</script>
</body></html>
"""


LIKELY_BLANK_BYTES = 1500  # real card photos are ~4-12KB; <~1.5KB tend to be near-blank templates


def _names_for_groups(out: Path, data_dir: Path, group_ids: list[str], cap: int = 30) -> dict:
    """Authoritative distinct applicant names per cluster, straight from the card
    table (avoids the lossy CSV list serialization)."""
    import duckdb

    card_path = data_dir / "rural_rationcard.csv.gz"
    if not card_path.exists():
        return {}
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    con.register("gids", pd.DataFrame({"group_id": group_ids}))
    con.execute(
        """CREATE TABLE mem AS
           SELECT group_id, lpad(replace(regexp_replace(m,'.*/',''),'.jpg',''),12,'0') AS card_id12
           FROM (SELECT group_id, unnest(string_split(members,'; ')) AS m
                 FROM read_csv_auto(?,header=true) WHERE group_id IN (SELECT group_id FROM gids))""",
        [str(out / "exact_groups.csv")],
    )
    con.execute(
        """CREATE TABLE cardn AS
           SELECT lpad(CAST(Ration_Card_Number AS VARCHAR),12,'0') AS card_id12,
                  trim(regexp_replace(CAST(Applicant_Name AS VARCHAR),'\\s+',' ','g')) AS appn
           FROM read_csv_auto(?,header=true,ignore_errors=true)""",
        [str(card_path)],
    )
    rows = con.execute("""SELECT m.group_id AS gid, array_agg(DISTINCT c.appn) AS nms
           FROM mem m JOIN cardn c USING (card_id12)
           GROUP BY m.group_id""").fetchall()
    con.close()
    return {g: [n for n in nms if n][:cap] for g, nms in rows}


def build_impersonation(
    out: Path,
    bucket_name: str,
    project: str | None = None,
    sample_size: int = 300,
    seed: int = 42,
    always_names: int = 20,
    workers: int = 32,
    data_dir: Path = Path("data"),
) -> Path:
    """Fire-1 viewer: one real photo under MANY DISTINCT applicant names.

    Requires fire1_photo_reuse.csv (from jaali.forensics) and
    clusters_annotated.csv (avg_bytes). Ranks/samples by number of distinct
    names (impersonation severity), always including the worst offenders, and
    shows the applicant names + a LIKELY-BLANK flag for low-byte templates.
    """
    f1 = pd.read_csv(out / "fire1_photo_reuse.csv")
    ann = pd.read_csv(out / "clusters_annotated.csv")[["group_id", "avg_bytes"]]
    df = f1.merge(ann, on="group_id", how="left")
    df = df[(df["md5"] != EMPTY_MD5) & (df["n_distinct_names"] > 1)].copy()
    df["likely_blank"] = df["avg_bytes"].fillna(0) < LIKELY_BLANK_BYTES
    LOG.info(
        "impersonation pool: %s clusters (one photo, >1 name); %s look like real photos",
        f"{len(df):,}",
        f"{int((~df['likely_blank']).sum()):,}",
    )

    always = df[df["n_distinct_names"] >= always_names]
    rest = df[df["n_distinct_names"] < always_names]
    take = max(0, sample_size - len(always))
    if take and len(rest):
        rng = np.random.default_rng(seed)
        w = rest["n_distinct_names"].to_numpy(dtype=float)
        w = w / w.sum()
        k = min(take, len(rest))
        idx = rng.choice(len(rest), size=k, replace=False, p=w)
        sample = pd.concat([always, rest.iloc[np.sort(idx)]], ignore_index=True)
    else:
        sample = always.copy()
    # real photos first, then by distinct-name count
    sample = sample.sort_values(
        ["likely_blank", "n_distinct_names", "member_count"],
        ascending=[True, False, False],
        ignore_index=True,
    )
    LOG.info("viewer sample: %s impersonation clusters (seed=%s)", len(sample), seed)

    viewer = out / "viewer_impersonation"
    (viewer / "thumbs").mkdir(parents=True, exist_ok=True)
    bucket = get_bucket(bucket_name, project)

    # the representative card image = first member of the cluster (need exact_groups for member list)
    groups = pd.read_csv(out / "exact_groups.csv")[["group_id", "members"]]
    rep = dict(zip(groups["group_id"], groups["members"].str.split("; ").str[0]))

    def work(gid: str):
        r = rep.get(gid)
        if not r:
            return gid, None
        relp = f"thumbs/{_safe(r)}.jpg"
        ok = _thumb(bucket.blob(r), viewer / relp)
        return gid, (relp if ok else None)

    thumb_ok: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for gid, relp in ex.map(work, sample["group_id"].tolist()):
            if relp:
                thumb_ok[gid] = relp

    names_map = _names_for_groups(out, data_dir, sample["group_id"].tolist())

    entries = []
    for r in sample.itertuples(index=False):
        entries.append(
            {
                "group_id": r.group_id,
                "member_count": int(r.member_count),
                "n_distinct_names": int(r.n_distinct_names),
                "n_distinct_fps": int(r.n_distinct_fps),
                "n_distinct_district": int(r.n_distinct_district),
                "n_subsidised": int(r.n_subsidised),
                "avg_bytes": int(r.avg_bytes) if pd.notna(r.avg_bytes) else 0,
                "likely_blank": bool(r.likely_blank),
                "thumb": thumb_ok.get(r.group_id),
                "sample_names": names_map.get(r.group_id, []),
            }
        )

    data = {
        "bucket": bucket_name,
        "seed": seed,
        "sampled": len(entries),
        "total_impersonation_clusters": int(len(df)),
        "entries": entries,
    }
    (viewer / "data.js").write_text(
        "window.RD_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n"
    )
    (viewer / "index.html").write_text(_HTML_IMP)
    LOG.info("impersonation viewer -> %s (open index.html)", viewer / "index.html")
    return viewer


_HTML_IMP = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Ration card photo-impersonation review</title>
<style>
 body{font-family:-apple-system,system-ui,sans-serif;margin:0;background:#f4f4f6;color:#1a1a1a}
 header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:12px 20px;z-index:10}
 header h1{font-size:16px;margin:0 0 6px} .stats{font-size:13px;color:#555}
 .filters{margin-top:8px;font-size:13px} .filters label{margin-right:12px}
 main{padding:16px 20px 90px;max-width:1000px;margin:0 auto}
 .card{background:#fff;border:1px solid #e2e2e6;border-radius:10px;padding:14px;margin-bottom:14px;display:flex;gap:16px}
 .card.blank{opacity:.6}
 .imgwrap{flex:0 0 auto;text-align:center}
 .imgwrap img{width:150px;border:1px solid #ccc;background:#fafafa}
 .missing{display:inline-block;width:130px;padding:46px 10px;color:#a00;font-size:12px;border:1px dashed #c99}
 .meta{flex:1}
 .badge{display:inline-block;font-size:11px;padding:2px 7px;border-radius:10px;color:#fff;margin:0 6px 4px 0}
 .b-imp{background:#b00020}.b-shop{background:#d35400}.b-sub{background:#6a1b9a}.b-blank{background:#888}
 .count{font-size:20px;font-weight:700;margin:4px 0}
 .names{font-size:13px;color:#222;margin-top:6px}
 .names .lbl{color:#666;font-size:12px;margin-bottom:3px}
 .nlist{max-height:150px;overflow:auto;border:1px solid #eee;border-radius:6px;padding:6px 8px;background:#fcfcfd}
 .nlist div{padding:2px 0;border-bottom:1px solid #f1f1f1} .nlist .n{color:#999;margin-right:8px}
 .actions{margin-top:8px} .actions button{font-size:12px;padding:5px 10px;margin:0 6px 6px 0;border:1px solid #bbb;border-radius:6px;background:#fafafa;cursor:pointer}
 .actions button.sel{background:#2e7d32;color:#fff;border-color:#2e7d32}
 .note{width:100%;margin-top:6px;font-size:13px;padding:6px;box-sizing:border-box}
 .bar{position:fixed;bottom:0;left:0;right:0;background:#fff;border-top:1px solid #ddd;padding:10px 20px;display:flex;gap:12px;align-items:center}
 .bar button{font-size:14px;padding:8px 16px;border-radius:6px;border:1px solid #1565c0;background:#1565c0;color:#fff;cursor:pointer}
 .prog{font-size:13px;color:#555}
</style></head><body>
<header>
 <h1>Photo-impersonation review — one photo, many names</h1>
 <div class="stats" id="stats"></div>
 <div class="filters">
   <label><input type="checkbox" id="hideBlank"> hide likely-blank templates</label>
   <label><input type="checkbox" id="subOnly"> subsidised (BPL/AAY) only</label>
 </div>
</header>
<main id="list"></main>
<div class="bar">
 <span class="prog" id="prog"></span>
 <button onclick="exportJSON()">Export annotations.json</button>
 <button onclick="resetAll()" style="background:#888;border-color:#888">Reset</button>
</div>
<script src="data.js"></script>
<script>
const D=window.RD_DATA||{entries:[]};
const KEY="rd_imp_"+(D.bucket||"")+"_"+(D.seed||0);
let ANN=JSON.parse(localStorage.getItem(KEY)||"{}");
const LABELS=["impersonation","blank_template","same_person","benign","unsure"];
function save(){localStorage.setItem(KEY,JSON.stringify(ANN));render();}
function setV(id,v){ANN[id]=Object.assign(ANN[id]||{},{verdict:v});save();}
function setNote(id,t){ANN[id]=Object.assign(ANN[id]||{},{note:t});localStorage.setItem(KEY,JSON.stringify(ANN));updateProg();}
function resetAll(){if(confirm("Clear all annotations?")){ANN={};save();}}
function exportJSON(){
 const rows=D.entries.map(e=>({group_id:e.group_id,member_count:e.member_count,n_distinct_names:e.n_distinct_names,
   n_distinct_fps:e.n_distinct_fps,n_subsidised:e.n_subsidised,likely_blank:e.likely_blank,
   verdict:(ANN[e.group_id]||{}).verdict||null,note:(ANN[e.group_id]||{}).note||""}));
 const b=new Blob([JSON.stringify(rows,null,2)],{type:"application/json"});
 const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="annotations.json";a.click();
}
function updateProg(){const n=D.entries.length,done=Object.values(ANN).filter(a=>a.verdict).length;
 document.getElementById("prog").textContent=`${done} / ${n} reviewed`;}
function render(){
 const hideBlank=document.getElementById("hideBlank").checked, subOnly=document.getElementById("subOnly").checked;
 document.getElementById("stats").innerHTML=
  `<b>${D.sampled}</b> clusters sampled (weighted by #distinct names, seed <b>${D.seed}</b>) from <b>${D.total_impersonation_clusters.toLocaleString()}</b> impersonation clusters · bucket <b>${D.bucket}</b>`;
 const list=document.getElementById("list");list.innerHTML="";
 D.entries.filter(e=>!(hideBlank&&e.likely_blank)).filter(e=>!(subOnly&&e.n_subsidised===0)).forEach(e=>{
  const a=ANN[e.group_id]||{};
  const img=e.thumb?`<img src="${e.thumb}">`:`<span class="missing">no thumbnail</span>`;
  let badges=`<span class="badge b-imp">${e.n_distinct_names} DISTINCT NAMES</span>`;
  if(e.n_distinct_fps>1)badges+=`<span class="badge b-shop">${e.n_distinct_fps} shops · ${e.n_distinct_district} distr</span>`;
  if(e.n_subsidised>0)badges+=`<span class="badge b-sub">${e.n_subsidised} subsidised</span>`;
  if(e.likely_blank)badges+=`<span class="badge b-blank">LIKELY BLANK ${e.avg_bytes}B</span>`;
  const div=document.createElement("div");div.className="card"+(e.likely_blank?" blank":"");
  div.innerHTML=`
   <div class="imgwrap">${img}<div style="font-size:11px;color:#666">${e.avg_bytes}B</div></div>
   <div class="meta">
     <div>${badges}</div>
     <div class="count">${e.member_count.toLocaleString()} cards share this one photo</div>
     <div class="names"><div class="lbl">registered under ${e.n_distinct_names} distinct names${e.n_distinct_names>e.sample_names.length?` (showing ${e.sample_names.length})`:""}:</div>
       <div class="nlist">${e.sample_names.map((x,i)=>`<div><span class="n">${i+1}.</span>${x}</div>`).join("")}</div></div>
     <div class="actions">${LABELS.map(l=>`<button class="${a.verdict===l?'sel':''}" onclick="setV('${e.group_id}','${l}')">${l}</button>`).join("")}</div>
     <input class="note" placeholder="note..." value="${(a.note||'').replace(/"/g,'&quot;')}" oninput="setNote('${e.group_id}',this.value)">
   </div>`;
  list.appendChild(div);
 });
 updateProg();
}
document.getElementById("hideBlank").addEventListener("change",render);
document.getElementById("subOnly").addEventListener("change",render);
render();
</script>
</body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
