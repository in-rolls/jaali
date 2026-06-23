"""Build a static, offline HTML annotation viewer over a sample of flagged pairs.

Picks a (stratified) random sample of duplicate edges, downloads small
thumbnails for the files involved, and writes a self-contained viewer/ folder.
Open viewer/index.html by double-clicking - no server needed. The annotator
marks each pair True duplicate / Not a duplicate / Unsure with a note;
annotations persist in localStorage and export to annotations.json.

Loads data via a `data.js` global (not fetch) so it works under file://.
"""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from .common import LOG, get_bucket

THUMB_MAX = 320


def _read_edges(out: Path) -> pd.DataFrame:
    frames = []
    for fn in ("exact_edges.csv", "near_edges.csv"):
        p = out / fn
        if p.exists() and p.stat().st_size > 0:
            try:
                df = pd.read_csv(p)
            except pd.errors.EmptyDataError:
                continue
            if not df.empty:
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _sample(edges: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if edges.empty or len(edges) <= n:
        return edges
    # stratify by method so both exact and near are represented
    parts = []
    methods = edges["method"].unique()
    per = max(1, n // len(methods))
    for m in methods:
        sub = edges[edges["method"] == m]
        parts.append(sub.sample(min(per, len(sub)), random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    if len(out) > n:
        out = out.sample(n, random_state=seed).reset_index(drop=True)
    return out


def _safe(name: str) -> str:
    return name.replace("/", "__")


def _download_thumb(blob, dest: Path) -> bool:
    try:
        data = blob.download_as_bytes()
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            rgb = img.convert("RGB")
            rgb.thumbnail((THUMB_MAX, THUMB_MAX))
            rgb.save(dest, "JPEG", quality=85)
        return True
    except Exception as e:  # noqa: BLE001
        LOG.debug("thumb failed for %s: %s", blob.name, e)
        return False


def build_viewer(
    out: Path,
    bucket_name: str,
    project: str | None = None,
    sample_size: int = 300,
    seed: int = 0,
    workers: int = 32,
) -> Path:
    viewer = out / "viewer"
    thumbs = viewer / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)

    edges = _read_edges(out)
    if edges.empty:
        LOG.warning("no edges found - run stage 1/2 first; building empty viewer")
    sample = _sample(edges, sample_size, seed)

    files = sorted(set(sample["file"]) | set(sample["similar_to"])) if not sample.empty else []
    LOG.info("viewer: %s pairs sampled, downloading %s thumbnails", len(sample), len(files))

    bucket = get_bucket(bucket_name, project) if files else None
    thumb_ok: dict[str, str] = {}

    def work(name: str):
        rel = f"thumbs/{_safe(name)}.jpg"
        ok = _download_thumb(bucket.blob(name), viewer / rel)
        return name, (rel if ok else None)

    if files:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for name, rel in ex.map(work, files):
                if rel:
                    thumb_ok[name] = rel

    entries = []
    for i, r in sample.reset_index(drop=True).iterrows():
        entries.append(
            {
                "id": str(i),
                "method": r["method"],
                "file": r["file"],
                "similar_to": r["similar_to"],
                "reason": r["reason"],
                "score": (None if pd.isna(r.get("score")) else int(r["score"])),
                "file_thumb": thumb_ok.get(r["file"]),
                "similar_thumb": thumb_ok.get(r["similar_to"]),
            }
        )

    data = {
        "bucket": bucket_name,
        "total_edges": int(len(edges)),
        "sampled": len(entries),
        "entries": entries,
    }
    (viewer / "data.js").write_text("window.RD_DATA = " + json.dumps(data) + ";\n")
    (viewer / "index.html").write_text(_HTML)
    LOG.info("viewer written -> %s (open index.html)", viewer / "index.html")
    return viewer


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Ration card duplicate review</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; margin: 0; background:#f4f4f6; color:#1a1a1a; }
  header { position:sticky; top:0; background:#fff; border-bottom:1px solid #ddd; padding:12px 20px; z-index:10; }
  header h1 { font-size:16px; margin:0 0 6px; }
  .stats { font-size:13px; color:#555; }
  .stats b { color:#1a1a1a; }
  .filters { margin-top:8px; font-size:13px; }
  .filters label { margin-right:14px; }
  main { padding:16px 20px 80px; max-width:1100px; margin:0 auto; }
  .card { background:#fff; border:1px solid #e2e2e6; border-radius:10px; padding:14px; margin-bottom:14px; }
  .pair { display:flex; gap:18px; align-items:flex-start; }
  .img { flex:1; text-align:center; }
  .img img { max-width:100%; border:1px solid #ccc; background:#fafafa; min-height:60px; }
  .img .cap { font-size:11px; color:#666; word-break:break-all; margin-top:4px; }
  .missing { display:inline-block; padding:30px 10px; color:#a00; font-size:12px; border:1px dashed #c99; }
  .reason { font-size:13px; margin:10px 0; }
  .badge { display:inline-block; font-size:11px; padding:2px 7px; border-radius:10px; color:#fff; margin-right:6px; }
  .badge.exact { background:#b00020; } .badge.near { background:#1565c0; }
  .actions button { font-size:13px; padding:6px 12px; margin-right:8px; border:1px solid #bbb; border-radius:6px; background:#fafafa; cursor:pointer; }
  .actions button.sel-dup { background:#b00020; color:#fff; border-color:#b00020; }
  .actions button.sel-not { background:#2e7d32; color:#fff; border-color:#2e7d32; }
  .actions button.sel-uns { background:#999; color:#fff; border-color:#999; }
  .note { width:100%; margin-top:8px; font-size:13px; padding:6px; box-sizing:border-box; }
  .bar { position:fixed; bottom:0; left:0; right:0; background:#fff; border-top:1px solid #ddd; padding:10px 20px; display:flex; gap:12px; align-items:center; }
  .bar button { font-size:14px; padding:8px 16px; border-radius:6px; border:1px solid #1565c0; background:#1565c0; color:#fff; cursor:pointer; }
  .prog { font-size:13px; color:#555; }
  .hidden { display:none; }
</style>
</head>
<body>
<header>
  <h1>Ration card duplicate review</h1>
  <div class="stats" id="stats"></div>
  <div class="filters">
    <label><input type="checkbox" class="mf" value="exact" checked> exact</label>
    <label><input type="checkbox" class="mf" value="near" checked> near</label>
    <label><input type="checkbox" id="onlyUn"> only un-annotated</label>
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
const D = window.RD_DATA || {entries:[]};
const KEY = "rd_ann_" + (D.bucket||"");
let ANN = JSON.parse(localStorage.getItem(KEY) || "{}");
function save(){ localStorage.setItem(KEY, JSON.stringify(ANN)); render(); }
function setV(id, v){ ANN[id] = Object.assign(ANN[id]||{}, {verdict:v}); save(); }
function setNote(id, t){ ANN[id] = Object.assign(ANN[id]||{}, {note:t}); localStorage.setItem(KEY, JSON.stringify(ANN)); updateProg(); }
function resetAll(){ if(confirm("Clear all annotations?")){ ANN={}; save(); } }
function exportJSON(){
  const rows = D.entries.map(e=>({file:e.file, similar_to:e.similar_to, method:e.method,
    reason:e.reason, verdict:(ANN[e.id]||{}).verdict||null, note:(ANN[e.id]||{}).note||""}));
  const blob = new Blob([JSON.stringify(rows,null,2)], {type:"application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "annotations.json"; a.click();
}
function activeMethods(){ return [...document.querySelectorAll(".mf:checked")].map(c=>c.value); }
function imgHTML(thumb, cap){
  const body = thumb ? `<img src="${thumb}">` : `<span class="missing">thumbnail unavailable</span>`;
  return `<div class="img">${body}<div class="cap">${cap}</div></div>`;
}
function updateProg(){
  const n = D.entries.length, done = Object.values(ANN).filter(a=>a.verdict).length;
  document.getElementById("prog").textContent = `${done} / ${n} annotated`;
}
function render(){
  const methods = activeMethods(), onlyUn = document.getElementById("onlyUn").checked;
  const list = document.getElementById("list"); list.innerHTML = "";
  document.getElementById("stats").innerHTML =
    `<b>${D.sampled}</b> pairs sampled from <b>${D.total_edges}</b> flagged · bucket <b>${D.bucket}</b>`;
  D.entries.filter(e=>methods.includes(e.method))
    .filter(e=> !onlyUn || !(ANN[e.id]||{}).verdict)
    .forEach(e=>{
    const a = ANN[e.id]||{};
    const div = document.createElement("div"); div.className = "card";
    div.innerHTML = `
      <div><span class="badge ${e.method}">${e.method}</span></div>
      <div class="pair">
        ${imgHTML(e.file_thumb, e.file)}
        ${imgHTML(e.similar_thumb, "similar to: " + e.similar_to)}
      </div>
      <div class="reason">${e.reason}</div>
      <div class="actions">
        <button class="${a.verdict==='duplicate'?'sel-dup':''}" onclick="setV('${e.id}','duplicate')">Duplicate</button>
        <button class="${a.verdict==='not'?'sel-not':''}" onclick="setV('${e.id}','not')">Not a duplicate</button>
        <button class="${a.verdict==='unsure'?'sel-uns':''}" onclick="setV('${e.id}','unsure')">Unsure</button>
      </div>
      <input class="note" placeholder="note..." value="${(a.note||'').replace(/"/g,'&quot;')}"
             oninput="setNote('${e.id}', this.value)">
    `;
    list.appendChild(div);
  });
  updateProg();
}
document.querySelectorAll(".mf").forEach(c=>c.addEventListener("change", render));
document.getElementById("onlyUn").addEventListener("change", render);
render();
</script>
</body>
</html>
"""
