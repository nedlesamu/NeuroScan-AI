"""
Build a self-contained interactive HTML report (results/NeuroScan_results.html) summarizing all 16 pooled model
workbooks and 3 summary workbooks (aggregates only; no single-person rows or NACC IDs).
USAGE: .venv/bin/python code/pooled/make_results_html.py
"""
import json
import os
import re

import numpy as np
import openpyxl

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(PROJECT, "results")
# Optional: an earlier NeuroScan_results.html holding the OASIS-1 brain illustrations (set BRAIN_HTML to its path).
# Without it the report is built without the illustrations.
BRAIN_HTML = os.environ.get("BRAIN_HTML", "")
OUT_HTML = os.path.join(RES, "NeuroScan_results.html")

HEIGHTS = [59, 69, 79, 89, 99, 109, 119]
INPUTS = ["3d"] + [f"z{h}" for h in HEIGHTS]
LABELS = {"3d": "3D whole brain", **{f"z{h}": f"2D slice z {h}" for h in HEIGHTS}}
SHORT_LABELS = {"3d": "3D", **{f"z{h}": f"z {h}" for h in HEIGHTS}}


def extract_brain_json():
    """Read the public OASIS-1 brain slice illustrations from an earlier report, or None if it is not available."""
    if not BRAIN_HTML or not os.path.exists(BRAIN_HTML):
        print("Brain illustrations not found (set BRAIN_HTML); building the report without them")
        return None
    txt = open(BRAIN_HTML, encoding="utf-8").read()
    m = re.search(r"const BRAIN = (\{.*?\});\s*\n", txt)
    if not m:
        print("No brain illustrations in", BRAIN_HTML, "- building the report without them")
        return None
    return json.loads(m.group(1))


def read_table(ws, start_row=1):
    rows = list(ws.iter_rows(min_row=start_row, values_only=True))
    head = list(rows[0])
    out = []
    for r in rows[1:]:
        if all(v is None for v in r):
            break
        out.append(dict(zip(head, r)))
    return out


def load_all_aggregates():
    swb = openpyxl.load_workbook(os.path.join(RES, "summary", "NeuroScan_summary.xlsx"), data_only=True)
    all_rows = read_table(swb["All workbooks"])

    areas = {}
    for r in all_rows:
        z = r["Slice height (z)"]
        if z is not None:
            areas[int(z)] = float(r["Brain area of the slice (voxels, OASIS-1 average)"])

    ttests, slice_corr, by_sample = {}, {}, {}
    for task, tag in (("2class", "2class"), ("4class", "4stages")):
        ws = swb[f"3D vs 2D {tag}"]
        vals = list(ws.iter_rows(values_only=True))
        idx = next(i for i, r in enumerate(vals) if r and r[0] == "Comparison (7 matched trials)")
        hdr = vals[idx]
        tt = []
        for r in vals[idx + 1:]:
            if not r or r[0] is None:
                break
            d = dict(zip(hdr, r))
            tt.append({
                "comp": d["Comparison (7 matched trials)"],
                "mean3d": float(d["3D mean"]),
                "meanOther": float(d["Other mean"]),
                "diff": float(d["Mean difference"]),
                "t": float(d["Paired t"]),
                "p": float(d["p (paired t-test)"]),
                "tNB": float(d["t, corrected for overlapping splits (Nadeau-Bengio)"]),
                "pNB": float(d["p, corrected"]),
                "holm": int(d["Different after Holm # (1 = yes)"]),
            })
        ttests[task] = tt

        ws_h = swb[f"Slice height {tag}"]
        hv = list(ws_h.iter_rows(values_only=True))
        r_val = next(r[1] for r in hv if r and r[0] and "Correlation of brain area" in str(r[0]))
        p_val = next(r[1] for r in hv if r and r[0] == "p")
        slice_corr[task] = {"r": float(r_val), "p": float(p_val)}

        ws_s = swb[f"By sample {tag}"]
        sv = list(ws_s.iter_rows(values_only=True))
        idx_s = next(i for i, r in enumerate(sv) if r and r[0] == "Input")
        hdr_s = sv[idx_s]
        bs = []
        for r in sv[idx_s + 1:]:
            if not r or r[0] is None:
                break
            d = dict(zip(hdr_s, r))
            bs.append({
                "input": d["Input"],
                "scan": float(d["Balanced accuracy, NACC SCAN (3T)"]),
                "older": float(d["Balanced accuracy, NACC older (1.5T and 3T)"]),
                "oasis": float(d["Balanced accuracy, OASIS-1 (1.5T)"]),
            })
        by_sample[task] = bs

    models = {"2class": [], "4class": []}
    conf = {"2class": {}, "4class": {}}
    for task, folder, tag, K in (("2class", "2_class", "2class", 2), ("4class", "4_stages", "4stages", 4)):
        for kind in INPUTS:
            path = os.path.join(RES, folder, f"NeuroScan_{tag}_{kind}.xlsx")
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            sm_rows = list(wb["Summary"].iter_rows(values_only=True))
            hdr = list(sm_rows[0])
            trials_d = [dict(zip(hdr, r)) for r in sm_rows[1:8]]
            mean_d = dict(zip(hdr, sm_rows[8]))
            sd_d = dict(zip(hdr, sm_rows[9]))

            recall_cols = [c for c in hdr if c and str(c).startswith("Recall ")]
            auc_col = "AUC" if task == "2class" else "AUC (mean of one-vs-rest)"
            models[task].append({
                "kind": kind,
                "label": LABELS[kind],
                "short": SHORT_LABELS[kind],
                "is3d": kind == "3d",
                "z": None if kind == "3d" else int(kind[1:]),
                "area": None if kind == "3d" else areas[int(kind[1:])],
                "workbook": f"{folder}/NeuroScan_{tag}_{kind}.xlsx",
                "balAccMean": float(mean_d["Balanced accuracy"]),
                "balAccSD": float(sd_d["Balanced accuracy"]),
                "accMean": float(mean_d["Accuracy"]),
                "macroF1Mean": float(mean_d["Macro F1"]),
                "aucMean": float(mean_d[auc_col]),
                "offByOne": float(mean_d["Errors off by one stage"]) if task == "4class" else None,
                "trials": [float(t["Balanced accuracy"]) for t in trials_d],
                "seeds": [int(t["Seed"]) for t in trials_d],
                "recalls": {c.replace("Recall ", ""): float(mean_d[c]) for c in recall_cols},
            })

            per_trial_cm = []
            tot_cm = np.zeros((K, K), dtype=int)
            for t in range(1, 8):
                ws_t = wb[f"Trial {t}"]
                found, mat = False, []
                for row in ws_t.iter_rows(values_only=True):
                    if not found:
                        if row and row[0] and str(row[0]).startswith("Confusion matrix"):
                            found = True
                    else:
                        if len(mat) < K:
                            mat.append([int(row[1 + k]) for k in range(K)])
                        else:
                            break
                arr = np.array(mat, dtype=int)
                per_trial_cm.append(arr.tolist())
                tot_cm += arr
            conf[task][kind] = {"total": tot_cm.tolist(), "perTrial": per_trial_cm}
            wb.close()

    cohorts = [
        {"name": "NACC SCAN (3T)", "counts": [3640, 1967, 335, 96], "total": 6038},
        {"name": "NACC Older (1.5T & 3T)", "counts": [1679, 1469, 434, 164], "total": 3746},
        {"name": "OASIS-1 (1.5T)", "counts": [135, 70, 28, 2], "total": 235},
        {"name": "Combined Pooled", "counts": [5454, 3506, 797, 262], "total": 10019},
    ]

    return {
        "cohorts": cohorts,
        "areas": areas,
        "models": models,
        "ttests": ttests,
        "sliceCorr": slice_corr,
        "bySample": by_sample,
        "conf": conf,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroScan AI — Pooled MRI Results</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
<style>
  :root{
    --bg:#faf9f6; --surface:#f2efe9; --white:#ffffff;
    --ink:#141413; --ink2:#4c4b47; --mut:#7c7a74;
    --rule:#e3dfd7; --grid:#ece8e0;
    --c3d:#c47400; --c2d:#0068a5;
    --scan:#0068a5; --older:#c47400; --oasis:#228b7d;
    --s0:#b5b1a7; --s1:#ec9972; --s2:#d6452b; --s3:#860e0e;
    --r:8px; --max:960px;
  }
  *{box-sizing:border-box}
  html{scroll-behavior:smooth}
  body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "IBM Plex Sans",system-ui,sans-serif;-webkit-font-smoothing:antialiased}

  /* Sticky top bar */
  .topbar{position:sticky;top:0;z-index:40;background:rgba(250,249,246,.88);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);border-bottom:1px solid var(--rule)}
  .topbar-in{max-width:var(--max);margin:0 auto;padding:12px 24px;display:flex;align-items:center;justify-content:space-between;gap:16px}
  .brand{font:600 16px/1 "Source Serif 4",Georgia,serif;letter-spacing:-.01em;color:var(--ink);text-decoration:none;white-space:nowrap}
  .nav{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px}
  .nav a{color:var(--ink2);text-decoration:none;position:relative;padding:3px 0;transition:color .15s}
  .nav a::after{content:"";position:absolute;left:0;right:0;bottom:0;height:1.5px;background:var(--ink);transform:scaleX(0);transform-origin:left;transition:transform .2s ease}
  .nav a:hover{color:var(--ink)}
  .nav a:hover::after{transform:scaleX(1)}

  .wrap{max-width:var(--max);margin:0 auto;padding:0 24px 80px}

  /* Hero */
  .hero{padding:52px 0 36px;border-bottom:1px solid var(--rule);animation:enter .45s ease both}
  @keyframes enter{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
  @media (prefers-reduced-motion:reduce){.hero{animation:none}}
  .eyebrow{font:500 12px/1 "IBM Plex Mono",monospace;letter-spacing:.08em;text-transform:uppercase;color:var(--c3d);margin:0 0 12px}
  h1{font:600 clamp(32px,4.4vw,46px)/1.08 "Source Serif 4",Georgia,serif;letter-spacing:-.02em;margin:0 0 12px}
  .hero-sub{font-size:16px;color:var(--ink2);margin:0 0 28px;max-width:60ch}

  .kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
  .kpi{background:var(--white);border:1px solid var(--rule);border-radius:var(--r);padding:18px 20px;transition:transform .16s ease,border-color .16s ease}
  .kpi:hover{transform:translateY(-2px);border-color:#c8c3b8}
  .kpi .v{font:600 30px/1.1 "Source Serif 4",Georgia,serif;font-variant-numeric:tabular-nums}
  .kpi .l{font-size:13px;font-weight:500;color:var(--ink);margin-top:6px}
  .kpi .s{font-size:12px;color:var(--mut);margin-top:3px;font-variant-numeric:tabular-nums}

  /* Sections */
  section{padding:48px 0 12px;scroll-margin-top:58px}
  .sec-head{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:18px;padding-bottom:10px;border-bottom:1px solid var(--rule)}
  h2{font:600 24px/1.2 "Source Serif 4",Georgia,serif;letter-spacing:-.01em;margin:0}
  h2 .n{font:500 13px/1 "IBM Plex Mono",monospace;color:var(--mut);margin-right:10px;vertical-align:2px}
  .sub{font-size:13.5px;color:var(--ink2);margin:4px 0 0}

  .panel{background:var(--white);border:1px solid var(--rule);border-radius:var(--r);padding:20px 22px}
  .key{display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;color:var(--ink2);margin:0 0 14px}
  .key i{display:inline-block;width:10px;height:10px;margin-right:6px;vertical-align:-1px;border-radius:2px}

  /* Segmented controls */
  .controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  .seg{display:inline-flex;background:var(--surface);border:1px solid var(--rule);border-radius:7px;padding:2px}
  .seg button{background:transparent;border:0;border-radius:5px;padding:6px 13px;font:500 12.5px/1 "IBM Plex Sans",sans-serif;color:var(--ink2);cursor:pointer;transition:background .15s,color .15s,transform .1s}
  .seg button:hover:not(.on){color:var(--ink)}
  .seg button:active{transform:scale(.97)}
  .seg button.on{background:var(--ink);color:var(--bg)}

  /* Charts */
  svg{display:block;overflow:visible}
  svg text{fill:var(--ink2);font:11.5px "IBM Plex Sans",sans-serif}
  .axis path,.axis line{stroke:var(--rule)}
  .grid line{stroke:var(--grid)}
  .grid path{display:none}
  .statline{display:flex;gap:20px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin-top:14px;padding-top:12px;border-top:1px solid var(--rule);font-variant-numeric:tabular-nums}
  .statline b{color:var(--ink)}

  /* Brain slice explorer */
  .brainpair{display:grid;grid-template-columns:1.25fr 1fr;gap:16px;align-items:end}
  .brainpair svg{width:100%;height:auto;border-radius:4px}
  .axrow{display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin-top:16px}
  .axrow > div{cursor:pointer;text-align:center;font-size:12px;color:var(--ink2);font-variant-numeric:tabular-nums;transition:transform .15s ease}
  .axrow > div:hover{transform:translateY(-2px)}
  .axrow img{width:100%;display:block;background:#000;border-radius:4px;outline:2px solid transparent;outline-offset:2px;transition:outline-color .15s}
  .axrow > div.on img{outline-color:var(--c3d)}
  .axrow > div.on{color:var(--ink);font-weight:600}
  .readout{margin-top:14px;padding:12px 16px;background:var(--surface);border-radius:6px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px 20px;font-size:13.5px;font-variant-numeric:tabular-nums}

  /* Tables */
  table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;margin-top:16px}
  th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--rule)}
  th{font-weight:600;color:var(--ink2);font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;background:var(--surface)}
  tbody tr{transition:background .12s}
  tbody tr:hover{background:#f7f5f0}
  td.num,th.num{text-align:right}
  tr.hi td{background:#fbf3e4;font-weight:500}
  .pill{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11px;font-weight:600}
  .pill.sig{background:#e2f2e6;color:#185a26}
  .pill.ns{background:#eeebe4;color:#6c6a64}
  code{font-family:"IBM Plex Mono",monospace;font-size:.86em;color:var(--ink2)}

  .tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);border-radius:6px;padding:8px 12px;font-size:12.5px;line-height:1.45;opacity:0;transition:opacity .1s;max-width:290px;z-index:60;box-shadow:0 6px 20px rgba(0,0,0,.18)}
  .tip b{color:#fff}

  footer{margin-top:56px;padding-top:18px;border-top:1px solid var(--rule);color:var(--mut);font-size:12.5px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
  @media (max-width:760px){.kpis{grid-template-columns:repeat(2,1fr)}.brainpair{grid-template-columns:1fr}.nav{display:none}}
  @media print{.topbar,.controls{display:none}.panel{border:0;padding:0}section{break-inside:avoid}}
</style>
</head>
<body>

<div class="topbar">
  <div class="topbar-in">
    <a class="brand" href="#">NeuroScan AI</a>
    <nav class="nav">
      <a href="#people">Dataset</a>
      <a href="#cuts">Slices</a>
      <a href="#compare">3D vs 2D</a>
      <a href="#height">Height</a>
      <a href="#categories">Stages</a>
      <a href="#cohorts">Scanners</a>
      <a href="#matrix">Matrix</a>
      <a href="#workbooks">Workbooks</a>
    </nav>
  </div>
</div>

<div class="wrap">
  <header class="hero">
    <p class="eyebrow">Pooled Structural MRI Benchmark · 7 Matched Seeds</p>
    <h1>3D Whole-Brain vs. 2D Single-Slice Dementia Staging</h1>
    <p class="hero-sub">10,019 unique participants across NACC SCAN (3T), NACC older (1.5T &amp; 3T), and OASIS-1 (1.5T). 112 GPU models across 16 workbooks.</p>
    <div class="kpis">
      <div class="kpi"><div class="v">10,019</div><div class="l">Unique Participants</div><div class="s">6,413 train · 1,602 val · 2,004 test</div></div>
      <div class="kpi"><div class="v" style="color:var(--c3d)">70.1%</div><div class="l">3D 2-Class Bal. Acc</div><div class="s">± 1.4% · +4.1% over 2D (p = 0.0014)</div></div>
      <div class="kpi"><div class="v" style="color:var(--c3d)">50.4%</div><div class="l">3D 4-Stage Bal. Acc</div><div class="s">± 2.1% · +5.3% over 2D (p = 0.0001)</div></div>
      <div class="kpi"><div class="v">112</div><div class="l">CUDA Models Trained</div><div class="s">8 inputs × 2 tasks × 7 seeds</div></div>
    </div>
  </header>

  <section id="people">
    <div class="sec-head"><div><h2><span class="n">01</span>Pooled Dataset</h2><p class="sub">Zero OASIS-1 duplicates in NACC · strict 64 / 16 / 20 person-level splits shared across all 16 workbooks</p></div></div>
    <div class="panel">
      <div class="key">
        <span><i style="background:var(--s0)"></i>CDR 0 · NonDemented (5,454)</span>
        <span><i style="background:var(--s1)"></i>CDR 0.5 · VeryMild (3,506)</span>
        <span><i style="background:var(--s2)"></i>CDR 1 · Mild (797)</span>
        <span><i style="background:var(--s3)"></i>CDR 2+ · Moderate (262)</span>
      </div>
      <div id="peoplechart"></div>
    </div>
  </section>

  <section id="cuts">
    <div class="sec-head"><div><h2><span class="n">02</span>Axial Slice Heights (z 59 – z 119)</h2><p class="sub">Hover or click any height (10 mm spacing, bottom to top of the head) on a public OASIS-1 scan</p></div></div>
    <div class="panel">
      <div class="brainpair">
        <div><svg id="sagview"></svg></div>
        <div><svg id="corview"></svg></div>
      </div>
      <div class="axrow" id="axrow"></div>
      <div class="readout" id="zreadout"></div>
    </div>
  </section>

  <section id="compare">
    <div class="sec-head">
      <div><h2><span class="n">03</span>3D Whole Brain vs. 2D Single Slices</h2><p class="sub">Box-and-whisker distribution across the 7 matched random-seed trials (2,004 test people each)</p></div>
      <div class="controls"><div class="seg" id="cmpTask"></div></div>
    </div>
    <div class="panel">
      <div class="key">
        <span><i style="background:var(--c3d)"></i>3D Whole Brain (5-block CNN)</span>
        <span><i style="background:var(--c2d)"></i>2D Single Slice (ResNet-18)</span>
        <span>Box = IQR · Ring = Mean · Dots = 7 Trials</span>
      </div>
      <div id="cmpchart"></div>
      <div id="ttable"></div>
    </div>
  </section>

  <section id="height">
    <div class="sec-head">
      <div><h2><span class="n">04</span>Slice Height &amp; Brain Area</h2><p class="sub">Balanced accuracy across z 59–z 119 plotted over cross-sectional brain area (voxels)</p></div>
      <div class="controls"><div class="seg" id="htTask"></div></div>
    </div>
    <div class="panel">
      <div id="htchart"></div>
      <div class="statline" id="htstat"></div>
    </div>
  </section>

  <section id="categories">
    <div class="sec-head">
      <div><h2><span class="n">05</span>Per-Stage Recall</h2><p class="sub">Mean share predicted correctly per CDR stage across 7 trials (3D outlined)</p></div>
      <div class="controls"><div class="seg" id="catTask"></div></div>
    </div>
    <div class="panel">
      <div class="key" id="catkey"></div>
      <div id="catchart"></div>
    </div>
  </section>

  <section id="cohorts">
    <div class="sec-head">
      <div><h2><span class="n">06</span>Generalization Across Scanners (1.5T &amp; 3T)</h2><p class="sub">Test balanced accuracy broken down by source cohort (mean of 7 trials)</p></div>
      <div class="controls"><div class="seg" id="cohTask"></div></div>
    </div>
    <div class="panel">
      <div class="key">
        <span><i style="background:var(--scan)"></i>NACC SCAN 3T (1,207 test/trial)</span>
        <span><i style="background:var(--older)"></i>NACC Older 1.5T &amp; 3T (750 test/trial)</span>
        <span><i style="background:var(--oasis)"></i>OASIS-1 1.5T (47 test/trial)</span>
      </div>
      <div id="cohchart"></div>
    </div>
  </section>

  <section id="matrix">
    <div class="sec-head">
      <div><h2><span class="n">07</span>Confusion Matrices</h2><p class="sub">Actual stage (rows) vs. predicted stage (columns) across all 16 workbooks</p></div>
      <div class="controls">
        <div class="seg" id="cmTask"></div>
        <div class="seg" id="cmInput"></div>
        <div class="seg" id="cmTrial"></div>
        <div class="seg" id="cmMode"></div>
      </div>
    </div>
    <div class="panel"><div id="cmchart"></div></div>
  </section>

  <section id="workbooks">
    <div class="sec-head"><div><h2><span class="n">08</span>Workbook Directory (19 Files)</h2><p class="sub">16 per-model workbooks + 3 summary workbooks · General numeric cells (0–1 scale)</p></div></div>
    <div class="panel" style="padding:0;overflow-x:auto"><div id="wbtable"></div></div>
  </section>

  <footer>
    <span>Aggregate statistics read from <code>results/</code> · zero person IDs or individual NACC rows</span>
    <span id="braincredit">MRI illustrations: one OASIS-1 participant (Marcus et al., 2007)</span>
  </footer>
</div>

<div class="tip" id="tip"></div>

<script>
const DATA = __DATA_JSON__;
const BRAIN = __BRAIN_JSON__;
const ZS = [59, 69, 79, 89, 99, 109, 119];
const ANAT = {
  59: "Lower temporal lobe & hippocampus",
  69: "Hippocampus & amygdala",
  79: "Lower ventricles & thalamus",
  89: "Mid-brain & basal ganglia",
  99: "Middle ventricles (Kaggle slice 29)",
  109: "Upper ventricles & parietal cortex",
  119: "Upper cerebral cortex"
};
const pct = v => (v * 100).toFixed(1) + "%";
const pct0 = v => Math.round(v * 100) + "%";
const tip = d3.select("#tip");
function showTip(e, html){
  tip.html(html).style("opacity", 1);
  const w = tip.node().offsetWidth, h = tip.node().offsetHeight;
  tip.style("left", Math.min(e.clientX + 14, window.innerWidth - w - 12) + "px")
     .style("top", Math.max(10, Math.min(e.clientY - h/2, window.innerHeight - h - 10)) + "px");
}
function hideTip(){ tip.style("opacity", 0); }
function svgIn(node, W, H){
  d3.select(node).selectAll("*").remove();
  return d3.select(node).append("svg").attr("viewBox", `0 0 ${W} ${H}`).style("width", "100%").style("height", "auto");
}
function makeSeg(id, items, cur, onChange){
  const el = d3.select("#" + id);
  el.selectAll("button").data(items).join("button")
    .text(d => d[1]).classed("on", d => d[0] === cur)
    .on("click", (e, d) => {
      el.selectAll("button").classed("on", x => x[0] === d[0]);
      onChange(d[0]);
    });
}

function drawPeople(){
  const node = document.getElementById("peoplechart"), W = Math.max(node.clientWidth, 540), H = 186;
  const m = {l:168, r:68, t:8, b:24}, w = W - m.l - m.r, h = H - m.t - m.b;
  const svg = svgIn(node, W, H).append("g").attr("transform", `translate(${m.l},${m.t})`);
  const cols = ["var(--s0)","var(--s1)","var(--s2)","var(--s3)"];
  const stNames = ["CDR 0 (NonDemented)","CDR 0.5 (VeryMild)","CDR 1 (Mild)","CDR 2+ (Moderate)"];
  const y = d3.scaleBand().domain(DATA.cohorts.map(d => d.name)).range([0, h]).padding(0.3);
  const x = d3.scaleLinear().domain([0, 10500]).range([0, w]);
  svg.append("g").attr("class","grid").call(d3.axisBottom(x).ticks(5).tickSize(h).tickFormat(""));
  svg.append("g").attr("class","axis").attr("transform",`translate(0,${h})`).call(d3.axisBottom(x).ticks(5));
  DATA.cohorts.forEach(d => {
    const yy = y(d.name), bh = y.bandwidth();
    svg.append("text").attr("x",-12).attr("y",yy+bh/2+4).attr("text-anchor","end")
      .style("font-weight", d.total===10019 ? 600 : 400).style("fill","var(--ink)").text(d.name);
    let x0 = 0;
    d.counts.forEach((c, k) => {
      const bw = x(x0 + c) - x(x0);
      svg.append("rect").attr("x", x(x0)).attr("y", yy).attr("width", Math.max(bw, 1.5)).attr("height", bh)
        .attr("rx", k===0||k===3 ? 2 : 0).attr("fill", cols[k]).attr("stroke","var(--white)").attr("stroke-width",0.8)
        .on("mousemove", e => showTip(e, `<b>${d.name}</b><br>${stNames[k]}: <b>${c.toLocaleString()}</b> (${(100*c/d.total).toFixed(1)}%)`))
        .on("mouseleave", hideTip);
      x0 += c;
    });
    svg.append("text").attr("x", x(d.total) + 8).attr("y", yy + bh/2 + 4)
      .style("font-weight", 600).style("fill","var(--ink)").text(d.total.toLocaleString());
  });
}

function setZ(z){
  d3.selectAll(".zline").attr("stroke", d => d===z ? "#f0a500" : "rgba(255,255,255,.5)").attr("stroke-width", d => d===z ? 1.8 : 0.7);
  d3.selectAll(".zlab").style("fill", d => d===z ? "var(--ink)" : "var(--mut)").style("font-weight", d => d===z ? 600 : 400);
  d3.selectAll("#axrow > div").classed("on", d => d===z);
  d3.selectAll("#zseg button").classed("on", d => d===z).attr("aria-pressed", d => d===z);
  const m2 = DATA.models["2class"].find(m => m.z === z);
  const m4 = DATA.models["4class"].find(m => m.z === z);
  d3.select("#zreadout").html(
    `<span><b>z ${z}</b> — ${ANAT[z]}</span>` +
    `<span>Area: <b>${Math.round(DATA.areas[z]).toLocaleString()}</b> voxels</span>` +
    `<span>2-Class: <b>${pct(m2.balAccMean)} ± ${pct(m2.balAccSD)}</b></span>` +
    `<span>4-Stage: <b>${pct(m4.balAccMean)} ± ${pct(m4.balAccSD)}</b></span>`
  );
}
function buildBrain(){
  if(!BRAIN){                      // no illustrations: a plain selector for the 7 heights instead of the pictures
    d3.selectAll(".brainpair, #axrow, #braincredit").style("display", "none");
    d3.select("#cuts .sub").text("Choose a height (10 mm spacing, bottom to top of the head) to see its brain area and balanced accuracy");
    d3.select("#cuts .panel").insert("div", "#zreadout").attr("class", "seg").attr("id", "zseg")
      .attr("role", "group").attr("aria-label", "Slice height")
      .selectAll("button").data(ZS).join("button").attr("type", "button").text(z => "z " + z)
      .on("click", (e, z) => setZ(z));
    setZ(59);
    return;
  }
  [["#sagview", BRAIN.sag, true], ["#corview", BRAIN.cor, false]].forEach(([id, b, lab]) => {
    const pad = lab ? 40 : 0, svg = d3.select(id).attr("viewBox", `0 0 ${b.w+pad} ${b.h}`);
    svg.append("image").attr("href", b.src).attr("width", b.w).attr("height", b.h);
    ZS.forEach(z => {
      const y = b.row[z] + 0.5;
      svg.append("line").datum(z).attr("class","zline").attr("x1",0).attr("x2",b.w).attr("y1",y).attr("y2",y);
      svg.append("rect").attr("x",0).attr("y",y-4).attr("width",b.w+pad).attr("height",8).attr("fill","transparent")
        .style("cursor","pointer").on("mouseenter", () => setZ(z)).on("click", () => setZ(z));
      if(lab) svg.append("text").datum(z).attr("class","zlab").attr("x",b.w+5).attr("y",y+2.6)
        .style("font-size","7.5px").style("pointer-events","none").text("z " + z);
    });
  });
  d3.select("#axrow").selectAll("div").data(ZS).join("div")
    .html(z => `<img src="${BRAIN.ax[z]}" alt="slice z ${z}"><div style="margin-top:5px">z ${z}</div>`)
    .on("mouseenter", (e, z) => setZ(z)).on("click", (e, z) => setZ(z));
  setZ(59);
}

let cmpState = "2class";
function drawCompare(){
  const task = cmpState, list = DATA.models[task], chance = task === "2class" ? 0.5 : 0.25;
  const node = document.getElementById("cmpchart"), W = Math.max(node.clientWidth, 560), H = 300;
  const m = {l:48, r:14, t:22, b:36}, w = W - m.l - m.r, h = H - m.t - m.b;
  const svg = svgIn(node, W, H).append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x = d3.scaleBand().domain(list.map(d => d.short)).range([0, w]).padding(0.32);
  const y = d3.scaleLinear().domain(task === "2class" ? [0.46, 0.77] : [0.22, 0.58]).range([h, 0]);
  svg.append("g").attr("class","grid").call(d3.axisLeft(y).ticks(6).tickSize(-w).tickFormat(""));
  svg.append("g").attr("class","axis").call(d3.axisLeft(y).ticks(6).tickFormat(d => Math.round(d*100) + "%"));
  svg.append("g").attr("class","axis").attr("transform",`translate(0,${h})`).call(d3.axisBottom(x));

  svg.append("line").attr("x1",0).attr("x2",w).attr("y1",y(chance)).attr("y2",y(chance))
    .attr("stroke","var(--mut)").attr("stroke-dasharray","4,4");
  svg.append("text").attr("x",w-4).attr("y",y(chance)-5).attr("text-anchor","end")
    .style("fill","var(--mut)").text(`Chance ${pct0(chance)}`);

  list.forEach(d => {
    const cx = x(d.short) + x.bandwidth()/2, bw = Math.min(x.bandwidth()*0.72, 42);
    const col = d.is3d ? "var(--c3d)" : "var(--c2d)";
    const s = d.trials.slice().sort((a,b) => a-b);
    const q1 = d3.quantile(s, 0.25), med = d3.quantile(s, 0.5), q3 = d3.quantile(s, 0.75), mn = s[0], mx = s[s.length-1];
    svg.append("line").attr("x1",cx).attr("x2",cx).attr("y1",y(mn)).attr("y2",y(mx)).attr("stroke",col).attr("stroke-width",1.4);
    svg.append("line").attr("x1",cx-bw/4).attr("x2",cx+bw/4).attr("y1",y(mn)).attr("y2",y(mn)).attr("stroke",col).attr("stroke-width",1.4);
    svg.append("line").attr("x1",cx-bw/4).attr("x2",cx+bw/4).attr("y1",y(mx)).attr("y2",y(mx)).attr("stroke",col).attr("stroke-width",1.4);
    svg.append("rect").attr("x",cx-bw/2).attr("y",y(q3)).attr("width",bw).attr("height",Math.max(y(q1)-y(q3), 2))
      .attr("rx",3).attr("fill",col).attr("fill-opacity",0.16).attr("stroke",col).attr("stroke-width",1.5)
      .on("mousemove", e => showTip(e, `<b>${d.label}</b><br>Mean: <b>${pct(d.balAccMean)} ± ${pct(d.balAccSD)}</b><br>Median: ${pct(med)} · IQR: ${pct(q1)}–${pct(q3)}<br>Acc: ${pct(d.accMean)} · AUC: ${d.aucMean.toFixed(3)}`))
      .on("mouseleave", hideTip);
    svg.append("line").attr("x1",cx-bw/2).attr("x2",cx+bw/2).attr("y1",y(med)).attr("y2",y(med)).attr("stroke",col).attr("stroke-width",2.2);
    svg.append("circle").attr("cx",cx).attr("cy",y(d.balAccMean)).attr("r",4.2).attr("fill",col).attr("stroke","#fff").attr("stroke-width",1.4);
    d.trials.forEach((v, i) => {
      svg.append("circle").attr("cx", cx + ((i - 3) / 3) * (bw * 0.28)).attr("cy", y(v)).attr("r", 2.8)
        .attr("fill", col).attr("fill-opacity", 0.72)
        .on("mousemove", e => showTip(e, `<b>${d.label} · Trial ${i+1}</b> (seed ${d.seeds[i]})<br>Balanced accuracy: <b>${pct(v)}</b>`))
        .on("mouseleave", hideTip);
    });
    svg.append("text").attr("x",cx).attr("y",y(mx)-8).attr("text-anchor","middle")
      .style("font-weight", d.is3d ? 600 : 500).style("fill", d.is3d ? "var(--c3d)" : "var(--ink)").text(pct(d.balAccMean));
  });

  const tt = DATA.ttests[task];
  let html = `<table><thead><tr><th>Paired comparison</th><th class="num">3D</th><th class="num">Other</th><th class="num">Diff</th><th class="num">Paired p</th><th class="num">Corrected p</th><th>Holm</th></tr></thead><tbody>`;
  tt.forEach(r => {
    const isMean = r.comp.includes("mean of");
    const badge = r.holm ? `<span class="pill sig">Significant</span>` : (r.p < 0.05 ? `<span class="pill ns">p &lt; 0.05 raw</span>` : `<span class="pill ns">n.s.</span>`);
    html += `<tr class="${isMean ? "hi" : ""}"><td>${r.comp}</td><td class="num">${pct(r.mean3d)}</td><td class="num">${pct(r.meanOther)}</td><td class="num">+${(r.diff*100).toFixed(1)}%</td><td class="num">${r.p.toFixed(4)}</td><td class="num">${r.pNB.toFixed(4)}</td><td>${badge}</td></tr>`;
  });
  html += `</tbody></table>`;
  document.getElementById("ttable").innerHTML = html;
}

let htState = "4class";
function drawHeight(){
  const task = htState, list = DATA.models[task].filter(d => !d.is3d), m3d = DATA.models[task].find(d => d.is3d);
  const sc = DATA.sliceCorr[task];
  const node = document.getElementById("htchart"), W = Math.max(node.clientWidth, 560), H = 260;
  const m = {l:48, r:52, t:16, b:34}, w = W - m.l - m.r, h = H - m.t - m.b;
  const svg = svgIn(node, W, H).append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x = d3.scalePoint().domain(ZS.map(z => "z " + z)).range([0, w]).padding(0.4);
  const y = d3.scaleLinear().domain(task === "2class" ? [0.60, 0.72] : [0.38, 0.53]).range([h, 0]);
  const yA = d3.scaleLinear().domain([0, 21000]).range([h, 0]);

  svg.append("g").attr("class","grid").call(d3.axisLeft(y).ticks(5).tickSize(-w).tickFormat(""));
  svg.append("g").attr("class","axis").call(d3.axisLeft(y).ticks(5).tickFormat(d => Math.round(d*100) + "%"));
  svg.append("g").attr("class","axis").attr("transform",`translate(0,${h})`).call(d3.axisBottom(x));
  svg.append("g").attr("class","axis").attr("transform",`translate(${w},0)`).call(d3.axisRight(yA).ticks(4).tickFormat(d => (d/1000).toFixed(0) + "k"));

  const areaGen = d3.area().x(d => x("z " + d.z)).y0(h).y1(d => yA(d.area)).curve(d3.curveMonotoneX);
  svg.append("path").datum(list).attr("d", areaGen).attr("fill","#e5e0d5").attr("fill-opacity",0.65);

  svg.append("line").attr("x1",0).attr("x2",w).attr("y1",y(m3d.balAccMean)).attr("y2",y(m3d.balAccMean))
    .attr("stroke","var(--c3d)").attr("stroke-width",1.8).attr("stroke-dasharray","6,4");
  svg.append("text").attr("x",w-4).attr("y",y(m3d.balAccMean)-6).attr("text-anchor","end")
    .style("fill","var(--c3d)").style("font-weight",600).text(`3D ${pct(m3d.balAccMean)}`);

  svg.append("path").datum(list).attr("d", d3.line().x(d => x("z " + d.z)).y(d => y(d.balAccMean)))
    .attr("fill","none").attr("stroke","var(--c2d)").attr("stroke-width",2.2);
  list.forEach(d => {
    const cx = x("z " + d.z);
    svg.append("line").attr("x1",cx).attr("x2",cx).attr("y1",y(d.balAccMean-d.balAccSD)).attr("y2",y(d.balAccMean+d.balAccSD))
      .attr("stroke","var(--c2d)").attr("stroke-width",1.4);
    svg.append("circle").attr("cx",cx).attr("cy",y(d.balAccMean)).attr("r",5.2).attr("fill","var(--c2d)").attr("stroke","#fff").attr("stroke-width",1.6)
      .on("mousemove", e => showTip(e, `<b>z ${d.z}</b> — ${ANAT[d.z]}<br>Bal. Acc: <b>${pct(d.balAccMean)} ± ${pct(d.balAccSD)}</b><br>Brain area: ${Math.round(d.area).toLocaleString()} voxels`))
      .on("mouseleave", hideTip);
  });
  d3.select("#htstat").html(
    `<span>Brain area correlation: <b>r = ${sc.r.toFixed(3)}</b> (p = ${sc.p.toFixed(4)})</span>` +
    `<span>Top 2D slice: <b>z 59</b> (${pct(list[0].balAccMean)}, hippocampus/temporal)</span>` +
    `<span>Peak area slice: <b>z 79</b> (18,759 voxels)</span>`
  );
}

let catState = "4class";
function drawCategories(){
  const task = catState, list = DATA.models[task];
  const cats = task === "2class"
    ? [["NonDemented (CDR 0)","var(--s0)","CDR 0"],["Demented (CDR 0.5+)","var(--s2)","CDR 0.5+"]]
    : [["NonDemented (CDR 0)","var(--s0)","CDR 0"],["VeryMildDemented (CDR 0.5)","var(--s1)","CDR 0.5"],["MildDemented (CDR 1)","var(--s2)","CDR 1"],["ModerateDemented (CDR 2+)","var(--s3)","CDR 2+"]];
  d3.select("#catkey").html(cats.map(c => `<span><i style="background:${c[1]}"></i>${c[2]}</span>`).join(""));

  const node = document.getElementById("catchart"), W = Math.max(node.clientWidth, 560), H = 275;
  const m = {l:48, r:12, t:12, b:34}, w = W - m.l - m.r, h = H - m.t - m.b;
  const svg = svgIn(node, W, H).append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x0 = d3.scaleBand().domain(list.map(d => d.short)).range([0, w]).padding(0.22);
  const x1 = d3.scaleBand().domain(cats.map(c => c[0])).range([0, x0.bandwidth()]).padding(0.08);
  const y = d3.scaleLinear().domain([0, 0.85]).range([h, 0]);
  svg.append("g").attr("class","grid").call(d3.axisLeft(y).ticks(5).tickSize(-w).tickFormat(""));
  svg.append("g").attr("class","axis").call(d3.axisLeft(y).ticks(5).tickFormat(d => Math.round(d*100) + "%"));
  svg.append("g").attr("class","axis").attr("transform",`translate(0,${h})`).call(d3.axisBottom(x0));
  list.forEach(d => {
    const gx = x0(d.short);
    cats.forEach(([k, col, lbl]) => {
      const v = d.recalls[k];
      svg.append("rect").attr("x", gx + x1(k)).attr("y", y(v)).attr("width", x1.bandwidth()).attr("height", h - y(v))
        .attr("rx",2).attr("fill", col).attr("stroke", d.is3d ? "var(--ink)" : "none").attr("stroke-width", d.is3d ? 1 : 0)
        .on("mousemove", e => showTip(e, `<b>${d.label}</b><br>${lbl} recall: <b>${pct(v)}</b>${d.offByOne ? `<br>Errors off by 1 stage: ${pct(d.offByOne)}` : ""}`))
        .on("mouseleave", hideTip);
    });
  });
}

let cohState = "4class";
function drawCohorts(){
  const task = cohState, rows = DATA.bySample[task];
  const grps = [["scan","var(--scan)","NACC SCAN 3T"],["older","var(--older)","NACC Older 1.5T/3T"],["oasis","var(--oasis)","OASIS-1 1.5T"]];
  const node = document.getElementById("cohchart"), W = Math.max(node.clientWidth, 560), H = 260;
  const m = {l:48, r:12, t:12, b:34}, w = W - m.l - m.r, h = H - m.t - m.b;
  const svg = svgIn(node, W, H).append("g").attr("transform", `translate(${m.l},${m.t})`);
  const short = s => s.startsWith("3D") ? "3D" : s.replace("2D slice ", "");
  const x0 = d3.scaleBand().domain(rows.map(r => short(r.input))).range([0, w]).padding(0.24);
  const x1 = d3.scaleBand().domain(grps.map(g => g[0])).range([0, x0.bandwidth()]).padding(0.08);
  const y = d3.scaleLinear().domain(task === "2class" ? [0.50, 0.80] : [0.25, 0.62]).range([h, 0]);
  svg.append("g").attr("class","grid").call(d3.axisLeft(y).ticks(5).tickSize(-w).tickFormat(""));
  svg.append("g").attr("class","axis").call(d3.axisLeft(y).ticks(5).tickFormat(d => Math.round(d*100) + "%"));
  svg.append("g").attr("class","axis").attr("transform",`translate(0,${h})`).call(d3.axisBottom(x0));
  rows.forEach(r => {
    const gx = x0(short(r.input));
    grps.forEach(([k, col, lbl]) => {
      svg.append("rect").attr("x", gx + x1(k)).attr("y", y(r[k])).attr("width", x1.bandwidth()).attr("height", h - y(r[k]))
        .attr("rx",2).attr("fill", col)
        .on("mousemove", e => showTip(e, `<b>${r.input}</b><br>${lbl}: <b>${pct(r[k])}</b>`))
        .on("mouseleave", hideTip);
    });
  });
}

let cm = {task:"4class", input:"3d", trial:"all", mode:"share"};
function drawMatrix(){
  const src = DATA.conf[cm.task][cm.input];
  const M = cm.trial === "all" ? src.total : src.perTrial[cm.trial];
  const K = M.length;
  const stg = K === 2 ? ["CDR 0", "CDR 0.5+"] : ["CDR 0", "CDR 0.5", "CDR 1", "CDR 2+"];
  const col = cm.input === "3d" ? "var(--c3d)" : "var(--c2d)";
  const node = document.getElementById("cmchart"), W = Math.max(node.clientWidth, 420);
  const m = {l:86, t:44, r:72, b:12}, side = Math.min(W - m.l - m.r, K === 2 ? 270 : 410), cs = side / K, H = side + m.t + m.b;
  const svg = svgIn(node, W, H);
  const rowTot = M.map(r => d3.sum(r));
  const shade = d3.scaleLinear().domain([0, 1]).range(["#faf9f6", "#22211f"]).interpolate(d3.interpolateLab);

  svg.append("text").attr("x", m.l + side/2).attr("y", 14).attr("text-anchor","middle").style("fill","var(--ink)").style("font-weight",600).text("Predicted");
  svg.append("text").attr("transform", `translate(14,${m.t+side/2}) rotate(-90)`).attr("text-anchor","middle").style("fill","var(--ink)").style("font-weight",600).text("Actual");
  svg.append("text").attr("x", m.l + side + 12).attr("y", m.t - 10).style("fill","var(--mut)").text("n");

  stg.forEach((s, k) => {
    svg.append("text").attr("x", m.l + k*cs + cs/2).attr("y", m.t - 10).attr("text-anchor","middle").text(s);
    svg.append("text").attr("x", m.l - 10).attr("y", m.t + k*cs + cs/2 + 4).attr("text-anchor","end").text(s);
    svg.append("text").attr("x", m.l + side + 12).attr("y", m.t + k*cs + cs/2 + 4).style("fill","var(--ink)").text(rowTot[k].toLocaleString());
  });

  M.forEach((row, i) => row.forEach((v, j) => {
    const sh = rowTot[i] ? v / rowTot[i] : 0, x0 = m.l + j*cs, y0 = m.t + i*cs;
    svg.append("rect").attr("x", x0+2).attr("y", y0+2).attr("width", cs-4).attr("height", cs-4).attr("rx",4)
      .attr("fill", shade(sh * 0.88)).attr("stroke", i===j ? col : "var(--rule)").attr("stroke-width", i===j ? 2.6 : 1)
      .on("mousemove", e => showTip(e, `Actual <b>${stg[i]}</b> · Predicted <b>${stg[j]}</b><br><b>${v.toLocaleString()}</b> / ${rowTot[i].toLocaleString()} (${pct(sh)})`))
      .on("mouseleave", hideTip);
    svg.append("text").attr("x", x0 + cs/2).attr("y", y0 + cs/2 + 5).attr("text-anchor","middle")
      .style("pointer-events","none").style("font-size", Math.max(12, Math.min(16, cs/5)) + "px")
      .style("font-weight", i===j ? 600 : 400).style("fill", sh*0.88 > 0.45 ? "#fff" : "var(--ink)")
      .text(cm.mode === "share" ? pct(sh) : v.toLocaleString());
  }));
}

function drawWorkbooks(){
  let html = `<table style="margin:0"><thead><tr><th>Workbook</th><th>Task</th><th class="num">Bal. Acc</th><th class="num">SD</th><th class="num">Accuracy</th><th class="num">Macro F1</th><th class="num">AUC</th></tr></thead><tbody>`;
  [["2class","2-Class"],["4class","4-Stage"]].forEach(([t, q]) => {
    DATA.models[t].forEach(m => {
      html += `<tr class="${m.is3d ? "hi" : ""}"><td><code>results/${m.workbook}</code></td><td>${q}</td><td class="num">${pct(m.balAccMean)}</td><td class="num">±${pct(m.balAccSD)}</td><td class="num">${pct(m.accMean)}</td><td class="num">${pct(m.macroF1Mean)}</td><td class="num">${m.aucMean.toFixed(3)}</td></tr>`;
    });
  });
  html += `<tr><td colspan="7" style="background:var(--surface);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--ink2)">Summary Workbooks</td></tr>`;
  html += `<tr><td><code>results/summary/NeuroScan_summary.xlsx</code></td><td colspan="6">All 16 workbooks, 3D vs 2D paired t-tests &amp; Nadeau-Bengio p-values, slice height, per-cohort</td></tr>`;
  html += `<tr><td><code>results/summary/NeuroScan_categories_2class.xlsx</code></td><td colspan="6">2-Class category-grouped accuracy (per workbook, 2D vs 3D, whole project)</td></tr>`;
  html += `<tr><td><code>results/summary/NeuroScan_categories_4stages.xlsx</code></td><td colspan="6">4-Stage category-grouped accuracy (per workbook, 2D vs 3D, whole project)</td></tr>`;
  html += `</tbody></table>`;
  document.getElementById("wbtable").innerHTML = html;
}

makeSeg("cmpTask", [["2class","2-Class"],["4class","4-Stage"]], cmpState, v => { cmpState = v; drawCompare(); });
makeSeg("htTask", [["2class","2-Class"],["4class","4-Stage"]], htState, v => { htState = v; drawHeight(); });
makeSeg("catTask", [["2class","2-Class"],["4class","4-Stage"]], catState, v => { catState = v; drawCategories(); });
makeSeg("cohTask", [["2class","2-Class"],["4class","4-Stage"]], cohState, v => { cohState = v; drawCohorts(); });
makeSeg("cmTask", [["4class","4-Stage"],["2class","2-Class"]], cm.task, v => { cm.task = v; drawMatrix(); });
makeSeg("cmInput", [["3d","3D"],["z59","z59"],["z69","z69"],["z79","z79"],["z89","z89"],["z99","z99"],["z109","z109"],["z119","z119"]], cm.input, v => { cm.input = v; drawMatrix(); });
makeSeg("cmTrial", [["all","All 7"]].concat([0,1,2,3,4,5,6].map(i => [i, "T"+(i+1)])), cm.trial, v => { cm.trial = v; drawMatrix(); });
makeSeg("cmMode", [["share","Row %"],["count","Count"]], cm.mode, v => { cm.mode = v; drawMatrix(); });

buildBrain();
drawWorkbooks();
function drawAll(){ drawPeople(); drawCompare(); drawHeight(); drawCategories(); drawCohorts(); drawMatrix(); }
(document.fonts ? document.fonts.ready : Promise.resolve()).then(drawAll);
window.addEventListener("resize", drawAll);
</script>
</body>
</html>
"""


def main():
    data = load_all_aggregates()
    brain = extract_brain_json()
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data)).replace("__BRAIN_JSON__", json.dumps(brain))
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {os.path.relpath(OUT_HTML, PROJECT)} ({os.path.getsize(OUT_HTML):,} bytes)")


if __name__ == "__main__":
    main()
