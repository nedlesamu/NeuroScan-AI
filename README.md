# NeuroScan AI

Code for comparing neural networks that classify structural brain MRI scans by Clinical Dementia Rating (CDR):
CDR 0 vs CDR 0.5+ (2 classes) and CDR 0 / 0.5 / 1 / 2+ (4 stages), using the whole brain in 3D or one 2D slice at
7 heights.

## Current pipeline: pooled sample (run in this order)

| Step | Script | Environment | What it does |
|---|---|---|---|
| 1 | [pack_pooled_cache.py](code/pooled/pack_pooled_cache.py) | `.venv-nacc` | Packs the aligned NACC and OASIS-1 brains into small arrays (3D volumes and 7 slice heights) |
| 2 | [train_pooled.py](code/pooled/train_pooled.py) | `.venv` | Makes the 7 person-level splits and trains the 112 networks (8 inputs x 2 questions x 7 trials); resumable, GPU if available |
| 3 | [make_pooled_workbooks.py](code/pooled/make_pooled_workbooks.py) | `.venv` | Builds the 16 model workbooks and 3 summary workbooks from the saved answers |
| 4 | [make_paper_figures.py](code/pooled/make_paper_figures.py) | `.venv` | Draws 4 figures from the workbooks |
| 5 | [make_results_html.py](code/pooled/make_results_html.py) | `.venv` | Builds a results web page from the workbooks (aggregates only) |

Before step 1, the scans have to be prepared with the scripts below: OASIS-1 with
[extract_oasis1.py](code/OASIS-1/extract_oasis1.py) and [build_oasis1_table.py](code/OASIS-1/build_oasis1_table.py), and
NACC with [download_scan_t1.py](code/NACC/download_scan_t1.py), [make_template.py](code/NACC/make_template.py) and
[preprocess.py](code/NACC/preprocess.py) (which writes the aligned brains to `SAMPLE/NACC/work/t88/`).

## Earlier scripts

| Procedure | Scripts |
|---|---|
| Pilot study | [Kaggle scripts](code/KAGGLE/) — start with `step1_make_dataset.py` |
| OASIS-1 scans and experiments | [OASIS-1 scripts](code/OASIS-1/) |
| NACC preparation and experiments | [NACC scripts](code/NACC/) |
| Earlier result workbooks (separate NACC and OASIS-1 samples, before pooling) | [make_workbooks.py](code/general/make_workbooks.py) |

## Setting up

Two Python environments, created from the project root:

```bash
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python -r requirements.txt
uv venv --python 3.12 .venv-nacc && uv pip install --python .venv-nacc/bin/python -r code/NACC/requirements-nacc.txt
```

`.venv` runs the networks, workbooks, figures and web page; `.venv-nacc` runs the MRI image tools (conversion, skull
removal, alignment and packing). To download the scripts together, select **Code → Download ZIP**. Keep the folders
together and run commands from the extracted project root.

## What is not included

This repository contains code, not MRI scans, patient records, trained models, run outputs or result workbooks.
Obtain the data separately from the original providers (OASIS-1 and NACC) and follow their access requirements; NACC
data may not be shared. The scripts read these inputs, which are not in this repository:

- the OASIS-1 archives and the NACC scans, downloaded by each user under their own access;
- the NACC tables used to pick and label people (scan list, clinical ratings and processing logs in `SAMPLE/NACC/`);
- the list of older NACC scans (`SAMPLE/NACC/older_t1/manifest.csv`) and the older scans themselves. The steps that
  download these scans and write that list are not part of this repository, so the code here prepares the NACC SCAN
  scans and OASIS-1 but not the older NACC group. Without it, step 1 packs fewer people and step 2 stops at its check
  that the pooled sample has the expected number of people.

Steps 3 to 5 need the outputs of the earlier steps, so downloading this repository alone does not reproduce the
workbooks.
