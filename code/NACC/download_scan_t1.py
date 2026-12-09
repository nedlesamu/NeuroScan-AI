"""
Download the NACC SCAN T1 brain scans: one scan per person, each with a CDR score from a visit within one year
===============================================================================================================
NACC request #20511. The SCAN images are in NACC's Amazon S3 storage (s3://naccmri-quickaccess-sub/scan/MRI/),
one zip per scan series (a zip of DICOM slices). This script:

  manifest   picks, for every person, the EARLIEST T1 scan that has a global CDR from a UDS visit within
             365 days of the scan (the closest such visit), and writes SAMPLE/NACC/scan_t1/manifest.csv
             (the label table: NACCID, scan, dates, days apart, CDR, age, diagnosis, S3 file and size).
             The T1 scan of each row is the one NACC used for its brain measurements (LONIIMAGET1 in the
             SCAN brain-measurement table), which matches the image number in the file names.
  download   downloads the files of the manifest to SAMPLE/NACC/scan_t1/zips/, 8 at a time. A file that is already
             there with the right size is skipped, so the download can be stopped and started again.
  add-unmeasured  adds SCAN people whose T1 scan NACC did not measure (see add_unmeasured); run after manifest
  check      counts the downloaded files and compares every size with the manifest.

The image keys from NACC's email for SCAN images must be in the environment (AWS_ACCESS_KEY_ID and
AWS_SECRET_ACCESS_KEY); they are never written to a file. The SAMPLE/NACC/ folder is not part of git (data use agreement).

USAGE (from the project folder):
    python code/NACC/download_scan_t1.py manifest
    python code/NACC/download_scan_t1.py add-unmeasured
    python code/NACC/download_scan_t1.py download
    python code/NACC/download_scan_t1.py check
"""
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QUICK = os.path.join(PROJECT, "SAMPLE", "NACC", "quick_access")
OUT = os.path.join(PROJECT, "SAMPLE", "NACC", "scan_t1")
ZIPS = os.path.join(OUT, "zips")
MANIFEST = os.path.join(OUT, "manifest.csv")
BUCKET, PREFIX = "naccmri-quickaccess-sub", "scan/MRI/"
MAX_DAYS = 365          # the CDR visit must be within this many days of the scan
WORKERS = 8


def s3():
    import boto3
    from botocore.config import Config
    if not (os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY")):
        sys.exit("Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY (NACC SCAN image keys) first.")
    return boto3.client("s3", region_name="us-west-2", config=Config(retries={"max_attempts": 10, "mode": "adaptive"},
                                                                     max_pool_connections=WORKERS * 2))


def make_manifest():
    client = s3()
    files = {}
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=PREFIX):
        for o in page.get("Contents", []):
            m = re.search(r"_I(\d+)_", o["Key"])
            if m:
                files[m.group(1)] = (o["Key"], o["Size"])
    print(f"Files in SCAN MRI storage: {len(files):,}")

    sbm = pd.read_csv(os.path.join(QUICK, "scan_clariti_mri", "investigator_scan_clariti_mrisbm_nacc75.csv"),
                      dtype={"LONIIMAGET1": str}, usecols=["NACCID", "NACCADC", "SCANDT", "LONIIMAGET1"])
    sbm = sbm[sbm["LONIIMAGET1"].isin(files)].copy()
    sbm["SCANDT"] = pd.to_datetime(sbm["SCANDT"], errors="coerce")
    sbm = sbm.dropna(subset=["SCANDT"])
    uds = pd.read_csv(os.path.join(QUICK, "investigator_nacc75.csv"), low_memory=False,
                      usecols=["NACCID", "VISITDATE", "CDRGLOB", "CDRSUM", "NACCAGE", "NACCUDSD", "EDUC", "NACCMMSE"])
    uds["VISITDATE"] = pd.to_datetime(uds["VISITDATE"], errors="coerce")
    uds = uds[uds["CDRGLOB"].isin([0, 0.5, 1, 2, 3]) & uds["VISITDATE"].notna()]

    pairs = sbm.merge(uds, on="NACCID")
    pairs["DAYS_APART"] = (pairs["VISITDATE"] - pairs["SCANDT"]).dt.days.abs()
    closest = pairs.sort_values("DAYS_APART").groupby("LONIIMAGET1").head(1)
    closest = closest[closest["DAYS_APART"] <= MAX_DAYS]
    one = closest.sort_values(["SCANDT", "LONIIMAGET1"]).groupby("NACCID").head(1).copy()   # earliest scan per person
    one["S3_KEY"] = one["LONIIMAGET1"].map(lambda i: files[i][0])
    one["SIZE_BYTES"] = one["LONIIMAGET1"].map(lambda i: files[i][1])
    one["FILE"] = one["S3_KEY"].str.split("/").str[-1]
    one = one.sort_values("NACCID")[["NACCID", "NACCADC", "LONIIMAGET1", "SCANDT", "VISITDATE", "DAYS_APART", "CDRGLOB",
                                     "CDRSUM", "NACCUDSD", "NACCAGE", "EDUC", "NACCMMSE", "FILE", "S3_KEY", "SIZE_BYTES"]]
    assert one["NACCID"].is_unique and one["LONIIMAGET1"].is_unique
    os.makedirs(OUT, exist_ok=True)
    one.to_csv(MANIFEST, index=False)
    print(f"Manifest: {len(one):,} people, one T1 scan each, {one['SIZE_BYTES'].sum() / 1024**3:.1f} GiB")
    print("People per global CDR:", one["CDRGLOB"].value_counts().sort_index().to_dict())


def add_unmeasured():
    """Add SCAN people who have a T1 scan in storage but no row in the brain-measurement table (NACC did not
    measure their scan, so `manifest` missed them). Only people with exactly ONE T1 file in storage and ONE T1
    scan date in the quality table are added, so the file and its date cannot be mixed up. Uses the storage
    listing saved in SAMPLE/NACC/storage_listings (no keys needed). Rows get T1_SOURCE = "quality table"."""
    man = pd.read_csv(MANIFEST, dtype={"LONIIMAGET1": str})
    if "T1_SOURCE" in man.columns:
        man = man[man["T1_SOURCE"] != "quality table"]
    man["T1_SOURCE"] = "brain-measurement table"
    rows = []
    for line in open(os.path.join(PROJECT, "SAMPLE", "NACC", "storage_listings", "list_scan_mri.txt")):
        m = re.search(r"(\d+) (scan/MRI/SCAN_(NACC\d+)_I(\d+)_(.*)\.zip)", line)
        if m:
            rows.append(dict(SIZE_BYTES=int(m.group(1)), S3_KEY=m.group(2), NACCID=m.group(3), LONIIMAGET1=m.group(4),
                             DESC=m.group(5).upper()))
    st = pd.DataFrame(rows)
    st = st[st["DESC"].str.contains("MPRAGE|FSPGR|SPGR|BRAVO|TFE|T1")
            & ~st["DESC"].str.contains("FLAIR|T2|DWI|DTI|ASL|SWI")]
    sbm = pd.read_csv(os.path.join(QUICK, "scan_clariti_mri", "investigator_scan_clariti_mrisbm_nacc75.csv"),
                      usecols=["NACCID"])
    st = st[~st["NACCID"].isin(set(sbm["NACCID"]))]
    st = st[st.groupby("NACCID")["NACCID"].transform("size") == 1]
    qc = pd.read_csv(os.path.join(QUICK, "scan_clariti_mri", "investigator_scan_clariti_mriqc_nacc75.csv"),
                     low_memory=False, usecols=["NACCID", "NACCADC", "SERIESTYPE", "STUDYDATE"])
    qc = qc[(qc["SERIESTYPE"] == "T1w") & qc["NACCID"].isin(set(st["NACCID"]))].drop_duplicates(["NACCID", "STUDYDATE"])
    qc = qc[qc.groupby("NACCID")["NACCID"].transform("size") == 1]
    st = st.merge(qc[["NACCID", "NACCADC", "STUDYDATE"]], on="NACCID")
    st["SCANDT"] = pd.to_datetime(st["STUDYDATE"])
    uds = pd.read_csv(os.path.join(QUICK, "investigator_nacc75.csv"), low_memory=False,
                      usecols=["NACCID", "VISITDATE", "CDRGLOB", "CDRSUM", "NACCAGE", "NACCUDSD", "EDUC", "NACCMMSE"])
    uds["VISITDATE"] = pd.to_datetime(uds["VISITDATE"], errors="coerce")
    uds = uds[uds["CDRGLOB"].isin([0, 0.5, 1, 2, 3]) & uds["VISITDATE"].notna()]
    p = st.merge(uds, on="NACCID")
    p["DAYS_APART"] = (p["VISITDATE"] - p["SCANDT"]).dt.days.abs()
    p = p[p["DAYS_APART"] <= MAX_DAYS].sort_values("DAYS_APART").groupby("NACCID").head(1).copy()
    p["FILE"] = p["S3_KEY"].str.split("/").str[-1]
    p["T1_SOURCE"] = "quality table"
    p["SCANDT"] = p["SCANDT"].dt.strftime("%Y-%m-%d")
    p["VISITDATE"] = p["VISITDATE"].dt.strftime("%Y-%m-%d")
    out = pd.concat([man, p[man.columns]], ignore_index=True).sort_values("NACCID")
    assert out["NACCID"].is_unique and out["FILE"].is_unique
    out.to_csv(MANIFEST, index=False)
    print(f"Added {len(p):,} people (manifest now {len(out):,}); their CDR:",
          p["CDRGLOB"].value_counts().sort_index().to_dict(), f"; {p['SIZE_BYTES'].sum() / 1024**3:.1f} GiB")


def download():
    from boto3.s3.transfer import TransferConfig
    client = s3()
    man = pd.read_csv(MANIFEST, dtype={"LONIIMAGET1": str})
    os.makedirs(ZIPS, exist_ok=True)
    todo = [r for r in man.itertuples() if not (os.path.exists(os.path.join(ZIPS, r.FILE))
                                                 and os.path.getsize(os.path.join(ZIPS, r.FILE)) == r.SIZE_BYTES)]
    total = man["SIZE_BYTES"].sum()
    done_bytes = total - sum(r.SIZE_BYTES for r in todo)
    print(f"{len(man) - len(todo):,} of {len(man):,} files already complete; downloading {len(todo):,} "
          f"({sum(r.SIZE_BYTES for r in todo) / 1024**3:.1f} GiB)", flush=True)

    def fetch(r):
        dest, part = os.path.join(ZIPS, r.FILE), os.path.join(ZIPS, r.FILE + ".part")
        for attempt in range(5):
            try:
                client.download_file(BUCKET, r.S3_KEY, part, Config=TransferConfig(max_concurrency=2))
                if os.path.getsize(part) == r.SIZE_BYTES:
                    os.replace(part, dest)
                    return r.SIZE_BYTES
                raise IOError(f"size {os.path.getsize(part)} != {r.SIZE_BYTES}")
            except Exception as e:
                last = e
                time.sleep(5 * (attempt + 1))
        print(f"FAILED: {type(last).__name__} (file name not printed: it contains a NACC ID; 'check' counts what is missing)", flush=True)
        return 0

    start, n, failed = time.time(), 0, 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for fut in as_completed([pool.submit(fetch, r) for r in todo]):
            got = fut.result()
            n += 1
            failed += got == 0
            done_bytes += got
            if n % 100 == 0 or n == len(todo):
                rate = (done_bytes - (total - sum(r.SIZE_BYTES for r in todo))) / max(time.time() - start, 1)
                left = (total - done_bytes) / rate / 3600 if rate else float("nan")
                print(f"{time.strftime('%H:%M')}  {n:,}/{len(todo):,} files  {done_bytes / 1024**3:.1f}/"
                      f"{total / 1024**3:.1f} GiB  {rate / 1024**2:.1f} MB/s  about {left:.1f} h left  failed {failed}",
                      flush=True)
    print("Download finished." if not failed else f"Download finished with {failed} failures: run it again.")


def check():
    man = pd.read_csv(MANIFEST, dtype={"LONIIMAGET1": str})
    sizes = {f: os.path.getsize(os.path.join(ZIPS, f)) for f in os.listdir(ZIPS)} if os.path.isdir(ZIPS) else {}
    ok = sum(sizes.get(r.FILE) == r.SIZE_BYTES for r in man.itertuples())
    partial = [f for f in sizes if f.endswith(".part")]
    print(f"Complete: {ok:,} of {len(man):,} files | partial files: {len(partial)} | "
          f"on disk {sum(sizes.values()) / 1024**3:.1f} GiB")
    return ok == len(man)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "manifest":
        make_manifest()
    elif step == "add-unmeasured":
        add_unmeasured()
    elif step == "download":
        download()
    elif step == "check":
        sys.exit(0 if check() else 1)
    else:
        sys.exit(__doc__)
