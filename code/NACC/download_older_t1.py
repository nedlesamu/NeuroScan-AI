"""
Download the T1 scans of the OLDER NACC MRI set (investigator/MRI, 2005-2021) for people NOT in the SCAN download
=================================================================================================================
NACC request #20511. Each file in s3://naccmri-quickaccess-sub/investigator/MRI/all/nifti/ is a zip of a whole
scan session (every series, already converted to NIfTI), about 65 MB on average. To avoid downloading whole
sessions, this script reads only the zip's table of contents (a few kB at the end of the file, by ranged reads)
and then downloads only the T1 member.

  manifest   people with a T1 scan (MRIT1 = 1), a NIfTI zip in storage and a global CDR from a visit within 365 days
             (the earliest such scan per person), who are NOT in SAMPLE/NACC/scan_t1/manifest.csv
             -> SAMPLE/NACC/older_t1/manifest.csv  (no keys needed: uses the saved storage listing)
  probe      lists the contents of 5 zips (names with digits hidden) to check how the T1 member is named
  download   picks the T1 member of each zip (name says MPRAGE / SPGR / T1 / BRAVO / TFE, not T2 / FLAIR / DTI / ...;
             the largest one if several) and saves it as SAMPLE/NACC/older_t1/nifti/<NACCID>.nii.gz. Every zip's member
             list goes to SAMPLE/NACC/older_t1/members_log.csv. Stopping and restarting is safe (done people are skipped).
  check      counts what is done

The NACC image keys must be in the environment (AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY) or in an AWS profile
(AWS_PROFILE); they are never written by this script. SAMPLE/NACC/ is not part of git (data use agreement).

USAGE (from the project folder):  .venv/bin/python code/NACC/download_older_t1.py manifest | probe | download | check
"""
import gzip
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QUICK = os.path.join(PROJECT, "SAMPLE", "NACC", "quick_access")
OUT = os.path.join(PROJECT, "SAMPLE", "NACC", "older_t1")
NIFTI = os.path.join(OUT, "nifti")
MANIFEST = os.path.join(OUT, "manifest.csv")
MEMBERS_LOG = os.path.join(OUT, "members_log.csv")
BUCKET, PREFIX = "naccmri-quickaccess-sub", "investigator/MRI/all/nifti/"
MAX_DAYS = 365
WORKERS = 8
T1_WORDS = re.compile(r"MPRAGE|MP-RAGE|MP_RAGE|SPGR|BRAVO|TFE|T1|MPR", re.I)
NOT_T1 = re.compile(r"(?<![A-Z])T2|FLAIR|DTI|DWI|DIFF|ASL|BOLD|REST|FMRI|PERF|SWI|LOCAL|SCOUT|CALIB|FIELD|PD|ADC|TRACE|MASK|SEG|"
                    r"POST|GAD|\+C|CONTRAST",
                    re.I)


def make_manifest():
    nifti = set()
    for line in open(os.path.join(PROJECT, "SAMPLE", "NACC", "storage_listings", "list_all_nifti.txt")):
        if line.strip():
            nifti.add(line.split()[-1].split("/")[-1])
    old = pd.read_csv(os.path.join(QUICK, "investigator_mri_nacc75.csv"), low_memory=False,
                      usecols=["NACCID", "NACCADC", "MRIYR", "MRIMO", "MRIDY", "NACCMRFI", "MRIT1", "MRIFIELD", "MRIMANU"])
    old["FILE"] = old["NACCMRFI"].astype(str).str.replace(r"\.zip$", "ni.zip", regex=True)
    old["SCANDT"] = pd.to_datetime(dict(year=old["MRIYR"], month=old["MRIMO"], day=old["MRIDY"]), errors="coerce")
    old = old[(old["MRIT1"] == 1) & old["FILE"].isin(nifti) & old["SCANDT"].notna()]
    uds = pd.read_csv(os.path.join(QUICK, "investigator_nacc75.csv"), low_memory=False,
                      usecols=["NACCID", "VISITDATE", "CDRGLOB", "CDRSUM", "NACCAGE", "NACCUDSD", "EDUC", "NACCMMSE"])
    uds["VISITDATE"] = pd.to_datetime(uds["VISITDATE"], errors="coerce")
    uds = uds[uds["CDRGLOB"].isin([0, 0.5, 1, 2, 3]) & uds["VISITDATE"].notna()]
    p = old.merge(uds, on="NACCID")
    p["DAYS_APART"] = (p["VISITDATE"] - p["SCANDT"]).dt.days.abs()
    p = p[p["DAYS_APART"] <= MAX_DAYS].sort_values("DAYS_APART").groupby("FILE").head(1)
    p = p.sort_values(["SCANDT", "FILE"]).groupby("NACCID").head(1)
    scan = pd.read_csv(os.path.join(PROJECT, "SAMPLE", "NACC", "scan_t1", "manifest.csv"), usecols=["NACCID"])
    p = p[~p["NACCID"].isin(set(scan["NACCID"]))].copy()
    p["S3_KEY"] = PREFIX + p["FILE"]
    p["SCANDT"] = p["SCANDT"].dt.strftime("%Y-%m-%d")
    p["VISITDATE"] = p["VISITDATE"].dt.strftime("%Y-%m-%d")
    p = p.sort_values("NACCID")[["NACCID", "NACCADC", "SCANDT", "VISITDATE", "DAYS_APART", "CDRGLOB", "CDRSUM",
                                 "NACCUDSD", "NACCAGE", "EDUC", "NACCMMSE", "MRIFIELD", "MRIMANU", "FILE", "S3_KEY"]]
    assert p["NACCID"].is_unique
    os.makedirs(OUT, exist_ok=True)
    p.to_csv(MANIFEST, index=False)
    print(f"Manifest: {len(p):,} people not in the SCAN download; CDR:",
          p["CDRGLOB"].value_counts().sort_index().to_dict())


_local = threading.local()


def s3():
    if not hasattr(_local, "client"):
        import boto3
        from botocore.config import Config
        _local.client = boto3.client("s3", region_name="us-west-2",
                                     config=Config(retries={"max_attempts": 10, "mode": "adaptive"}))
    return _local.client


class S3File(io.RawIOBase):
    """A read-only, seekable view of one S3 object; every read is a ranged GET."""

    def __init__(self, key):
        self.key, self.pos = key, 0
        self.size = s3().head_object(Bucket=BUCKET, Key=key)["ContentLength"]
        self.fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def prefetch(self, start, end):
        """Download bytes start..end-1 in one request and serve later reads in that range from memory."""
        end = min(end, self.size)
        self.cache_start = start
        self.cache = s3().get_object(Bucket=BUCKET, Key=self.key, Range=f"bytes={start}-{end - 1}")["Body"].read()
        self.fetched += len(self.cache)

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        c = getattr(self, "cache", None)
        if c is not None and self.cache_start <= self.pos < self.cache_start + len(c):
            data = c[self.pos - self.cache_start: self.pos - self.cache_start + len(b)]
            b[:len(data)] = data
            self.pos += len(data)
            return len(data)
        end = min(self.pos + len(b), self.size) - 1
        data = s3().get_object(Bucket=BUCKET, Key=self.key, Range=f"bytes={self.pos}-{end}")["Body"].read()
        b[:len(data)] = data
        self.pos += len(data)
        self.fetched += len(data)
        return len(data)


def open_zip(key, buffer=1 << 16):
    raw = S3File(key)
    return raw, zipfile.ZipFile(io.BufferedReader(raw, buffer))


def describe(z, infos):
    """For each NIfTI member: folder name, and from its .json sidecar (dcm2niix) the series name, 2D/3D and
    slice thickness. Only the small .json files are read."""
    names = {i.filename for i in infos}
    out = []
    for i in infos:
        if not re.search(r"\.nii(\.gz)?$", i.filename, re.I):
            continue
        stem = re.sub(r"\.nii(\.gz)?$", "", i.filename, flags=re.I)
        meta = {}
        if stem + ".json" in names:
            try:
                meta = json.loads(z.read(stem + ".json"))
            except Exception:
                meta = {}
        text = " ".join([os.path.dirname(i.filename), str(meta.get("SeriesDescription", "")),
                         str(meta.get("ProtocolName", ""))])
        out.append(dict(info=i, text=text, acq=str(meta.get("MRAcquisitionType", "")),
                        thick=meta.get("SliceThickness"), size=i.file_size))
    return out


def pick_t1(items):
    """The T1 member: name says T1 / MPRAGE / SPGR / ... and not T2 / FLAIR / DTI / contrast-injected (POST) ...;
    3D preferred, then the thinnest slices (skips 2 mm reformats), then the largest file."""
    c = [d for d in items if T1_WORDS.search(d["text"]) and not NOT_T1.search(d["text"])]

    def thickness(d):
        try:
            return float(d["thick"])
        except (TypeError, ValueError):
            return 99.0
    return max(c, key=lambda d: (d["acq"] == "3D", -thickness(d), d["size"])) if c else None


def probe():
    man = pd.read_csv(MANIFEST)
    for key in man["S3_KEY"].iloc[:: max(1, len(man) // 8)][:8]:
        raw, z = open_zip(key)
        items = describe(z, [i for i in z.infolist() if not i.is_dir()])
        t1 = pick_t1(items)
        mask = lambda t: re.sub(r"[0-9]{3,}", "#", t)
        print(f"zip {raw.size / 1e6:.0f} MB, {len(items)} scans, read {raw.fetched / 1e3:.0f} kB; picked: "
              f"{mask(t1['text']) + ' (' + t1['acq'] + ')' if t1 else 'NONE'}")
        for d in items:
            print(f"   {d['size'] / 1e6:6.1f} MB  {d['acq'] or '?':2}  {d['thick']}  {mask(d['text'])[:90]}")


def fetch(r):
    out = os.path.join(NIFTI, r.NACCID + ".nii.gz")
    raw, z = open_zip(r.S3_KEY)
    items = describe(z, [i for i in z.infolist() if not i.is_dir()])
    best = pick_t1(items)
    log = {"NACCID": r.NACCID, "scans": " | ".join(f"{d['text'].strip()} [{d['acq']}]" for d in items),
           "picked": best["text"].strip() if best else "", "acq": best["acq"] if best else "",
           "slice_thickness": best["thick"] if best else None}
    if best is None:
        return log, 0
    t1 = best["info"]
    # local header (30 bytes + name + extra field, at most 64 kB each) + the compressed data, in one request
    raw.prefetch(t1.header_offset, t1.header_offset + 30 + 2 * 65536 + t1.compress_size)
    part = out + ".part"
    with z.open(t1) as src:
        if t1.filename.lower().endswith(".gz"):
            with open(part, "wb") as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
        else:
            with gzip.open(part, "wb", compresslevel=4) as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
    os.replace(part, out)
    log["bytes_read"] = raw.fetched
    return log, raw.fetched


def download():
    man = pd.read_csv(MANIFEST)
    os.makedirs(NIFTI, exist_ok=True)
    done_log = set()
    if os.path.exists(MEMBERS_LOG):   # people whose zip had no T1 under the current rule are tried again
        log = pd.read_csv(MEMBERS_LOG)
        done_log = set(log.loc[log["picked"].fillna("") != "", "NACCID"])
    todo = [r for r in man.itertuples() if not os.path.exists(os.path.join(NIFTI, r.NACCID + ".nii.gz"))
            and r.NACCID not in done_log]
    print(f"{len(man) - len(todo):,} of {len(man):,} done before; {len(todo):,} to do", flush=True)
    rows, total, t, failed = [], 0, time.time(), 0
    with ThreadPoolExecutor(WORKERS) as pool:
        futs = {pool.submit(fetch, r): r.NACCID for r in todo}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                log, got = f.result()
                rows.append(log)
                total += got
            except Exception as e:
                failed += 1
                print(f"FAILED: {type(e).__name__}", flush=True)
            if n % 50 == 0 or n == len(todo):
                pd.DataFrame(rows).to_csv(MEMBERS_LOG, mode="a", header=not os.path.exists(MEMBERS_LOG), index=False)
                rows = []
                print(f"{time.strftime('%H:%M')}  {n:,}/{len(todo):,}  {total / 1024**3:.1f} GiB read  "
                      f"{total / 1024**2 / max(time.time() - t, 1):.1f} MB/s  failed {failed}", flush=True)
    print("Done." if not failed else f"Done with {failed} failures: run it again.")


def check():
    man = pd.read_csv(MANIFEST)
    have = sum(os.path.exists(os.path.join(NIFTI, p + ".nii.gz")) for p in man["NACCID"])
    log = pd.read_csv(MEMBERS_LOG).drop_duplicates("NACCID", keep="last") if os.path.exists(MEMBERS_LOG) \
        else pd.DataFrame(columns=["picked"])
    print(f"T1 saved: {have:,} of {len(man):,}; zips with no T1 found: {(log['picked'].fillna('') == '').sum():,}")
    return have + (log["picked"].fillna("") == "").sum() >= len(man)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    {"manifest": make_manifest, "probe": probe, "download": download,
     "check": lambda: sys.exit(0 if check() else 1)}.get(step, lambda: sys.exit(__doc__))()
