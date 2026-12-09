"""Table of the OASIS-1 scan sessions (age, sex, CDR, MMSE, brain volumes, file paths), read from the unpacked scans.
Usage: python code/OASIS-1/build_oasis1_table.py   (reads SAMPLE/OASIS-1/extracted/OASIS1/, writes SAMPLE/OASIS-1/tables/oasis1_sessions.csv)
"""
import os, re, csv, glob
import nibabel as nib
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the project folder
EXT = os.path.join(BASE, "SAMPLE", "OASIS-1", "extracted", "OASIS1")
OUT = os.path.join(BASE, "SAMPLE", "OASIS-1", "tables", "oasis1_sessions.csv")
KEYS = {"AGE":"age","M/F":"sex","HAND":"hand","EDUC":"educ","SES":"ses","CDR":"cdr","MMSE":"mmse",
        "eTIV":"etiv","ASF":"asf","nWBV":"nwbv"}
cols = ["session_id","subject_id","mr_number","age","sex","hand","educ","ses","cdr","mmse","etiv","asf","nwbv",
        "n_scans","raw_vox_res","masked_path","unmasked_path","fseg_path","shape","voxel_size_mm","dtype","missing"]
rows = []
for d in sorted(glob.glob(os.path.join(EXT, "OAS1_*"))):
    sid = os.path.basename(d)
    r = {c: "" for c in cols}
    r["session_id"] = sid; r["subject_id"] = sid[:9]; r["mr_number"] = int(sid.split("MR")[1])
    txt = os.path.join(d, sid + ".txt")
    miss = []
    if os.path.isfile(txt):
        lines = open(txt, encoding="latin-1").read().splitlines()
        scans = 0
        for ln in lines:
            m = re.match(r"^([A-Za-z/]+):\s*(.*?)\s*$", ln)
            if m and m.group(1) in KEYS: r[KEYS[m.group(1)]] = m.group(2)
            if re.match(r"^mpr-\d+\s+MPRAGE", ln): scans += 1
            m = re.match(r"^Vox res \(mm\):\s*(.*?)\s*$", ln)
            if m and not r["raw_vox_res"]: r["raw_vox_res"] = m.group(1)
        r["n_scans"] = scans
    else: miss.append("txt")
    def one(pat, key):
        f = [x for x in glob.glob(os.path.join(d, pat))]
        if len(f) != 1: miss.append(key); return None
        r[key + "_path"] = os.path.relpath(f[0], EXT).replace("\\", "/")
        return f[0]
    mk = one("*_t88_masked_gfc.img", "masked")
    one("*_t88_gfc.img", "unmasked")
    one("*_fseg.img", "fseg")
    if mk:
        try:
            im = nib.load(mk[:-4] + ".hdr")
            r["shape"] = "x".join(map(str, im.shape))
            r["voxel_size_mm"] = "x".join("%g" % z for z in im.header.get_zooms()[:3])
            r["dtype"] = str(im.get_data_dtype())
        except Exception as e: miss.append("hdr:" + repr(e))
    r["missing"] = ";".join(miss)
    rows.append(r)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
print(len(rows), "rows written")
