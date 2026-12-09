"""Selectively extract OASIS-1 discs (streaming, safe). Re-runnable.
Usage: python code/OASIS-1/extract_oasis1.py [disc numbers...]   (default 1..12)
Needs the OASIS-1 archives oasis_cross-sectional_disc1.tar.gz ... disc12.tar.gz in SAMPLE/OASIS-1/ (not kept in the
project: download them again from the OASIS website). Writes SAMPLE/OASIS-1/extracted/OASIS1/.
"""
import os, re, sys, tarfile, shutil

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "SAMPLE", "OASIS-1")
OUT = os.path.join(BASE, "extracted", "OASIS1")
LIMIT = 20 * 1024**3

S = r"OAS1_\d{4}_MR\d+"
PATTERNS = [
    re.compile(r"^disc\d+/(%s)/PROCESSED/MPRAGE/T88_111/[^/]+_t88_masked_gfc\.(img|hdr)$" % S),
    re.compile(r"^disc\d+/(%s)/PROCESSED/MPRAGE/T88_111/[^/]+_t88_gfc\.(img|hdr)$" % S),
    re.compile(r"^disc\d+/(%s)/\1\.txt$" % S),
    re.compile(r"^disc\d+/(%s)/FSL_SEG/[^/]+_fseg\.(img|hdr)$" % S),
]

def match(name):
    if name.startswith("/") or "\\" in name or ".." in name.split("/"):
        return None
    for p in PATTERNS:
        m = p.match(name)
        if m:
            return m.group(1)
    return None

def total_size():
    t = 0
    for r, _, fs in os.walk(OUT):
        for f in fs:
            t += os.path.getsize(os.path.join(r, f))
    return t

def do_disc(n):
    path = os.path.join(BASE, "oasis_cross-sectional_disc%d.tar.gz" % n)
    new = skipped = 0
    try:
        with tarfile.open(path, "r|gz") as tf:
            for m in tf:
                if not m.isreg():
                    continue
                sess = match(m.name)
                if not sess:
                    continue
                d = os.path.join(OUT, sess)
                os.makedirs(d, exist_ok=True)
                dest = os.path.join(d, os.path.basename(m.name))
                if os.path.isfile(dest) and os.path.getsize(dest) == m.size:
                    skipped += 1
                    continue
                src = tf.extractfile(m)
                tmp = dest + ".part"
                with open(tmp, "wb") as o:
                    shutil.copyfileobj(src, o, 1024 * 1024)
                if os.path.getsize(tmp) != m.size:
                    raise IOError("size mismatch " + m.name)
                os.replace(tmp, dest)
                new += 1
                if new % 200 == 0 and total_size() > LIMIT:
                    print("ABORT: extracted size exceeds 20 GB"); sys.exit(2)
        print("disc%d OK: new=%d skipped=%d" % (n, new, skipped), flush=True)
        return True
    except Exception as e:
        print("disc%d FAILED after new=%d: %r" % (n, new, e), flush=True)
        return False

if __name__ == "__main__":
    discs = [int(a) for a in sys.argv[1:]] or list(range(1, 13))
    bad = [n for n in discs if not do_disc(n)]
    print("failed discs:", bad, "| total GB: %.2f" % (total_size() / 1024**3))
