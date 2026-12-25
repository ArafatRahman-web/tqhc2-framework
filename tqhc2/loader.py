"""Loader: verify the TQH-C2 archives and build one flow table.

In:  the four Zenodo archives in data/raw/ (names unchanged) and a list of testbeds.
Out: a pandas DataFrame, one row per labelled flow, cached as data/cache/flows_<testbeds>.csv.gz.

Only the label archives are read: each cell's labeled.jsonl is joined to its conn.log by uid.
Every label is kept; the `role` column says how the harness uses each flow:
  c2 -> class 1, benign -> class 0, benign_external -> scored separately, recon -> excluded.
"""
import gzip
import hashlib
import io
import json
import os
import shutil
import urllib.request
import zipfile

import pandas as pd

# Published SHA-256 checksums (SHA256SUMS_v125.txt, Zenodo DOI 10.5281/zenodo.23905375)
EXPECTED_SHA256 = {
    "TQH-C2_labels_v110.zip": "9a76cf80d1e9b920b3758df8e8c117da0ee0df6fa5dd81a8c7bb53c9d388ef58",
    "TQH-C2_labels_D.zip": "10d8e4ef6edd5416ae2d866d93e6165d174049c85a1ffa6861958784cabc2dc2",
    "TQH-C2_features_v110.zip": "c68ab96cd429bf2b999be9d1b6467cf9860b7292e9fc3ead5e79680215723617",
    "TQH-C2_features_D.zip": "5f1c6c26329f2d68079514b3cfc926931f4fcfe34284862b2681bf213d11a412",
}
ZENODO_FILES = "https://zenodo.org/records/23905375/files"
LABEL_ARCHIVE = {"A": "TQH-C2_labels_v110.zip", "B": "TQH-C2_labels_v110.zip",
                 "C": "TQH-C2_labels_v110.zip", "D": "TQH-C2_labels_D.zip"}
ROLE = {"malicious_c2": "c2", "benign": "benign", "benign_external": "benign_external",
        "malicious_recon": "recon"}

# Columns copied from the label record (r) or the Zeek conn record (c). Identity and content
# columns are kept for audit only; features.py decides what a model may see.
FROM_LABEL = ["orig_h", "resp_h", "orig_p", "resp_p", "proto", "conn_state", "history",
              "ja4", "ja4s", "ja4h", "server_name", "duration", "orig_bytes", "resp_bytes",
              "orig_pkts", "resp_pkts"]
FROM_CONN = ["service", "orig_ip_bytes", "resp_ip_bytes", "missed_bytes"]


class ChecksumError(RuntimeError):
    pass


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify(raw_dir, names=None, expected=EXPECTED_SHA256):
    """Return {archive: sha256}. Raise ChecksumError if any archive is missing or differs."""
    names = names or sorted(expected)
    found, problems = {}, []
    for name in names:
        path = os.path.join(raw_dir, name)
        if not os.path.exists(path):
            problems.append(f"missing: {name}")
            continue
        found[name] = sha256(path)
        if found[name] != expected[name]:
            problems.append(f"checksum mismatch: {name}")
    if problems:
        raise ChecksumError("; ".join(problems))
    return found


def download(raw_dir, names, base=ZENODO_FILES):
    """Fetch the archives that are not in raw_dir yet. verify() then checks them like any other."""
    os.makedirs(raw_dir, exist_ok=True)
    for name in names:
        path = os.path.join(raw_dir, name)
        if not os.path.exists(path):
            with urllib.request.urlopen(f"{base}/{name}") as r, open(path + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(path + ".part", path)


def archives_for(testbeds):
    return sorted({LABEL_ARCHIVE[t] for t in testbeds})


def _read_cell(z, cell_dir):
    conn = {}
    for line in io.TextIOWrapper(z.open(cell_dir + "/conn.log"), encoding="utf-8"):
        c = json.loads(line)
        conn[c["uid"]] = c
    rows = []
    for line in io.TextIOWrapper(z.open(cell_dir + "/labeled.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        c = conn.get(r["uid"], {})
        row = {"testbed": r["profile"], "cell": cell_dir.rsplit("/", 1)[-1],
               "interval_s": r["interval_s"], "jitter_pct": r["jitter_pct"], "uid": r["uid"],
               "label": r["label"], "role": ROLE.get(r["label"], "other")}
        row.update({k: r.get(k) for k in FROM_LABEL})
        row.update({k: c.get(k) for k in FROM_CONN})
        rows.append(row)
    return rows


def build(raw_dir, testbeds):
    rows = []
    for name in archives_for(testbeds):
        with zipfile.ZipFile(os.path.join(raw_dir, name)) as z:
            cells = sorted(n.rsplit("/", 1)[0] for n in z.namelist() if n.endswith("/labeled.jsonl"))
            for cell_dir in cells:
                if cell_dir.split("/")[0] in testbeds:
                    rows.extend(_read_cell(z, cell_dir))
    df = pd.DataFrame(rows)
    for col in ["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts",
                "orig_ip_bytes", "resp_ip_bytes", "missed_bytes"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["y"] = df["role"].map({"c2": 1, "benign": 0})
    return df


def load(raw_dir, cache_dir, testbeds, verify_checksums=True):
    """Verify the archives needed for `testbeds`, then return the flow table (cached)."""
    testbeds = sorted(testbeds)
    checksums = verify(raw_dir, archives_for(testbeds)) if verify_checksums else {}
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, f"flows_{''.join(testbeds)}.csv.gz")
    if os.path.exists(cache):
        df = pd.read_csv(cache, low_memory=False)
    else:
        df = build(raw_dir, testbeds)
        with gzip.open(cache, "wt", newline="") as f:
            df.to_csv(f, index=False)
    return df, checksums
