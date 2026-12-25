"""Feature schema: the only columns a detector may see.

The schema is an allow-list. A column that is not listed here can never reach a model, so new
columns in a future dataset release (for example HTTP URIs or user agents) cannot leak in.

In:  the flow table from loader.py and a feature-set name ("core" or "core+ja4").
Out: a numeric DataFrame X (one row per flow) in a fixed column order.
"""
import numpy as np
import pandas as pd

RAW = ["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts",
       "orig_ip_bytes", "resp_ip_bytes", "missed_bytes"]
DERIVED = ["bytes_ratio", "orig_mean_pkt", "resp_mean_pkt", "bps", "pkt_ratio"]
CORE = RAW + DERIVED
FINGERPRINT = ["ja4", "ja4s", "ja4h"]          # ablation group, encoded from training data only
IDENTITY = ["orig_h", "resp_h", "orig_p", "resp_p", "service", "history", "conn_state",
            "proto", "server_name", "uid", "cell", "testbed", "label", "role", "y"]
FEATURE_SETS = {"core": CORE, "core+ja4": CORE + FINGERPRINT}


class LeakError(AssertionError):
    pass


def add_derived(df):
    """Recompute the derived features from the raw ones (also used after a perturbation)."""
    df = df.copy()
    df["bytes_ratio"] = df.orig_bytes / (df.resp_bytes + 1)
    df["orig_mean_pkt"] = df.orig_ip_bytes / (df.orig_pkts + 1)
    df["resp_mean_pkt"] = df.resp_ip_bytes / (df.resp_pkts + 1)
    df["bps"] = (df.orig_bytes + df.resp_bytes) / (df.duration + 1e-3)
    df["pkt_ratio"] = df.orig_pkts / (df.resp_pkts + 1)
    return df


def fingerprint_vocab(train):
    return {c: {v: i for i, v in enumerate(sorted(train[c].fillna("").astype(str).unique()))}
            for c in FINGERPRINT if c in train}


def matrix(df, feature_set, vocab=None):
    """Return X for `feature_set`. JA4 codes come from `vocab` (training split); unseen -> -1."""
    cols = FEATURE_SETS[feature_set]
    X = pd.DataFrame(index=df.index)
    for c in CORE:
        X[c] = df[c].astype(float)
    if feature_set == "core+ja4":
        if vocab is None:
            raise ValueError("core+ja4 needs a vocabulary built on the training split")
        for c in FINGERPRINT:
            X[c] = df[c].fillna("").astype(str).map(vocab[c]).fillna(-1).astype(int)
    assert_no_identity(X)
    return X[cols]


def assert_no_identity(X):
    bad = sorted(set(X.columns) & set(IDENTITY))
    if bad:
        raise LeakError(f"identity columns reached the model: {bad}")
    if not np.isfinite(X.select_dtypes("number").to_numpy()).all():
        raise LeakError("non-finite feature values")
