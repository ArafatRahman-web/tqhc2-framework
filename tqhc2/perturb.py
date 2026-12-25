"""Perturbation engine (flow-record backend).

In:  a test slice of the flow table, a perturbation spec and a seed.
Out: a copy of the slice in which only C2 flows are changed, with derived features recomputed.

Rules that keep every perturbation realisable by a C2 operator (Chapter 3, Section 3.7):
  1. Only C2 flows change; benign flows are never touched.
  2. Values can only grow: bytes, packets and time can be added, never removed, because the
     C2 messages themselves must still be delivered.
  3. Padding never makes a data packet exceed the MTU (payload capped at the TCP MSS, 1,448 bytes).
  4. A flow may not last longer than 90% of the beacon interval, so check-ins still arrive.

Native jitter needs no perturbation: the framework's 30% and 70% settings are already captured,
and the harness tests them through the jitter-held-out regime.

Some captured flows already carry more bytes per packet than the MSS allows (the capture
merged segments, e.g. through segmentation offload). Padding adds nothing in that direction of
such a flow, and the realisability check flags only violations that a perturbation introduces.

This backend edits Zeek flow records. Zeek does not record per-packet payload sizes, so padding
is applied to a lower bound of data-carrying packets, ceil(bytes / MSS). The PCAP backend, which
rewrites packets and re-extracts features, is the next build step (Chapter 4, Section 4.5).
"""
import numpy as np

from .features import add_derived

MTU, MSS, MAX_DURATION_SHARE = 1500, 1448, 0.9
MIMIC_FIELDS = ["orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts", "duration"]


NUMERIC = ["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts", "orig_ip_bytes", "resp_ip_bytes"]


def _c2(df):
    return (df["role"] == "c2").to_numpy()


def _float_copy(df):
    out = df.copy()
    out[NUMERIC] = out[NUMERIC].astype(float)
    return out


def pad(df, budget, mtu=MTU, mss=MSS, directions=("orig", "resp")):
    """Add up to `budget` bytes to each data-carrying packet of every C2 flow."""
    out = _float_copy(df)
    m = _c2(out)
    for d in directions:
        b, k = out.loc[m, f"{d}_bytes"].to_numpy(float), out.loc[m, f"{d}_pkts"].to_numpy(float)
        n_data = np.minimum(k, np.where(b > 0, np.ceil(b / mss), 0))
        mean_payload = np.divide(b, n_data, out=np.zeros_like(b), where=n_data > 0)
        per_pkt = np.clip(np.minimum(budget, mss - mean_payload), 0, None)
        add = per_pkt * n_data
        out.loc[m, f"{d}_bytes"] = b + add
        out.loc[m, f"{d}_ip_bytes"] = out.loc[m, f"{d}_ip_bytes"].to_numpy(float) + add
    return add_derived(out)


def mimic(df, alpha, seed, benign_pool=None):
    """Move each C2 flow a share `alpha` of the way toward a benign flow of the same cell,
    raising (never lowering) bytes, packets and duration."""
    rng = np.random.default_rng(seed)
    out = _float_copy(df)
    pool = benign_pool if benign_pool is not None else df[df["role"] == "benign"]
    for cell, idx in out.index[_c2(out)].groupby(out.loc[_c2(out), "cell"]).items():
        cand = pool[pool["cell"] == cell]
        if cand.empty:
            continue
        tgt = cand.iloc[rng.integers(0, len(cand), size=len(idx))]
        for f in MIMIC_FIELDS:
            x, t = out.loc[idx, f].to_numpy(float), tgt[f].to_numpy(float)
            new = x + alpha * np.maximum(0.0, t - x)
            if f.endswith("_pkts"):
                new = np.ceil(new)
            if f == "duration":
                cap = MAX_DURATION_SHARE * out.loc[idx, "interval_s"].to_numpy(float)
                new = np.maximum(x, np.minimum(new, cap))
            out.loc[idx, f] = new
        for d in ("orig", "resp"):            # more bytes need enough packets to carry them
            b_new = out.loc[idx, f"{d}_bytes"].to_numpy(float)
            out.loc[idx, f"{d}_pkts"] = np.maximum(out.loc[idx, f"{d}_pkts"].to_numpy(float), np.ceil(b_new / MSS))
        for d in ("orig", "resp"):            # IP bytes grow by the added payload plus headers
            pk0 = df.loc[idx, f"{d}_pkts"].to_numpy(float)
            hdr = np.divide(df.loc[idx, f"{d}_ip_bytes"] - df.loc[idx, f"{d}_bytes"], pk0,
                            out=np.full(len(idx), 40.0), where=pk0 > 0)
            d_bytes = out.loc[idx, f"{d}_bytes"].to_numpy(float) - df.loc[idx, f"{d}_bytes"].to_numpy(float)
            d_pkts = out.loc[idx, f"{d}_pkts"].to_numpy(float) - pk0
            out.loc[idx, f"{d}_ip_bytes"] = df.loc[idx, f"{d}_ip_bytes"].to_numpy(float) + d_bytes + hdr * d_pkts
    return add_derived(out)


def apply(df, spec, seed, benign_pool=None):
    """spec = {"type": "padding", "budget": 256} or {"type": "mimicry", "alpha": 0.5}."""
    if spec["type"] == "padding":
        return pad(df, spec["budget"])
    if spec["type"] == "mimicry":
        return mimic(df, spec["alpha"], seed, benign_pool)
    raise ValueError(f"unknown perturbation {spec['type']}")


def label(spec):
    return f"padding_{spec['budget']}B" if spec["type"] == "padding" else f"mimicry_{spec['alpha']}"


def check_realisable(before, after, mtu=MTU):
    """Return a list of rule violations (empty when the perturbation is realisable)."""
    problems = []
    benign = ~_c2(before)
    num = ["orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts", "duration", "orig_ip_bytes", "resp_ip_bytes"]
    if not np.allclose(before.loc[benign, num].to_numpy(float), after.loc[benign, num].to_numpy(float)):
        problems.append("benign flows changed")
    if (after[num].to_numpy(float) < before[num].to_numpy(float) - 1e-9).any():
        problems.append("a value decreased")
    c2 = _c2(after)
    for d in ("orig", "resp"):               # only violations the perturbation introduced count:
        def per_packet(df):                  # some captured flows already exceed the MSS (offload)
            b, k = df.loc[c2, f"{d}_bytes"].to_numpy(float), df.loc[c2, f"{d}_pkts"].to_numpy(float)
            n = np.minimum(k, np.ceil(b / MSS))
            return np.divide(b, n, out=np.zeros_like(b), where=n > 0)
        was_ok, now = per_packet(before) <= MSS + 1e-6, per_packet(after)
        if (was_ok & (now > MSS + 1e-6)).any():
            problems.append(f"{d}: mean data packet pushed above the MTU")
    changed = after.loc[c2, "duration"].to_numpy(float) > before.loc[c2, "duration"].to_numpy(float) + 1e-9
    over = after.loc[c2, "duration"].to_numpy(float) > MAX_DURATION_SHARE * after.loc[c2, "interval_s"].to_numpy(float) + 1e-9
    if (changed & over).any():
        problems.append("a lengthened flow exceeds 90% of the beacon interval")
    return problems
