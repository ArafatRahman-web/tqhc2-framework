"""Evaluation regimes. Every split keeps whole capture cells together.

In:  the flow table (rows with role c2 or benign) and a regime name.
Out: Split objects (regime, test_id, train_index, test_index). Random per-flow splits are not
offered, because flows of one session or cell would land on both sides.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold


@dataclass
class Split:
    regime: str
    test_id: str
    train: np.ndarray
    test: np.ndarray


def loto(df):
    for tb in sorted(df.testbed.unique()):
        yield Split("loto", tb, df.index[df.testbed != tb].to_numpy(), df.index[df.testbed == tb].to_numpy())


def cell_grouped(df, k=4):
    for tb in sorted(df.testbed.unique()):
        g = df[df.testbed == tb]
        for i, (a, b) in enumerate(GroupKFold(k).split(g, g.y, g.cell)):
            yield Split("cell_grouped", f"{tb}_fold{i}", g.index[a].to_numpy(), g.index[b].to_numpy())


def jitter_heldout(df, train_jitter=0):
    for tb in sorted(df.testbed.unique()):
        g = df[df.testbed == tb]
        yield Split("jitter_heldout", f"{tb}_j{train_jitter}->rest",
                    g.index[g.jitter_pct == train_jitter].to_numpy(), g.index[g.jitter_pct != train_jitter].to_numpy())


def transport_transfer(df, pairs=(("B", "D"), ("D", "B"))):
    for src, dst in pairs:
        if {src, dst} <= set(df.testbed.unique()):
            yield Split("transport_transfer", f"{src}->{dst}",
                        df.index[df.testbed == src].to_numpy(), df.index[df.testbed == dst].to_numpy())


REGIMES = {"loto": loto, "cell_grouped": cell_grouped, "jitter_heldout": jitter_heldout,
           "transport_transfer": transport_transfer}


def make(df, regimes, k=4):
    for name in regimes:
        gen = REGIMES[name](df, k) if name == "cell_grouped" else REGIMES[name](df)
        for s in gen:
            check(df, s)
            yield s


def check(df, s):
    """Refuse a split that leaks: shared cells, or the held-out testbed in training."""
    tr = set(zip(df.loc[s.train, "testbed"], df.loc[s.train, "cell"]))
    te = set(zip(df.loc[s.test, "testbed"], df.loc[s.test, "cell"]))
    if tr & te:
        raise AssertionError(f"{s.regime} {s.test_id}: cells in both train and test: {sorted(tr & te)[:3]}")
    if s.regime == "loto" and s.test_id in set(df.loc[s.train, "testbed"]):
        raise AssertionError(f"loto {s.test_id}: held-out testbed present in training")
    if len(s.train) == 0 or len(s.test) == 0:
        raise AssertionError(f"{s.regime} {s.test_id}: empty side")


def validation_split(df, train_idx, seed, frac=0.2):
    """Hold out whole training cells (about `frac` of them) to set the decision threshold."""
    rng = np.random.default_rng(seed)
    cells = df.loc[train_idx, ["testbed", "cell"]].drop_duplicates().to_numpy().tolist()
    rng.shuffle(cells)
    n_val = max(1, int(round(frac * len(cells))))
    val_cells = {tuple(c) for c in cells[:n_val]}
    key = list(zip(df.loc[train_idx, "testbed"], df.loc[train_idx, "cell"]))
    in_val = np.array([k in val_cells for k in key])
    return train_idx[~in_val], train_idx[in_val]
