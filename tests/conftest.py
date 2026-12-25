import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tqhc2.features import add_derived  # noqa: E402


def make_flows(seed=0, testbeds=("B", "D"), per_cell=(40, 20, 3)):
    """Synthetic flow table with the same columns as the real one. C2 flows are small and
    regular; benign flows are larger and more varied. Includes identity columns on purpose."""
    rng = np.random.default_rng(seed)
    rows = []
    for tb in testbeds:
        for interval in (30, 300):
            for jitter in (0, 30, 70):
                cell = f"{tb}_i{interval}_j{jitter}"
                n_b, n_c, n_x = per_cell
                for role, n in (("benign", n_b), ("c2", n_c), ("benign_external", n_x)):
                    for i in range(n):
                        c2 = role == "c2"
                        ob = int(rng.integers(80, 200) if c2 else rng.integers(300, 5000))
                        rb = int(rng.integers(100, 300) if c2 else rng.integers(500, 20000))
                        op = int(rng.integers(4, 8) if c2 else rng.integers(6, 40))
                        rp = int(rng.integers(3, 6) if c2 else rng.integers(6, 40))
                        rows.append(dict(
                            testbed=tb, cell=cell, interval_s=interval, jitter_pct=jitter,
                            uid=f"{cell}-{role}-{i}", label={"c2": "malicious_c2"}.get(role, role), role=role,
                            orig_h="10.0.0.5" if c2 else f"10.0.1.{i % 200}", resp_h="10.0.0.9", orig_p=40000 + i,
                            resp_p=443 if c2 else 8443, proto="tcp", conn_state="SF", history="ShADadFf",
                            ja4=f"t13d_{tb}_{'x' if c2 else 'y'}", ja4s=None, ja4h=None, server_name=None, service="ssl",
                            duration=float(rng.uniform(0.01, 0.5) if c2 else rng.uniform(0.5, 20)),
                            orig_bytes=ob, resp_bytes=rb, orig_pkts=op, resp_pkts=rp,
                            orig_ip_bytes=ob + 52 * op, resp_ip_bytes=rb + 52 * rp, missed_bytes=0))
    df = pd.DataFrame(rows)
    df["y"] = df.role.map({"c2": 1, "benign": 0})
    return add_derived(df)


@pytest.fixture
def flows():
    return make_flows()


@pytest.fixture
def binary(flows):
    return flows[flows.role.isin(["c2", "benign"])].copy()
