import numpy as np
import pandas as pd
import pytest

from tqhc2 import perturb
from tqhc2.features import add_derived

NUM = ["orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts", "duration", "orig_ip_bytes", "resp_ip_bytes"]


def test_padding_changes_only_c2_and_never_decreases(flows):
    adv = perturb.pad(flows, 256)
    benign = flows.role != "c2"
    pd.testing.assert_frame_equal(flows.loc[benign, NUM], adv.loc[benign, NUM], check_dtype=False)
    assert (adv[NUM].to_numpy() >= flows[NUM].to_numpy()).all()
    assert (adv.loc[~benign, "orig_bytes"] > flows.loc[~benign, "orig_bytes"]).all()
    assert perturb.check_realisable(flows, adv) == []


def test_padding_amount_for_one_flow():
    row = dict(role="c2", cell="x", interval_s=30, duration=0.1, orig_bytes=90.0, resp_bytes=3000.0,
               orig_pkts=6.0, resp_pkts=4.0, orig_ip_bytes=410.0, resp_ip_bytes=3200.0, missed_bytes=0.0)
    df = add_derived(pd.DataFrame([row]))
    adv = perturb.pad(df, 64)
    assert adv.orig_bytes[0] == 90 + 64 * 1          # 1 data packet (ceil(90/1448))
    assert adv.resp_bytes[0] == 3000 + 64 * 3        # 3 data packets (ceil(3000/1448))
    assert adv.orig_ip_bytes[0] - 410 == adv.orig_bytes[0] - 90


def test_padding_respects_the_mss():
    row = dict(role="c2", cell="x", interval_s=30, duration=0.1, orig_bytes=1400.0, resp_bytes=0.0,
               orig_pkts=2.0, resp_pkts=1.0, orig_ip_bytes=1500.0, resp_ip_bytes=40.0, missed_bytes=0.0)
    df = add_derived(pd.DataFrame([row]))
    adv = perturb.pad(df, 1024)
    assert adv.orig_bytes[0] == perturb.MSS           # capped: 48 bytes of room, not 1,024
    assert adv.resp_bytes[0] == 0                     # no payload, nothing to pad


def test_flows_already_above_the_mss_are_left_alone():
    row = dict(role="c2", cell="x", interval_s=30, duration=0.1, orig_bytes=20000.0, resp_bytes=50.0,
               orig_pkts=2.0, resp_pkts=1.0, orig_ip_bytes=20080.0, resp_ip_bytes=90.0, missed_bytes=0.0)
    df = add_derived(pd.DataFrame([row]))
    adv = perturb.pad(df, 256)
    assert adv.orig_bytes[0] == 20000                 # merged segments in the capture: no room to pad
    assert perturb.check_realisable(df, adv) == []


def test_mimicry_zero_is_identity_and_one_moves_toward_benign(flows):
    same = perturb.mimic(flows, 0.0, seed=1)
    pd.testing.assert_frame_equal(flows[NUM], same[NUM], check_dtype=False)
    adv = perturb.mimic(flows, 1.0, seed=1)
    c2 = flows.role == "c2"
    assert adv.loc[c2, "orig_bytes"].mean() > flows.loc[c2, "orig_bytes"].mean()
    assert perturb.check_realisable(flows, adv) == []


def test_mimicry_keeps_beacons_inside_the_interval(flows):
    adv = perturb.mimic(flows, 1.0, seed=1)
    c2 = flows.role == "c2"
    grown = adv.loc[c2, "duration"] > flows.loc[c2, "duration"]
    assert (adv.loc[c2][grown].duration <= 0.9 * adv.loc[c2][grown].interval_s + 1e-9).all()


def test_check_realisable_catches_violations(flows):
    bad = flows.copy()
    bad.loc[bad.role == "c2", "orig_bytes"] -= 1
    bad.loc[bad.role == "benign", "resp_bytes"] += 1
    problems = perturb.check_realisable(flows, bad)
    assert "a value decreased" in problems and "benign flows changed" in problems


def test_same_seed_same_perturbation(flows):
    a, b = perturb.mimic(flows, 0.5, seed=3), perturb.mimic(flows, 0.5, seed=3)
    assert np.array_equal(a[NUM].to_numpy(), b[NUM].to_numpy())


def test_mimicry_adds_packets_for_added_bytes():
    rows = [dict(role="c2", cell="x", interval_s=30, duration=0.1, orig_bytes=100.0, resp_bytes=100.0,
                 orig_pkts=2.0, resp_pkts=1.0, orig_ip_bytes=180.0, resp_ip_bytes=140.0, missed_bytes=0.0),
            dict(role="benign", cell="x", interval_s=30, duration=1.0, orig_bytes=100.0, resp_bytes=20000.0,
                 orig_pkts=2.0, resp_pkts=1.0, orig_ip_bytes=180.0, resp_ip_bytes=20040.0, missed_bytes=0.0)]
    df = add_derived(pd.DataFrame(rows))
    adv = perturb.mimic(df, 1.0, seed=0)
    assert adv.resp_bytes[0] == 20000 and adv.resp_pkts[0] >= np.ceil(20000 / perturb.MSS)
    assert perturb.check_realisable(df, adv) == []


def test_unknown_perturbation(flows):
    with pytest.raises(ValueError):
        perturb.apply(flows, {"type": "teleport"}, 0)
