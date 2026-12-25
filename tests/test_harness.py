import gzip
import json
import os

import pandas as pd

from tests.conftest import make_flows
from tqhc2 import harness


def _cfg(tmp_path):
    cache = tmp_path / "data" / "cache"
    cache.mkdir(parents=True)
    df = make_flows(testbeds=("B", "D"))
    with gzip.open(cache / "flows_BD.csv.gz", "wt", newline="") as f:
        df.to_csv(f, index=False)
    return dict(name="t", data=dict(raw_dir="data/raw", cache_dir="data/cache", testbeds=["B", "D"],
                                    verify_checksums=False),
                regimes=["loto", "transport_transfer"], feature_sets=["core"], seeds=[0], bootstrap=50,
                detectors=[{"type": "random_forest", "n_estimators": 30},
                           {"type": "random_forest", "n_estimators": 10, "name": "rf_small"}],
                perturbations=[{"type": "padding", "budget": 256}, {"type": "mimicry", "alpha": 1.0}])


def test_end_to_end_outputs_and_manifest(tmp_path):
    cfg = _cfg(tmp_path)
    res, manifest = harness.run(cfg, root=str(tmp_path), log=lambda *_: None)
    out = tmp_path / "results" / "t"
    for f in ("results.csv", "summary.csv", "comparisons.csv", "manifest.json"):
        assert (out / f).exists()
    # 4 splits (B, D held out; B->D, D->B) x 2 detectors x (clean + 2 perturbations)
    assert len(res) == 4 * 2 * 3
    assert res[res.condition != "clean"][["asr", "macro_f1_drop"]].notna().all().all()
    m = json.loads((out / "manifest.json").read_text())
    assert m["config_sha256_12"] == harness.config_hash(cfg) and m["seeds"] == [0]
    assert m["n_benign_external"] > 0 and res.benign_external_fpr.notna().any()
    comp = pd.read_csv(out / "comparisons.csv")
    assert {"p", "p_holm"} <= set(comp.columns)


def test_same_config_same_results(tmp_path):
    cfg = _cfg(tmp_path)
    a, _ = harness.run(cfg, root=str(tmp_path), log=lambda *_: None)
    b, _ = harness.run(cfg, root=str(tmp_path), log=lambda *_: None)
    cols = [c for c in a.columns if c != "latency_us"]
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_resume_reuses_finished_detectors_and_gives_the_same_results(tmp_path):
    cfg, quiet = _cfg(tmp_path), lambda *_: None
    a, _ = harness.run(cfg, root=str(tmp_path), log=quiet)
    partial = tmp_path / "results" / "t" / "partial"
    done = sorted(partial.glob("*.json"))
    assert len(done) == 4 * 2
    for f in done[:3]:                                     # as if the run had stopped early
        f.unlink()
    b, manifest = harness.run(cfg, root=str(tmp_path), log=quiet, resume=True)
    assert manifest["n_resumed"] == 5
    cols = [c for c in a.columns if c != "latency_us"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    _, more = harness.run(dict(cfg, seeds=[0, 1]), root=str(tmp_path), log=quiet, resume=True)
    assert more["n_resumed"] == 8                          # adding a seed keeps the finished one
    _, other = harness.run(dict(cfg, val_frac=0.4), root=str(tmp_path), log=quiet, resume=True)
    assert other["n_resumed"] == 0                         # a setting that matters is never mixed
