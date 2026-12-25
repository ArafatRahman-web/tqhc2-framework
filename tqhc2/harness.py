"""Evaluation harness: runs one configuration end to end and records everything needed to rerun it.

In:  a configuration dict (see configs/*.yaml).
Out: results/<run>/results.csv     one row per split x feature set x detector x seed x condition
     results/<run>/comparisons.csv McNemar tests between detectors, Holm-corrected
     results/<run>/summary.csv     means over seeds
     results/<run>/manifest.json   config, its hash, seeds, data checksums, versions, timings
"""
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd

from . import __version__, detectors, evaluate, features, loader, perturb, splits


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def _versions():
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "tqhc2": __version__}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "xgboost", "torch", "transformers", "peft"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def _git_commit(root):
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "not under version control"


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def _unit_path(out_dir, cfg, *parts):
    """File that stores one finished detector run. Its name depends on the version, on every setting
    that affects the run and on `parts`, not on which other seeds or detectors the config lists."""
    shared = {k: v for k, v in cfg.items() if k not in ("name", "seeds", "detectors", "regimes", "feature_sets")}
    key = json.dumps([__version__, config_hash(shared), *parts], sort_keys=True)
    return os.path.join(out_dir, "partial", hashlib.sha256(key.encode()).hexdigest()[:16] + ".json")


def run(cfg, root=".", log=print, resume=False):
    """Run `cfg`. Each finished detector is saved at once; resume=True reuses those of an earlier,
    interrupted run of the same config and framework version (for example a lost Colab session)."""
    t0 = time.time()
    out_dir = os.path.join(root, cfg.get("results_dir", "results"), cfg["name"])
    os.makedirs(os.path.join(out_dir, "partial"), exist_ok=True)
    data, checksums = loader.load(os.path.join(root, cfg["data"]["raw_dir"]), os.path.join(root, cfg["data"]["cache_dir"]),
                                  cfg["data"]["testbeds"], cfg["data"].get("verify_checksums", True))
    data = features.add_derived(data)
    flows = data[data.role.isin(["c2", "benign"])].copy()
    external = data[data.role == "benign_external"]
    log(f"{len(flows):,} flows ({int(flows.y.sum()):,} C2); {len(external):,} benign_external scored separately; "
        f"{int((data.role == 'recon').sum()):,} recon excluded")

    rows, comps, reused = [], [], 0
    for s in splits.make(flows, cfg["regimes"], cfg.get("cell_folds", 4)):
        test = flows.loc[s.test]
        ext = external[external.testbed.isin(test.testbed.unique()) & external.cell.isin(test.cell.unique())]
        for fs in cfg["feature_sets"]:
            for seed in cfg["seeds"]:
                seed_everything(seed)
                fit_i, val_i = splits.validation_split(flows, s.train, seed, cfg.get("val_frac", 0.2))
                vocab = features.fingerprint_vocab(flows.loc[s.train]) if fs == "core+ja4" else None
                X = lambda d: features.matrix(d, fs, vocab)          # noqa: E731
                preds = {}
                for spec in cfg["detectors"]:
                    unit = _unit_path(out_dir, cfg, s.regime, s.test_id, fs, seed, spec)
                    if resume and os.path.exists(unit):
                        with open(unit) as f:
                            saved = json.load(f)
                        rows.extend(saved["rows"])
                        preds[saved["label"]] = np.array(saved["pred"])
                        reused += 1
                        continue
                    first_row = len(rows)
                    det = detectors.build(spec, seed)
                    tr, va = flows.loc[fit_i], flows.loc[val_i]
                    det.fit(tr, X(tr), tr.y.to_numpy())
                    thr = evaluate.choose_threshold(va.y, det.predict_proba(va, X(va)))
                    if cfg.get("refit_on_full_train", True):     # refit on all training cells
                        full = flows.loc[s.train]
                        det = detectors.build(spec, seed).fit(full, X(full), full.y.to_numpy())
                    t1 = time.time()
                    p = det.predict_proba(test, X(test))
                    latency = (time.time() - t1) / len(test) * 1e6
                    pred = (p >= thr).astype(int)
                    preds[det.label] = pred
                    base = dict(regime=s.regime, test=s.test_id, features=fs, detector=det.label, seed=seed, threshold=thr)
                    m = evaluate.metrics(test.y, p, thr)
                    lo, hi = evaluate.cluster_bootstrap_ci(test.y, pred, test.cell, cfg.get("bootstrap", 1000), seed)
                    ext_fpr = float((det.predict_proba(ext, X(ext)) >= thr).mean()) if len(ext) else np.nan
                    rows.append(dict(base, condition="clean", **m, f1_ci_low=lo, f1_ci_high=hi,
                                     benign_external_fpr=ext_fpr, asr=np.nan, macro_f1_drop=np.nan, latency_us=latency))
                    log(f"{s.regime:18s} {s.test_id:14s} {fs:8s} {det.label:14s} seed {seed}  macro-F1 {m['macro_f1']:.3f}  "
                        f"[{lo:.3f}, {hi:.3f}]  FPR {m['fpr']:.3f}")
                    for pspec in cfg.get("perturbations", []):
                        adv = perturb.apply(test, pspec, seed)
                        bad = perturb.check_realisable(test, adv)
                        if bad:
                            raise AssertionError(f"{perturb.label(pspec)} is not realisable: {bad}")
                        pa = det.predict_proba(adv, X(adv))
                        ma = evaluate.metrics(test.y, pa, thr)
                        asr = evaluate.attack_success_rate(test.y, pred, (pa >= thr).astype(int))
                        rows.append(dict(base, condition=perturb.label(pspec), **ma, f1_ci_low=np.nan, f1_ci_high=np.nan,
                                         benign_external_fpr=np.nan, asr=asr,
                                         macro_f1_drop=m["macro_f1"] - ma["macro_f1"], latency_us=np.nan))
                        log(f"{'':18s} {'':14s} {'':8s} {det.label:14s} seed {seed}  {perturb.label(pspec):14s} "
                            f"macro-F1 {ma['macro_f1']:.3f}  ASR {asr:.3f}")
                    with open(unit + ".part", "w") as f:
                        json.dump(dict(label=det.label, rows=rows[first_row:], pred=pred.tolist()), f)
                    os.replace(unit + ".part", unit)
                for a, b in combinations(sorted(preds), 2):
                    comps.append(dict(regime=s.regime, test=s.test_id, features=fs, seed=seed, a=a, b=b,
                                      **evaluate.mcnemar(test.y.to_numpy(), preds[a], preds[b])))

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "results.csv"), index=False)
    if comps:
        comp = pd.DataFrame(comps)
        comp["p_holm"] = evaluate.holm(comp.p)
        comp.to_csv(os.path.join(out_dir, "comparisons.csv"), index=False)
    summary = (res.groupby(["regime", "test", "features", "detector", "condition"])
               [["macro_f1", "pr_auc", "fpr", "c2_recall", "asr", "macro_f1_drop"]].agg(["mean", "std"]).round(4))
    summary.to_csv(os.path.join(out_dir, "summary.csv"))
    manifest = dict(run=cfg["name"], config=cfg, config_sha256_12=config_hash(cfg), seeds=cfg["seeds"],
                    data_sha256=checksums, git_commit=_git_commit(root), versions=_versions(),
                    n_rows=len(res), n_resumed=reused, n_flows=len(flows), n_c2=int(flows.y.sum()), n_benign_external=len(external),
                    started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), seconds=round(time.time() - t0, 1))
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    log(f"done in {manifest['seconds']} s: {len(res)} result rows -> {out_dir}")
    return res, manifest
