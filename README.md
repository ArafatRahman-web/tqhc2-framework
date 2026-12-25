# TQH-C2 Robustness Evaluation Framework

The design-science artifact of the MSc dissertation *Evaluating Large Language Models for Encrypted C2
Malware Traffic Detection and Adversarial Robustness* (Md Abdulla Al Mamun). It evaluates classical and
LLM detectors of encrypted command-and-control (C2) traffic on TQH-C2 v1.2.5
(Zenodo, DOI 10.5281/zenodo.23905375, CC BY 4.0), under leakage-free splits and realisable evasion.

## Reproduce a run in one command

```
python run.py --config configs/smoke_c.yaml --download       # smoke run: Testbed C, one seed, under a minute
python run.py --config configs/full.yaml --download          # full classical run: 4 testbeds, 5 seeds
python run.py --config configs/e1_llm_colab.yaml --download  # LLM side of E1 (GPU; see notebooks/)
```

`--download` fetches the label archives that are missing (31 MB, plus 2 MB for Testbed D).
`--resume` continues an interrupted run: every finished detector is saved in `results/<name>/partial/`.

Each run verifies the dataset checksums, builds the flow table, runs every split, detector, seed and
perturbation in the config, and writes `results/<name>/`:

| File | Contents |
|---|---|
| `results.csv` | one row per split x feature set x detector x seed x condition (clean or perturbed) |
| `comparisons.csv` | exact McNemar tests between detectors, with Holm-corrected p-values |
| `summary.csv` | mean and standard deviation over seeds |
| `manifest.json` | the config and its hash, seeds, dataset SHA-256, git commit, package versions, run time |

The same config and seeds give the same results on CPU (checked by `tests/test_harness.py`). GPU runs
may differ in the last digits. The expected output of the smoke run is in `reference/smoke_c/`; to get
its exact package versions, install `requirements-lock.txt` instead of `requirements.txt`.

## Set up

1. Python 3.10 or newer. In this folder:
   ```
   python -m venv .venv
   .venv\Scripts\activate            (Windows)   or   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   For the LLM detectors also run `pip install -r requirements-llm.txt` (GPU recommended).
2. Data: add `--download` to the first run, or put `TQH-C2_labels_v110.zip` and `TQH-C2_labels_D.zip`
   from Zenodo into `data/raw/` (names unchanged).
3. Check it: `python run.py --config configs/full.yaml --verify-only` (both must say MATCH).
4. Run the tests: `python -m pytest`.

## Modules (`tqhc2/`)

| Module | Takes in | Gives back |
|---|---|---|
| `loader.py` | the Zenodo archives, a list of testbeds | checksums; a flow table (one row per labelled flow, with a `role`) |
| `features.py` | the flow table, a feature set (`core`, `core+ja4`) | an identity-free numeric matrix (allow-list) |
| `serialiser.py` | flow rows, optional labelled examples | fixed key-value text, or a zero/few-shot prompt |
| `splits.py` | the flow table, regime names | cell-disjoint train/test splits, checked for leakage |
| `detectors.py` | a detector spec and a seed | a model with `fit` and `predict_proba` (Random Forest, XGBoost, LLM encoder, LoRA LLM, prompted LLM) |
| `perturb.py` | a test slice, a perturbation spec, a seed | the slice with only C2 flows changed, within realisability rules |
| `evaluate.py` | labels, scores, decisions, cells | macro-F1, PR-AUC, FPR, attack success rate, cluster-bootstrap CIs, McNemar, Holm |
| `harness.py` | a config | the four output files above |

## Version control

Configs and seeds live in `configs/` and are tracked by Git; data, caches and results are not
(`.gitignore`). Each `manifest.json` records the commit the run came from, so a marker can check out
that commit and rerun the same command. A commit marked `-dirty` had uncommitted changes.

## Status (v0.5.1)

- Classical path (loader to harness): built, unit-tested and smoke-run on Testbed C.
- LLM detectors: built; the real Hugging Face code runs in the tests on tiny random models. Not yet run on
  the pre-trained models (`notebooks/e1_llm_colab.ipynb` on a Colab GPU).
- Perturbation engine: flow-record backend built and tested. PCAP backend (rewrite packets, re-extract
  features with the dataset's feature builder) is the next step for E3.
