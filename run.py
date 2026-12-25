"""One command for a full run:  python run.py --config configs/full.yaml

Steps: verify the dataset checksums -> load flows -> splits -> detectors -> perturbations ->
metrics and statistics -> results/<name>/ (results, comparisons, summary, manifest).
"""
import argparse
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from tqhc2 import harness, loader  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="YAML file in configs/")
    ap.add_argument("--verify-only", action="store_true", help="only check the dataset checksums")
    ap.add_argument("--download", action="store_true", help="first fetch missing archives from Zenodo (31 MB for A-C, 2 MB for D)")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run of the same config")
    ap.add_argument("--seeds", type=int, nargs="+", help="run only these seeds; add the others later with --resume")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.seeds:
        cfg["seeds"] = args.seeds
    raw = os.path.join(ROOT, cfg["data"]["raw_dir"])
    if args.download:
        loader.download(raw, loader.archives_for(cfg["data"]["testbeds"]))
    if args.verify_only:
        for name, h in loader.verify(raw, loader.archives_for(cfg["data"]["testbeds"])).items():
            print(f"MATCH  {name}  {h}")
        return
    harness.run(cfg, root=ROOT, resume=args.resume)


if __name__ == "__main__":
    main()
