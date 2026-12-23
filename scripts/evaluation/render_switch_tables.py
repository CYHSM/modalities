#!/usr/bin/env python3
"""Tables for the full switch (update-only gating, total-FLOP matching): mean +- sd per arm.

Reads config_files/janus/switch/runs.tsv. Reused runs (Nov 2026) come from
dualpath_results/runs.jsonl; new runs are found under --root the same way the eval pipeline does:
the experiment dir that holds the config (or its _WARMSTART twin) with a finished checkpoint. If a
run exists twice, the copy that started first is used (rule fixed in advance, see
render_review_tables.find_run). Metric conventions as in render_paper_tables.py.

  render_switch_tables.py --root <experiments root of the new runs>
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_paper_tables import summary  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
METRICS = [("c4", 3), ("wiki", 3), ("cs_acc", 4), ("cs_bpb", 4), ("gsm8k", 4), ("math_bpb", 4)]


def find_run(root, config_name):
    twin = config_name[: -len(".yaml")] + "_WARMSTART.yaml"
    for d in sorted(glob.glob(f"{root}/*/")):
        if not (os.path.exists(d + config_name) or os.path.exists(d + twin)):
            continue
        for c in glob.glob(d + "eid_*"):
            m = re.search(r"seen_steps_(\d+)-.*target_steps_(\d+)", c)
            if m and m.group(1) == m.group(2):
                return os.path.basename(d.rstrip("/"))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/leonardo_scratch/large/userexternal/mfrey000/experiments_budapest")
    a = ap.parse_args()
    exported = {}
    f = os.path.join(REPO, "dualpath_results/runs.jsonl")
    if os.path.exists(f):
        exported = {r["experiment"]: r for r in map(json.loads, open(f))}
    arms = defaultdict(list)
    missing = []
    for r in csv.DictReader(open(os.path.join(REPO, "config_files/janus/switch/runs.tsv")), delimiter="\t"):
        key = (r["group"], r["level"], int(r["L"]), r["arm"], r["K"], r["alpha"])
        res = None
        if r["status"] == "reuse" and r["experiment"] in exported:
            res = exported[r["experiment"]]
        else:
            exp = find_run(a.root, r["config"])
            res = summary(a.root, exp) if exp else None
        if res and all(res.get(k) is not None for k, _ in METRICS):
            arms[key].append(res)
        else:
            missing.append(r["config"])
    for group in ("main", "depth", "sweep"):
        print(f"\n## {group}\n")
        print("| level | L | arm | K | alpha | seeds | " + " | ".join(k for k, _ in METRICS) + " |")
        print("|---" * (6 + len(METRICS)) + "|")
        for key in sorted(k for k in arms if k[0] == group):
            runs = arms[key]
            cells = []
            for k, nd in METRICS:
                v = [x[k] for x in runs]
                cells.append(f"{st.mean(v):.{nd}f}" + (f" ± {st.stdev(v):.{nd}f}" if len(v) > 1 else ""))
            print(f"| {key[1]} | {key[2]} | {key[3]} | {key[4]} | {key[5]} | {len(runs)} | " + " | ".join(cells) + " |")
    if missing:
        print(f"\n{len(missing)} runs without a finished eval: " + ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""))


if __name__ == "__main__":
    main()
