#!/usr/bin/env python3
"""Export the final eval of every dual-path run on Leonardo into dualpath_results/ (no cluster needed after).

For every experiment dir under experiments_emnlp/ and experiments_budapest/ that has an OLMES eval of its
final checkpoint (step 18360), write one record with: experiment id, config name, seed, the six paper
metrics (same conventions as render_paper_tables.py: limit=1024, primary_score; commonsense = mean of 6
tasks; math BPB = olmo3:base_easy:math_bpb) and every task's primary score. Runs used by a paper table
are tagged from config_files/janus/paper_checkpoints_manifest.tsv and scripts/backup/review_round_layout.tsv.

  python scripts/evaluation/export_results.py      -> dualpath_results/runs.jsonl, runs.csv
"""
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_paper_tables import _collect, summary  # noqa: E402

SCRATCH = "/leonardo_scratch/large/userexternal/mfrey000"
ROOTS = ("experiments_emnlp", "experiments_budapest")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "dualpath_results")
METRICS = ("c4", "wiki", "cs_acc", "cs_bpb", "gsm8k", "math_bpb")


def tags():
    t = {}
    man = os.path.join(REPO, "config_files/janus/paper_checkpoints_manifest.tsv")
    for line in open(man):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2 and "/" in p[1]:
            t.setdefault(p[1].split("/")[-1], []).append(p[0])
    rr = os.path.join(REPO, "scripts/backup/review_round_layout.tsv")
    if os.path.exists(rr):
        for line in open(rr):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4:
                t.setdefault(p[2].split("/")[-1], []).append(p[3].split(";")[0])
    return t


def config_name(d):
    ys = sorted(os.path.basename(y) for y in glob.glob(d + "/*.yaml"))
    base = [y for y in ys if not y.endswith("_WARMSTART.yaml")]
    name = (base or ys or [None])[0]
    return name[: -len("_WARMSTART.yaml")] + ".yaml" if name and name.endswith("_WARMSTART.yaml") else name


def seed_of(d):
    for y in glob.glob(d + "/*.yaml.resolved")[:1]:
        m = re.search(r"^\s+seed:\s*(\d+)", open(y).read(), re.M)
        if m:
            return int(m.group(1))
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    tg = tags()
    recs = []
    for root in ROOTS:
        for d in sorted(glob.glob(f"{SCRATCH}/{root}/*/")):
            exp = os.path.basename(d.rstrip("/"))
            rows = _collect(f"{SCRATCH}/{root}", exp)
            if not rows:
                continue
            s = summary(f"{SCRATCH}/{root}", exp)
            tasks = {}
            for r in rows:
                m = r["metrics"]
                key = r["task_config"].get("metadata", {}).get("alias", r["task_name"])
                tasks[key] = m.get("primary_score", m.get("primary_score_macro"))
            recs.append({"root": root, "experiment": exp, "config": config_name(d), "seed": seed_of(d),
                         "used_in": tg.get(exp, []), **{k: s.get(k) for k in METRICS}, "tasks": tasks})
    with open(os.path.join(OUT, "runs.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(OUT, "runs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["root", "experiment", "config", "seed", "used_in", *METRICS])
        for r in recs:
            w.writerow([r["root"], r["experiment"], r["config"], r["seed"], " | ".join(r["used_in"]),
                        *[("" if r[k] is None else f"{r[k]:.4f}") for k in METRICS]])
    print(f"{len(recs)} runs -> {OUT}/runs.jsonl, runs.csv")


if __name__ == "__main__":
    main()
