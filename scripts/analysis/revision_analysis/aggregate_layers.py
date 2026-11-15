#!/usr/bin/env python
"""Aggregate layer_sweep.py results into per-layer scores and candidate layouts.

Per checkpoint and layer, loss increase over the learned model (nats), per source:
  loop  = K1   (looping in this layer -> 1 iteration)
  deep  = wide (deep path removed, gate sum kept)   -> how much this layer needs the deep path
  wide  = deep (wide path removed, gate sum kept)   -> how much this layer needs the wide path
Scores are averaged over the selected checkpoints (default: all K=4); p-values are Wilcoxon
signed-rank tests against zero across checkpoints. It also reports how well the cheap proxies
(deep share, step displacement, update norms) rank layers by loop value (Spearman across layers,
per checkpoint), and proposes layouts: which M layers keep a dual block, and a per-layer alpha
from the deep/wide need ratio.

  aggregate_layers.py [results_dir] [--k 4] [--budget 80M|160M] [--m 4 6 8]   (olmes_uv venv: scipy)
"""
import argparse
import json
import statistics as st
from pathlib import Path

from scipy.stats import spearmanr, wilcoxon

SRC = ("gsm8k", "triviaqa", "wikitext_103")
MEAS = {"loop": "K1", "deep": "wide", "wide": "deep"}  # score name -> intervention removing it


def load(d, k, budget):
    runs = {}
    for f in sorted(Path(d).glob("*.json")):
        r = json.loads(f.read_text())
        name = f.stem
        if k and f"_K{k}" not in name:
            continue
        if budget and not name.startswith(budget):
            continue
        if len(r.get("layers", {})) < r.get("n_layers", 16):
            print(f"skip {name}: incomplete ({len(r.get('layers', {}))} layers)")
            continue
        runs[name] = r
    return runs


def dloss(r, layer, kind, src):
    return r["layers"][str(layer)][kind][src]["mean_loss"] - r["learned"][src]["mean_loss"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=str(Path(__file__).parent / "results_layers"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--budget", default=None)
    ap.add_argument("--m", type=int, nargs="*", default=[4, 6, 8])
    a = ap.parse_args()
    runs = load(a.results, a.k, a.budget)
    if not runs:
        raise SystemExit("no complete results")
    L = next(iter(runs.values()))["n_layers"]
    print(f"{len(runs)} checkpoints: {', '.join(runs)}\n")

    score = {m: [] for m in MEAS}   # m -> per layer mean over sources and checkpoints
    for m, kind in MEAS.items():
        print(f"== {m} value: loss increase when layer l loses its {m} {'iterations' if m == 'loop' else 'path'}")
        print("layer  " + "  ".join(f"{s:>16}" for s in SRC) + "      mean")
        for l in range(L):
            cells, means = [], []
            for s in SRC:
                v = [dloss(r, l, kind, s) for r in runs.values()]
                p = wilcoxon(v).pvalue if len(v) > 5 and any(v) else float("nan")
                cells.append(f"{st.mean(v):+.4f} ({sum(x > 0 for x in v)}/{len(v)})")
                means.append(st.mean(v))
            score[m].append(st.mean(means))
            print(f"{l:5d}  " + "  ".join(f"{c:>16}" for c in cells) + f"   {score[m][-1]:+.4f}")
        print()

    # proxies vs loop value, per checkpoint
    print("== proxies: Spearman(proxy, loop value) across layers, mean over checkpoints")
    for proxy in ("rho", "gsum", "delta_deep_norm", "loop_displacement", "step_late"):
        rhos = []
        for r in runs.values():
            prof = r["profile"]
            target = [st.mean(dloss(r, l, "K1", s) for s in SRC) for l in range(L)]
            if proxy == "step_late":   # displacement of iterations 2..K relative to iteration 1
                x = [st.mean(sum(prof[s]["step_displacement"][l][1:]) / max(prof[s]["step_displacement"][l][0], 1e-6)
                             for s in SRC) for l in range(L)]
            else:
                x = [st.mean(prof[s][proxy][l] for s in SRC) for l in range(L)]
            rhos.append(spearmanr(x, target).correlation)
        print(f"  {proxy:18} {st.mean(rhos):+.2f}  (min {min(rhos):+.2f}, max {max(rhos):+.2f})")
    print()

    # agreement across checkpoints: does each checkpoint rank layers like the others?
    per_ckpt = {n: [st.mean(dloss(r, l, "K1", s) for s in SRC) for l in range(L)] for n, r in runs.items()}
    names = list(per_ckpt)
    pair = [spearmanr(per_ckpt[x], per_ckpt[y]).correlation for i, x in enumerate(names) for y in names[i + 1:]]
    if pair:
        print(f"== layer ranking by loop value, agreement between checkpoints: mean Spearman {st.mean(pair):+.2f}\n")

    # layouts
    order = sorted(range(L), key=lambda l: -score["loop"][l])
    print("== candidate layouts (D = dual block kept, . = plain layer)")
    for M in a.m:
        keep = set(order[:M])
        print(f"  M={M:2d}  " + "".join("D" if l in keep else "." for l in range(L)) + f"   layers {sorted(keep)}")
    print("\n== per-layer alpha suggestion from deep/wide need (need_deep / (need_deep + need_wide))")
    for l in range(L):
        nd, nw = max(score["deep"][l], 0.0), max(score["wide"][l], 0.0)
        share = nd / (nd + nw) if nd + nw > 0 else 0.5
        alpha = 25 if share < 0.4 else 75 if share > 0.6 else 50
        print(f"  layer {l:2d}: deep need {score['deep'][l]:+.4f}  wide need {score['wide'][l]:+.4f}  "
              f"share {share:.2f} -> alpha {alpha}")


if __name__ == "__main__":
    main()
