# Dual-path model: hand-over (state 2026-12-23)

Read this first, then `CLAUDE.md` (code layout, cluster notes). This file says what was done, what
the results are, where everything is, and what is left. Paper text and review correspondence are
NOT in this public repo (see "Paper side" at the end).

## 1. Where things stand

- **No compute.** The Leonardo allocation `AIFAC_S07_154` ended on 2026-12-01. Nothing can be trained
  or evaluated there any more. Scratch is purged over time and the work area will be locked about six
  months after the end date.
- **All evals are done and exported.** `dualpath_results/runs.jsonl` / `runs.csv` hold the final eval
  of all 130 evaluated runs (six paper metrics + every task's primary score). You do not need the
  cluster to finish the paper.
- **Checkpoints are on S3** (`fraunhofer:janus-dualpath/paper_checkpoints/`, layout in
  `scripts/backup/README_s3.md`): every run behind the original tables, plus `review_round/` for the
  Nov 2026 runs (upload started 2026-12-23 as jobs 231464-6; check `logs/s3-backup-2314*.log`).
  DCP training shards are not backed up, so no run can be resumed.

## 2. The model in one paragraph

Each layer has a deep path (a block applied K times with shared weights, ACT halting) and a wide path
(one block with a larger FFN). Gates mix them per token. `alpha` = share of the per-layer FFN FLOPs on
the deep path. Baselines: PureWide (all wide) and PureLoop (all deep) at the same per-layer budget
F_M (F80M / F160M). Main setting: L=16, d=768, K=4, 38.5B tokens, seeds 42/43/44.

## 3. Results (all in `dualpath_results/`)

Metric conventions: C4/Wiki = Paloma BPB, CS = mean of 6 commonsense tasks, math BPB = OLMES
`base_easy:math_bpb`, all at limit=1024. "Agg." = mean BPB of C4, Wiki, CS, math. Lower BPB is better.

**3.1 FLOP accounting.** The original budgets matched weight-matmul FLOPs only; attention scores
(QK^T, AV) run 1 / K / K+1 times per layer in PureWide / PureLoop / Dual. With them (T=4096, causal),
Dual K=4 uses 1.27x PureWide's forward FLOPs at F80M and 1.14x at F160M
(`analysis/total_flops_table.tex`, `analysis/flop_table.py`).

**3.2 Matched total compute** (PureWide / PureLoop widened to Dual K=4's total FLOPs; 3 seeds;
`review_tables.txt`, arms `pw_cm_*`, `pl_cm_*`, `cap_*`):

| | Params | C4 | Wiki | CS acc | GSM8K | Agg. |
|---|---|---|---|---|---|---|
| F80M PureWide, compute-matched | 927M | 1.029 | 0.933 | 0.528 | 0.091 | 0.865 |
| F80M Dual a=25, capped | 606M | 1.032 | 0.931 | 0.528 | 0.104 | 0.865 |
| F160M PureWide, compute-matched | 1559M | 1.016 | 0.918 | 0.539 | 0.108 | 0.851 |
| F160M Dual a=25, capped | 1125M | 1.007 | 0.897 | 0.543 | 0.151 | 0.837 |

F160M: Dual wins every metric with 28% fewer parameters. F80M: level on aggregate, PureWide better on
C4, Dual better on math, 35% fewer parameters. Compute-matched PureLoop is worst at both budgets.

**3.3 How to combine the paths** (F80M, a=50, K=4, 3 seeds, trained from scratch; arms `gate_*`, `cap_a50_F80`):

| | C4 | Wiki | CS acc | GSM8K |
|---|---|---|---|---|
| token-wise, y = g_d h_deep + g_w h_wide (original) | 1.038 | 0.940 | 0.523 | 0.098 |
| same + gate cap g_d+g_w <= 1 | 1.037 | 0.935 | 0.523 | 0.118 |
| **update-only**, y = x + g_d (h_deep - x) + g_w (h_wide - x) | **1.033** | **0.930** | 0.525 | 0.122 |
| per-layer gates (not token-wise) | 1.037 | 0.936 | 0.528 | 0.128 |
| static 0.5 / 0.5 | 1.036 | 0.938 | 0.521 | 0.120 |

Most of the gain comes from having both paths in every layer; the form of the gate matters little.
Rescaling the residual by g_d+g_w (original gate) hurts; update-only gating removes that and is best.

**3.4 Depth, L=32** (F80M, a=50; `review_tables.txt` arms `l32_*`, `ungated_l32`, `ungated_cap_l32`):

| L=32 | seeds | C4 | Wiki | CS acc | CS BPB | GSM8K | math BPB |
|---|---|---|---|---|---|---|---|
| PureWide | 3 | 1.008 | 0.903 | 0.547 | 0.954 | 0.141 | 0.490 |
| Dual, capped (original gate) | 3 | 1.019 | 0.912 | 0.531 | 0.960 | 0.187 | 0.491 |
| **Dual, update-only, no cap** | 1 | **1.008** | **0.899** | 0.547 | **0.944** | **0.187** | **0.480** |
| Dual, update-only + cap | 1 | 1.012 | 0.904 | 0.544 | 0.961 | 0.195 | 0.493 |

The original gate loses to PureWide at L=32 on language modelling and diverges without the cap.
Update-only gating trains stably at L=32 without a cap and matches or beats PureWide on every metric.
**This is the most important new result, but it is a single seed.**

**3.5 Update-only elsewhere (1 seed each):** F160M a=50: C4 1.007, Wiki 0.897, CS acc 0.546,
GSM8K 0.144, math 0.496 (better than both capped Dual a=50 and the compute-matched PureWide on LM).
F80M a=25: C4 1.030, Wiki 0.931, GSM8K 0.119. Adding the cap to update-only hurts LM at L=16
(C4 1.037 vs 1.033).

**3.6 Speed.** 64 A100, FSDP (the real training setup, runs of the same week): Dual trains 1.2-1.7x
faster than the compute-matched PureWide (fewer parameters to shard). Single GPU: Dual K=4 is
0.54-0.66x PureWide's training throughput and prefill is 1.4-1.7x slower; decoding cost grows with K
(each iteration has its own KV cache). Files: `cluster_throughput_*.txt`, `analysis/bench_throughput.jsonl`,
`analysis/throughput_table.tex`, `analysis/decode_benchmark/` (eager + CUDA-graph decoding).

**3.7 Gate interventions at inference** (15 checkpoints of the original sweep; `gate_interventions.txt`):
changing only the deep/wide ratio at fixed gate sum raises loss on all 15 checkpoints (+0.04 to +0.32
nats); changing the sum matters more. Forcing arithmetic tokens wide hurts GSM8K beyond a random
control matched in perturbation size; the function-word effect does not survive that control.
Recall vs computation on numeric tokens: `analysis/recall_vs_compute.json`.

**3.8 Which layers need the loop** (inference only, `layer_sweep_K*.txt`, script
`scripts/analysis/revision_analysis/layer_sweep.py`): running one iteration instead of K in a single
layer costs most at layer 0 (+0.94 nats), then layers 1-3 (+0.09 to +0.15) and the last layer (+0.16);
layers 4-14 cost only +0.01 to +0.04. Consistent across budgets and K. Almost every layer needs its
wide path more than its deep path. Caveat: measured on models trained all-dual with the original gate.

## 4. Recommended method for the next version

Update-only gating, K=4, a=25-50, no cap (config knob `gate_residual: "ungated"`; examples in
`config_files/janus/review/*gateungated*`). Everything in 3.4/3.5 that supports it is single-seed.

## 5. Full re-run with both fixes (prepared, needs compute)

`config_files/janus/switch/` (start with its README) holds the configs for re-running the paper's
experiments with update-only gating AND total-FLOP matching (attention scores counted):
- **Runs:** 66 in total. 18 are reused from the review round (identical settings); 48 are new.
- **Cost:** about 40k A100 GPU-hours. The depth and main-table lists alone are about 31k.
- **Inputs on S3:** training data and tokenizer under `fraunhofer:janus-dualpath/training_data/`.
- **Generator:** `tools/make_switch_configs.py`; widths come from `tools/total_flops.py`.
- **Tables:** `scripts/evaluation/render_switch_tables.py`.

Not started: local (sliding-window) attention in loop iterations 2..K, and placing dual blocks only
in the layers that need them (3.8).

## 6. Where things are

| What | Where |
|---|---|
| All final evals | `dualpath_results/runs.jsonl` (`used_in` = which table), `runs.csv` |
| Review-round tables (mean, sd over seeds) | `dualpath_results/review_tables.txt` |
| Table renderers (need Leonardo paths) | `scripts/evaluation/render_paper_tables.py`, `render_review_tables.py` |
| Export script | `scripts/evaluation/export_results.py` |
| Review-round configs and launch lists | `config_files/janus/review/` |
| Full re-run configs (update-only, total-FLOP matched) | `config_files/janus/switch/` |
| Which run is behind which original table | `config_files/janus/paper_checkpoints_manifest.tsv` |
| Which run is behind which review-round arm | `scripts/backup/review_round_layout.tsv` |
| Inference analyses (gate interventions, layer sweep) | `scripts/analysis/revision_analysis/` |
| Throughput / decode benchmarks | `scripts/analysis/bench_throughput.py`, `bench_decode.py`, `cluster_throughput.py` |
| Checkpoint backup | `fraunhofer:janus-dualpath/paper_checkpoints/` (rclone remote `fraunhofer`, S3 endpoint `s3.iais.fraunhofer.de`) |

Duplicate runs: several Nov runs were trained twice (normal queue + a fallback bundle, same seed).
The tables use the copy that started first (rule in `render_review_tables.find_run`, fixed before
looking at results); the copies differ slightly through GPU nondeterminism.

Example, mean of an arm from the export without the cluster:

```python
import json, statistics as st
runs = [json.loads(l) for l in open("dualpath_results/runs.jsonl")]
sel = [r for r in runs if "Table 12 update-only" in " ".join(r["used_in"])]
print(len(sel), st.mean(r["c4"] for r in sel))
```

## 7. Paper side (not in this repo)

The paper source lives on Overleaf. Review correspondence, the rebuttal drafts and the list of text
changes made for the revision are kept outside this public repo (the repo must stay free of anything
that identifies the authors of a submission under double-blind review). Ask the first author for the
paper hand-over bundle.
