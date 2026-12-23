#!/usr/bin/env python3
"""Generate the configs for the full switch: update-only gating + total-FLOP matching.

Two changes against the original paper runs:
  1. Every dual-path model uses update-only gating, y = x + g_d (h_deep - x) + g_w (h_wide - x)
     (`gate_residual: "ungated"`, no gate cap).
  2. All configurations of a budget level are matched in TOTAL forward FLOPs, including the
     attention-score products QK^T and AV (see total_flops.py for the formula and the budget).

Everything else is the original recipe: one template (the F80M Dual a50 K=4 main-table config)
with only the model block, seed and run name changed, same data, same 38.5B tokens, seeds 42/43/44.
As in the review round: only the newest checkpoint is kept, and no inline eval (the final
checkpoint is evaluated by scripts/evaluation/queue_eval_after_training.sh). A _WARMSTART twin is
written next to each config for runs that need a second 24h link.

Run groups (lists in config_files/janus/switch/, priority order inside each list):
  main    L=16, 3 seeds: PureWide, PureLoop K=2/3/4, Dual K=4 a=25/50/75, both levels
  depth   F80M, L=8 and L=32, 3 seeds: PureWide and Dual K=4 a=50
  sweep   L=16, seed 42: Dual K=2/3 x a=25/50/75, both levels (appendix sweep, Fig. 2)
Runs that already exist with exactly these settings (review round, Nov 2026) are listed in
switch/runs.tsv as `reuse` with their experiment id and S3 folder, and are not regenerated.

For another cluster, pass its paths (all three are rewritten in every config):
  make_switch_configs.py [--data-root DIR] [--experiments-root DIR] [--tokenizer-dir DIR]
"""
import argparse
import sys
from pathlib import Path

JANUS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_warmstart_config import transform as to_warmstart  # noqa: E402
from total_flops import alpha_of, budget, layer_flops, params, solve  # noqa: E402

TEMPLATE = JANUS / "l16_sweep" / "8e7_loops4__dm768_L16_loop4_F80M_ffnD1600_ffnW11392_dual_a50_nocross.yaml"
OUT = JANUS / "switch"
SEEDS = (42, 43, 44)
LEO_DATA = "/leonardo_scratch/large/userexternal/mfrey000/tokenized"
LEO_EXP = "/leonardo_scratch/large/userexternal/mfrey000/experiments_budapest"
LEO_TOK = "/leonardo_work/AIFAC_S07_154/mfrey/tokenizer/local_gpt2_tokenizer"

# (group, level, L, kind, K, alpha, seed) -> (experiment id, S3 folder under paper_checkpoints/)
REUSE = {
    ("F80M", 16, "purewide", 1, None, 42): ("2026-11-08__05-29-54_0773225fe3cee2c1", "review_round/pw_cm_F80_s42"),
    ("F80M", 16, "purewide", 1, None, 43): ("2026-11-08__05-33-20_23005f528a79a078", "review_round/pw_cm_F80_s43"),
    ("F80M", 16, "purewide", 1, None, 44): ("2026-11-08__05-33-42_7922ee0611c322a3", "review_round/pw_cm_F80_s44"),
    ("F80M", 16, "pureloop", 4, None, 42): ("2026-11-08__05-34-35_2d74843bfe6ede4e", "review_round/pl_cm_F80_s42"),
    ("F80M", 16, "pureloop", 4, None, 43): ("2026-11-08__05-42-16_28745c6c20619aad", "review_round/pl_cm_F80_s43"),
    ("F80M", 16, "pureloop", 4, None, 44): ("2026-11-08__05-43-35_127970a9aa30e159", "review_round/pl_cm_F80_s44"),
    ("F160M", 16, "purewide", 1, None, 42): ("2026-11-11__09-38-52_0f0bb2902547c8c4", "review_round/pw_cm_F160_s42"),
    ("F160M", 16, "purewide", 1, None, 43): ("2026-11-11__09-40-24_d3076bf661b8ad87", "review_round/pw_cm_F160_s43"),
    ("F160M", 16, "purewide", 1, None, 44): ("2026-11-08__06-04-20_75fa156f066af0b9", "review_round/pw_cm_F160_s44"),
    ("F160M", 16, "pureloop", 4, None, 42): ("2026-11-08__06-13-03_f12c1411eab47516", "review_round/pl_cm_F160_s42"),
    ("F160M", 16, "pureloop", 4, None, 43): ("2026-11-08__06-26-40_bc00629ab4f6c455", "review_round/pl_cm_F160_s43"),
    ("F160M", 16, "pureloop", 4, None, 44): ("2026-11-08__07-01-20_e89446ef5a480dc5", "review_round/pl_cm_F160_s44"),
    ("F80M", 16, "dual", 4, 50, 42): ("2026-11-08__14-54-57_c3b115fd5106f22a", "review_round/gate_ungated_s42"),
    ("F80M", 16, "dual", 4, 50, 43): ("2026-11-08__17-55-00_52709f02b939b3d8", "review_round/gate_ungated_s43"),
    ("F80M", 16, "dual", 4, 50, 44): ("2026-11-08__18-01-59_d910683f4bda3724", "review_round/gate_ungated_s44"),
    ("F80M", 16, "dual", 4, 25, 42): ("2026-11-15__04-14-40_7f2a1fcfe095a5ca", "review_round/ungated_a25_F80_s42"),
    ("F160M", 16, "dual", 4, 50, 42): ("2026-11-15__08-19-37_8630e254a9c2fd8a", "review_round/ungated_F160_s42"),
    ("F80M", 32, "dual", 4, 50, 42): ("2026-11-15__08-19-37_06837177f6d1d990", "review_round/ungated_l32_s42"),
}


def runs():
    """(group, level, L, kind, K, alpha, seed) for the whole switch, in launch-priority order."""
    out = []
    # depth first at L=32 (the open question), then the main table, then the rest
    for L in (32, 8):
        for s in SEEDS:
            out += [("depth", "F80M", L, "dual", 4, 50, s), ("depth", "F80M", L, "purewide", 1, None, s)]
    for lv in ("F160M", "F80M"):
        for s in SEEDS:
            out += [("main", lv, 16, "dual", 4, a, s) for a in (25, 50, 75)]
            out += [("main", lv, 16, "purewide", 1, None, s)]
            out += [("main", lv, 16, "pureloop", k, None, s) for k in (4, 3, 2)]
    for lv in ("F80M", "F160M"):
        out += [("sweep", lv, 16, "dual", k, a, 42) for k in (2, 3) for a in (25, 50, 75)]
    return out


def stem(lv, L, kind, k, a, s):
    arm = {"purewide": "purewide", "pureloop": f"pureloop_K{k}", "dual": f"dual_K{k}_a{a}"}[kind]
    return f"sw_{lv}_L{L}_{arm}_s{s}"


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def make(tpl, lv, L, kind, k, a, s, paths):
    fd, fw = solve(lv, kind, k, a)
    t = once(tpl, "            seed: 43\n", f"            seed: {s}\n")
    t = once(t, "        k: -1\n", "        k: 1  # keep only the newest checkpoint\n")
    t = once(t, "    eval_interval: ${settings.intervals.evaluation_interval_in_steps}\n",
             "    eval_interval: 999999  # final checkpoint is evaluated by queue_eval_after_training.sh\n")
    t = once(t, "    n_layer: 16\n", f"    n_layer: {L}\n")
    t = once(t, "    ffn_hidden: 1600\n", f"    ffn_hidden: {fd if fd else 64}\n")
    t = once(t, "      max_loops: 4\n", f"      max_loops: {k}\n")
    lt = {"purewide": "wide", "pureloop": "loop", "dual": "dual"}[kind]
    old_lt = "      layer_types: [" + ", ".join(['"dual"'] * 16) + "]\n"
    t = once(t, old_lt, "      layer_types: [" + ", ".join([f'"{lt}"'] * L) + "]\n")
    t = once(t, "      wide_ffn_hidden: 11392\n", f"      wide_ffn_hidden: {fw}\n")
    if kind == "dual":
        t = once(t, '      gate_mode: "two_gates"\n', '      gate_mode: "two_gates"\n      gate_residual: "ungated"\n')
    name = stem(lv, L, kind, k, a, s)
    t = once(t, "    experiment_id: dm768_L16_loop4_F80M_ffnD1600_ffnW11392_dual_a50_nocross\n",
             f"    experiment_id: {name}\n")
    t = t.replace(LEO_EXP, paths.experiments_root).replace(LEO_DATA, paths.data_root)
    t = t.replace(LEO_TOK, paths.tokenizer_dir.rstrip("/"))
    total = layer_flops(kind, k, fd, fw)
    head = (f"# {name}: {kind}" + (f" K={k}" if kind != "purewide" else "") + (f" alpha={a}" if a else "")
            + f", L={L}, f_d={fd}, f_w={fw}, alpha(actual)={alpha_of(k, fd, fw) if kind == 'dual' else '-'}\n"
            f"# total forward FLOPs/token = {L * total / 1e9:.3f} G ({total / budget(lv):.3f} x budget {lv}),"
            f" ~{params(kind, L, k, fd, fw) / 1e6:.0f}M params. Generated by tools/make_switch_configs.py.\n")
    return name, fd, fw, total, head + t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=LEO_DATA)
    ap.add_argument("--experiments-root", default=LEO_EXP)
    ap.add_argument("--tokenizer-dir", default=LEO_TOK)
    paths = ap.parse_args()
    tpl = TEMPLATE.read_text()
    OUT.mkdir(exist_ok=True)
    lists = {"depth": [], "main": [], "sweep": []}
    rows = ["group\tconfig\tlevel\tL\tarm\tK\talpha\tseed\tf_d\tf_w\ttotal_GFLOPs\tx_budget\tstatus\texperiment\ts3_folder"]
    for g, lv, L, kind, k, a, s in runs():
        name, fd, fw, total, text = make(tpl, lv, L, kind, k, a, s, paths)
        key = (lv, L, kind, k, a, s)
        status, exp, s3 = ("reuse",) + REUSE[key] if key in REUSE else ("new", "", "")
        rows.append("\t".join(map(str, [g, f"{name}.yaml", lv, L, kind, k, a or "", s, fd, fw,
                                        f"{L * total / 1e9:.3f}", f"{total / budget(lv):.3f}", status,
                                        exp or "", s3 or ""])))
        if status == "reuse":
            continue
        (OUT / f"{name}.yaml").write_text(text)
        (OUT / f"{name}_WARMSTART.yaml").write_text(to_warmstart(text))
        lists[g].append(f"config_files/janus/switch/{name}.yaml")
    for i, (g, paths_) in enumerate(lists.items(), 1):
        (OUT / f"{i}_{g}.txt").write_text("\n".join(paths_) + "\n")
        print(f"{g}: {len(paths_)} new configs -> switch/{i}_{g}.txt")
    (OUT / "runs.tsv").write_text("\n".join(rows) + "\n")
    n_reuse = sum("\treuse\t" in r for r in rows)
    print(f"{len(rows) - 1} runs in switch/runs.tsv ({n_reuse} reused)")


if __name__ == "__main__":
    main()
