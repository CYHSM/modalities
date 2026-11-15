#!/usr/bin/env python
"""Per-layer value of the deep (looped) path and of the wide path, at inference.

For every layer l of a dual-path checkpoint, change ONLY layer l and measure the loss increase
over the learned model on each cached source (GSM8K, TriviaQA, WikiText-103, with POS breakdown):

  K1    the deep path runs 1 iteration instead of K             -> value of looping in layer l
  wide  each token's gate sum g_d+g_w is sent to the wide path   -> value of the deep path in l
  deep  each token's gate sum is sent to the deep path           -> value of the wide path in l

"wide"/"deep" keep the per-token gate sum, so they change the path mixture and not the residual
gain (the confound raised in the reviews). From one recorded learned pass it also stores per-layer
proxies: deep share rho_d = g_d/(g_d+g_w), gate sum, ||h_deep - x||, ||h_wide - x||, the per-step
displacement ||h_s - h_{s-1}|| of the loop, and the loop displacement ||h_K - h_1|| / ||h_1||.

The output JSON is rewritten after every layer, so a rerun resumes where it stopped.

  layer_sweep.py --ckpt HF_DIR --paloma-dir HF_DIR/paloma_diagnostics --out OUT.json [--max-chunks N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_eval as AE  # noqa: E402

KINDS = ("K1", "wide", "deep")
MIX = {"wide": "ratio_wide", "deep": "ratio_deep"}
PROFILE_KEYS = ("gate_deep", "gate_wide", "delta_deep_norm", "delta_wide_norm", "loop_displacement")


def blocks_of(model):
    return [m for m in model.modules() if type(m).__name__ == "AdaptiveRecursiveBlock"]


def apply(block, kind):
    if kind == "K1":
        block._sw_max, block._sw_scales = block.max_loops, block.loop_scales
        block.max_loops = 1
        block.loop_scales = torch.nn.Parameter(block._sw_scales.detach()[:1].clone(), requires_grad=False)
    else:
        AE._wrap_two_gates(block.dual_gate, None, None, False, mix=MIX[kind])


def restore(block, kind):
    if kind == "K1":
        block.max_loops, block.loop_scales = block._sw_max, block._sw_scales
    else:
        del block.dual_gate.forward  # drop the instance override, back to the class method


def sources(paloma_dir, wanted):
    out = []
    for p in sorted(Path(paloma_dir).glob("paloma_*.parquet")):
        if p.stem.endswith("_pos"):
            continue
        name = p.stem.replace("paloma_", "")
        if wanted and name not in wanted:
            continue
        pos_path = p.with_name(p.stem + "_pos.parquet")
        pos_map = None
        if pos_path.exists():
            pos_map = {(int(r["doc"]), int(r["chunk"])): r["pos"] for r in pq.read_table(pos_path).to_pylist()}
        out.append((name, p, pos_map))
    return out


def evaluate(model, srcs, max_chunks, device):
    res = {}
    for name, path, pos_map in srcs:
        r = AE.eval_one_source(model, path, max_chunks, device, pos_map, None, {})
        res[name] = {"mean_loss": r["mean_loss"], "n_tokens": r["n_tokens_with_loss"],
                     "by_pos": {t: v["mean_loss"] for t, v in r["by_pos"].items() if v["n_tokens"] >= 50}}
    return res


@torch.no_grad()
def profile(model, srcs, max_chunks, device, n_layers, k):
    """Per-layer token means of the recorded diagnostics, per source."""
    model.set_record_diagnostics(True)
    out = {}
    for name, path, _ in srcs:
        rows = pq.read_table(path).to_pylist()
        rows = rows[:max_chunks] if max_chunks > 0 else rows
        acc = {key: torch.zeros(n_layers, dtype=torch.float64) for key in PROFILE_KEYS + ("rho", "gsum")}
        step = torch.zeros(n_layers, k, dtype=torch.float64)
        n_tok = 0
        for r in rows:
            ids = torch.tensor([r["tokens"]], dtype=torch.long, device=device)
            model(ids)
            d = model.last_diagnostics
            gd, gw = d["gate_deep"].float(), d["gate_wide"].float()           # (L, B, T)
            vals = {key: d[key].float() for key in PROFILE_KEYS}
            vals["rho"] = gd / (gd + gw).clamp_min(1e-6)
            vals["gsum"] = gd + gw
            for key, v in vals.items():
                acc[key] += v.sum(dim=(1, 2)).double()
            step += d["step_displacement"].float().double()                  # (L, K), batch means
            n_tok += gd.shape[1] * gd.shape[2]
        out[name] = {key: (v / n_tok).tolist() for key, v in acc.items()}
        out[name]["step_displacement"] = (step / len(rows)).tolist()
    model.set_record_diagnostics(False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--paloma-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="subset, for tests")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, trust_remote_code=True).to(a.device).eval()
    blocks = blocks_of(model)
    n_layers, k = len(blocks), int(blocks[0].max_loops)
    assert all(b.layer_type == "dual" for b in blocks), "expects an all-dual model"
    assert all(type(b.dual_gate).__name__ == "DualPathGateTwoGates" for b in blocks)
    srcs = sources(a.paloma_dir, set(a.sources) if a.sources else None)
    print(f"{n_layers} layers, K={k}, sources {[s[0] for s in srcs]}", flush=True)

    out_path = Path(a.out)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    res.update({"ckpt": a.ckpt, "n_layers": n_layers, "K": k, "max_chunks": a.max_chunks})
    res.setdefault("layers", {})

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1))
        tmp.replace(out_path)

    if "learned" not in res:
        t = time.time()
        res["learned"] = evaluate(model, srcs, a.max_chunks, a.device)
        print(f"learned {json.dumps({s: round(v['mean_loss'], 4) for s, v in res['learned'].items()})} "
              f"({time.time() - t:.0f}s)", flush=True)
        save()
    if "profile" not in res:
        res["profile"] = profile(model, srcs, a.max_chunks, a.device, n_layers, k)
        save()

    for l in (a.layers if a.layers is not None else range(n_layers)):
        lr = res["layers"].setdefault(str(l), {})
        for kind in KINDS:
            if kind in lr:
                continue
            t = time.time()
            apply(blocks[l], kind)
            try:
                lr[kind] = evaluate(model, srcs, a.max_chunks, a.device)
            finally:
                restore(blocks[l], kind)
            d = {s: round(lr[kind][s]["mean_loss"] - res["learned"][s]["mean_loss"], 4) for s in lr[kind]}
            print(f"layer {l:2d} {kind:4s} dloss {json.dumps(d)} ({time.time() - t:.0f}s)", flush=True)
            save()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
