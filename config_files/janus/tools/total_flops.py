#!/usr/bin/env python3
"""Total forward FLOPs per token (incl. attention scores) and FFN widths matched to a total budget.

The original configs matched only weight-matmul FLOPs (Eq. 9 of the paper): the attention-score
products QK^T and AV, which run once per layer in PureWide, K times in PureLoop and K+1 times in
Dual, were left out. Here every term is counted, per layer and token, forward pass:

  proj    = 8 d^2                 Q, K, V, O projections, per attention pass
  ffn(f)  = 6 d h(f)              SwiGLU, h(f) = 64 * ceil((2f // 3) / 64) (the model's hidden size)
  scores  = 2 T d                 QK^T + AV with causal masking, per attention pass
  gate    = 4 d                   dual-path gates

  PureWide        proj + ffn(f_w) + scores
  PureLoop K      K (proj + ffn(f_l) + scores)
  Dual K          K (proj + ffn(f_d) + scores) + proj + ffn(f_w) + scores + gate

The budget B of a level (F80M, F160M) is the most expensive Dual K=4 of the original main table
(widths below): every other configuration gets the narrowest FFN (multiple of 64) whose total
reaches B. This is the rule of the compute-matched baselines of the review round and reproduces
their widths, so those runs stay valid. alpha keeps the paper's meaning: the deep path's share of
the layer's weight-matmul FLOPs, K (proj + ffn(f_d)) / (K (proj + ffn(f_d)) + proj + ffn(f_w)).
With total-FLOP matching, the weight-matmul FLOPs left after attention scores and gate are split by
alpha. Per-layer quantities do not depend on L, so the same widths serve every depth.

  total_flops.py            table of all configurations (per-layer widths, totals, params)
"""
import math

D, T, V = 768, 4096, 50304
LEVELS = ("F80M", "F160M")
# Dual K=4 widths of the original main table: (f_d, f_w) per alpha
DUAL_K4 = {"F80M": {25: (64, 17920), 50: (1600, 11392), 75: (3264, 4864)},
           "F160M": {25: (1600, 37440), 50: (4864, 24448), 75: (8128, 11392)}}


def h(f: int) -> int:
    return 64 * math.ceil((2 * f // 3) / 64) if f else 0


PROJ, SCORES, GATE = 8 * D * D, 2 * T * D, 4 * D


def ffn(f: int) -> int:
    return 6 * D * h(f)


def layer_flops(kind: str, k: int = 1, f_d: int = 0, f_w: int = 0) -> int:
    if kind == "purewide":
        return PROJ + ffn(f_w) + SCORES
    if kind == "pureloop":
        return k * (PROJ + ffn(f_d) + SCORES)
    if kind == "dual":
        return k * (PROJ + ffn(f_d) + SCORES) + PROJ + ffn(f_w) + SCORES + GATE
    raise ValueError(kind)


def layer_params(kind: str, k: int = 1, f_d: int = 0, f_w: int = 0) -> int:
    attn, mlp = 4 * D * D, lambda f: 3 * D * h(f)
    if kind == "purewide":
        return attn + mlp(f_w)
    if kind == "pureloop":
        return attn + mlp(f_d)
    return 2 * attn + mlp(f_d) + mlp(f_w) + 2 * D + 2


def params(kind: str, n_layer: int, k: int = 1, f_d: int = 0, f_w: int = 0) -> int:
    return n_layer * layer_params(kind, k, f_d, f_w) + 2 * V * D  # untied embedding + LM head


def budget(level: str) -> int:
    return max(layer_flops("dual", 4, fd, fw) for fd, fw in DUAL_K4[level].values())


def alpha_of(k: int, f_d: int, f_w: int) -> float:
    deep, wide = k * (PROJ + ffn(f_d)), PROJ + ffn(f_w)
    return deep / (deep + wide)


def _smallest(fn, start=64, step=64, stop=200_000):
    for f in range(start, stop, step):
        if fn(f):
            return f
    raise ValueError("no width reaches the budget")


def solve(level: str, kind: str, k: int = 1, alpha: int = None):
    """Per-layer widths (f_d, f_w) for a configuration at budget level `level`."""
    b = budget(level)
    if kind == "dual" and k == 4 and alpha in DUAL_K4[level]:
        return DUAL_K4[level][alpha]                      # reference configs, unchanged
    if kind == "purewide":
        return 0, _smallest(lambda f: layer_flops("purewide", f_w=f) >= b)
    if kind == "pureloop":
        return _smallest(lambda f: layer_flops("pureloop", k, f_d=f) >= b), 0
    if kind == "dual":
        # weight-matmul FLOPs left after attention scores and gate, split by alpha
        w = b - (k + 1) * SCORES - GATE
        f_d = min(range(64, 60_000, 64), key=lambda f: abs(k * (PROJ + ffn(f)) - alpha / 100 * w))
        f_w = _smallest(lambda f: layer_flops("dual", k, f_d, f) >= b)
        return f_d, f_w
    raise ValueError(kind)


def configurations():
    out = []
    for lv in LEVELS:
        out.append((lv, "purewide", 1, None))
        for k in (2, 3, 4):
            out.append((lv, "pureloop", k, None))
        for k in (2, 3, 4):
            for a in (25, 50, 75):
                out.append((lv, "dual", k, a))
    return out


def main():
    for lv in LEVELS:
        b = budget(lv)
        print(f"\n{lv}: budget B = {b / 1e6:.2f} MFLOPs per layer and token "
              f"(L=16: {16 * b / 1e9:.3f} GFLOPs/token forward, causal scores at T={T})")
        print(f"{'config':18} {'f_d':>6} {'f_w':>6} {'alpha':>6} {'total/B':>8} {'params L16':>11}")
        for lv2, kind, k, a in configurations():
            if lv2 != lv:
                continue
            fd, fw = solve(lv, kind, k, a)
            name = kind if kind == "purewide" else f"{kind} K{k}" + (f" a{a}" if a else "")
            al = alpha_of(k, fd, fw) if kind == "dual" else (1.0 if kind == "pureloop" else 0.0)
            print(f"{name:18} {fd:6d} {fw:6d} {al:6.2f} {layer_flops(kind, k, fd, fw) / b:8.3f} "
                  f"{params(kind, 16, k, fd, fw) / 1e6:10.0f}M")


if __name__ == "__main__":
    main()
