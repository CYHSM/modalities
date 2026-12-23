"""Per-token forward FLOPs for every L=16 config, with and without the attention-score terms."""
import math
d, T, L, V = 768, 4096, 16, 50304
heff = lambda f: 64 * math.ceil((2 * f // 3) / 64) if f else 0
proj = 8 * d * d                 # Eq. 9: q, k, v, o projections (n_rep = 1)
ffn = lambda f: 6 * d * heff(f)  # Eq. 10
causal, dense = 2 * T * d, 4 * T * d   # QK^T + AV per pass: causal-masked / full
gate = 4 * d
# (name, K, d_deep, d_wide) from Table 8; K=1 with d_deep=None means PureWide
CFG = {"F80M": [("PureWide",1,None,24576),("PureLoop K2",2,11392,None),("PureLoop K3",3,7104,None),("PureLoop K4",4,4864,None),
                ("Dual a25 K2",2,1600,17920),("Dual a25 K3",3,576,17920),("Dual a25 K4",4,64,17920),
                ("Dual a50 K2",2,4864,11392),("Dual a50 K3",3,2752,11392),("Dual a50 K4",4,1600,11392),
                ("Dual a75 K2",2,8128,4864),("Dual a75 K3",3,4864,4864),("Dual a75 K4",4,3264,4864)],
       "F160M":[("PureWide",1,None,50624),("PureLoop K2",2,24448,None),("PureLoop K3",3,15744,None),("PureLoop K4",4,11392,None),
                ("Dual a25 K2",2,4864,37440),("Dual a25 K3",3,2752,37440),("Dual a25 K4",4,1600,37440),
                ("Dual a50 K2",2,11392,24448),("Dual a50 K3",3,7104,24448),("Dual a50 K4",4,4864,24448),
                ("Dual a75 K2",2,17920,11392),("Dual a75 K3",3,11392,11392),("Dual a75 K4",4,8128,11392)]}
for b, rows in CFG.items():
    print(f"% {b}: name & attn passes & weight GFLOPs (matched) & +causal scores & total causal (x PureWide) & total dense (x PureWide)")
    base = None
    for name, K, dd, dw in rows:
        if dd is None: passes, w = 1, proj + ffn(dw)
        elif dw is None: passes, w = K, K * (proj + ffn(dd))
        else: passes, w = K + 1, K * (proj + ffn(dd)) + proj + ffn(dw) + gate
        W, C, D = L * w / 1e9, L * (w + passes * causal) / 1e9, L * (w + passes * dense) / 1e9
        base = base or (C, D)
        print(f"{name:12} & {passes} & {W:.2f} & {L*passes*causal/1e9:.2f} & {C:.2f} ({C/base[0]:.2f}$\\times$) & {D:.2f} ({D/base[1]:.2f}$\\times$) \\\\")
print(f"% LM head adds {2*d*V/1e9:.3f} GFLOPs/token to every config (not included). Training FLOPs = 3x forward.")
