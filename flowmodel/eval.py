"""在 **完全相同** 的 leave-n-out 协议下评测 LAFO，并与 testbed 里的所有基线对齐。

用法:
  python eval.py --ckpt ckpt/v1.pt --cases 000065,000066,000067,000070 --ns 2,3,5 \
                 --methods linear,shape,shape_ot,lafo
"""
import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "testbed"))
from fm import LAFO, CaseStore, build_X, CACHE
from tb_common import score_frames, load_mask, split_inner
from tb_methods import REGISTRY, m_nearest


@torch.no_grad()
def predict_lafo(net, img, msk, D, tr, te, dev="cuda", chan=0, ablate="none",
                 extra=False, qval=1.0, qchan=False, diff=0.0,
                 spanchan=False, dz=1.0, lam=None, growth=False, G=None,
                 bridge=0.0, bridge_mask=0.0, curv=0.0, curv_mask_only=False,
                 mask_ap=0.0, pht=None, wide=False, gate_control=None):
    """对给定 (tr, te) 用训练好的流算子预测所有 te 切片。

    chan: 0 = 图像通道（插值基准用），1 = 掩膜通道（几何基准用，走 0.5 水平集）。
          早期 eval_mesh 直接复用本函数却没指定通道，把**预测图像**送进 marching
          cubes 当掩膜，导致 CD≈6mm 的假性崩溃。
    extra: 与 FlowDS(extra=...) 必须一致 —— 输入通道的构造**只在 fm.build_X 一处**，
          本函数不再自己拼通道。此前训练与评测各写一份构造，是 train/eval skew
          的温床（改一处忘一处，指标照常输出但模型被喂错东西）。
    lam:  残差强度，乘在 `net` 的残差输出上（λ=0 恰好退化成线性混合）。
          ★ 默认 **None = 完全不碰 `net.lam`**，与加这个参数之前**逐位一致**；
          只有显式传数值时才写。这个默认值是刻意的：`net` 是**共享对象**，若默认
          写成 1.0，那么所有"调用方自己设 `net.lam = x` 再调本函数"的既有代码
          （E5/E5b/E7 都是这么写的）会被**静默改回 λ=1**——指标照常输出、
          数字全错、不报任何错。默认 None 把这条泄漏面关掉。
          新代码建议显式传 lam。
    """
    if lam is not None:
        net.lam = float(lam)
    H, W, T = img.shape
    out = np.zeros((H, W, len(te)), np.float32)
    # NEXT6/pht：调用方既可像 build_X 那样传单切片对 (wi0_z, wi1_z)（旧语义，
    # 逐位不变），也可直接传整卷对 (wi0, wi1)（(T,H,W)），本函数按 z 取片——
    # 评测循环逐 z 调 build_X，整卷传入才真正可用（此前无调用方传过 pht）。
    pht_vol = pht is not None and getattr(pht[0], "ndim", 2) == 3
    inner, outer = split_inner(tr, te)
    pos = {z: j for j, z in enumerate(te)}
    trf = np.asarray(tr, float)
    for z in inner:
        k = int(np.clip(np.searchsorted(trf, z) - 1, 0, len(tr) - 2))
        z0, z1 = int(tr[k]), int(tr[k + 1])
        al = (z - z0) / max(z1 - z0, 1)
        pw = (pht[0][z], pht[1][z]) if pht_vol else pht
        X = build_X(img, msk, D, tr, k, z, al, ablate=ablate, extra=extra,
                    qval=qval, qchan=qchan, diff=diff,
                    spanchan=spanchan, dz=dz, growth=growth, G=G,
                    bridge=bridge, bridge_mask=bridge_mask,
                    curv=curv, curv_mask_only=curv_mask_only, mask_ap=mask_ap,
                    pht=pw, wide=wide)
        P = net(X[None].to(dev), gate_control=gate_control)[0].cpu().numpy()
        out[..., pos[z]] = np.clip(P[chan], 0, 1)
    if outer:
        q = m_nearest(img if chan == 0 else msk, tr, outer)
        for jj, z in enumerate(outer):
            out[..., pos[z]] = q[..., jj]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    # 与 final_table.py 对齐到定版表的 8 例（曾是 6 例，会让"不带 --cases 重跑"静默换代）。
    ap.add_argument("--cases", default="000065,000066,000067,000068,"
                                       "000069,000070,000071,000072")
    ap.add_argument("--split", default="val")
    ap.add_argument("--ns", default="2,3,5")
    ap.add_argument("--methods", default="linear,shape,shape_ot,lafo")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = "cuda"
    net = None
    ablate = "none"
    if "lafo" in a.methods and a.ckpt:
        ck = torch.load(a.ckpt, map_location=dev)
        net = LAFO(cin=16, base=ck["args"]["base"], depth=ck["args"]["depth"],
                   mode=ck["args"].get("mode", "res"),
                   ss=ck["args"].get("ss", 4)).to(dev)
        net.load_state_dict(ck["sd"]); net.eval()
        ablate = ck["args"].get("ablate", "none")
        print("loaded", a.ckpt, "it", ck["it"], "ablate=", ablate, flush=True)
    store = CaseStore(a.split)
    res = {}
    for case in a.cases.split(","):
        img, msk = store.get(case)
        H, W, T = img.shape
        print(f"\n=== case{case} ({H}x{W}x{T}) ===", flush=True)
        for n in [int(x) for x in a.ns.split(",")]:
            tr = list(range(0, T, n))
            te = [i for i in range(T) if i % n != 0]
            z = np.load(os.path.join(CACHE, f"{case}_n{n}.npz"))
            D = z["D"]
            print(f"  -- n={n} obs={len(tr)} test={len(te)}", flush=True)
            for nm in a.methods.split(","):
                t0 = time.time()
                if nm == "lafo":
                    if net is None:
                        continue
                    p = predict_lafo(net, img, msk, D, tr, te, dev, ablate=ablate)
                else:
                    from tb_common import predict
                    p = predict(nm, img, tr, te)
                ps, ss = score_frames(p, img, te)
                res[f"{case}_{n}_{nm}"] = {"PSNR": ps, "SSIM": ss, "sec": time.time() - t0}
                print(f"     {nm:10s} PSNR {ps:7.3f}  SSIM {ss:.4f}   ({time.time()-t0:.1f}s)",
                      flush=True)
            sub = {k.split("_")[-1]: v for k, v in res.items() if k.startswith(f"{case}_{n}_")}
            if "linear" in sub:
                for k, v in sub.items():
                    v["dPSNR"] = v["PSNR"] - sub["linear"]["PSNR"]
                    v["dSSIM"] = v["SSIM"] - sub["linear"]["SSIM"]
                b = max(sub.items(), key=lambda kv: kv[1]["PSNR"])
                print("     >> best %s  PSNR %.3f  Δlinear %+.3f   | linear %.3f" %
                      (b[0], b[1]["PSNR"], b[1].get("dPSNR", 0), sub["linear"]["PSNR"]), flush=True)
    # 汇总
    if res:
        import collections
        agg = collections.defaultdict(list)
        for k, v in res.items():
            agg[k.split("_")[-1]].append(v)
        print("\n=== 平均 (all cases/n) ===")
        for m, vs in sorted(agg.items(), key=lambda kv: -np.mean([x["PSNR"] for x in kv[1]])):
            print(f"  {m:10s} PSNR {np.mean([x['PSNR'] for x in vs]):7.3f}  "
                  f"SSIM {np.mean([x['SSIM'] for x in vs]):.4f}  (n={len(vs)})")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1); print("saved", a.out)


if __name__ == "__main__":
    main()
