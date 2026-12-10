"""Unified RATEX/classical evaluator under the frozen leave-n-out protocol.

Outputs full-frame and target-window PSNR/SSIM. Flat full-frame slices are
excluded, target windows follow the original mask/bounding-box rules, and outer
frames use nearest-observation fallback. Deployed RATEX checkpoints use
``ablate=transport``; all input-affecting flags are read from the checkpoint.

Example:
  python scripts/final_table.py --split train --cases 000001 --ns 8,13,25 \
      --methods nearest,linear,pchip,flow,shape,shape_ot,ln2@l0.4 \
      --lafo_ckpts ln2=checkpoints/main/ln2_lung_0.pt --device cuda --out out.json

Prefer ``scripts/evaluate.py`` for fold-level runs: it adds strict preflight and
postflight coverage checks so missing caches or method failures cannot look like
a successful complete evaluation.
"""
import os, sys, json, time, argparse
import numpy as np
import torch

W = os.environ.get("LAFO_W", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(W, "testbed"))
sys.path.insert(0, os.path.join(W, "flowmodel"))
from tb_common import predict, score_frames_ex, split_inner, load_spacing   # noqa: E402
from tb_methods import m_nearest                                            # noqa: E402
from fm import (CaseStore, LAFO, CACHE, lafo_cin, lafo_flags,       # noqa: E402
                build_lafo)
from eval import predict_lafo                                                # noqa: E402

ALL = ["nearest", "linear", "pchip", "flow", "shape", "shape_ot",
       "lafo", "rife", "rife_ft", "b3d"]

# `--lam_json` 载入的**逐 (病例, n) 残差强度**，形如 {"cal": {"000065_2": {"lam_cal": 0.95}}}
# （即 E5b 的无标签留一观测估计产物 res_lamcal_*.json）。只在 `@lcal` 方法里读。
LAMCAL = {}


def fill_outer(pred_te, img, tr, te):
    """区间外帧统一回退 nearest —— 与 tb_common.predict / predict_lafo 完全一致。"""
    inner, outer = split_inner(tr, te)
    pos = {z: j for j, z in enumerate(te)}
    if outer:
        q = m_nearest(img, tr, outer)
        for jj, z in enumerate(outer):
            pred_te[..., pos[z]] = q[..., jj]
    return pred_te


# ============================ SSIM 三因子分解（E25b） ============================
# 为什么要它：NARRATIVE 限制 1 说"约束版零样本赢 PSNR 19/24、输 SSIM 22/24"，
# 给的解释是"单一稳态流缩了假设空间 ⇒ 绝对强度更稳，但自由残差保住了对 SSIM 有用的
# **局部纹理统计**"—— 这句**是推测，不是测量**。本函数把它变成测量。
#
# 公式**逐字抄自** skimage 0.21 `metrics/_structural_similarity.py`
# （本机 `skimage.__version__ == 0.21.0`，`structural_similarity(..., full=True)` 的源码）：
#
#     filter_func = uniform_filter, filter_args = {'size': 7}   # gaussian_weights=False
#     NP = win_size ** ndim;  cov_norm = NP/(NP-1)              # use_sample_covariance=True
#     ux,uy   = uniform_filter(im1), uniform_filter(im2)                       # mode 默认 'reflect'
#     uxx,uyy = uniform_filter(im1**2), uniform_filter(im2**2)
#     uxy     = uniform_filter(im1*im2)
#     vx = cov_norm*(uxx-ux*ux);  vy = cov_norm*(uyy-uy*uy);  vxy = cov_norm*(uxy-ux*uy)
#     C1 = (0.01*R)**2;  C2 = (0.03*R)**2
#     S  = (2*ux*uy + C1) * (2*vxy + C2) / ((ux**2+uy**2+C1) * (vx+vy+C2))
#     mssim = crop(S, pad=(7-1)//2 == 3).mean()
#
# ★ 三因子恒等式（**精确**，不是近似）。标准 SSIM 的 c·s 两项乘起来等于 skimage 的
#   "对比度-结构"合并项，关键在 C3 = C2/2：
#       c·s = [2σxσy+C2]/[(σx²+σy²)+C2] · [σxy+C3]/[σxσy+C3]
#           = [2(σxσy+C2/2)]/[...] · [(σxy+C2/2)/(σxσy+C2/2)]      ← 用 C2 = 2·(C2/2)
#           = 2(σxy+C2/2)/[(σx²+σy²)+C2]
#           = (2σxy+C2)/[(σx²+σy²)+C2]                              ← 与 skimage 的 A2/B2 逐字相同
#   ⇒ l·c·s ≡ S，逐像素恒等。所以 `mean(l·c·s)` 必须**逐位等于** skimage 的返回值 ——
#     这就是本实验的**等值自检**，过不了就不许判读（见下方 assert）。
#
# ★ 归因用**对数空间**：mean(log(l·c·s)) = mean(log l) + mean(log c) + mean(log s) **精确成立**。
#   ⚠️ 注意 mean(log S) ≠ log(mean S)（Jensen）⇒ 两个都要报：算术版是表里的 SSIM，
#   对数版是三因子的加性分解。禁止拿 mean(log S) 冒充 SSIM。
#   l,c,s 在 C1,C2>0 时**恒正**（l 的分子 2·ux·uy+C1、c 的分母 σx²+σy²+C2 都 >0）；
#   只有 s 的分子 (vxy+C3) 可能 ≤0（强反相关），故取 log 前按 `SSIM_EPS` 截断并**计数**。
SSIM_EPS = 1e-12


def ssim_factors(p, g, data_range=1.0, win=7):
    """返回裁掉 pad 后的三维 (l, c, s) 图。逐像素满足 l*c*s == skimage 的 SSIM 图。"""
    from scipy.ndimage import uniform_filter
    p = np.asarray(p, np.float64)
    g = np.asarray(g, np.float64)
    ndim = p.ndim
    NP = win ** ndim
    cov_norm = NP / (NP - 1)                     # use_sample_covariance=True
    ux = uniform_filter(p, size=win)
    uy = uniform_filter(g, size=win)
    uxx = uniform_filter(p * p, size=win)
    uyy = uniform_filter(g * g, size=win)
    uxy = uniform_filter(p * g, size=win)
    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)
    R = data_range
    C1 = (0.01 * R) ** 2
    C2 = (0.03 * R) ** 2
    C3 = C2 / 2.0
    l = (2 * ux * uy + C1) / (ux ** 2 + uy ** 2 + C1)
    sx = np.sqrt(np.maximum(vx, 0.0))
    sy = np.sqrt(np.maximum(vy, 0.0))
    c = (2 * sx * sy + C2) / (vx + vy + C2)
    s = (vxy + C3) / (sx * sy + C3)
    pad = (win - 1) // 2
    sl = (slice(pad, -pad) if pad else slice(None),) * ndim
    return l[sl], c[sl], s[sl]


def ssim_decomp(pred, vol, te, mask=None, skip_flat=True):
    """**逐字复刻** `tb_common.score_frames_ex` 的帧选择（剔恒定填充层、器官包围盒、
    包围盒边长 <7 跳过），只是把每帧的标量 SSIM 换成三因子均值。

    返回 dict(L=mean log l, C=mean log c, S=mean log s, LCS=L+C+S,     ← **精确加性**
              La=mean l, Ca=mean c, Sa=mean s,                          ← **算术**旁证
              ssim_check=重算的算术 SSIM, frac_neg=log 截断计数, n_used, n_flat, n_skip_mask)
    ——  `ssim_check` 用于与 `score_frames_ex` 的 SSIM 做**等值自检**。
    ⚠️ 算术三均值**不能**相乘当 SSIM 用（mean(l·c·s) ≠ mean(l)·mean(c)·mean(s)）；
       它们只是"这个因子典型有多大"的旁证。加性分解**只**用对数那一组。
    """
    from tb_common import FLAT_PTP
    L, C, S, La, Ca, Sa, chk, neg = [], [], [], [], [], [], [], 0
    npx = 0          # 参与分解的像素总数（所有评分帧之和）
    sneg = 0         # 其中 s ≤ 0 的像素数（**只有 s 会非正**，见下方注释）
    n_flat = n_skip_mask = 0
    for j, z in enumerate(te):
        g = vol[:, :, z]
        p = pred[:, :, j]
        if skip_flat and float(np.ptp(g)) < FLAT_PTP:
            n_flat += 1
            continue
        if mask is not None:
            m = mask[:, :, z] > 0.5
            if m.sum() < 16:
                n_skip_mask += 1
                continue
            ys, xs = np.nonzero(m)
            y0, y1 = max(int(ys.min()) - 2, 0), min(int(ys.max()) + 3, g.shape[0])
            x0, x1 = max(int(xs.min()) - 2, 0), min(int(xs.max()) + 3, g.shape[1])
            if (y1 - y0) < 7 or (x1 - x0) < 7:
                n_skip_mask += 1
                continue
            pc, gc = p[y0:y1, x0:x1], g[y0:y1, x0:x1]
        else:
            pc, gc = p, g
        lf, cf, sf = ssim_factors(pc, gc, 1.0)
        prod = lf * cf * sf
        # ★ 等值自检的**每帧**版：算术均值必须等于 (l·c·s) 的算术均值（同一张图）。
        chk.append(float(prod.mean()))
        # ⚠️ **只有 s 会非正**：l 的分子 2μxμy+C1（非负图 + C1>0）恒正、
        #    c 的分子 2σxσy+C2 ≥ C2 > 0 恒正；s 的分子 vxy+C3 可以 ≤ 0
        #    （局部强反相关，在**低方差平滑区**由噪声/舍入造成）。
        #    log 在非正处无定义 ⇒ 必须选一个**约定**，本函数选"截断到 SSIM_EPS"。
        #    这个约定会夸大 S：截断像素贡献 log(1e-12) = −27.6。
        #    ⇒ 因此额外记 `negfrac`（非正像素占比）与 `clipshare`
        #      （截断像素在 mean log s 里占的份额），让**这个约定本身可被审计**。
        npx += sf.size
        sneg += int((sf <= 0).sum())
        for arr, acc in ((lf, L), (cf, C), (sf, S)):
            neg += int((arr <= 0).sum())
            acc.append(float(np.log(np.maximum(arr, SSIM_EPS)).mean()))
        La.append(float(lf.mean())); Ca.append(float(cf.mean())); Sa.append(float(sf.mean()))
    if not chk:
        return None
    S_mean = float(np.mean(S))
    # 截断像素对 mean log s 的贡献份额：占比 × log(eps) / mean log s
    npx = max(npx, 1)
    clipshare = (sneg / npx) * float(np.log(SSIM_EPS)) / S_mean if abs(S_mean) > 1e-15 else float("nan")
    return {"L": float(np.mean(L)), "C": float(np.mean(C)), "S": S_mean,
            "LCS": float(np.mean(L) + np.mean(C) + S_mean),
            "La": float(np.mean(La)), "Ca": float(np.mean(Ca)), "Sa": float(np.mean(Sa)),
            "ssim_check": float(np.mean(chk)), "frac_neg": neg,
            "negfrac": sneg / npx, "clipshare": clipshare,
            "n_used": len(chk), "n_flat": n_flat, "n_skip_mask": n_skip_mask}


def _assert_smap_agrees():
    """`struct_probe.smap` 是 `ssim_factors` 里那个 s 的**抄件**（为解耦故意不 import
    本模块）。抄件会漂 ⇒ 开跑前用随机场断言两者**逐位一致**，不一致直接崩。
    覆盖多种尺寸与噪声强度；`pad=3` 要求边长 ≥ 7，故最小取 16。"""
    from struct_probe import smap
    rng = np.random.default_rng(0)
    worst = 0.0
    for shape, sg in (((16, 16), 0.3), ((37, 41), 0.05), ((64, 53), 0.0), ((128, 128), 0.4)):
        g = rng.normal(size=shape)
        p = g + rng.normal(scale=sg, size=shape) if sg > 0 else g.copy()
        worst = max(worst, float(np.abs(smap(p, g) - ssim_factors(p, g)[2]).max()))
    if worst > 1e-12:
        raise SystemExit(f"struct_probe.smap 与 ssim_factors 的 s 不一致 max|Δ|={worst:.3e}"
                         f" —— 抄件漂了，停止。")
    print(f"[struct_probe] smap ≡ ssim_factors 的 s，max|Δ| = {worst:.2e} ✅", flush=True)


def struct_probe_paired(pA, pB, vol, te, mask=None, skip_flat=True):
    """E25c：把「结构项 s 的亏损」归因到**错位**还是**抹平**。

    帧选择与裁剪与 `ssim_decomp_paired` **逐字相同**（同 flat 跳过、同器官 bbox），
    这样本函数的 `s_A`/`s_B` 与 E25b 的 `t_str` 同帧集、可并置。
    每个标量按帧取平均。测量定义与合成自检见 `scripts/struct_probe.py`。
    """
    from tb_common import FLAT_PTP
    from struct_probe import probe_frame
    acc = {}
    for j, z in enumerate(te):
        g = vol[:, :, z]
        if skip_flat and float(np.ptp(g)) < FLAT_PTP:
            continue
        pa_, pb_ = pA[:, :, j], pB[:, :, j]
        if mask is not None:
            m = mask[:, :, z] > 0.5
            if m.sum() < 16:
                continue
            ys, xs = np.nonzero(m)
            y0, y1 = max(int(ys.min()) - 2, 0), min(int(ys.max()) + 3, g.shape[0])
            x0, x1 = max(int(xs.min()) - 2, 0), min(int(xs.max()) + 3, g.shape[1])
            if (y1 - y0) < 7 or (x1 - x0) < 7:
                continue
            sl = (slice(y0, y1), slice(x0, x1))
            pa_, pb_, gg = pa_[sl], pb_[sl], g[sl]
        else:
            gg = g
        r = probe_frame(pa_, pb_, gg)
        for k, v in r.items():
            if isinstance(v, (list, tuple)):        # 频带：拆成 band_A0..3
                for i, vi in enumerate(v):
                    acc.setdefault(f"{k}{i}", []).append(float(vi))
            else:
                acc.setdefault(k, []).append(v)
    if not acc:
        return None
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out["npr"] = len(acc["s_A"])
    return out


def ssim_decomp_paired(pA, pB, vol, te, mask=None, skip_flat=True):
    """**配对**的三因子分解：A（约束版）与 B（无约束版）在同一帧、同一裁剪上算，
    用**逐像素精确的望远镜恒等式**分摊 ΔSSIM —— 不取对数、不需要非负假设：

        S_A − S_B = (l_A−l_B)·c_B·s_B  +  l_A·(c_A−c_B)·s_B  +  l_A·c_A·(s_A−s_B)

    展开右边即 l_A c_A s_A − l_B c_B s_B，**逐像素恒等**（与 `ssim_factors` 的推导无关，
    只用到 S=l·c·s 这一条）。⇒ 三项之和**精确等于** Δ(算术 SSIM)，
    可以直接说"ΔSSIM 里有百分之多少来自对比度项"，而且**没有任何 floor/截断约定**。

    为什么不用上一版的对数分解做归因：l、c 恒正（见 `ssim_decomp` 的注释）⇒ 那两项的
    对数均值是无约定的；但 **s 可以 ≤ 0**，取 log 必须先选一个 floor，而实测（本数据集
    val 首例 000065/n=2）该约定占 `mean log s` 的 **62%（linear）/ 22%（flow_exp）/
    14%（res_abl）** —— 三项都不一样 ⇒ 拿它分摊等于在报告约定。故归因改用本法。

    ⚠️ 本函数**必须**与两个预测在同一进程内调用（配对语义）。返回的 `*_mean` 都是
    帧平均；`resid` 是三项之和与 ΔSSIM 的差，只应来自浮点误差（断言 < 1e-12）。
    """
    from tb_common import FLAT_PTP
    T1, T2, T3, SA, SB, n = [], [], [], [], [], 0
    MA, MB, BA, BB, VAA, VBB, BA2, BB2 = [], [], [], [], [], [], [], []
    for j, z in enumerate(te):
        g = vol[:, :, z]
        if skip_flat and float(np.ptp(g)) < FLAT_PTP:
            continue
        pa_, pb_ = pA[:, :, j], pB[:, :, j]
        if mask is not None:
            m = mask[:, :, z] > 0.5
            if m.sum() < 16:
                continue
            ys, xs = np.nonzero(m)
            y0, y1 = max(int(ys.min()) - 2, 0), min(int(ys.max()) + 3, g.shape[0])
            x0, x1 = max(int(xs.min()) - 2, 0), min(int(xs.max()) + 3, g.shape[1])
            if (y1 - y0) < 7 or (x1 - x0) < 7:
                continue
            sl = (slice(y0, y1), slice(x0, x1))
            pa_, pb_, gg = pa_[sl], pb_[sl], g[sl]
        else:
            gg = g
        lA, cA, sA = ssim_factors(pa_, gg, 1.0)
        lB, cB, sB = ssim_factors(pb_, gg, 1.0)
        T1.append(float(((lA - lB) * cB * sB).mean()))
        T2.append(float((lA * (cA - cB) * sB).mean()))
        T3.append(float((lA * cA * (sA - sB)).mean()))
        SA.append(float((lA * cA * sA).mean()))
        SB.append(float((lB * cB * sB).mean()))
        # ---- PSNR 侧的**偏差/方差**精确分解（MSE 是 PSNR 的单调函数）----
        #   E[d²] = E[d]² + Var(d)（总体方差）⇒
        #   MSE_A − MSE_B = (b_A² − b_B²) + (v_A − v_B)，b=mean(d), d=预测−真值。
        #   **偏差项 = "绝对强度/尺度"这件事**，**方差项 = "局部起伏"这件事**
        #   —— 正好逐条对应叙事里"绝对强度更稳"与"保住局部纹理"两句话。
        dA = pa_ - gg
        dB = pb_ - gg
        MA.append(float((dA * dA).mean())); MB.append(float((dB * dB).mean()))
        bA = float(dA.mean()); bB = float(dB.mean())
        BA.append(bA); BB.append(bB)
        BA2.append(bA * bA); BB2.append(bB * bB)
        VAA.append(float((dA * dA).mean()) - bA * bA)
        VBB.append(float((dB * dB).mean()) - bB * bB)
        n += 1
    if not n:
        return None
    m1, m2, m3 = float(np.mean(T1)), float(np.mean(T2)), float(np.mean(T3))
    dssim = float(np.mean(SA)) - float(np.mean(SB))
    dmse = float(np.mean(MA)) - float(np.mean(MB))
    # ⚠️ 偏差项必须是 mean_f(b²) 而**不是** mean_f(b)²：逐帧 MSE=b²+v，两边对帧取平均
    #    之后仍是 mean(b²)+mean(v)；写成 mean(b)² 只在单帧才对（跨帧会丢掉帧间差异）。
    t_bias = float(np.mean(BA2)) - float(np.mean(BB2))
    t_var = float(np.mean(VAA)) - float(np.mean(VBB))
    return {"d_ssim": dssim, "t_lum": m1, "t_con": m2, "t_str": m3,
            "resid": (m1 + m2 + m3) - dssim,
            "ssim_A": float(np.mean(SA)), "ssim_B": float(np.mean(SB)),
            "bias_A": float(np.mean(BA)), "bias_B": float(np.mean(BB)),
            "d_mse": dmse, "t_bias": t_bias, "t_var": t_var,
            "resid_mse": (t_bias + t_var) - dmse,
            "n_used": n}


def main():
    ap = argparse.ArgumentParser()
    # ★ 默认必须是**定版表的 8 例**。这里一度是 6 例（065–070），于是不带 --cases
    # 重跑会把 8 例的定版表静默换成 6 例的旧口径表——文件照样生成、数字照样打印，
    # 只是少了两例，谁也看不出来。默认值就等于"论文里那张表"，不能是历史残留。
    ap.add_argument("--cases", default="000065,000066,000067,000068,"
                                       "000069,000070,000071,000072")
    ap.add_argument("--split", default="val")
    ap.add_argument("--ns", default="2,3,5")
    # ★ 物理跨度口径（留空 = 用 --ns，行为逐位不变）。
    # 为什么需要：`n` 是**步数**不是物理量，模型真正跨过的是 n·Δz 毫米。
    # 各数据集的 Δz 差一个量级 —— 原数据集 0.8mm 各向同性，MSD 前列腺逐例
    # 3.0–4.0mm，脾脏逐例 1.6–7.5mm（实测，见 scripts/span_caliber.py 的输出）。
    # 于是"脾脏 n=2"= 3.2~15.0mm，"前列腺 n=5"=15~20mm，**跨数据集的同一列 n
    # 根本不是同一件事**，把它们并排比较是站不住的。
    # 给了 --spans 就逐例取 n_c = max(2, round(s/Δz_c))，把每例都推到同一
    # 物理跨度上；实际达到的跨度记进结果（`span` 字段），聚合时按它分箱。
    ap.add_argument("--spans", default="",
                    help="逗号分隔的**目标物理跨度 mm**（如 8,16）。逐例推算 n_c，"
                         "覆盖 --ns。需要先把对应的 D cache 生成好："
                         "prep_flow.py --ns <所有会用到的 n>")
    ap.add_argument("--methods", default=",".join(ALL))
    ap.add_argument("--lafo_ckpt", default=os.path.join(W, "flowmodel/ckpt/flow.pt"))
    # 多检查点：`名字=路径,名字=路径`。每个变体作为**独立方法**进同一张表，
    # 才能回答"哪个方程更好"——跨表比较（旧表口径不同、病例集不同）不算数。
    ap.add_argument("--lafo_ckpts", default="")
    ap.add_argument("--rife_ft", default=os.path.join(W, "flowmodel/ckpt_rife/rife_ft.pkl"))
    # I3Net（TMI 2024 强基线）：每 (域,折,n) 一个检查点，tag=<dom>_f<fold>，
    # 按 n 惰性加载 <i3net_dir>/<tag>_n<n>.pt。
    ap.add_argument("--i3net_dir", default=os.path.join(W, "ext_baselines/ckpt_i3net"))
    ap.add_argument("--i3net_tag", default="")
    ap.add_argument("--b3d_ckpt", default=os.path.join(W, "flowmodel/ckpt/b3d.pt"))
    ap.add_argument("--b3d_phys_ckpt", default=os.path.join(W, "flowmodel/ckpt/b3dp.pt"))
    # 多检查点：`名字=路径,...`（裸名）。cv_b3d.sh 每折一个 `b3d_cv=ckpt/bd$k.pt`。
    ap.add_argument("--b3d_ckpts", default="")
    ap.add_argument("--lam_json", default="",
                    help="逐(病例,n) 的残差强度 λ，来自 scripts/e5b_lam_calib.sh "
                         "的无标签留一观测估计（res_lamcal_*.json）。"
                         "只被 `名字@lcal` 这类方法读取。")
    ap.add_argument("--out", default=os.path.join(W, "res_final.json"))
    # E25b：额外算 SSIM 的三因子（亮度/对比度/结构）对数分解。默认关 ⇒ 定版表**逐位不变**。
    # 开了之后每格多出 `ssimL/ssimC/ssimS/ssimLCS/ssim_check/ssim_frac_neg` 六项。
    ap.add_argument("--ssim_decomp", action="store_true")
    # E25b 的**配对**版（归因用的那一版）：`--ssim_decomp_paired "约束版,无约束版"`。
    # 两个名字都必须在 --methods 里。用逐像素望远镜恒等式分摊 ΔSSIM，**不取对数**⇒
    # 没有任何 floor 约定（对数版里 s 的 floor 会占 mean log s 的 62%，见函数注释）。
    ap.add_argument("--ssim_decomp_paired", default="")
    # E25c：结构项亏损的机制探查（错位 vs 抹平），格式同 --ssim_decomp_paired。
    ap.add_argument("--struct_probe", default="")
    ap.add_argument("--device", default=os.environ.get("RATEX_DEVICE", "cuda"),
                    help="PyTorch device (default: RATEX_DEVICE or cuda; use cpu for a smoke run)")
    a = ap.parse_args()

    names = a.methods.split(",")
    dev = a.device
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    store = CaseStore(a.split)

    # ---- 按需加载各模型 ----
    specs = []
    if a.lafo_ckpts:
        for kv in a.lafo_ckpts.split(","):
            nm_, p_ = kv.split("=", 1)
            specs.append((nm_.strip(), p_.strip()))
    elif "lafo" in names:
        specs.append(("lafo", a.lafo_ckpt))

    lafos = {}
    for nm_, p_ in specs:
        ck = torch.load(p_, map_location=dev, weights_only=True)
        # ★ 建网与全部开关只经 fm.build_lafo / fm.lafo_flags 一处推。
        # 这里曾出过一个**静默**的大错：只推了 extra 没推 ablate，于是
        # `abl_notransport.pt`（用 --ablate transport 训练的）被按 ablate="none"
        # 评测——喂给它训练时从未见过的输运帧与位移通道。它因此从 30.658 掉到
        # 26.553，凭空造出"输运底座贡献 +3.80 dB"的假结论（真值 −0.30 dB）。
        # 同类事故另有两次（b3d 的 cin、aniso_sweep 的 extra）。
        # 教训：**凡是训练时被某个开关改变过的输入，评测时必须同样施加它**，
        # 而对应关系只能从检查点自己读，不能靠调用方记得传。
        m_ = build_lafo(ck["args"], dev)
        m_.load_state_dict(ck["sd"]); m_.eval()
        _fl = lafo_flags(ck["args"])
        lafos[nm_] = (m_, _fl["extra"], _fl["ablate"], _fl["qchan"], _fl["diff"],
                      _fl["spanchan"])
        print(f"LAFO[{nm_}] it={ck['it']} mode={_fl['mode']} ss={_fl['ss']} "
              f"ablate={_fl['ablate']} extra={_fl['extra']} qchan={_fl['qchan']} "
              f"spanchan={_fl['spanchan']} "
              f"film={_fl['film']} cin={lafo_cin(ck['args'])} "
              f"<- {os.path.basename(p_)}", flush=True)

    runners = {}
    if "i3net" in names:
        if not a.i3net_tag:
            raise SystemExit("--methods 含 i3net 时必须给 --i3net_tag <dom>_f<fold>")
        from i3net_model import I3NetRunner
        runners["i3net"] = I3NetRunner(a.i3net_dir, a.i3net_tag, dev=dev)
        print(f"I3Net tag={a.i3net_tag} dir={a.i3net_dir}", flush=True)
    if "rife" in names or "rife_ft" in names:
        from rife_model import RifeRunner
        if "rife" in names:
            runners["rife"] = RifeRunner(ckpt_dir=None); print("RIFE 零样本", flush=True)
        if "rife_ft" in names:
            runners["rife_ft"] = RifeRunner(ckpt_dir=os.path.dirname(a.rife_ft))
            print("RIFE 微调", a.rife_ft, flush=True)

    # 同样支持多个 b3d 检查点：`b3d`（原始 5 通道）与 `b3d_phys`（+输运底座 7 通道）
    # 必须能在同一段代码、同一批病例上对照——这是"只变输入表示"的对照实验。
    # 外加 `--b3d_ckpts "名字=路径,..."`（裸名，与 LAFO 的 --lafo_ckpts 同一套写法）：
    # 5 折 CV 的 `cv_b3d.sh` 每个折一个检查点（`b3d_cv`），没有这条路就进不了表。
    # ★ 这里曾经**没有** `--b3d_ckpts`，而 `eval_mesh.py` **有** —— 于是 `cv_b3d.sh`
    # 传给本脚本的 `--b3d_ckpts` 直接被 argparse 判为未知参数：
    #     final_table.py: error: unrecognized arguments: --b3d_ckpts ...
    # 结果是 b3d 的 5 折 CV（全文"0.48M vs 13M 到底是不是噪声"的唯一证据）
    # 会在每折训练完之后、评测那一步整条失败。它会 exit 1 所以不算静默，
    # 但代价是白跑。两个脚本对同一件事的接口必须一致。
    b3ds = {}
    _b3d_specs = []
    for nm_, p_ in (("b3d", a.b3d_ckpt), ("b3d_phys", a.b3d_phys_ckpt)):
        if nm_ in names and p_:
            _b3d_specs.append((nm_, p_))
    for kv in (x for x in a.b3d_ckpts.split(",") if x.strip()):
        nm_, p_ = kv.split("=", 1)
        _b3d_specs.append((nm_.strip(), p_.strip()))
    for nm_, p_ in _b3d_specs:
        from baseline3d import UNet3D
        ck = torch.load(p_, map_location=dev, weights_only=True)
        # ★ phys 与 cin 只能从**检查点自己**读，不能从方法名猜：名字叫 `b3d_cv`
        # 的检查点如果 phys=True，按 5 通道造网就会在 load_state_dict 处炸。
        # （`eval_mesh.py` 里因为`b3d_phys` 恒用 5 通道造网，整条方法一条没跑出来过。）
        _ph = ck["args"].get("phys", False)
        m_ = UNet3D(cin=7 if _ph else 5,
                    **{k: ck["args"][k] for k in ("base", "depth")}).to(dev)
        m_.load_state_dict(ck["sd"]); m_.eval()
        b3ds[nm_] = (m_, bool(_ph))
        print(f"{nm_} it={ck['it']} cin={7 if _ph else 5} <- {os.path.basename(p_)}",
              flush=True)

    # ★ 跑之前先把"要的方法到底认不认得"查清楚，宁可直接崩掉。
    # 为什么：`build()` 里认不出方法名时抛 ValueError，而主循环**把它当成单点
    # 失败吞掉了**（只打一行 FAILED 就 continue）。本脚本的方法名是**裸名**
    # （`abl_orig`），而 `eval_mesh.py` 用 `lafo:名字` 前缀 —— 两个脚本用两套
    # 写法，照抄命令行就会得到"这个变体没进表"：
    # 实测踩过一次，`--methods "linear,lafo:abl_orig,lafo:abl_s1"` 只跑出 24 点的
    # linear，两个 FAILED 被我自己的 grep 过滤掉，看起来像跑完了。
    # 现在这种错配在**开始跑之前**就报错，而且把可用名字打出来。
    # ★ `spec` 单独放这里、**不放进 ALL**：`build()` 里确实认它（走 `predict`），
    # 但 `ALL` 同时是**默认方法集**，把它并进 ALL 会让每一次不带 --methods 的重跑
    # 都悄悄多出一列，等于改了定版表的定义——正是上面那条注释警告的那类事故。
    # 之前 `spec` 只在 build() 里认、不在白名单里，于是 `--methods …,spec,…`
    # 被这道守卫判为未知方法直接退出；而 cv_eval.sh 没查输出文件，就接着往下
    # 跑了网格评测，最后缺的是插值表——**看起来像跑完了**。
    # λ 族（`名字@l0/@lcal/@l1`）在**每个 lafo 名字**上现展开，不走通配——
    # 这样"`--methods abl@lcal` 但没传 `--lam_json`"这类错配会在**开始跑之前**
    # 就变成一条明确的报错，而不是跑完 24 组再在表尾发现少一列。
    # `smore` 同理不进 ALL：它的预测要在**另一个解释器**里先用
    # `scripts/smore_run.py` 算好落盘（res_smore/），不是每次评测都能现算的。
    _lamnames = {f"{k}@{s}" for k in lafos for s in ("l0", "lcal", "l1")}
    _gatenames = {f"{k}@{s}" for k in lafos for s in ("gmean", "gshuffle", "ghalf", "gone")}
    _known = set(ALL) | {"base", "b3d", "b3d_phys", "tv", "spec", "smore"} | set(lafos) \
             | set(runners) | set(b3ds) | _lamnames | _gatenames

    def _is_lambda_name(nm):
        """`<lafo>@l<float>`：任意 λ（E38 插值族扫描）。

        预测对 λ 是仿射的（`p(λ)=p0+λ(p1-p0)`，见 build 里的说明），所以任意 λ
        不需要重新训练、也不需要额外前向。这里只放行 `<lafo>@l<数字>`，
        `@lcal` 等具名档仍由上面的集合管；拼错（如 `@l0.2x`）在开跑前报错。
        """
        if "@" not in nm:
            return False
        b, s = nm.rsplit("@", 1)
        if b not in lafos or not s.startswith("l") or s == "l":
            return False
        try:
            float(s[1:])
        except ValueError:
            return False
        return True

    _bad = [n for n in names if n not in _known and not _is_lambda_name(n)]
    if _bad:
        raise SystemExit(
            f"未知方法名 {_bad}\n"
            f"  可用：{sorted(_known)}\n"
            f"  提示：本脚本的 LAFO 变体用**裸名**（--lafo_ckpts '名字=路径' 里的"
            f"名字），不要写 eval_mesh.py 那套 `lafo:名字` 前缀。")

    if a.lam_json:
        _lj = json.load(open(a.lam_json))["cal"]
        LAMCAL.update({k: v["lam_cal"] for k, v in _lj.items()})
        print(f"λ_cal 载入 {len(LAMCAL)} 组 <- {a.lam_json}", flush=True)
    _need_lam = [n for n in names if n.endswith("@lcal")]
    if _need_lam and not LAMCAL:
        raise SystemExit(f"方法 {_need_lam} 需要 --lam_json，但没传（或文件为空）。")

    # --- E25b 配对分解的前置检查（宁可在开跑前崩）---
    _pairAB = [x.strip() for x in a.ssim_decomp_paired.split(",") if x.strip()]
    _probeAB = [x.strip() for x in a.struct_probe.split(",") if x.strip()]
    for _lg, _ab in (("--ssim_decomp_paired", _pairAB), ("--struct_probe", _probeAB)):
        if _ab and len(_ab) != 2:
            raise SystemExit(f"{_lg} 必须恰好两个名字：'约束版,无约束版'")
        _miss = [x for x in _ab if x not in names]
        if _miss:
            raise SystemExit(f"{_lg} 里的 {_miss} 不在 --methods {names} 里。")
    # E25c 的结构探查依赖 `struct_probe.smap` 与 `ssim_factors` 的 s 同式 —— 先断言再跑
    if _probeAB:
        _assert_smap_agrees()
    if _pairAB:
        print(f"[ssim_decomp_paired] A={_pairAB[0]}（约束版） vs B={_pairAB[1]}（无约束版）："
              f"逐 (病例,n) 在同一进程里做**精确望远镜分解**（不取对数 ⇒ 无 floor 约定）",
              flush=True)

    spans = [float(x) for x in a.spans.split(",") if x.strip()]
    res = {}
    for case in a.cases.split(","):
        img, msk = store.get(case)
        H, Wd, T = img.shape
        # 逐例读 z 层距（正确性，不是噪声：脾脏 1.6 与 7.5 差 4.7 倍）。
        # 不传 modality ⇒ 用 tb_common 里由 LAFO_MODALITY 决定的那个默认值。
        dz = load_spacing(case, a.split)[2]
        if spans:
            # 逐例把目标跨度换成步数；下限 2（n=1 没有内插帧可评）
            nodes = sorted({max(2, int(round(s / max(dz, 1e-6)))) for s in spans})
            print(f"\n=== case{case} ({H}x{Wd}x{T})  Δz={dz:.3f}mm  "
                  f"目标跨度 {spans} ⇒ n={nodes} ===", flush=True)
        else:
            nodes = [int(x) for x in a.ns.split(",")]
            print(f"\n=== case{case} ({H}x{Wd}x{T})  Δz={dz:.3f}mm ===", flush=True)
        for n in nodes:
            # 观测点不足 3 个就没法构成插值区间（要用 len(range) 判，不是 T//n：
            # 前列腺 T=15、n=6 时 range(0,15,6)=[0,6,12] 恰好 3 个点，T//n=2 会误杀）
            if len(range(0, T, n)) < 3:
                print(f"   n={n} 跳过（T={T} 太薄，观测点不足 3 个）", flush=True)
                continue
            tr = list(range(0, T, n)); te = [i for i in range(T) if i % n != 0]
            _dp = os.path.join(CACHE, f"{case}_n{n}.npz")
            if not os.path.exists(_dp):
                print(f"   ★ 缺 D cache {os.path.basename(_dp)}，跳过 n={n}"
                      f"（先跑 prep_flow.py --ns {n}）", flush=True)
                continue
            D = np.load(_dp)["D"]
            _pred = {}          # E25b 配对分解用：本 (病例,n) 两个方法的预测
            for nm in names:
                t0 = time.time()
                try:
                    p = build(nm, case, img, msk, D, tr, te, dev, lafos, runners,
                              b3ds, dz=dz, n=n)
                except Exception as e:
                    print(f"     {nm:9s} FAILED {type(e).__name__}: {e}", flush=True)
                    continue
                r = score_frames_ex(p, img, te, mask=None)          # 全帧口径
                o = score_frames_ex(p, img, te, mask=msk)           # 器官口径
                _row = {
                    "psnr": r["PSNR"], "ssim": r["SSIM"], "n_used": r["n_used"],
                    "n_flat": r["n_flat"],
                    "psnr_org": o["PSNR"], "ssim_org": o["SSIM"], "n_org": o["n_used"],
                    # 物理跨度：dz 逐例不同，span=n*dz 才是可跨数据集比较的量。
                    # 旧结果文件没有这两个字段，span_caliber.py 会自己补算。
                    "dz": dz, "span": n * dz,
                    "sec": time.time() - t0}
                # ---- E25b：SSIM 三因子分解（默认关）----
                if a.ssim_decomp:
                    for suf, msk_ in (("", None), ("_org", msk)):
                        dc = ssim_decomp(p, img, te, mask=msk_)
                        # ★ **等值自检，每格都做**：由 l·c·s 重算的算术 SSIM 必须等于
                        #   score_frames_ex 给的那个值。l·c·s ≡ S 是**精确恒等式**，
                        #   差别只应来自浮点结合律（skimage 直接算 (A1·A2)/D，我们算
                        #   (A1/B1)·(A2/B2)）⇒ 容差取 1e-9 已经很宽。过不了说明
                        #   窗口/mode/cov_norm/C3 中的某一处抄错了 ⇒ **立刻崩**，
                        #   不许把一份口径不对的分解写进结果文件（本项目最贵的教训）。
                        ref = r["SSIM"] if suf == "" else o["SSIM"]
                        if dc is None or abs(dc["ssim_check"] - ref) > 1e-9:
                            raise SystemExit(
                                f"SSIM 分解等值自检失败 {case}/{n}/{nm}{suf}: "
                                f"重算 {None if dc is None else dc['ssim_check']} "
                                f"vs 表里 {ref} —— 分解口径不对，停止。")
                        _row[f"ssimL{suf}"] = dc["L"]
                        _row[f"ssimC{suf}"] = dc["C"]
                        _row[f"ssimS{suf}"] = dc["S"]
                        _row[f"ssimLCS{suf}"] = dc["LCS"]
                        _row[f"ssimLa{suf}"] = dc["La"]
                        _row[f"ssimCa{suf}"] = dc["Ca"]
                        _row[f"ssimSa{suf}"] = dc["Sa"]
                        _row[f"ssim_check{suf}"] = dc["ssim_check"]
                        _row[f"ssim_frac_neg{suf}"] = dc["frac_neg"]
                        _row[f"ssim_negfrac{suf}"] = dc["negfrac"]
                        _row[f"ssim_clipshare{suf}"] = dc["clipshare"]
                res[f"{case}_{n}_{nm}"] = _row
                if _pairAB and nm in _pairAB:
                    _pred[nm] = p
                if _probeAB and nm in _probeAB:
                    _pred[nm] = p
                print(f"     {nm:9s} 全帧 {r['PSNR']:7.3f}/{r['SSIM']:.4f}  "
                      f"器官 {o['PSNR']:7.3f}/{o['SSIM']:.4f}  "
                      f"(用 {r['n_used']} 帧, 剔 {r['n_flat']})", flush=True)
            # ---- E25b 配对分解：两个方法都在同一进程里 ⇒ 可以逐像素配对着算 ----
            if _pairAB and all(x in _pred for x in _pairAB):
                for suf, msk_ in (("", None), ("_org", msk)):
                    dp = ssim_decomp_paired(_pred[_pairAB[0]], _pred[_pairAB[1]],
                                            img, te, mask=msk_)
                    if dp is None:
                        raise SystemExit(f"配对分解无有效帧：{case}/{n}{suf}")
                    # ★ 精确性断言：两项分解的三项之和必须**精确**等于被测的量
                    #   （SSIM 用望远镜恒等式，逐像素；MSE 用 E[d²]=E[d]²+Var(d)，逐帧）
                    if abs(dp["resid"]) > 1e-12:
                        raise SystemExit(
                            f"望远镜分解残差过大 {case}/{n}{suf}: resid="
                            f"{dp['resid']:.3e} —— 恒等式不成立，停止。")
                    if abs(dp["resid_mse"]) > 1e-12 * max(abs(dp["d_mse"]), 1e-12):
                        raise SystemExit(
                            f"MSE 偏差/方差分解残差过大 {case}/{n}{suf}: resid_mse="
                            f"{dp['resid_mse']:.3e} vs ΔMSE={dp['d_mse']:.3e} —— 停止。")
                    # 与两个方法各自的算术 SSIM 对齐（同一帧集、同一裁剪）
                    for x, key in ((_pairAB[0], "ssim_A"), (_pairAB[1], "ssim_B")):
                        got, ref = dp[key], res[f"{case}_{n}_{x}"]["ssim" + suf]
                        if abs(got - ref) > 1e-9:
                            raise SystemExit(
                                f"配对分解的 {x}{suf} SSIM {got} 与单方法表 {ref} 不一致 ——"
                                f" 帧集/裁剪没对齐，停止。")
                    for key in ("d_ssim", "t_lum", "t_con", "t_str", "resid", "n_used",
                                "d_mse", "t_bias", "t_var", "resid_mse", "bias_A", "bias_B"):
                        for x in _pairAB:
                            res[f"{case}_{n}_{x}"][f"p_{key}{suf}"] = dp[key]
                    print(f"     [配对分解{suf or '全帧'}] ΔSSIM {dp['d_ssim']:+.6f} = "
                          f"亮度 {dp['t_lum']:+.6f} + 对比度 {dp['t_con']:+.6f} + "
                          f"结构 {dp['t_str']:+.6f}  (残差 {dp['resid']:.1e})", flush=True)
                    print(f"                            ΔMSE {dp['d_mse']:+.6f} = "
                          f"偏差² {dp['t_bias']:+.6f} + 方差 {dp['t_var']:+.6f}  "
                          f"(残差 {dp['resid_mse']:.1e})  偏差 A {dp['bias_A']:+.5f} "
                          f"B {dp['bias_B']:+.5f}", flush=True)
            # ---- E25c 结构探查：错位 vs 抹平（帧集/裁剪与上面的配对分解逐字相同）----
            if _probeAB and all(x in _pred for x in _probeAB):
                for suf, msk_ in (("", None), ("_org", msk)):
                    sp = struct_probe_paired(_pred[_probeAB[0]], _pred[_probeAB[1]],
                                             img, te, mask=msk_)
                    if sp is None:
                        raise SystemExit(f"结构探查无有效帧：{case}/{n}{suf}")
                    # ★ 内部一致性断言：探查里的 s_A/s_B 与同帧集、同裁剪的
                    #   **算术**结构项 `ssimSa` 必须对得上。⛔ 注意是 `Sa` **不是** `S`：
                    #   `S` 是 `mean(log s)`（带 SSIM_EPS 截断约定），`Sa` 才是 `mean(s)`。
                    #   第一版就写成了 `ssimS`，冒烟测试立刻炸出 0.936 vs −0.093。
                    for x, key in ((_probeAB[0], "s_A"), (_probeAB[1], "s_B")):
                        ref = res[f"{case}_{n}_{x}"].get(f"ssimSa{suf}")
                        if ref is not None and abs(sp[key] - ref) > 1e-9:
                            raise SystemExit(
                                f"结构探查的 {key}{suf} = {sp[key]} 与 SSIM 分解的"
                                f"**算术**结构项 ssimSa={ref} 不一致 —— 帧集/裁剪没对齐，停止。")
                    for key, val in sp.items():
                        for x in _probeAB:
                            res[f"{case}_{n}_{x}"][f"pr_{key}{suf}"] = val
                    print(f"     [结构探查{suf or '全帧'}] s_A {sp['s_A']:+.4f} → "
                          f"整帧补偿 {sp['s_A_g']:+.4f} → 分块补偿 {sp['s_A_b']:+.4f}  |  "
                          f"s_B {sp['s_B']:+.4f} → 分块 {sp['s_B_b']:+.4f}  |  "
                          f"位移模长 A {sp['gsh_A_mag']:.2f}px B {sp['gsh_B_mag']:.2f}px  "
                          f"分块中位 A {sp['bsh_A_med']:.2f} B {sp['bsh_B_med']:.2f}px",
                          flush=True)
                    print(f"                       高频带 A/G {sp['hband_A3']:.3e}/"
                          f"{sp['hband_G3']:.3e} B/G {sp['hband_B3']:.3e}/"
                          f"{sp['hband_G3']:.3e}  (n={sp['npr']})", flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
    print("\nsaved", a.out)


_LAM_CACHE = {}


def build(nm, case, img, msk, D, tr, te, dev, lafos, runners, b3ds, dz=1.0, n=None):
    if nm in ("nearest", "linear", "pchip", "flow", "shape", "shape_ot", "spec", "tv"):
        return predict(nm, img, tr, te)
    # ---- SMORE（自监督穿层超分，TMI 2021）：读预计算的 SR 体 ----
    # 预测由 `scripts/smore_run.py`（另一解释器）算好落盘。这里只做**重采样到
    # 原生层号**这一步，指标仍由本文件的 score_frames_ex 算 ⇒ 与其它方法逐格同口径。
    # ★ 一层偏移 (n-1)/2 的来源：SMORE 用 `resize.pytorch.resize` 造**训练**输入，
    #   该函数网格实测为 out[k]=in[k*r+(r-1)/2]（scale=2→[0.5,2.5,…]，scale=3→[1,4,7,…]），
    #   而 `test.py` 喂的是原始 LR（约定 LR 层 k 在 k*s）⇒ 两者差 (s-1)/2 个原生层。
    #   ⇒ 这里用**解析常数** (n-1)/2，不碰留出真值（拿 GT 试最优偏移就是用测试集拟合）。
    #   `smore_run.py` 另有一个**仅用输入**的相关法标定作哨兵（只抓符号翻转）；
    #   独立校验：留出层 PSNR 扫描在 n=2 上给 off=+0.50 → 29.339 dB 最优，
    #   而 off=0 → 27.417（错 1.92 dB）、off=+1.00 → 27.652。
    if nm == "smore":
        _d = os.environ.get("SMORE_OUT", os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "res_smore"))
        _f = os.path.join(_d, f"{case}_n{n}.npy")
        if not os.path.exists(_f):
            raise FileNotFoundError(
                f"缺 SMORE 产物 {_f}（先跑 scripts/smore_run.py --cases {case} --ns {n}）")
        sr = np.load(_f)
        S = sr.shape[2]
        off = (n - 1) / 2.0
        out = np.zeros((img.shape[0], img.shape[1], len(te)), np.float32)
        pos = {z: j for j, z in enumerate(te)}
        for z in te:
            p = float(z) + off
            lo = int(np.floor(p)); fr = float(p - lo)
            if lo >= S - 1:                      # 越尾 ⇒ 取最后一层（不外推）
                lo, fr = S - 2, 1.0
            if lo < 0:
                lo, fr = 0, 0.0
            out[..., pos[z]] = (1.0 - fr) * sr[:, :, lo] + fr * sr[:, :, lo + 1]
        return fill_outer(np.clip(out, 0, 1), img, tr, te)
    # GateRes 的推理期门控对照：只改变 g，不重算残差，也不改变 λ。
    if "@" in nm and nm.rsplit("@", 1)[1] in ("gmean", "gshuffle", "ghalf", "gone"):
        base, suf = nm.rsplit("@", 1)
        if base not in lafos:
            raise ValueError(f"门控对照 `{nm}` 的前缀 `{base}` 不在 --lafo_ckpts 里")
        net, ex, ab, qc, df, sc = lafos[base]
        if net.mode != "gres":
            raise ValueError(f"门控对照 `{nm}` 需要 mode=gres 检查点")
        ctl = {"gmean": "mean", "gshuffle": "shuffle", "ghalf": "half", "gone": "one"}[suf]
        return predict_lafo(net, img, msk, D, tr, te, dev, ablate=ab, extra=ex,
                            qval=1.0, qchan=qc, diff=df, spanchan=sc, dz=dz,
                            gate_control=ctl)
    # ---- λ 标定族：`<lafo 名>@l0` / `@lcal` / `@l1` ----
    # 为什么要有这一族、而不是"跑三遍改 λ 再拼表"：
    #   LAFO 的预测对 λ 是**仿射**的（`base + λ·net(...)`，两项都与 λ 无关），所以
    #       p(λ) = p(0) + λ·(p(1) − p(0))
    #   连**外框补帧**都严丝合缝（补帧值取最近观测节点的预测，两端点下分别是
    #   base[node] 与 base[node]+res[node]，仿射组合后恰等于该 λ 的真实补帧值）。
    #   ⇒ 三档 λ 只要**两次前向**，而且三行数字必然是同一批 D、同一批帧、同一份
    #     代码背靠背算出来的——对照是结构性的，不靠人记得对齐三次运行。
    #   `@lcal` 的 λ 逐 (病例, n) 取自 `--lam_json`（E5b 的**无标签**留一观测估计）。
    if "@" in nm:
        base, suf = nm.rsplit("@", 1)
        if base not in lafos:
            raise ValueError(f"λ 族 `{nm}` 的前缀 `{base}` 不在 --lafo_ckpts 里")
        if suf in ("l0", "l1", "lcal"):
            lamv = None
        else:
            # E38：任意 λ（`@l0.2` 等）。同一 (病例,n,模型) 的 p0/p1 只算一次；
            # 循环顺序是 case→n→method，所以只缓存最近一组即可（否则跨病例累积
            # 预测会吃掉数 GB）。
            try:
                lamv = float(suf[1:]) if suf.startswith("l") else None
            except ValueError:
                lamv = None
            if lamv is None:
                raise ValueError(f"未知 λ 档 `{suf}`（支持 l0 / lcal / l1 / l<数字>）")
        net, ex, ab, qc, df, sc = lafos[base]
        kw = dict(ablate=ab, extra=ex, qval=1.0, qchan=qc, diff=df,
                  spanchan=sc, dz=dz)
        global _LAM_CACHE
        ckey = (case, n, base, id(net))
        if _LAM_CACHE.get("key") != ckey:
            p0 = predict_lafo(net, img, msk, D, tr, te, dev, lam=0.0, **kw)
            p1 = predict_lafo(net, img, msk, D, tr, te, dev, lam=1.0, **kw)
            _LAM_CACHE = {"key": ckey, "p0": p0, "p1": p1}
        else:
            p0, p1 = _LAM_CACHE["p0"], _LAM_CACHE["p1"]
        if suf == "l0":
            return p0
        if suf == "l1":
            return p1
        # 仿射恒等式：p(λ) = p0 + λ(p1-p0)，对任意 λ 精确成立
        # （底座与残差都与 λ 无关；补帧值也按同一仿射组合对齐）。
        p1m0 = p1 - p0
        if lamv is not None:
            return p0 + lamv * p1m0
        key = f"{case}_{n}"
        if key not in LAMCAL:
            raise ValueError(f"`--lam_json` 里没有 {key} 的 λ_cal")
        return p0 + float(LAMCAL[key]) * p1m0
    if nm in lafos:
        net, ex, ab, qc, df, sc = lafos[nm]
        # qval=1.0：定版表跑的是**原生各向同性**数据（0.8mm 各向同性 ⇒ q=1），
        # 所以 q 条件通道取训练时 q=1 对应的那个值。
        # dz 必须传真实的逐例层距：跨度条件通道送进网络的是 log2(n·Δz/4mm)，
        # 传常数会让 MSD（Δz 逐例 1.6~7.5）上的条件值与训练分布系统性错位，
        # 而错位**不会报错**——只会静静地把模型拨到错误的体制上。
        return predict_lafo(net, img, msk, D, tr, te, dev, ablate=ab, extra=ex,
                            qval=1.0, qchan=qc, diff=df, spanchan=sc, dz=dz)
    if nm == "base":
        # **只取输运底座、不加学习残差** —— 等价于把 v1 的 res 分支里那 0.48M 输出置零。
        # 这是唯一"零参数、零训练、与训练集无关"的模块，因此是跨域可迁移性的
        # 唯一诚实的检验对象：跨域掉分到底该归咎于物理先验，还是归咎于那个
        # 在 TRUS 斑点上学出来的残差网络？不把这个测出来，跨域结论无从归因。
        from physbase import transport_base
        B = transport_base(img, msk, D, tr, img.shape[2])     # (2,T,H,W)
        out = np.zeros((img.shape[0], img.shape[1], len(te)), np.float32)
        for j, z in enumerate(te):
            out[..., j] = B[0, z]                             # 区间外已是 nearest 回退
        return np.clip(out, 0, 1)
    if nm == "i3net":
        rr = runners[nm]
        full = rr.infer_volume(img, n)      # [H,W,T']，T' 可能 < T（薄尾）
        out = np.zeros((img.shape[0], img.shape[1], len(te)), np.float32)
        inner, _ = split_inner(tr, te)
        pos = {z: j for j, z in enumerate(te)}
        for z in inner:
            if z < full.shape[2]:
                out[..., pos[z]] = full[:, :, z]
        return fill_outer(np.clip(out, 0, 1), img, tr, te)
    if nm in ("rife", "rife_ft"):
        rr = runners[nm]
        out = np.zeros((img.shape[0], img.shape[1], len(te)), np.float32)
        pos = {z: j for j, z in enumerate(te)}
        inner, _ = split_inner(tr, te)
        trf = np.asarray(tr, float)
        for z in inner:
            k = int(np.clip(np.searchsorted(trf, z) - 1, 0, len(tr) - 2))
            z0, z1 = int(tr[k]), int(tr[k + 1])
            al = (z - z0) / max(z1 - z0, 1)
            out[..., pos[z]] = rr.infer(img[:, :, z0], img[:, :, z1], al)
        return fill_outer(np.clip(out, 0, 1), img, tr, te)
    if nm in b3ds:
        from baseline3d import make_inputs
        from physbase import load_base
        # ★ phys 从检查点推出来的那个值走，不按方法名判断：名字不保证与通道数一致
        # （`b3d_cv` 是 5 通道，若有人拿 phys=True 的检查点也起 `b3d_cv` 这个名字，
        # 按名字判就会喂 5 通道给 7 通道的网）。
        netb, physb = b3ds[nm]
        T = img.shape[2]
        Tp = min(96, ((T + 7) // 8) * 8)
        # make_inputs 的第 3 个参数决定「哪些层被观测」，必须传真实的 n，
        # 不能传常数（否则 b3d 看到的稀疏图案与别人不是一个任务）。
        X, _ = make_inputs(img, msk, tr[1] - tr[0], T,
                           base=load_base(case, tr[1] - tr[0]) if physb else None)
        pad = [(0, 0)] * X.ndim; pad[-3] = (0, max(0, Tp - T))
        X = np.pad(X, pad, mode="edge")[..., :Tp, :, :]
        with torch.no_grad():
            P = netb(torch.from_numpy(X[None]).to(dev))[0].cpu().numpy()
        out = np.zeros((img.shape[0], img.shape[1], len(te)), np.float32)
        pos = {z: j for j, z in enumerate(te)}
        for z in te:
            out[..., pos[z]] = np.clip(P[0, z], 0, 1)
        return fill_outer(out, img, tr, te)
    raise ValueError(nm)


if __name__ == "__main__":
    main()
