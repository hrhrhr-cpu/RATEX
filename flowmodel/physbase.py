"""训练-free 的输运底座：把它当作**输入表示**喂给通用 3D 学习器。

为什么需要这个模块
------------------
域内 v1 与 b3d 打成平手（Δ=+0.012，p=0.90），这个结果本身无法回答
"那为什么要物理底座，直接用 3D U-Net 不就行了"。要回答它，必须做一个
**只变输入表示、其余全不变**的对照：

    同一个 UNet3D、同样 13.14M 参数、同样的训练轮数与超参
    （13.14M 是实测值：代码注释里长期写的"5.3M / LAFO 的 11 倍"是陈年错数，
      实际是 0.48M 的 **27 倍**。参数量对结论只有利：27 倍参数仍打平。）
    唯一的差别 = 输入里有没有这 2 个（图像/掩膜）输运底座通道

关键：底座必须是**训练-free** 的，否则实验不成立——
若喂的是 LAFO 的**预测**（含学习到的残差），那在训练病例上是在样本内的
（LAFO 见过这些病例），底座通道会异常干净，而验证时 LAFO 没见过验证病例，
通道质量骤降，形成 train/test 不匹配，实验结论会被这个人为落差污染。
这里用的 `(1-α)·w0 + α·w1` 只有 sw_disp_sym 的位移场 D 和观测帧参与，
**不含任何学习到的参数**，所以对训练和验证病例是同等质量的。

约定与 LAFO.forward 的 `res` 分支逐位一致（那正是被消融出来的 +3.8 dB 的来源）。
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fm import _warp_np, CACHE      # noqa: E402

BASE_CACHE = os.environ.get("LAFO_BASECACHE",
                            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phys_cache"))


def transport_base(img, msk, D, tr, T):
    """对**每一层**求训练-free 输运底座 → (2,T,H,W) float32 [图像, 掩膜]。

    观测层     ：底座就是它自己（位移 0、α=0）。
    区间内部   ：(1-α)·warp(I(z0), αD) + α·warp(I(z1), −(1−α)D) —— 与 LAFO 的
                 `res` 基线逐位相同。
    区间外部   ：回退到最近观测帧 —— 与其他所有方法的外推口径一致；若不回退而
                 外推，这几帧会成为只有本方法才有的异常通道。
    """
    H, W = img.shape[:2]
    out = np.zeros((2, T, H, W), np.float32)
    trs = set(int(t) for t in tr)
    for z in range(T):
        if z in trs:
            out[0, z] = img[:, :, z]; out[1, z] = msk[:, :, z]
            continue
        if z < tr[0] or z > tr[-1]:
            zz = min(tr, key=lambda t: abs(t - z))
            out[0, z] = img[:, :, zz]; out[1, z] = msk[:, :, zz]
            continue
        k = max(i for i, t in enumerate(tr) if t < z)
        z0, z1 = int(tr[k]), int(tr[k + 1])
        al = (z - z0) / (z1 - z0)
        dy, dx = D[k][0], D[k][1]
        out[0, z] = ((1 - al) * _warp_np(img[:, :, z0], al * dy, al * dx) +
                     al * _warp_np(img[:, :, z1], -(1 - al) * dy, -(1 - al) * dx))
        out[1, z] = ((1 - al) * _warp_np(msk[:, :, z0], al * dy, al * dx) +
                     al * _warp_np(msk[:, :, z1], -(1 - al) * dy, -(1 - al) * dx))
    return out


def base_path(case, n, cache=None):
    return os.path.join(cache or BASE_CACHE, f"{case}_n{n}.npy")


def load_base(case, n, cache=None):
    """读预计算底座；缺失时返回 None，由调用方决定回退（不要静默补零）。"""
    p = base_path(case, n, cache)
    if not os.path.exists(p):
        return None
    return np.load(p)


def main():
    """预计算。放磁盘而不是每次现算：一例一 n 要 T 层 × 4 次 map_coordinates，
    在 DataLoader 里现算会把训练管线拖垮（T=88 时约 0.4 s/样本）。"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--cases", default="all")
    ap.add_argument("--ns", default="2,3,5")
    ap.add_argument("--out", default=BASE_CACHE)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from fm import CaseStore
    from tb_common import RAW, DEFAULT_MODALITY
    store = CaseStore(a.split)
    if a.cases == "all":
        # 从图像目录自动发现，与 train._train_cases 同一套发现规则，
        # 换数据集（MSD）时不写死编号。
        d = os.path.join(RAW, a.split, f"{DEFAULT_MODALITY}_images")
        cases = sorted(f[len("case"):-len(".nii.gz")]
                       for f in os.listdir(d) if f.endswith(".nii.gz"))
    else:
        cases = a.cases.split(",")
    for c in cases:
        img, msk = store.get(c)
        T = img.shape[2]
        for n in [int(x) for x in a.ns.split(",")]:
            p = base_path(c, n, a.out)
            if os.path.exists(p):
                continue
            tr = list(range(0, T, n))
            D = np.load(os.path.join(CACHE, f"{c}_n{n}.npz"))["D"]
            np.save(p, transport_base(img, msk, D, tr, T))
        print(f"case{c} done", flush=True)


if __name__ == "__main__":
    main()
