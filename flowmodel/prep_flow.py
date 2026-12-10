"""预计算最优输运位移场 D（每个观测区间一个），供学习型轴向流算子使用。

物理：切片沿 z 的演化是**流**而非扩散（已由诊断确认：实测耗散符号 Λ≈0，
且 n=5 时 nearest 优于 linear）。位移场 D 是 sliced-Wasserstein 意义下的
最优输运图（Benamou–Brenier 测地线），即连续性方程 ∂_z u + ∇·(u v)=0 的 v。

对每个 (case, n)：tr = range(0,T,n)，对每个相邻观测对 (z_i, z_{i+1}) 计算
对称化位移场 D_i（由**图像**估计，掩膜共用同一运动场——同一解剖结构）。

输出：flow_cache/{case}_n{n}.npz  →  D (nint, 2, H, W) float32
"""
import os, sys, argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "testbed"))
from tb_common import load_img, load_mask
from tb_methods import sw_disp_sym

# 必须与 fm.py 的 CACHE 用同一套环境变量。原先这里写死路径，换数据集时
# fm.py 读 LAFO_CACHE 去新目录找、而 prep 往老目录写，现象是"prep 明明跑完了
# 但 eval 报缺 cache"——而且脾脏的 case 编号与前列腺重叠，写错目录还会
# **静默覆盖**另一个数据集的 cache。改成同源。
OUT = os.environ.get("LAFO_CACHE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flow_cache"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--cases", default="all")
    ap.add_argument("--ns", default="2,3,5")
    ap.add_argument("--ndir", type=int, default=24)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.cases == "all":
        from tb_common import RAW, DEFAULT_MODALITY
        d = os.path.join(RAW, a.split, f"{DEFAULT_MODALITY}_images")
        cases = sorted(f[4:10] for f in os.listdir(d) if f.endswith(".nii.gz"))
    else:
        cases = a.cases.split(",")

    for c in cases:
        img = load_img(c, a.split)
        T = img.shape[2]
        for n in [int(x) for x in a.ns.split(",")]:
            fp = os.path.join(a.out, f"{c}_n{n}.npz")
            if os.path.exists(fp):
                continue
            tr = list(range(0, T, n))
            Ds = []
            for i in range(len(tr) - 1):
                p0 = img[:, :, tr[i]]; p1 = img[:, :, tr[i + 1]]
                Ds.append(sw_disp_sym(p0, p1, a.ndir))
            np.savez_compressed(fp, D=np.asarray(Ds, np.float32),
                                tr=np.asarray(tr, np.int32))
        print(f"case{c} done", flush=True)


if __name__ == "__main__":
    main()
