"""把 MSD 公开数据转成我们的 data_raw 布局，用于**跨数据集泛化实验**。

输出布局（与原数据一致，差别只是根目录和模态名）：
  <out>/<ds>/{train,val}/<mod>_images/caseXXXXXX.nii.gz
  <out>/<ds>/{train,val}/<mod>_labels/caseXXXXXX.nii.gz
配合环境变量切换整套代码：
  LAFO_RAW=<out>/<ds> LAFO_SPACING=<面内mm> LAFO_ZSPACING=<z mm> LAFO_MODALITY=<mod>

为什么必须裁剪：脾脏原始 512×512×55 是 14.4M 体素，前列腺 512×512×~20 也有 5M+，
而 MedGS 自带数据只有 81×118×88（0.84M）。MedGS 是逐场景拟合、一例要 2 小时
（在 0.84M 上），体素翻几倍就是十几小时一例，跑不动。所以按掩膜包围盒裁到同量级。

**xyz 三个轴都裁**。只裁 x,y 是不够的：脾脏 z 向有 55–156 层而器官只占十几到
几十层，留着的空切片会把画布撑到 5.6M 体素（原数据的 6.7 倍）而信息量为零。

裁剪不改变任务难度：稀疏采样 n 是**在裁剪后的 T 上**取的，GT 也由同一裁剪后的
体数据生成，两边口径一致。唯一的代价是画布边界离器官更近了（margin 就是为此留的，
且 gaussian_filter 的 sigma 只有 1 mm 量级，0.4×器官边长的余量远大于它）。

标注处理：
  * 前列腺 MSD 标注是 {0,1,2}（外周带/中央腺），整腺二值化成 >0。
  * 影像 4D 的只取 channel 0（T2W），ADC 不用。
"""
import os, sys, argparse, glob
import numpy as np
import nibabel as nib

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = f"{W}/data_public/raw"
DST = f"{W}/data_public"

DATASETS = {
    "msd_prostate": dict(task="Task05_Prostate", mod="mr", n_val=8, margin=0.4),
    "msd_spleen":   dict(task="Task09_Spleen",   mod="ct", n_val=8, margin=0.4),
    # ★ 第三个域：**与脾脏同模态（CT）、换器官**。加它的唯一目的是把"远域失败"
    #   这个结论里的两个解释分开 —— 现在全部远域结论（E14 的 λ̂ 分解、E10 的噪声底、
    #   E16 的跨度上限、§1.5 第 7 行）都只建立在一个 CT 域上，"是 CT 的问题"还是
    #   "是脾脏的问题"**分不开**。同模态换器官正好只动一个因子。
    #   ⚠️ 标注 {1: 胰, 2: 胰肿瘤}，本脚本统一 `L > 0.5` 二值化 ⇒ 掩膜是**胰 ∪ 肿瘤**
    #   （与前列腺把 {1,2} 合成整腺同款处理）。写论文时要照实说明，不能写成"纯器官"。
    "msd_pancreas": dict(task="Task07_Pancreas", mod="ct", n_val=8, margin=0.4),
    # ★ 第四个域：**非腹部 CT（胸腔）**。加它是为了关掉 NARRATIVE §七 里
    #   "不许推广成任何 CT" 那条**仍未关闭**的缺口 —— 现有两个 CT 域（脾、胰）
    #   **都是腹部**，所以"是 CT 的问题"与"是腹部 CT 的问题"分不开。
    #
    #   ⚠️⚠️ **2026-10-14 探针后的重大更正：这不是"只动一个因子"** ⚠️⚠️
    #   本节原先写"胸部的肺是非腹部，正好只动'腹部与否'这一个因子"，**不成立**。
    #   实测（`scripts/e21a_lung_probe.py` 输出 + labelsTr 全 63 例直接统计）：
    #     · Task06 标签取值**只有 {0,1}**，**没有值 2** ⇒ 标注是**肺结节/肿瘤**，
    #       **不是肺这个器官**；原先写的"{1: 肺, 2: 肿瘤} ⇒ 掩膜是肺 ∪ 肿瘤"是**错的**，
    #       已删。病灶体素：val 中位 3106、区间 966~41143；而脾/胰器官是**百万级**
    #       ⇒ 差 2~3 个数量级。
    #     · 于是这一格**一次改了两件事**：解剖部位（胸 vs 腹）**和**靶标类型
    #       （小病灶 vs 整个器官）。⇒ **不得**当单因子证据用，也不得用它单独
    #       去关 §七 那条缺口；引用时必须明写"两因子同时变"。
    #     · 对症的办法：把真正的自变量写成几何量 ρ = L/s（L = 靶标沿 z 的支撑长度，
    #       s = 2nΔz = 锚点间距）。实测 n=12 时 ρ<1（靶标整块塞进一个 gap）的病例
    #       占比：脾 62.5%、胰 25.0%、**肺 75.0%** ⇒ 肺大多落在"锚点里根本没有它"的
    #       不适定区，这本身就是一条可预注册的机制预测。见 `scripts/e21d_rho.py`。
    #   其余三条口径差异（仍需随结果声明）：
    #     (1) 连通分量数常 >1（val 例 1~8），脾/胰基本单个连通体 ⇒ 拓扑不同；
    #     (2) Δz 约 1.245mm，而脾/胰是 3~5mm ⇒ **同样的 n 对应的 s 完全不同**，
    #         并表必须印 Δz 与 s；
    #     (3) 画布体素中位 0.109 M（margin=0.4），是胰腺 2.741 M 的 0.04×
    #         （探针量出来的，不是拍的）⇒ 评测成本更低，但**这是病灶小导致的**。
    "msd_lung":     dict(task="Task06_Lung",     mod="ct", n_val=8, margin=0.4),
}


def bbox3(mask, margin):
    """掩膜 xyz 三个轴的包围盒，每轴向外扩 margin×该轴边长，夹到体积内。

    **三个轴都要裁**，不能只裁 x,y：脾脏原始 z 有 55–156 层而器官只占十几层，
    不裁 z 的话画布会到 5.6M 体素（原数据 0.84M 的 6.7 倍），MedGS 逐场景拟合
    单例就要 13 小时，跑不动。按同一相对 margin 裁完，画布回到与原数据同量级。
    """
    occ = mask > 0.5
    out = []
    for ax in range(3):
        v = np.nonzero(occ.any(axis=tuple(i for i in range(3) if i != ax)))[0]
        if len(v) == 0:
            out.append((0, mask.shape[ax]))
            continue
        m = int(round((v[-1] - v[0]) * margin))
        out.append((max(0, v[0] - m), min(mask.shape[ax], v[-1] + 1 + m)))
    (x0, x1), (y0, y1), (z0, z1) = out
    return x0, x1, y0, y1, z0, z1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="msd_spleen", choices=sorted(DATASETS))
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--src", default=SRC, help="Directory containing extracted MSD TaskXX folders")
    ap.add_argument("--dst", default=DST, help="Output root for converted msd_* datasets")
    ap.add_argument("--overwrite", action="store_true", help="Replace existing converted NIfTI files")
    a = ap.parse_args()
    cfg = DATASETS[a.ds]
    margin = a.margin if a.margin is not None else cfg["margin"]
    task, mod = cfg["task"], cfg["mod"]
    src = os.path.join(a.src, task)
    dst = os.path.join(a.dst, a.ds)

    imgs = sorted(glob.glob(os.path.join(src, "imagesTr", "*.nii.gz")))
    if not imgs:
        raise SystemExit(f"No imagesTr NIfTI files found under {src}")
    print(f"{a.ds}: {task} 标注 {len(imgs)} 例  margin={margin}")
    # 先按病例号排序后做 split：val 取最后 n_val 例，train 取其余。
    # 不用 MSD 自己的 imagesTs——那 20/16 例的标注没有公开。
    val_ids = set(imgs[-cfg["n_val"]:])
    zs_ref = None

    for p in imgs:
        case = f"{int(os.path.basename(p).split('_')[1].split('.')[0]):06d}"
        split = "val" if p in val_ids else "train"
        lp = p.replace("imagesTr", "labelsTr")
        I = np.asarray(nib.load(p).dataobj)
        L = np.asarray(nib.load(lp).dataobj)
        if I.ndim == 4:
            I = I[..., 0]                      # 4D 只取 T2W
        if L.ndim == 4:
            L = L[..., 0]
        I = I.astype(np.float32)
        L = (L > 0.5).astype(np.uint8)         # 多通道标注（前列腺 1/2）二值化

        x0, x1, y0, y1, z0, z1 = bbox3(L, margin)
        Iz, Lz = I[x0:x1, y0:y1, z0:z1], L[x0:x1, y0:y1, z0:z1]

        # 影像归一化到 uint8：原数据就是 8bit 灰度，PNG 管线也只认 8bit
        lo, hi = float(Iz.min()), float(Iz.max())
        Iz8 = np.clip((Iz - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)

        # affine：裁剪只平移原点，方向列与体素尺寸沿用原 affine，
        # 这样下游 marching cubes 的 spacing 仍是真实 mm。
        base = np.array(nib.load(p).affine, np.float64)
        A = base.copy()
        A[:3, 3] = base[:3, :3] @ np.array([x0, y0, z0], float) + base[:3, 3]

        for sub, arr in [(f"{mod}_images", Iz8), (f"{mod}_labels", Lz)]:
            d = os.path.join(dst, split, sub)
            os.makedirs(d, exist_ok=True)
            fp = os.path.join(d, f"case{case}.nii.gz")
            if os.path.exists(fp) and not a.overwrite:
                raise FileExistsError(f"Refusing to overwrite {fp}; use --overwrite to replace converted data")
            nib.save(nib.Nifti1Image(np.ascontiguousarray(arr), A), fp)
        zooms = tuple(round(float(z), 3) for z in nib.load(p).header.get_zooms()[:3])
        if zs_ref is None:
            zs_ref = zooms
        print(f"  case{case} {split:5s} {I.shape[:2]} -> {Iz.shape}  zooms={zooms}")

    print(f"\n完成。用这组环境变量跑下游：")
    z = tuple(round(float(x), 3) for x in nib.load(imgs[0]).header.get_zooms()[:3])
    print(f"  LAFO_RAW={dst} LAFO_SPACING={z[0]} LAFO_ZSPACING={z[2]} LAFO_MODALITY={mod}")


if __name__ == "__main__":
    main()
