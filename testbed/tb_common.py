"""统一测试台：数据、切分、指标。两个任务共用。

任务 A（网格重建）：稀疏切片 mask → 稠密占用场 → marching cubes → CD/HD95 (mm)
任务 B（切片插值）：leave-n-out，帧 i≡0 (mod n) 训练，其余测试 → PSNR/SSIM

约定：
  vol (H, W, T)，T 为轴位（z）方向，最后一轴。
  方法签名统一为  f(vol, tr, te) -> (H, W, len(te)) float32  （已 clip 到 [0,1]）
  网格任务用  f 在任意 z 网格上求值，故另有  fz(vol, tr, zgrid) -> (H, W, len(zgrid))
"""
import os
import numpy as np

# 数据集位置与物理尺度改成环境变量可配，默认值 = 原 MedGS 自带数据，
# 因此已有结果不受影响。换公开数据集（MSD）时不改一行代码：
#   LAFO_RAW=<root> LAFO_SPACING=0.98 LAFO_ZSPACING=5.0 LAFO_MODALITY=ct
RAW = os.environ.get("LAFO_RAW", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/data_raw"))
SPACING_MM = float(os.environ.get("LAFO_SPACING", "0.8"))   # 面内像素间距 mm
# z 向层距。原数据集是 0.8mm 各向同性所以默认相同；MSD 是各向异性的
# （前列腺 0.6×0.6×4.0、脾脏 0.98×0.98×5.0），不区分的话 marching cubes 的
# 物理 z 尺度会算错，CD/HD95 直接失真。
Z_SPACING_MM = float(os.environ.get("LAFO_ZSPACING", str(SPACING_MM)))
DEFAULT_MODALITY = os.environ.get("LAFO_MODALITY", "us")


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
def load_img(case, split="val", modality=DEFAULT_MODALITY):
    """归一化到 [0,1] 的灰度体 (H,W,T)。"""
    import nibabel as nib
    p = os.path.join(RAW, split, f"{modality}_images", f"case{case}.nii.gz")
    v = np.squeeze(np.asarray(nib.load(p).get_fdata(), np.float32))
    return (v - v.min()) / max(v.max() - v.min(), 1e-6)


def load_spacing(case, split="val", modality=DEFAULT_MODALITY):
    """该病例真实的 (px, py, pz) 层距 mm，直接读 nii header。

    为什么必须逐病例读：原数据集是 0.8mm 各向同性（header 实测确认），全局常量没问题；
    但 MSD 这类公开数据**每例都不一样**（脾脏面内 0.63–0.96、z 向 1.6–7.5mm）。
    若仍用全局常量，marching cubes 的 spacing 就是错的，CD/HD95 会按间距比例整体失真
    —— 这是正确性 bug，不是噪声。读不到 header 时退回全局常量。
    """
    import nibabel as nib
    p = os.path.join(RAW, split, f"{modality}_labels", f"case{case}.nii.gz")
    try:
        z = nib.load(p).header.get_zooms()
        return (float(z[0]), float(z[1]), float(z[2]))
    except Exception:
        return (SPACING_MM, SPACING_MM, Z_SPACING_MM)


def load_mask(case, split="val", modality=DEFAULT_MODALITY, ch=0):
    """官方标签通道 ch 的二值体 (H,W,T)，值域 {0,1}。"""
    import nibabel as nib
    p = os.path.join(RAW, split, f"{modality}_labels", f"case{case}.nii.gz")
    v = np.asarray(nib.load(p).get_fdata(), np.float32)
    if v.ndim == 4:
        v = v[..., ch]
    return (v > 0.5).astype(np.float32)


def support_range(mask, thresh=0.0):
    """mask 非空/有信号的 z 范围 [z0, z1]（闭区间，切片索引）。"""
    occ = (mask > thresh).sum(axis=(0, 1))
    nz = np.nonzero(occ)[0]
    if len(nz) == 0:
        return 0, mask.shape[2] - 1
    return int(nz[0]), int(nz[-1])


def frame_grid(mask, pad=2):
    """可用的 z 切片索引列表（去掉两端不可分的外沿）。"""
    z0, z1 = support_range(mask)
    z0, z1 = z0 + pad, z1 - pad
    return list(range(z0, z1 + 1))


def loo_split(T, n, idx=None):
    """leave-n-out：每 n 帧取一帧观测。返回 (tr, te) 全局切片索引。"""
    if idx is None:
        idx = list(range(T))
    pos = [i for i, z in enumerate(idx) if i % n == 0]
    tr = [idx[i] for i in pos]
    te = [z for i, z in enumerate(idx) if i % n != 0]
    return tr, te


def split_inner(tr, te):
    """把 te 分成"在观测区间内"(可插值) 与"在区间外"(只能外推) 两部分。

    tr = range(0,T,n) 时最后一个观测帧可能 < T-1，尾部若干帧落在区间外。
    外推在任何模型里都是无信息的（pchip/样条/谱方法会爆炸），
    因此**统一**对所有方法在区间外回退到最近观测帧 —— 这是公平且诚实的处理。
    """
    lo, hi = min(tr), max(tr)
    inner = [z for z in te if lo <= z <= hi]
    outer = [z for z in te if z < lo or z > hi]
    return inner, outer


def predict(name, vol, tr, te, **kw):
    """统一预测入口：区间内用方法，区间外回退最近观测帧。"""
    from tb_methods import REGISTRY, m_nearest
    inner, outer = split_inner(tr, te)
    K = len(te)
    out = np.zeros((vol.shape[0], vol.shape[1], K), np.float32)
    pos = {z: j for j, z in enumerate(te)}
    if inner:
        p = REGISTRY[name](vol, tr, inner, **kw)
        for jj, z in enumerate(inner):
            out[..., pos[z]] = p[..., jj]
    if outer:
        q = m_nearest(vol, tr, outer)
        for jj, z in enumerate(outer):
            out[..., pos[z]] = q[..., jj]
    return out


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------
def psnr(a, b, data_range=1.0):
    return float(10 * np.log10(data_range ** 2 / max(float(np.mean((a - b) ** 2)), 1e-12)))


def ssim(a, b, data_range=1.0):
    from skimage.metrics import structural_similarity as f
    return float(f(np.asarray(a, np.float64), np.asarray(b, np.float64),
                   data_range=data_range))


FLAT_PTP = 1e-3


def score_frames_ex(pred, vol, te, mask=None, skip_flat=True):
    """pred (H,W,K) 对应测试帧 te。返回 dict(PSNR, SSIM, n_used, n_flat, skipped)。

    **skip_flat 是必须的，不是可选的洁癖。**
    本数据集的 volume 尾部有若干层是采集结束后的**恒定填充层**
    （实测：case 000066 的 z=83..87、case 000070 的 z=85..87，逐层 ptp < 1e-4，
    相邻层 L1 恰为 0.000000）。这些层没有任何信息可插值，任何输出近常数的方法
    都"完美命中"：MSE=0 ⇒ `psnr` 返回 10·log10(1/1e-12) = **120 dB**。
    70 个测试帧里混进 3 个 120 dB，均值被抬高 4 dB 以上，而各方法抬高的幅度不同
    （取决于它在背景上飘多少），于是**指标差异既被放大又被扭曲**。
    实测全帧 vs 器官口径差 1.4–10.2 dB。

    判据用 ptp（极差）而不是 std：实测退化层 ptp < 1e-4，而含器官的层 ptp ≥ 0.64，
    中间是**四个数量级的空隙**，阈值取 1e-3 完全无歧义，不存在"临界样本"。
    """
    ps, ss = [], []
    n_flat = 0
    n_skip_mask = 0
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
            # 器官口径 = **在器官包围盒内**评分。
            # 早先这里是"掩膜内 PSNR + 全帧 SSIM"—— 两个指标口径不一致，
            # 而且掩膜内逐像素 PSNR 忽略了器官边界的形状误差（边界挪一寸，
            # 掩膜内像素可能几乎没变）。裁包围盒则同时含边界与内部，
            # PSNR 与 SSIM 也终于是同一个区域上的同一个问题。
            ys, xs = np.nonzero(m)
            y0, y1 = max(int(ys.min()) - 2, 0), min(int(ys.max()) + 3, g.shape[0])
            x0, x1 = max(int(xs.min()) - 2, 0), min(int(xs.max()) + 3, g.shape[1])
            # ★ 包围盒还必须够**大**：skimage 的 SSIM 默认 win_size=7，裁剪边长
            # <7 时 `structural_similarity` 直接抛 ValueError（不是给 NaN，也不是
            # 给 1.0 —— 它会**中断整个评测**）。上面那条 `m.sum() < 16` 只挡住
            # "掩膜像素太少"，挡不住"像素不算少、但包围盒很窄"：一个 1×30 的细条
            # 能过 sum 检查，却必然抛错。
            # 实测口径（审计脚本一次跑完 val 与 train 的全部评分帧）：
            #   val 8 例   —— 触发 **0** 帧 ⇒ 定版表逐位不变，这条补丁不碰它；
            #   train 65 例 —— 触发 **1** 帧（case000000, n=2, z=75；掩膜 21 px，
            #   包围盒 15×6）⇒ CV 表少这一帧，n_org 从 39 变 38。
            # 因此这只是把"器官区域太小、无法可靠评分"这条**既有规则**的判据补全，
            # 不改动任何本来能评分的帧。触发原因记在 n_skip_mask 里，可核对。
            if (y1 - y0) < 7 or (x1 - x0) < 7:
                n_skip_mask += 1
                continue
            pc, gc = p[y0:y1, x0:x1], g[y0:y1, x0:x1]
            ps.append(psnr(pc, gc))
            ss.append(ssim(pc, gc, 1.0))
        else:
            ps.append(psnr(p, g))
            ss.append(ssim(p, g, 1.0))
    if not ps:
        return {"PSNR": float("nan"), "SSIM": float("nan"), "n_used": 0,
                "n_flat": n_flat, "n_skip_mask": n_skip_mask}
    return {"PSNR": float(np.mean(ps)), "SSIM": float(np.mean(ss)), "n_used": len(ps),
            "n_flat": n_flat, "n_skip_mask": n_skip_mask}


def score_frames(pred, vol, te, mask=None, skip_flat=True):
    """向后兼容的两元组版本。新代码请用 score_frames_ex 以拿到 n_used/n_flat。"""
    r = score_frames_ex(pred, vol, te, mask=mask, skip_flat=skip_flat)
    return r["PSNR"], r["SSIM"]


# --------------------------------------------------------------------------
# 表面指标（mm）
# --------------------------------------------------------------------------
def surface_metrics(pred_pts, gt_pts, seed=0):
    """表面指标（mm）。★ 下面这一行里 **CD 与 ASD 是同一个表达式** —— 见注释。

    ⛔ **2026-10-14 查出的静默重复字段**：本函数原先写的是
        `"CD": 0.5*(d_pg.mean()+d_gp.mean())` 与
        `"ASD": 0.5*(d_pg.mean()+d_gp.mean())`
    两行**逐字相同**（复制粘贴），于是全项目**每一份** mesh JSON 里
    `ASD == CD` 都是成立的：实测 `res_msd/{msd_spleen,msd_prostate,msd_lung}_range_mesh.json`
    与 `res_msd/e20_zdz{1..4}_mesh.json` 共 **1056/1056 格逐位相等**。
    后果：论文表里若把 CD 与 ASD 并排当**两个独立指标**互相印证，那是**同义反复**，
    不是验证（`RESULTS.md` 的 CV 几何表原先就是这么并排的，已改）。

    为什么**不改数**：`0.5*(mean d_pg + mean d_gp)` 正是标准的**对称平均表面距离
    (ASSD)**。所以现役的 "CD" 这一列**本来就是 ASSD**；若把 CD 改回
    标准 chamfer 的**求和**形式（`mean d_pg + mean d_gp`，差一个 2× 因子），
    全项目所有已落盘的 CD 数字都会失效。⇒ **保留字段、把重复写明白**，
    并保证下游不再把它当第二个指标用。`ASD` 只作为**兼容别名**存在。

    另注：`CD`/`ASD` 的配对性由调用方保证 —— `cd_hd` 用**同一个 seed** 对
    两个网格取样，否则 50k 点的蒙特卡洛噪声会让它在第三位小数上漂。
    """
    from scipy.spatial import cKDTree
    d_pg, _ = cKDTree(gt_pts).query(pred_pts)
    d_gp, _ = cKDTree(pred_pts).query(gt_pts)
    both = np.concatenate([d_pg, d_gp])
    assd = float(0.5 * (d_pg.mean() + d_gp.mean()))
    # 显式别名：语义上 CD 这一列**就是** ASSD（见上面 docstring），不是两个量。
    return {"CD": assd,
            "ASD": assd,                       # ← 兼容别名，**不是独立指标**
            "HD95": float(np.percentile(both, 95)),
            "HD": float(both.max())}


def cd_hd(pred_mesh, gt_mesh, n_samples=50000, seed=0):
    """网格表面指标。**两个网格用同一个随机流**取样，保证配对。

    seed 必须传 int，不能传 `np.random.RandomState`：新版 trimesh（≥4.12）
    直接把 seed 丢给 `np.random.default_rng`，遇到 RandomState 会抛
    `TypeError: SeedSequence expects int or sequence of ints`。
    改采样流会让 CD 在**第三位小数**上漂移（50k 点的蒙特卡洛噪声），
    所以同一张表里的所有方法必须由同一版代码、同一 seed 算出——
    跨版本混用会引入与方法无关的伪差异。
    """
    import trimesh
    p = trimesh.sample.sample_surface(pred_mesh, n_samples, seed=int(seed))[0]
    g = trimesh.sample.sample_surface(gt_mesh, n_samples, seed=int(seed))[0]
    return surface_metrics(p, g)
