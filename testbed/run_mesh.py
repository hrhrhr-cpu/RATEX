"""任务 A：稀疏切片 → 稠密占用场 → marching cubes → CD / HD95 (mm)。

严格复刻原仓库 `slices_to_ply.py` 的几何后处理：
  1) z 方向上采样 inter 倍（本测试台 I=4，与 inter=8 物理等价：0.8/I mm/体素）
  2) gaussian_filter(sigma=(0.75*I, 1.3, 1.3))   等效物理平滑 σ_z=0.6mm, σ_xy=1.04mm
  3) marching cubes, level=0.5, spacing=(0.8/I, 0.8, 0.8)
GT 用**同一条管线**作用于稠密官方掩膜，保证系统性偏差抵消。

用法：
  python run_mesh.py --cases 000070 --ns 5 --methods nearest,linear,shape,shape_ot
"""
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tb_common import load_mask, load_spacing, predict, cd_hd, SPACING_MM, Z_SPACING_MM

I_DEF = 4


def _pipeline(vol_hwz, inter, sigma_mm=(0.6, 1.04, 1.04), spacing=None,
              surface="mc", poisson_depth=8, trim_q=0.05, level=0.5):
    """(H,W,Z_fine) → 平滑 → 曲面提取 → 网格。返回 trimesh.Trimesh 或 None。

    **vol_hwz 必须已经在细 z 网格上**（长度 (T-1)*inter+1）。GT 也要走同一条上采样，
    否则两者物理 z 尺度不同（早期版本就踩了这个坑）。

    spacing=(px,py,pz) 是该病例的真实层距 mm，由调用方从 nii header 取（load_spacing）。
    None 时退回全局常量（原数据集 0.8mm 各向同性）。**必须逐病例传**：MSD 的层距
    每例不同，用错常量会让 CD/HD95 按间距比例整体失真。

    surface:
      "mc"      —— marching cubes（论文 Table 1 的 ISO-surface 基线，也是我全表的默认）
      "poisson" —— 取 MC 的顶点+法向，再解一次 screened Poisson 把面平滑掉。
                   论文对 Poisson 的描述是 "generates **smooth surfaces** by solving
                   a 3D Poisson equation"。所以它跟 MC 的差别**只在"光滑"这一步**，
                   不在"层间怎么填"。因此两者共用同一份体数据与同一层间策略（linear），
                   唯一变量是曲面提取算子 —— 这才是一次干净的对照。
    """
    from scipy.ndimage import gaussian_filter
    from skimage import measure
    import trimesh
    px, py, pz = spacing if spacing else (SPACING_MM, SPACING_MM, Z_SPACING_MM)
    zs = pz / inter                       # 细网格的 z 间距
    v = np.ascontiguousarray(vol_hwz.transpose(2, 0, 1).astype(np.float32))
    sig = (sigma_mm[0] / zs, sigma_mm[1] / px, sigma_mm[2] / py)
    v = gaussian_filter(v, sigma=sig)
    if float(v.max() - v.min()) < 1e-6:
        return None
    # ★ 补上第二个退化判据：**极小的目标**（例如 MSD 胰腺里 1102 体素的肿瘤）
    #   经 σ_z=0.6mm 的高斯平滑后峰值会掉到 0.5 **以下**，而体数据本身**不是常数**
    #   ⇒ 上面那条 `max−min<1e-6` 拦不住，`marching_cubes(level=0.5)` 直接抛
    #     `ValueError: Surface level must be within volume data range.`
    #   （实测：case000418 肿瘤 1102 体素，n=5 时锚点对夹住的肿瘤区为空。）
    #   这里返回 None，走 eval_mesh.py 里**早就有**的 `empty surface → continue` 分支。
    #
    # ⚠️ 这是**单调安全**的改动：`level` 不在 [min,max] 内时 marching_cubes 本来就会抛，
    #    所以本条件为真的集合 == 今天会崩的集合；**任何曾经成功跑完的 (病例,n,方法)
    #    结果逐位不变**。这正是允许改这条共享评测路径的理由，不是"顺手优化"。
    if float(v.max()) < level or float(v.min()) > level:
        return None
    verts, faces, vnrm, _ = measure.marching_cubes(v, level=level, spacing=(zs, px, py))
    if surface != "poisson":
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    import open3d as o3d
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(verts.astype(np.float64))
    # MC 自带梯度法向（一致朝向），直接拿来当 Poisson 的输入约束，
    # 比手搓或 PCA 估计都准 —— 这是上一版 CD 翻倍的根因，
    # 后来用 open3d estimate_normals 也没救回来，因为问题不在法向估计而在协议。
    pc.normals = o3d.utility.Vector3dVector(vnrm.astype(np.float64))
    try:
        m, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pc, depth=poisson_depth, width=0, scale=1.1, linear_fit=False)
    except Exception:
        return None
    dens = np.asarray(dens)
    if len(dens) == 0:
        return None
    if trim_q > 0:
        m.remove_vertices_by_mask(dens < np.quantile(dens, trim_q))
    V = np.asarray(m.vertices); F = np.asarray(m.triangles)
    if len(V) < 20 or len(F) < 20:
        return None
    return trimesh.Trimesh(vertices=V, faces=F, process=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="000070")
    ap.add_argument("--split", default="val")
    ap.add_argument("--modality", default="us")
    ap.add_argument("--ns", default="2,3,5")
    ap.add_argument("--methods", default="nearest,linear,shape,shape_ot")
    ap.add_argument("--inter", type=int, default=I_DEF)
    ap.add_argument("--n_samples", type=int, default=50000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    names = a.methods.split(",")
    res = {}
    for case in a.cases.split(","):
        vol = load_mask(case, a.split, a.modality)          # (H,W,T) float32 {0,1}
        H, W, T = vol.shape
        sp = load_spacing(case, a.split, a.modality)        # 该例真实层距 mm
        zg = np.linspace(0, T - 1, (T - 1) * a.inter + 1)   # 细 z 网格（切片索引单位）
        # GT：稠密官方掩膜经**同一**细网格（线性上采样）后过同一条管线
        gt_fine = predict("linear", vol, list(range(T)), list(zg))
        gt_mesh = _pipeline(gt_fine, a.inter, spacing=sp)
        if gt_mesh is None:
            print(f"{case}: empty mask, skip"); continue
        occ = float((vol > 0.5).mean())
        print(f"\n=== case{case} {a.modality} ({H}x{W}x{T}) occ={occ:.4f} "
              f"gt_mesh v={len(gt_mesh.vertices)} f={len(gt_mesh.faces)} ===", flush=True)
        for n in [int(x) for x in a.ns.split(",")]:
            tr = list(range(0, T, n))
            print(f"  -- n={n} obs={len(tr)}  (细网格 {len(zg)})", flush=True)
            for nm in names:
                t0 = time.time()
                try:
                    # poisson 与 mc 的区别只在下游的曲面提取算子，层间填充统一用
                    # linear（论文没规定 Poisson 的层间策略，固定住它才能隔离变量）。
                    if nm == "poisson":
                        p = predict("linear", vol, tr, list(zg))
                        m = _pipeline(p, a.inter, spacing=sp, surface="poisson")
                    else:
                        p = predict(nm, vol, tr, list(zg))
                        m = _pipeline(p, a.inter, spacing=sp)
                except Exception as e:
                    print(f"     {nm:10s} FAILED {type(e).__name__}: {e}", flush=True)
                    continue
                if m is None:
                    print(f"     {nm:10s} empty surface", flush=True); continue
                s = cd_hd(m, gt_mesh, a.n_samples)
                dt = time.time() - t0
                res[f"{case}_{n}_{nm}"] = {**s, "sec": dt,
                                           "nv": int(len(m.vertices))}
                print(f"     {nm:10s} CD {s['CD']:7.4f}  HD95 {s['HD95']:7.4f}  "
                      f"ASD {s['ASD']:7.4f}   ({dt:.1f}s)", flush=True)
            sub = {k.split("_")[-1]: v for k, v in res.items() if k.startswith(f"{case}_{n}_")}
            if "linear" in sub:
                for k, v in sub.items():
                    v["dCD_vs_linear"] = v["CD"] - sub["linear"]["CD"]
                    v["dHD95_vs_linear"] = v["HD95"] - sub["linear"]["HD95"]
                best = min(sub.items(), key=lambda kv: kv[1]["CD"] + kv[1]["HD95"])
                print(f"     >> n={n} best {best[0]}  (linear CD "
                      f"{sub['linear']['CD']:.4f}/HD95 {sub['linear']['HD95']:.4f})", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
        print("saved", a.out)


if __name__ == "__main__":
    main()
