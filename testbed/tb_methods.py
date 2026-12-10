"""三条数理路线的**最小原型** + 经典对照，统一签名。

统一接口：f(vol, tr, te) -> (H, W, len(te)) float32
  vol (H,W,T)  z 沿最后一轴；tr 观测切片 index（int 或 float）；te 待求 z（可为非整数）

路线与物理假设
--------------
(A) 变分/PDE 约束（抛物型，"扩散/耗散"假设）
    m_spec  —— 谱域格林函数：d/dz û(k,z) = -Λ(k) û(k,z)，Λ 由观测帧自相关**实测**
    m_tv    —— TV 变分：min ‖∂_z u‖² + λ‖∇_xy u‖₁  s.t. u|tr = f  （Chambolle–Pock）
(B) 水平集 / Hamilton–Jacobi（双曲型几何演化，"形状保持"假设）
    m_shape —— 层蛋糕分解 u=∫1[u≥ℓ]dℓ，逐层做 Raya–Udupa 符号距离插值后重组
(C) 最优输运 / Wasserstein 梯度流（双曲型，"输运"假设）
    m_sw    —— sliced-Wasserstein 位移插值（Benamou–Brenier 测地线的最小原型）
    m_adv   —— 连续性方程 ∂_z u + ∇·(u v)=0，v 由最小二乘局部估计后半拉格朗日输运

经典对照：m_nearest / m_linear / m_pchip
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates, gaussian_filter


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def _bracket(tr, te):
    """对每个 te 返回 (左观测索引 i, 相对位置 w in [0,1])。"""
    zt = np.asarray(tr, float)
    out = []
    for z in te:
        i = int(np.clip(np.searchsorted(zt, z) - 1, 0, len(zt) - 2))
        d = zt[i + 1] - zt[i]
        out.append((i, (z - zt[i]) / max(d, 1e-9)))
    return out


def _fill(lhs, rhs, w, H, W):
    return ((1.0 - w) * lhs + w * rhs).astype(np.float32)


# --------------------------------------------------------------------------
# 经典对照
# --------------------------------------------------------------------------
def m_nearest(vol, tr, te):
    obs, H, W = vol[:, :, list(np.round(np.asarray(tr)).astype(int))], vol.shape[0], vol.shape[1]
    zt = np.asarray(tr, float)
    out = np.empty((H, W, len(te)), np.float32)
    for j, z in enumerate(te):
        i = int(np.clip(np.searchsorted(zt, z) - 1, 0, len(zt) - 2))
        k = i if (z - zt[i]) < (zt[i + 1] - z) else i + 1
        out[..., j] = obs[..., min(k, obs.shape[2] - 1)]
    return np.clip(out, 0, 1)


def m_linear(vol, tr, te):
    obs, H, W = vol[:, :, list(np.round(np.asarray(tr)).astype(int))], vol.shape[0], vol.shape[1]
    out = np.empty((H, W, len(te)), np.float32)
    for j, (i, w) in enumerate(_bracket(tr, te)):
        out[..., j] = _fill(obs[..., i], obs[..., i + 1], float(np.clip(w, 0, 1)), H, W)
    return np.clip(out, 0, 1)


def m_flow(vol, tr, te, smooth=15.0, winsize=15, levels=3, iters=3):
    """论文 Table 3 的 **Flow** 基线：逐层光流引导的插值。

    论文原文："optical flow, which computes voxel-wise motion between slices for guidance"。
    实现：对每一对相邻观测层 (z_i, z_{i+1})，用 Farneback 稠密光流估出 I_i → I_{i+1} 的
    位移场 (dy, dx)，则在中间位置 α∈(0,1) 处
        I(α) = (1−α)·warp(I_i, +α·F) + α·warp(I_{i+1}, −(1−α)·F)
    即"从两端各自推进到中间再混合"。这与论文的描述一致，且不越界（只用该区间的两个观测层，
    不碰任何留出层，符合 leave-n-out 的公平性约束）。

    为什么必须补这一条：它是论文 Table 3 里 **除 linear 外唯一的基线**。
    我的表里没有它 ⇒ 与论文的表不可比，审稿人会直接指出。
    """
    import cv2
    obs = vol[:, :, list(np.round(np.asarray(tr)).astype(int))]
    H, W = vol.shape[0], vol.shape[1]
    out = np.empty((H, W, len(te)), np.float32)
    xg, yg = np.meshgrid(np.arange(W, dtype=np.float32),
                         np.arange(H, dtype=np.float32))
    for j, (i, w) in enumerate(_bracket(tr, te)):
        a, b = obs[..., i], obs[..., i + 1]
        u8a = np.clip(a * 255, 0, 255).astype(np.uint8)
        u8b = np.clip(b * 255, 0, 255).astype(np.uint8)
        F = cv2.calcOpticalFlowFarneback(
            u8a, u8b, None, 0.5, levels, winsize, iters, 5, 1.2, 0)
        # OpenCV 约定：F[...,0] = **dx**，F[...,1] = **dy**（不是 dy,dx），
        # 且 F 是"prev 处的点移动到 next 的位置"的位移。
        # 所以要在 a 上采样出 α 处的位置，得**回退** α·F： (x−α·dx, y−α·dy)。
        # （第一版把两轴写反、符号也写反，冒烟测试里"平移圆盘"上 flow 反而输给
        #  linear —— 就是这里。修好后 flow 在该场景必须赢。）
        al = float(np.clip(w, 0, 1))
        mf = np.stack([yg - al * F[..., 1], xg - al * F[..., 0]], -1)          # 从 a 前进
        mb = np.stack([yg + (1 - al) * F[..., 1], xg + (1 - al) * F[..., 0]], -1)  # 从 b 回退
        wa = cv2.remap(a, mf[..., 1], mf[..., 0], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(b, mb[..., 1], mb[..., 0], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
        out[..., j] = (1 - al) * wa + al * wb
    return np.clip(out, 0, 1)


def m_pchip(vol, tr, te):
    from scipy.interpolate import PchipInterpolator
    H, W, T = vol.shape
    F = vol[:, :, list(np.round(np.asarray(tr)).astype(int))].transpose(2, 0, 1).reshape(len(tr), -1)
    p = PchipInterpolator(np.asarray(tr, float), F, axis=0, extrapolate=True)
    out = p(np.asarray(te, float)).reshape(len(te), H, W).transpose(1, 2, 0)
    return np.clip(out, 0, 1).astype(np.float32)


# --------------------------------------------------------------------------
# (A) 谱域：抛物型耗散算子 + 硬数据约束（格林函数/sinh 桥）
# --------------------------------------------------------------------------
def measure_symbol(vol, tr, floor=1e-3):
    """Λ(k) = -log|ρ_L(k)|/(L·Δz)，ρ 为观测帧沿 z 的复自相关。不偷看测试帧。"""
    obs = np.asarray(tr, float)
    A = np.fft.fft2(vol[:, :, list(np.round(obs).astype(int))], axes=(0, 1))
    n = A.shape[2]
    L = max(1, n // 3)
    d = float(np.median(np.diff(obs)))
    p0 = (np.abs(A) ** 2).mean(-1)
    rho = np.abs((A[:, :, L:] * np.conj(A[:, :, :-L])).mean(-1)) / np.maximum(p0, 1e-20)
    ok = rho > 1e-3
    Lam = np.where(ok, -np.log(np.clip(rho, 1e-6, 1.0)) / (L * d), 0.0)
    return np.nan_to_num(Lam), ok


def spec_bridge(vol, tr, te, Lam):
    """sinh 桥：u(z)=[f0 sinh(Λ(z1-z)) + f1 sinh(Λ(z-z0))]/sinh(Λ(z1-z0))。Λ→0 退化为线性。"""
    H, W, T = vol.shape
    F = np.fft.fft2(vol[:, :, list(np.round(np.asarray(tr)).astype(int))], axes=(0, 1))
    V = F.reshape(H * W, len(tr))
    k = Lam.reshape(-1)[:, None]
    zt = np.asarray(tr, float)
    pred = np.empty((len(te), H * W), np.complex128)
    for j, z in enumerate(te):
        i = int(np.clip(np.searchsorted(zt, z) - 1, 0, len(zt) - 2))
        d = zt[i + 1] - zt[i]
        a0, a1 = zt[i + 1] - z, z - zt[i]
        kd = k * d
        small = kd < 1e-6
        kds = np.where(small, 1.0, kd)
        inv = np.where(small, 0.0, 1.0 / np.where(np.abs(np.sinh(kds)) < 1e-300, 1e-300, np.sinh(kds)))
        s0 = np.where(small, a0 / d, np.sinh(kds * (a0 / d)) * inv)
        s1 = np.where(small, a1 / d, np.sinh(kds * (a1 / d)) * inv)
        pred[j] = s0[:, 0] * V[:, i] + s1[:, 0] * V[:, i + 1]
    return np.fft.ifft2(pred.reshape(len(te), H, W), axes=(1, 2)).real.transpose(1, 2, 0)


def m_spec(vol, tr, te, **kw):
    Lam, _ = measure_symbol(vol, tr)
    return np.clip(spec_bridge(vol, tr, te, Lam), 0, 1).astype(np.float32)


# --------------------------------------------------------------------------
# (A') TV 变分 + 硬数据约束（Chambolle–Pock）
# --------------------------------------------------------------------------
def _grad_z(u):
    g = np.zeros_like(u); g[..., :-1] = u[..., 1:] - u[..., :-1]; return g


def _div_z(p):
    d = np.zeros_like(p)
    d[..., 0] = -p[..., 0]; d[..., 1:-1] = p[..., :-2] - p[..., 1:-1]; d[..., -1] = p[..., -2]
    return d


def _grad_xy(u):
    gx = np.zeros_like(u); gy = np.zeros_like(u)
    gx[:, :-1] = u[:, 1:] - u[:, :-1]
    gy[:-1, :] = u[1:, :] - u[:-1, :]
    return gx, gy


def _div_xy(px, py):
    dx = np.zeros_like(px); dy = np.zeros_like(py)
    dx[:, 0] = -px[:, 0]; dx[:, 1:-1] = px[:, :-2] - px[:, 1:-1]; dx[:, -1] = px[:, -2]
    dy[0, :] = -py[0, :]; dy[1:-1, :] = py[:-2, :] - py[1:-1, :]; dy[-1, :] = py[-2, :]
    return dx + dy


def m_tv(vol, tr, te, lam=0.05, iters=300, mu=0.5):
    """min_u ½‖∂_z u‖² + λ‖∇_xy u‖₁  s.t. u(z)=f(z) for z∈tr。

    未知量在细网格 zg = 观测∪待求 上；硬约束用投影实现。
    vol 需为 (H,W,T_full)，tr/te 为整数/浮点 z 索引；仅用 te 位置的输出。
    """
    H, W, _ = vol.shape
    zg = np.unique(np.concatenate([np.asarray(tr, float), np.asarray(te, float)]))
    nz = len(zg)
    # 观测值插到细网格的观测位置
    obs = vol[:, :, list(np.round(np.asarray(tr)).astype(int))]
    f = np.zeros((H, W, nz), np.float32)
    for k, z in enumerate(zg):
        if np.any(np.isclose(z, np.asarray(tr, float))):
            f[:, :, k] = obs[:, :, int(np.argmin(np.abs(np.asarray(tr, float) - z)))]
    con = np.isin(np.round(zg, 6), np.round(np.asarray(tr, float), 6))
    # 初始：线性插值
    u = np.zeros((H, W, nz), np.float32)
    for k, z in enumerate(zg):
        i = int(np.clip(np.searchsorted(np.asarray(tr, float), z) - 1, 0, len(tr) - 2))
        w = (z - tr[i]) / max(tr[i + 1] - tr[i], 1e-9)
        u[:, :, k] = (1 - w) * obs[:, :, i] + w * obs[:, :, i + 1]
    p = np.zeros_like(u); qx = np.zeros_like(u); qy = np.zeros_like(u)
    tau = 0.25; sig = 1.0 / (8 * tau);
    for _ in range(iters):
        u = u - tau * (_div_z(p) + _div_xy(qx, qy))
        u[..., con] = f[..., con]                      # 硬投影
        p = p + sig * _grad_z(u)
        p = np.clip(p, -1.0, 1.0)
        gx, gy = _grad_xy(u)
        qx = qx + sig * gx; qy = qy + sig * gy
        nrm = np.maximum(1.0, np.sqrt(qx ** 2 + qy ** 2) / lam)
        qx /= nrm; qy /= nrm
    u = np.clip(u, 0, 1)
    out = np.empty((H, W, len(te)), np.float32)
    for j, z in enumerate(te):
        k = int(np.argmin(np.abs(zg - z)))
        out[..., j] = u[:, :, k]
    return out


def m_rofts(vol, tr, te, w_z=1.0, w_xy=1.0, eta=0.0, iters=200, prior=None,
            prior_kw=None, clip=True):
    """★ 统一模型：**带硬数据约束的 3D 各向异性 TV（周长）最小化 + 输运先验**

        min_u  Σ_z [ w_z‖∂_z u‖₁ + w_xy‖∇_xy u‖₁ ]  +  (η/2)‖u − u₀‖²
        s.t.   u(z) = f(z)  for z ∈ tr

    数理依据（co-area 公式）：
        ∫|∇u| dV  =  ∫₀^∞ P({u > ℓ}) dℓ
    即**强度的全变差 = 各层水平集周长之和**。因此 TV 最小化 ⇔ 同时让每一条
    水平集按**平均曲率流**演化 ⇔ 在稀疏切片约束下求**极小曲面补全**。
    这与论文 Poisson 基线的 Dirichlet 能量 ∫|∇u|²（膜/皂膜在**幅值**上）有本质
    区别：后者会收缩、糊掉薄结构；前者保持界面（Sharp interface）。

    η=0    → 纯几何极小曲面（最适合网格表）；η→∞ → 纯输运先验（最适合强度表）。
    u₀ 默认用 sliced-Wasserstein 输运插值（`m_sw`）作为先验。

    Chambolle–Pock 求解；硬约束用投影实现。
    """
    H, W, _ = vol.shape
    zg = np.unique(np.concatenate([np.asarray(tr, float), np.asarray(te, float)]))
    nz = len(zg)
    obs = vol[:, :, list(np.round(np.asarray(tr)).astype(int))]
    trf = np.asarray(tr, float)
    # 硬约束数据 + 观测掩膜
    f = np.zeros((H, W, nz), np.float32)
    con = np.zeros(nz, bool)
    for k, z in enumerate(zg):
        j = int(np.argmin(np.abs(trf - z)))
        if abs(trf[j] - z) < 1e-6:
            f[:, :, k] = vol[:, :, int(round(trf[j]))]
            con[k] = True
    # 初值 / 先验 u0
    if prior is not None and eta > 0:
        p0 = REGISTRY[prior](vol, tr, list(zg), **(prior_kw or {}))
        u0 = p0.astype(np.float32)
    else:
        u0 = f.copy()
    u = u0.copy()
    u[..., con] = f[..., con]
    p = np.zeros_like(u); qx = np.zeros_like(u); qy = np.zeros_like(u)
    tau = 0.25
    sig = 1.0 / (8 * tau)
    denom = 1.0 + tau * eta
    for _ in range(iters):
        u = (u - tau * (_div_z(p) + _div_xy(qx, qy)) + tau * eta * u0) / denom
        u[..., con] = f[..., con]
        p = np.clip(p + sig * _grad_z(u), -w_z, w_z)
        gx, gy = _grad_xy(u)
        qx = qx + sig * gx; qy = qy + sig * gy
        nrm = np.maximum(1.0, np.sqrt(qx ** 2 + qy ** 2) / w_xy)
        qx /= nrm; qy /= nrm
    u = np.clip(u, 0, 1)
    out = np.empty((H, W, len(te)), np.float32)
    for j, z in enumerate(te):
        out[..., j] = u[:, :, int(np.argmin(np.abs(zg - z)))]
    return np.clip(out, 0, 1) if clip else out


# --------------------------------------------------------------------------
# (B) 水平集 / 形状插值（层蛋糕 + Raya–Udupa 符号距离）
# --------------------------------------------------------------------------
def _sdf_stack(obs, levels):
    """S[l, :, :, i] = 该层二值集 {obs_i ≥ ℓ} 的符号距离场（内 < 0）。"""
    H, W, nobs = obs.shape
    S = np.empty((len(levels), H, W, nobs), np.float32)
    for li, lv in enumerate(levels):
        for oi in range(nobs):
            b = obs[:, :, oi] >= lv
            if b.all():
                S[li, :, :, oi] = -1.0; continue
            if not b.any():
                S[li, :, :, oi] = 1.0; continue
            S[li, :, :, oi] = (distance_transform_edt(~b) - distance_transform_edt(b))
    return S


def m_shape(vol, tr, te, nlev=32, **kw):
    """Raya–Udupa 形状插值：u = ∫₀¹ 1[u≥ℓ] dℓ，每层的符号距离场沿 z 线性插值。

    这是**纯几何**路线的最小原型；注意它不是"混合强度"，而是让**水平集沿 z 移动**。
    """
    obs = vol[:, :, list(np.round(np.asarray(tr)).astype(int))]
    levels = (np.arange(nlev) + 0.5) / nlev
    S = _sdf_stack(obs, levels)
    H, W = vol.shape[0], vol.shape[1]
    out = np.zeros((H, W, len(te)), np.float32)
    for j, (i, w) in enumerate(_bracket(tr, te)):
        w = float(np.clip(w, 0, 1))
        s = (1 - w) * S[..., i] + w * S[..., i + 1]
        out[..., j] = (s <= 0).mean(0)
    return np.clip(out, 0, 1).astype(np.float32)


def m_shape_ot(vol, tr, te, nlev=32, ndir=32, seed=0, **kw):
    """★ 几何 + 输运耦合：先把符号距离场用最优输运位移场**输运**（∂_z φ + v·∇φ = 0），
    再对输运后的水平集做几何插值。

    两项各司其职：输运修正**位置**，SDF 插值修正**形状/曲率**。
    这是三条路线中"几何"与"输运"两胜者的最小耦合形式。
    """
    obs = vol[:, :, list(np.round(np.asarray(tr)).astype(int))]
    levels = (np.arange(nlev) + 0.5) / nlev
    S = _sdf_stack(obs, levels)
    H, W = vol.shape[0], vol.shape[1]
    out = np.zeros((H, W, len(te)), np.float32)
    dmap = {}
    for j, (i, w) in enumerate(_bracket(tr, te)):
        w = float(np.clip(w, 0, 1))
        if i not in dmap:
            dmap[i] = sw_disp_sym(obs[..., i], obs[..., i + 1], ndir, seed)
        D = dmap[i]
        s0 = np.stack([_warp(S[l, :, :, i], w * D[0], w * D[1]) for l in range(nlev)])
        s1 = np.stack([_warp(S[l, :, :, i + 1], -(1 - w) * D[0], -(1 - w) * D[1])
                       for l in range(nlev)])
        s = (1 - w) * s0 + w * s1
        out[..., j] = (s <= 0).mean(0)
    return np.clip(out, 0, 1).astype(np.float32)


# --------------------------------------------------------------------------
# (C) 最优输运：sliced-Wasserstein 位移插值
# --------------------------------------------------------------------------
def _warp(img, dy, dx):
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    return map_coordinates(img, [yy - dy, xx - dx], order=1, mode="nearest")


def m_sw(vol, tr, te, ndir=16, seed=0, clip=True):
    obs = vol[:, :, list(np.round(np.asarray(tr)).astype(int))]
    H, W = vol.shape[0], vol.shape[1]
    out = np.empty((H, W, len(te)), np.float32)
    cache = {}
    for j, (i, w) in enumerate(_bracket(tr, te)):
        if i not in cache:
            cache[i] = _sw_disp(obs[..., i], obs[..., i + 1], ndir, seed)
        D = cache[i]
        if w <= 0:
            out[..., j] = obs[..., i]
        elif w >= 1:
            out[..., j] = obs[..., i + 1]
        else:
            A = _warp(obs[..., i], w * D[0], w * D[1])          # 前推 u0
            B = _warp(obs[..., i + 1], -(1 - w) * D[0], -(1 - w) * D[1])   # 后推 u1
            out[..., j] = (1 - w) * A + w * B
    return (np.clip(out, 0, 1) if clip else out).astype(np.float32)


# --------------------------------------------------------------------------
# (C') 连续性方程：v 由最小二乘估计 + 半拉格朗日输运
# --------------------------------------------------------------------------
def _est_velocity(u0, u1, smooth=12.0, win=5):
    """∂_z u + ∇·(u v) = 0  ⇒  (∂_z u) = -∇u·v - u∇·v。
    以局部窗口最小二乘估计 (vx,vy)，u∇·v 用小窗口散度近似。"""
    from scipy.ndimage import uniform_filter
    gu = u1 - u0
    gx = np.zeros_like(u0); gy = np.zeros_like(u0)
    gx[:, :-1] = u0[:, 1:] - u0[:, :-1]
    gy[:-1, :] = u0[1:, :] - u0[:-1, :]
    um = uniform_filter(u0, win)
    # 未知 (vx,vy)：残差 = gu + gx*vx + gy*vy + um*(dvx/dx+dvy/dy)
    # 简化：把散度项并入扩散正则（Tikhonov），用归一化最小二乘 + 平滑
    num_x = uniform_filter(gx * gu, win); num_y = uniform_filter(gy * gu, win)
    den = uniform_filter(gx * gx + gy * gy, win) + 1e-3
    vx = -num_x / den; vy = -num_y / den
    vx = gaussian_filter(vx, smooth); vy = gaussian_filter(vy, smooth)
    return vx, vy


def m_adv(vol, tr, te, smooth=12.0, **kw):
    obs = vol[:, :, list(np.round(np.asarray(tr)).astype(int))]
    H, W = vol.shape[0], vol.shape[1]
    out = np.empty((H, W, len(te)), np.float32)
    cache = {}
    for j, (i, w) in enumerate(_bracket(tr, te)):
        if i not in cache:
            cache[i] = _est_velocity(obs[..., i], obs[..., i + 1], smooth=smooth)
        vx, vy = cache[i]
        A = _warp(obs[..., i], w * vy, w * vx)
        B = _warp(obs[..., i + 1], -(1 - w) * vy, -(1 - w) * vx)
        out[..., j] = (1 - w) * A + w * B
    return np.clip(out, 0, 1).astype(np.float32)


# --------------------------------------------------------------------------
# (D) ★ 新模型原型：LSOT = 水平集-最优输运耦合流
#
# 物理假设（Benamou–Brenier 优化系统 + 界面能梯度流）：
#   沿 z 方向的切片族 {ρ_z} 是测度空间中的一条曲线，其生成元是
#       ∂_z ρ + ∇·(ρ v) = 0,   v = ∇φ        (最优输运/连续性方程)
#   而对"形状"（ρ 的水平集）而言，界面能泛函 P(Ω) = ∫|∇1_Ω| 的 L² 梯度流是
#   平均曲率流 ∂_z φ = -κ|∇φ|，配上输运项即**被输运的平均曲率流**
#       ∂_z φ + v·∇φ = -κ|∇φ|
#   其在数值上的标准离散化 = MBO 阈值动力学（热核 → 阈值）。
#
# 于是本模型对**每一层水平集**（层蛋糕分解 u = ∫ 1[u≥ℓ] dℓ）分别：
#   1) 用 sliced-Wasserstein 最优位移场 D 把两层观测形状沿测地线输运；
#   2) 用**布朗桥方差** α(1-α) 定标的热时间做曲率流（MBO 阈值），
#      端点 α=0,1 处热时间→0（插值退化为观测帧本身，无偏）。
#   3) 重组 u = mean_ℓ b_ℓ。
#
# 退化极限（即消融）：
#   v≡0 且不做 MBO（τ→0 的层蛋糕线性）  → 纯几何；
#   只用单层 ℓ=0.5、不做 MBO            → 输运(sw)；
#   直接对**强度**做线性混合             → MedGS 的 IBFR 伪标签（linear）。
# --------------------------------------------------------------------------
def _sw_disp(p0, p1, ndir=16, seed=0, damp=3.0):
    """把 p0 的质点沿 ndir 个方向搬到 p1 位置的（最优）位移场 (dy,dx)。

    每个方向上是 1D 单调重排（最优输运的闭式解），多方向平均即
    sliced-Wasserstein 位移场（Benamou–Brenier 测地线的 min-sw 近似）。

    ★ damp：位移场只在**有质量的地方**可信。掩膜类输入下 90% 像素质量为 0，
    其"分位"由累积质量决定而非几何决定 → 背景位移纯属噪声；若把它施加到
    符号距离场（SDF 在背景里并不为 0），会污染水平集。故用并集支撑的
    平滑指示函数把位移阻尼到 0。对连续图像（处处有信号）该阻尼 ≈ 1，无影响。
    """
    H, W = p0.shape
    yy, xx = np.mgrid[0:H, 0:W]
    rng = np.random.RandomState(seed)
    th = rng.uniform(0, np.pi, ndir)
    acc = np.zeros((2, H, W), np.float32)
    a0 = np.maximum(p0.ravel(), 1e-6); a1 = np.maximum(p1.ravel(), 1e-6)
    for t in th:
        c, s = np.cos(t), np.sin(t)
        pr = (c * xx + s * yy).ravel()
        o0 = np.argsort(pr)
        m0, m1 = a0[o0], a1[o0]
        c0, c1 = np.cumsum(m0), np.cumsum(m1)
        r0 = (c0 - 0.5 * m0) / c0[-1]
        r1 = (c1 - 0.5 * m1) / c1[-1]
        q = np.interp(r0, r1, pr[o0])          # 单调重排：p0 分位 → p1 位置
        d = np.empty_like(q); d[o0] = q - pr[o0]
        d = d.reshape(H, W)
        acc[0] += s * d; acc[1] += c * d
    acc /= ndir
    if damp:
        sup = ((p0 > 1e-3) | (p1 > 1e-3)).astype(np.float32)
        acc *= gaussian_filter(sup, damp)[None]
    return acc


def sw_disp_sym(p0, p1, ndir=32, seed=0, damp=3.0):
    """对称化位移场：前推图与后推图取平均，消除方向偏置。"""
    Df = _sw_disp(p0, p1, ndir, seed, damp)
    Db = _sw_disp(p1, p0, ndir, seed, damp)
    return 0.5 * (Df - Db)


def m_sw2(vol, tr, te, ndir=32, seed=0):
    return m_sw(vol, tr, te, ndir=ndir, seed=seed)


def m_lsot(vol, tr, te, nlev=16, ndir=32, tau0=0.9, niter=2, use_ot=True,
           use_mbo=True, clip=True):
    """水平集-最优输运耦合流（新模型原型）。

    nlev  : 层蛋糕层数
    tau0  : 曲率流热时间尺度（乘以布朗桥方差 α(1-α)）
    niter : MBO 阈值迭代次数（每步热时间 tau/niter）
    """
    H, W = vol.shape[0], vol.shape[1]
    obs = vol[:, :, list(np.round(np.asarray(tr)).astype(int))]
    levels = (np.arange(nlev) + 0.5) / nlev
    out = np.empty((H, W, len(te)), np.float32)
    dmap = {}
    for j, (i, w) in enumerate(_bracket(tr, te)):
        w = float(np.clip(w, 0, 1))
        if use_ot:
            if i not in dmap:
                dmap[i] = sw_disp_sym(obs[..., i], obs[..., i + 1], ndir)
            D = dmap[i]
        else:
            D = None
        # 布朗桥方差定标的热时间：端点 0，中点最大
        tau = tau0 * w * (1.0 - w) * 4.0
        acc = np.zeros((H, W), np.float32)
        for lv in levels:
            b0 = (obs[..., i] >= lv).astype(np.float32)
            b1 = (obs[..., i + 1] >= lv).astype(np.float32)
            if D is not None:
                b0 = _warp(b0, w * D[0], w * D[1])
                b1 = _warp(b1, -(1 - w) * D[0], -(1 - w) * D[1])
            s = (1 - w) * b0 + w * b1
            if use_mbo and tau > 1e-6:
                for _ in range(niter):
                    s = gaussian_filter(s, max(tau / niter, 1e-3))
            acc += (s >= 0.5)
        out[..., j] = acc / nlev
    return (np.clip(out, 0, 1) if clip else out).astype(np.float32)


def m_ls_only(vol, tr, te, **kw):
    """消融：层蛋糕 + MBO，无输运（v≡0）。"""
    return m_lsot(vol, tr, te, use_ot=False, **kw)


def m_ls_lin(vol, tr, te, nlev=16, **kw):
    """消融：层蛋糕线性混合，无输运无 MBO（τ→0）。"""
    return m_lsot(vol, tr, te, nlev=nlev, use_ot=False, use_mbo=False, **kw)


def m_ot_only(vol, tr, te, ndir=32, **kw):
    """消融：只在 lv=0.5 单层上做输运（≈ sw 在二值场上的版本）。"""
    return m_lsot(vol, tr, te, nlev=1, ndir=ndir, use_mbo=False, **kw)


# --------------------------------------------------------------------------
REGISTRY = {
    "nearest": m_nearest, "linear": m_linear, "pchip": m_pchip,
    "flow": m_flow,                       # 论文 Table 3 的 Flow 基线
    "spec": m_spec, "tv": m_tv, "shape": m_shape,
    "sw": m_sw, "adv": m_adv, "sw2": m_sw2,
    "shape_ot": m_shape_ot, "tv3d": m_rofts, "rofts": m_rofts, "lsot": m_lsot, "ls_only": m_ls_only, "ls_lin": m_ls_lin, "ot_only": m_ot_only,
}
