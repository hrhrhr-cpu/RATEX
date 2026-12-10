"""Core network and input runtime for RATEX and historical research controls.

The deployed RATEX checkpoints use ``mode=res`` and ``ablate=transport``.
Observed images and masks define a linear axial base; a shared 2-D U-Net
predicts image and mask residuals. There is no flow-field output, transport-PDE
solve, explicit sampling-rate channel, or span channel in this deployed path.

Other transport, flow, and conditioning options remain in this module so that
historical control checkpoints can be loaded. Their presence is not a claim
that the final RATEX model uses those mechanisms. Input-affecting flags must
be read from each checkpoint through ``build_lafo`` and ``lafo_flags``.
"""
import os, sys, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CACHE = os.environ.get("LAFO_CACHE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flow_cache"))
# 各向异性增强（q-aug）用的位移场缓存。q = Δz/Δxy 是**采集各向异性比**：
# 训练时随机沿 z 块平均 q 倍，等价于让网络见到厚层采集的数据。
# 为什么必须这么做见 scripts/aniso_sweep.py 的文档——定量的诊断结论是
# "LAFO 的学习残差只在其训练时的各向异性下有效"。
QAUG_CACHE = os.environ.get("LAFO_QAUG", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "qaug_cache"))
# NEXT6/PHT 相位输运底座缓存（flow_cache_pht_{dom}）：{case}_n{n}.npz 存
# wi0/wi1 (T,H,W)——左/右帧各自的相位输运版本（免双线性重采样税）。
PHT_CACHE = os.environ.get("LAFO_PHT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flow_cache_pht"))


def block_reduce_z(a, q):
    """沿 z 块平均 q 倍（模拟厚层采集，Δz → q·Δz）；面内不动。

    ★ 用块平均而不是抽样：块平均是采集 PSF 的合理模型。直接抽样会把
    高频混叠成假运动，SW 位移场会被混叠信号带偏，测出来的就不是
    "层变厚"而是"噪声变大"。中心裁剪到 q 的整数倍，避免残块。
    """
    T = a.shape[2]
    t = (T // q) * q
    z0 = (T - t) // 2
    a = a[:, :, z0:z0 + t]
    H, W = a.shape[:2]
    return a.reshape(H, W, t // q, q).mean(axis=3).astype(np.float32)
# 数据根目录**只从 tb_common 取一处**。此前这里各自写死一份，
# 改成环境变量后可配时两处会不一致（fm 改对了、tb_common 没改之类的），
# 所以统一到单一来源。
# 路径用 __file__ 相对定位（<work>/flowmodel → <work>/testbed），本地/远程通吃；
# 旧写法写死本地绝对路径，rsync 到远程即 ModuleNotFoundError（11-03 事故）。
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "testbed"))
from tb_common import RAW, DEFAULT_MODALITY   # noqa: E402


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
class CaseStore:
    """按需载入并缓存每个病例的 (图像, 掩膜)。图像存 uint8 省内存。"""

    def __init__(self, split, case_dirs=None):
        self.split = split
        self._c = {}
        # NEXT15 跨域联合训练：case_dirs[case] = (raw_dir, modality)，
        # 缺省 None ⇒ 走模块级 RAW/DEFAULT_MODALITY，旧行为逐位不变。
        self.case_dirs = case_dirs or {}

    def get(self, case):
        if case not in self._c:
            import nibabel as nib
            ent = self.case_dirs.get(case)
            if ent is None:
                raw, mod, cbase = RAW, DEFAULT_MODALITY, case
            else:
                raw, mod, cbase = ent   # doms 模式：case 是 "dom_000001" 前缀键
            pi = os.path.join(raw, self.split, f"{mod}_images", f"case{cbase}.nii.gz")
            pm = os.path.join(raw, self.split, f"{mod}_labels", f"case{cbase}.nii.gz")
            v = np.squeeze(np.asarray(nib.load(pi).get_fdata(), np.float32))
            v = (v - v.min()) / max(v.max() - v.min(), 1e-6)
            m = np.asarray(nib.load(pm).get_fdata(), np.float32)
            if m.ndim == 4:
                m = m[..., 0]
            self._c[case] = (v.astype(np.float32), (m > 0.5).astype(np.float32))
        return self._c[case]


def _warp_np(img, dy, dx):
    from scipy.ndimage import map_coordinates
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    return map_coordinates(img, [yy - dy, xx - dx], order=1, mode="nearest")


# NEXT4/MCF 平均曲率流：∂z u + v·∇u = εκ|∇u| 的曲率项（LAFO 方程缺位的那一半）。
# 图像走显式曲率流（子步 ≤0.2 保稳定）；掩膜走 MBO 阈值动力学
# m ← [G_√(2Δt) * m > 0.5] —— 同一 PDE 的收敛格式，保边、不造假边界
# （与 ASB 的纯高斯模糊机制相反：ASB 是各向同性扩散毁边，MCF 沿等照线方向
# 不扩散、只法向收缩，TV 意义下单调）。


def _curv_flow_np(img, dt):
    """显式平均曲率流 ∂t u = κ|∇u|，演化时长 dt（层）。dt<=0 原样返回。"""
    if dt <= 0:
        return img
    u = img.astype(np.float32).copy()
    n_sub = max(1, int(np.ceil(dt / 0.2)))
    h = dt / n_sub
    for _ in range(n_sub):
        uy, ux = np.gradient(u)
        uyy, uyx = np.gradient(uy)
        uxy, uxx = np.gradient(ux)
        num = uxx * uy ** 2 - 2 * ux * uy * uxy + uyy * ux ** 2
        u = u + h * num / (ux ** 2 + uy ** 2 + 1e-6)
    return np.clip(u, 0.0, 1.0)


def _mbo_np(msk, dt):
    """MBO 阈值动力学：平均曲率流在示性函数上的收敛格式。dt<=0 原样返回。"""
    if dt <= 0:
        return msk
    from scipy.ndimage import gaussian_filter
    return (gaussian_filter(msk, math.sqrt(2.0 * dt), mode="nearest") > 0.5).astype(np.float32)


def _mbo_ap_np(msk, dt):
    """**保面积** MBO（Cahn–Hilliard 精神的守恒阈值动力学）。

    MCF 的 P0 死因是三域清一色 ΔDice≈−0.004 的**收缩税**（曲率流单调缩质量）。
    守恒格式把阈值从 0.5 换成"恰好保住 warp 后面积"的分位数：边界高频抖动
    （κ 大 ⇒ 演化快）照样被削，但整体质量一个字节不少 —— 收缩项被构造性拆除。
    dt<=0 或器官缺席时原样返回。"""
    if dt <= 0:
        return msk
    from scipy.ndimage import gaussian_filter
    target = float((msk > 0.5).sum())
    if target < 1.0:
        return msk
    b = gaussian_filter(msk, math.sqrt(2.0 * dt), mode="nearest")
    thr = np.quantile(b, 1.0 - target / b.size)
    return (b > thr).astype(np.float32)


def _gauss_np(img, s):
    """面内各向同性高斯模糊（σ=s 像素）。s<=0 时原样返回（⇒ 旧行为逐位不变）。

    用途：把底座从**纯平流** `S_v` 改成**平流-扩散** `S_v∘G_σ`（等价地，去掉输运后
    变成"模糊后的线性混合"）。动机是实测的轴向算子诊断（`scripts/axial_model_test.py`
    /`axial_interval_test.py`）：剔除逐层强度增益这一混淆项后，相邻层残差里"模糊"解释的
    方差**多于**全局平移（热半群 0.9312 vs 平移 1.0403，val 冻结复测同序），且区间标度律
    给出 σ_n ∝ √n 与 |v_n| ∝ n **同时**成立。即真实生成元的每步增量里有一份是模糊，
    而现有底座把这一份整个丢给残差网去补。

    只模糊**图像**、不模糊掩膜：掩膜是几何支撑，模糊它会造出并不存在的边界。
    """
    if s <= 0:
        return img
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(img, float(s), mode="nearest")


# --------------------------------------------------------------------------
# 轴向上下文（mode="res_ax"）：沿流把多个观测层搬到目标平面
# --------------------------------------------------------------------------
# α-误差谱给出的结论：n=5 时 lafo 相对 linear 的增益在 α 上**完全平坦**
# （+4.02…+4.36，无 ∩ 形），而 b3d 的优势呈 ∩ 形且只在区间内部最大
# （α=0.4 处 +5.08 vs lafo 的 +4.36）。所以 n=5 的差距**不是输运方程错了**，
# 而是残差网是 2D 的：区间内部只有"跨层的全局上下文"才补得出信息，
# 而 2D 网在结构上拿不到。修法因此是把轴向感受野还给残差网，
# 而不是去改输运方程。
#
# 关键：不能简单地"多喂几层原始观测帧"。区间外的观测层（|o|>1）离目标平面
# 有 2n～3n 层之远，直接并排喂进去，网络还得自己把它们对齐——而它本来就只有
# 2D 感受野。正确做法是用**流的半群性质**把它们搬到目标平面：
#     z_j → z 的映射 = 沿途各相邻区间位移场的复合
# D[m] 只在相邻观测对上估过，但复合给出任意远的层到目标的位移场，
# 这正是"轴向演化是流"这一物理假设的直接推论，不需要额外训练。
EXTRA_OFF = (-2, -1, 2, 3)      # 相对包围区间下标 k 的观测偏移（0,1 是包围对本身）

# 物理跨度的参考尺度 mm：跨度通道送进网络的是 log2(s/SPAN_REF_MM)。
# 取 4.0 mm 是因为它落在原数据集常用网格 n=5（0.8mm×5）上，于是该点恰好为 0，
# 网络在这个点附近的工作点与"完全没有跨度通道"时最接近，改动最小。
# 用 log2 而不是线性 s：训练网格 n∈{2..16} 对应 s∈[1.6,12.8] mm 已跨 8 倍，
# 跨数据集还要到 45 mm（28 倍），线性量纲会和其它 O(1) 通道失衡（同 qchan 的理由）。
SPAN_REF_MM = 4.0


def _compose(dy1, dx1, dy2, dx2):
    """位移场复合 d1 ∘ d2（先走 d1 再走 d2）：d(x) = d1(x) + d2(x + d1(x))。

    与 `_ss_exp` 里的复合同约定：`_warp_np(f, -d)` 即 f(x + d(x))。
    """
    return dy1 + _warp_np(dy2, -dy1, -dx1), dx1 + _warp_np(dx2, -dy1, -dx1)


def ctx_fields(D, k, al, noff):
    """返回 {off: (dy,dx)}：把 tr[k+off] 那一层搬到目标平面 z 的位移场。

    A[j] 是 tr[j]→tr[k] 的复合场，B[j] 是 tr[j]→tr[k+1] 的复合场；
    最后一段用 α 缩放的稳态流接到目标平面。

    **只沿链推进到 min/max(EXTRA_OFF) 那么远，不是推到体的两端。**
    每个 `_compose` 要两次 map_coordinates，而 n=2 时一条链有 44 个区间——
    "把整条链都复合出来再挑几个用"会让每个训练样本多做近百次插值，
    吞吐直接掉一个量级（这不是洁癖，是能不能训得动的问题）。
    """
    zero = np.zeros_like(D[0][0])
    # 最后一段：tr[k] --α·D[k]--> z ；tr[k+1] --(1-α)·D[k]--> z（方向相反）
    tail0 = (al * D[k][0], al * D[k][1])
    tail1 = (-(1 - al) * D[k][0], -(1 - al) * D[k][1])
    A = {k: (zero, zero)}
    for m in range(k - 1, max(k + min(EXTRA_OFF), 0) - 1, -1):
        A[m] = _compose(D[m][0], D[m][1], A[m + 1][0], A[m + 1][1])
    B = {}
    if k + 1 < noff:
        B[k + 1] = (zero, zero)
        for m in range(k + 2, min(k + max(EXTRA_OFF), noff - 1) + 1):
            B[m] = _compose(-D[m - 1][0], -D[m - 1][1], B[m - 1][0], B[m - 1][1])
    out = {}
    for o in EXTRA_OFF:
        j = k + o
        if j < 0 or j >= noff:
            continue
        src = A if j <= k else B
        tail = tail0 if j <= k else tail1
        if j in src:
            out[o] = _compose(src[j][0], src[j][1], tail[0], tail[1])
    return out


def lafo_cin(args):
    """从检查点的 args 推出 LAFO 的输入通道数。

    必须只有这一处决定 cin —— 散着写就一定会有一处忘改，而 cin 不对**未必报错**：
    `res_ax`(28) 与 `res`+qchan(17) 都可能与别的组合撞上形状，或者更糟，
    形状恰好对得上但通道语义错位，模型被静默喂错东西（本项目已栽过两次）。
    """
    cin = 16
    if args.get("mode") == "res_ax":
        cin += 3 * len(EXTRA_OFF)
    if args.get("wide"):
        cin += 4
    if args.get("growth"):
        cin += 1
    if args.get("spanchan"):
        cin += 1
    if args.get("qchan"):
        cin += 1
    return cin


def lafo_flags(args):
    """把**所有**影响 LAFO 输入/输出的训练开关，从检查点的 args 一处读出。

    为什么要有这个函数（而不是各消费端自己 `.get(...)` 一串）
    --------------------------------------------------------
    这个项目已经因为"某个开关只在一处生效"栽了三次，且每次都是**静默**的：
      · `ablate` 未推 → abl_notransport.pt 被按 ablate=none 评测，虚低 4.1 dB，
        把"输运底座有贡献"的归因符号弄反；
      · `b3d` 的 `cin` 未从 `phys` 推 → 权重形状/通道语义错位；
      · `extra` 未推 → `res_ax` 的 lafo 列**整列 FAILED**，JSON 里其它方法
        看着正常，下游取 lafo 只得到 NaN。
    共同点：漏传一个开关**不一定报错**，报错时也不一定在出数字的地方。
    消费端只写一行 `mode, ss, ablate, extra, qchan, film = lafo_flags(ck["args"])`，
    就没有"记得传"这件事了。
    """
    return dict(mode=args.get("mode", "res"),
                ss=args.get("ss", 4),
                ablate=args.get("ablate", "none"),
                extra=(args.get("mode") == "res_ax"),
                qchan=bool(args.get("qchan", False)),
                film=bool(args.get("film", False)),
                # `spanchan` 与 `qchan` 同类：把那个**训练时免费已知**的体制变量
                # 显式喂给算子。它也改 cin，所以必须在这里出场——漏推的后果是
                # 评测侧按少一通道建网，形状对不上会硬报错，但若恰好与别的组合
                # 撞上形状就会静默错位（本文件开头那段注释列的正是这种事故）。
                spanchan=bool(args.get("spanchan", False)),
                noalpha=bool(args.get("noalpha", False)),
                poolgate=bool(args.get("poolgate", False)),
                # `growth`（NEXT2/UAT）：非平衡输运生灭场。True 时 cache 里除 D
                # 还有 G（区间 log 质量比场），build_X 把输运帧乘上 exp(±αG)
                # 并追加 G 通道（在 spanchan/qchan 之前）。默认 False ⇒ 旧行为
                # 逐位不变。它与 spanchan/qchan 同类（改输入构造+cin），
                # 所以必须在这里出场。
                growth=bool(args.get("growth", False)),
                # `diff` 是**数据侧**开关（改输入怎么造），和 ablate 同类。
                # 必须在这里出场：漏推它 ⇒ 训练时模糊了、评测时没模糊，
                # 模型被喂错东西且**不报错**，正是本函数存在的理由。
                diff=float(args.get("diff", 0.0)),
                # `bridge`/`bridge_mask`（NEXT3/ASB）：数据侧开关，桥模糊率
                # r（px/层）。不改 cin，但训练/评测必须同值——漏推 ⇒ 训练时
                # 底座带桥模糊、评测时没有，与漏推 diff 同型事故。
                bridge=float(args.get("bridge", 0.0)),
                bridge_mask=float(args.get("bridge_mask", 0.0)),
                # `curv`/`curv_mask_only`（NEXT4/MCF）：数据侧开关，曲率率 c
                # （Δt=c·输运距离，层）。不改 cin，训练/评测同值——与 bridge 同型。
                curv=float(args.get("curv", 0.0)),
                curv_mask_only=bool(args.get("curv_mask_only", False)),
                # `mask_ap`（NEXT4b）：保面积 MBO 率（掩膜通道专用，与 curv 互斥
                # 使用——curv 管图像+掩膜的 MCF，mask_ap 只管掩膜的守恒格式）。
                mask_ap=float(args.get("mask_ap", 0.0)),
                # `pht`（NEXT6）：图像两路输运槽换相位输运底座。不改 cin，
                # 训练/评测同值（漏推 = train/eval skew，家规事故型）。
                pht=bool(args.get("pht", False)))


def build_lafo(args, dev="cuda"):
    """按检查点的 args 建网（cin 与全部开关都从这一处推）。

    ★ 只把**模型侧**的开关喂给 LAFO.__init__：`mode/ss/qchan/film`。
    `ablate` 与 `extra` 是**数据侧**的（前者改输入怎么造，后者由 mode 蕴含），
    它们不属于网络结构；早先图省事直接 `**lafo_flags(args)` 传进去，
    结果是 `TypeError: __init__() got an unexpected keyword argument 'ablate'`——
    好在是硬报错，不是静默错配。
    """
    f = lafo_flags(args)
    return LAFO(cin=lafo_cin(args), base=args["base"], depth=args["depth"],
                mode=f["mode"], ss=f["ss"], qchan=f["qchan"], film=f["film"],
                spanchan=f["spanchan"], noalpha=f["noalpha"],
                poolgate=f["poolgate"]).to(dev)


def build_X(img, msk, D, tr, k, z, al, ablate="none", extra=False,
            qval=1.0, qchan=False, diff=0.0, spanchan=False, dz=0.8,
            growth=False, G=None, bridge=0.0, bridge_mask=0.0,
            curv=0.0, curv_mask_only=False, mask_ap=0.0, pht=None,
            wide=False):
    """构造 LAFO 的输入张量 (C,H,W)。

    **训练与评测必须共用这一个函数** —— 早先 FlowDS.__getitem__ 与
    eval.predict_lafo 各写一份 16 通道构造，任何一处改通道顺序/归一化都会
    造成静默的 train/eval skew（指标看着正常，模型其实在被喂错东西）。

    extra=False → 16 通道（v1/v2 及其变体，保持向后兼容）
    extra=True  → 28 通道（+EXTRA_OFF 各层的输运图像/掩膜/轴向偏移，mode="res_ax"）
    qchan=True  → 再追加 1 个通道：`log2(q)/3`，即**采集各向异性比**。

    ★ 为什么要把 q 喂给算子（而不是让它从输入里自己猜）
    --------------------------------------------------
    q-aug 实验给出的定量事实：同一个无条件算子，在 q=1 上增益 +4.40 dB，
    到 q=8 只剩 +0.28（16/16 例单调塌陷）。而用 q∈{1,2,4,8} 混合训练后，
    q=8 恢复到 +3.17，**代价是 q=1 掉到 +2.49（0/16，p=3e-5）**。
    也就是说：不是数据不够，是**一个算子装不下两个体制**——低 q 时层间变化
    主要是面内输运，高 q 时主要是穿层结构变化，最优映射本质不同，网络只能
    折中。折中点的位置由训练分布决定，所以调权重（过采样 q=1）只是**搬动**
    这个折中，不能消除它。
    把 q 作为条件输入则是让算子变成**一族** Φ_q，网络按 q 取不同的分支——
    折中在结构上消失。而 q 在测试时是**免费已知**的（就是体数据 header 里的
    层距比），所以这不是作弊。
    """
    H, W = img.shape[:2]
    z0, z1 = int(tr[k]), int(tr[k + 1])
    dy, dx = D[k][0], D[k][1]
    ci0, ci1 = img[:, :, z0], img[:, :, z1]
    cm0, cm1 = msk[:, :, z0], msk[:, :, z1]
    zb0 = int(tr[max(k - 1, 0)]); zb1 = int(tr[min(k + 2, len(tr) - 1)])

    # "transport"   = 输运底座退化为线性混合（隔离 SW 输运的净贡献）
    # "transport_noctx" = 在上一条基础上**再把轴向上下文通道清零**（见函数尾），
    #                     用来回答"增益到底来自跨切片机制，还是只是一个 2.5D 卷积网"。
    _ab_tr = ablate in ("transport", "transport_noctx")

    if _ab_tr:
        # diff>0 时这里不是恒等：底座变成"先模糊再线性混合"，即 σ 与 v 解耦、
        # 只留扩散的那一半。diff=0.0 时 `_gauss_np` 原样返回 ⇒ 旧行为逐位不变。
        wi0, wi1, wm0, wm1 = _gauss_np(ci0, diff), _gauss_np(ci1, diff), cm0, cm1
        dy, dx = np.zeros_like(dy), np.zeros_like(dx)

    else:
        # 先模糊后平流 = 平流-扩散的算子分裂形式 S_v∘G_σ（与
        # `axial_interval_test.fit_interval` 里联合族的复合顺序**保持一致**，
        # 否则两处测的不是同一个算子，没法互相印证）。
        gi0, gi1 = _gauss_np(ci0, diff), _gauss_np(ci1, diff)
        wi0 = _warp_np(gi0, al * dy, al * dx)
        wi1 = _warp_np(gi1, -(1 - al) * dy, -(1 - al) * dx)
        wm0 = _warp_np(cm0, al * dy, al * dx)
        wm1 = _warp_np(cm1, -(1 - al) * dy, -(1 - al) * dx)

    # NEXT6/PHT 相位输运：图像两路换成频域相位输运底座（分块 FFT 预计算，
    # 免双线性重采样糊）。掩膜不动（几何不是纹理，相位化造振铃）。
    # pht=(wi0_pht, wi1_pht) 由调用方按 z 从 pht 缓存取出；None ⇒ 旧行为逐位不变。
    if pht is not None and not _ab_tr:
        wi0, wi1 = pht

    # NEXT2/UAT 生灭校正：非平衡输运（WFR）的第二场 G = 区间 log 质量比。
    # 左帧向 z 走 al 步 ⇒ 乘 exp(al·G)；右帧反向走 (1−al) 步 ⇒ 乘 exp(−(1−al)·G)。
    # 质量守恒区 G≈0 ⇒ 逐位退化回守恒底座（无税的构造性来源）。
    # ablate="transport" 下 dy/dx=0 但 G 仍生效 —— 那就是"纯生灭"消融臂（U2）。
    if growth:
        assert G is not None, "growth=True 需要 cache 里的 G 场（wfr_cache）"
        gk = G[k]
        wi0 = wi0 * np.exp(np.clip(al * gk, -2.0, 2.0))
        wi1 = wi1 * np.exp(np.clip(-(1 - al) * gk, -2.0, 2.0))

    # NEXT3/ASB 薛定谔桥：相关微运动下中间层的 MMSE 预测 = 输运插值经
    # G_σ 平滑，σ = r·n·α(1−α)（v1.1 线性式，P0 实测 β≈2 弹道区；r 按域
    # 一个冻结常数，仅训练例标定，存 next3/rates.json）。对 wi0/wi1 两路
    # 分别施加同一 σ —— 高斯模糊与线性混合可交换，两路各 blur σ 再混合
    # ≡ 混合后 blur σ，与 P0 标定口径（blend 后 blur）逐位一致。
    # bridge_mask>0 时掩膜通道同 σ 模糊（B2 对照臂；B0 主臂 mask 不模糊）。
    # 默认 0/0 ⇒ 旧行为逐位不变。不改 cin（改的是已有通道的内容）。
    if bridge > 0:
        sig = bridge * (z1 - z0) * al * (1.0 - al)
        wi0 = _gauss_np(wi0, sig)
        wi1 = _gauss_np(wi1, sig)
        if bridge_mask > 0:
            sigm = bridge_mask * (z1 - z0) * al * (1.0 - al)
            wm0 = _gauss_np(wm0, sigm)
            wm1 = _gauss_np(wm1, sigm)

    # NEXT4/MCF 平均曲率流：每帧按其**输运距离**演化（左帧 Δt=c·(z−z0)，
    # 右帧 Δt=c·(z1−z)）——端点恒等、区间中点演化最长，这是"观测距离"调度
    # 的物理形式（bridge 的 α(1−α) 是不确定度形式，二者同属一类调度但语义不同：
    # 曲率是真实演化，不是置信模糊）。掩膜走 MBO（保边），图像走显式曲率流。
    # curv_mask_only=True（c2 对照臂）：只演化掩膜，隔离几何收益与图像税。
    # 默认 0 ⇒ 旧行为逐位不变。不改 cin（改已有通道内容，同 bridge 模式）。
    if curv > 0:
        dt0 = curv * (z - z0)
        dt1 = curv * (z1 - z)
        wm0 = _mbo_np(wm0, dt0)
        wm1 = _mbo_np(wm1, dt1)
        if not curv_mask_only:
            wi0 = _curv_flow_np(wi0, dt0)
            wi1 = _curv_flow_np(wi1, dt1)

    # NEXT4b 保面积 MBO：只动掩膜两路（图像不动——MCF 对图像的 P0 已证税）。
    # Δt 调度与 curv 同（c·输运距离）。与 curv 互斥使用。
    if mask_ap > 0:
        wm0 = _mbo_ap_np(wm0, mask_ap * (z - z0))
        wm1 = _mbo_ap_np(wm1, mask_ap * (z1 - z))

    def st(a):
        return np.ascontiguousarray(a[None])

    ch = [st(ci0), st(ci1), st(wi0), st(wi1),
          st(cm0), st(cm1), st(wm0), st(wm1),
          st(img[:, :, zb0]), st(img[:, :, zb1]),
          st(msk[:, :, zb0]), st(msk[:, :, zb1]),
          st(dy), st(dx), st(np.sqrt(dy ** 2 + dx ** 2)),
          st(np.full((H, W), al, np.float32))]
    # NEXT14 宽模板：再外一层的 anchor 上下文（tr[k-2], tr[k+3]，越界夹回）。
    # z 曲率的 zb 尸检显示 4 片上下文不够 ⇒ 信息增广轴，只加输入不动底座。
    # 默认 False ⇒ 旧行为逐位不变（cin 由 lafo_cin 同步 +4）。
    if wide:
        zb2a = int(tr[max(k - 2, 0)])
        zb2b = int(tr[min(k + 3, len(tr) - 1)])
        ch += [st(img[:, :, zb2a]), st(img[:, :, zb2b]),
               st(msk[:, :, zb2a]), st(msk[:, :, zb2b])]
    if extra:
        noff = len(tr)
        span = max(z1 - z0, 1)
        cf = ctx_fields(D, k, al, noff)
        for o in EXTRA_OFF:
            if o not in cf:
                # 观测不够（区间靠近体的端点）：图像/掩膜置零，轴向偏移用
                # **哨兵值 99**（不能用 0——0 与"恰好落在目标平面上的层"撞车，
                # 网络无法区分"这一路没有数据"和"这一路就是目标平面本身"）。
                cimg = cmsk = np.zeros((H, W), np.float32)
                off = np.full((H, W), 99.0, np.float32)
            else:
                gy, gx = cf[o]
                if _ab_tr:
                    gy, gx = np.zeros_like(gy), np.zeros_like(gx)
                    cimg = img[:, :, k + o]; cmsk = msk[:, :, k + o]
                else:
                    cimg = _warp_np(img[:, :, k + o], gy, gx)
                    cmsk = _warp_np(msk[:, :, k + o], gy, gx)
                off = np.full((H, W), (tr[k + o] - z) / span, np.float32)
            ch += [st(cimg), st(cmsk), st(off)]
    if growth:
        # G 通道排在 spanchan/qchan 之前（那两个的约定是"永远最后"，见
        # LAFO.__init__ 的 sidx/qidx 推导；lafo_cin 的计数顺序与此一致）。
        ch.append(st(np.asarray(gk, np.float32)))
    if spanchan:
        # ★ **物理跨度条件通道**：log2(s/SPAN_REF_MM)，s = n·Δz 是**毫米**跨度
        # 而不是步数 n —— 逐例 Δz 不同（脾脏 1.6 vs 7.5 差 4.7 倍），同一个 n
        # 在不同数据集上差一个量级，只有 s 才是可跨数据集比较的体制变量。
        #
        # 为什么必须把它喂进去（三条独立证据指向同一个改动）：
        #   ① 实测标度律 |v_n| ∝ n^0.7814、σ_n ∝ n^0.4742 —— 轴向算子的两个
        #      参数**本来就随跨度变**，而模型里它们是学死的常数，表示不出来；
        #   ② ctx_oracle 的实测信息上限：那 4 路轴向上下文通道能提供的增量
        #      随跨度衰减，s≥8mm 后落到 0 附近 —— 算子必须**按跨度给上下文折价**，
        #      现在的模型无条件信任它们，跨域（脾脏）在长跨度上被拖成负增益；
        #   ③ 现在的模型只用 n∈{2,3,5} 训练（见 train.py 的 FlowDS(ns=...)），
        #      却在 n 到 25 上被评测和宣称 —— 跨度行为整个是外推。
        # 这与 qchan 是**同一类修复**（D3 已在本项目验证过）：一个算子装不下
        # 两个体制时，把体制变量作为条件喂进去，折中在结构上消失。且 s 在
        # 测试时免费已知（就是体数据 header 的层距 × 步数），不是作弊。
        # 顺序上放在 qchan **之前**：qchan 的约定是"永远追加在最后"
        # （见 LAFO.__init__ 的 self.qidx = cin-1），插在它后面会打破那条约定。
        # 跨度由 tr 与 dz 现算，不额外传参：tr=range(0,T,n) 时区间宽度恒为 n，
        # 所以 s = (tr[k+1]−tr[k])·dz = n·dz。少一个可能忘传的参数。
        s_mm = (int(tr[k + 1]) - int(tr[k])) * float(dz)
        ch.append(st(np.full((H, W), np.clip(np.log2(max(s_mm, 1e-3) / SPAN_REF_MM),
                                             -8.0, 8.0), np.float32)))
    if qchan:
        # log2(q)/3：q=1→0、q=2→1/3、q=4→2/3、q=8→1，正好把训练时见过的
        # q∈{1,2,4,8} 铺在 [0,1] 上。不直接把 q 送进去是因为量纲——1 与 8 差
        # 8 倍，而网络其他通道都在 O(1)，不归一化的通道会让第一层权重的
        # 初始化尺度失衡，收敛慢且学到的系数难以比较。
        ch.append(st(np.full((H, W), np.log2(max(qval, 1.0)) / 3.0, np.float32)))
    if ablate == "transport_noctx":
        # ★ 只把**轴向上下文**那四路清零（I_{z−1} / I_{z+2} 与它们的掩膜），
        # 其余一切不动：通道数、参数量、训练预算、种子、底座全都与
        # `ablate="transport"`（= 头条模型 res_abl）逐位相同。
        # 于是 "res_abl − transport_noctx" 就是**跨切片机制**的净贡献，
        # 而且没有"小模型 vs 大模型"的容量混淆——这正是论文核心主张
        # （"增益来自轴向机制，不是随便一个二维卷积网"）唯一缺的那个对照。
        # 清零而不是把 cin 从 16 改成 12：改 cin 会同时改掉第一层权重矩阵的形状，
        # 那样比的就成了两个不同的网络。
        for _i in (8, 9, 10, 11):
            ch[_i] = np.zeros_like(ch[_i])   # ch 里此时都是 (1,H,W) 的 numpy
    return torch.from_numpy(np.concatenate(ch, 0))


class FlowDS(torch.utils.data.Dataset):
    """(case, n, 留出切片) 三元组 → 输入张量 / 目标。"""

    def __init__(self, cases, ns=(2, 3, 5), split="train", nc=8,
                 length_per_case=400, seed=0, cache=CACHE, ablate="none",
                 extra=False, qaug=(), qchan=False, diff=0.0, spanchan=False,
                 growth=False, bridge=0.0, bridge_mask=0.0,
                 curv=0.0, curv_mask_only=False, mask_ap=0.0, pht=None,
                 zb=False, wide=False, doms=None):
        """ablate="transport"：把输运底座退化为恒等——输运后的左右帧被换成
        原始帧、位移场通道清零。此时 LAFO.forward 里的 base 恰为线性混合，
        于是该消融恰好隔离出「sliced-Wasserstein 输运底座」的净贡献。"""
        self.cases = cases
        self.ns = ns
        # NEXT15 跨域联合：doms[case]=域名 ⇒ 每例按域解析 raw 目录与
        # flow_cache_msd_{dom} 缓存（此时 cache 参数传 work 根目录），
        # 并按域均衡重采样索引（病例数悬殊时少数域复制补齐）。
        # 缺省 None ⇒ 单域旧行为逐位不变。
        self.doms = dict(doms) if doms else None
        if self.doms:
            cd = {c: (os.path.join(cache, "data_public", f"msd_{self.doms[c]}"),
                      "ct", c.split("_", 1)[1])
                  for c in cases}
            self.store = CaseStore(split, case_dirs=cd)
        else:
            self.store = CaseStore(split)
        self.cache = cache
        self.ablate = ablate
        self.extra = extra      # True: 追加 EXTRA_OFF 各层的输运视图（mode="res_ax"）
        self.diff = float(diff)  # >0: 底座成了平流-扩散 S_v∘G_σ（见 _gauss_np）
        self.qchan = qchan      # True: 追加 q=log2(各向异性比)/3 条件通道
        # True（NEXT2/UAT）：cache 里须有 G 场；输运帧乘生灭校正并追加 G 通道。
        # qaug cache 没有 G，两者不兼容（q 轴是 RCAO 的叙事，UAT 不碰）。
        self.growth = growth
        if growth and qaug:
            raise ValueError("growth 与 qaug 不兼容：qaug cache 无 G 场")
        # True: 追加 log2(s/4mm) 条件通道，s = n·Δz·q 是**毫米**物理跨度。
        # 逐例 Δz 必须现读（MSD 逐例不同），所以按病例缓存，别每步都开 nibabel。
        self.spanchan = spanchan
        # NEXT3/ASB 桥模糊率 r（px/层）；σ=r·n·α(1−α) 在 build_X 内施加。
        # 默认 0 ⇒ 旧行为逐位不变。与 growth 正交（ASB 训练 growth=False）。
        self.bridge = float(bridge)
        self.bridge_mask = float(bridge_mask)
        # NEXT4/MCF 曲率率 c（1/层）：Δt=c·输运距离，在 build_X 内施加。
        # 默认 0 ⇒ 旧行为逐位不变。
        self.curv = float(curv)
        self.curv_mask_only = bool(curv_mask_only)
        # NEXT4b 保面积 MBO 率（掩膜专用；与 curv 互斥）。默认 0 逐位不变。
        self.mask_ap = float(mask_ap)
        # NEXT6/PHT：图像两路读相位输运缓存。与 qaug 不兼容（缓存只在 q=1 造）。
        self.pht = bool(pht)
        if self.pht and qaug:
            raise ValueError("pht 与 qaug 不兼容：pht 缓存只在 q=1 生成")
        self.pht_dc = {}
        self._dzc = {}
        # NEXT10 z 向弯曲能监督：True 时 __getitem__ 追加 (Yp, Ym, meta)。
        # 默认 False ⇒ 返回 (X, Y) 二元组，旧行为逐位不变。
        self.zb = bool(zb)
        # NEXT14 宽模板：透传给 build_X（默认 False 逐位不变）
        self.wide = bool(wide)
        # qaug：训练时随机把体积沿 z 加厚 q 倍。索引因此变成三元组——
        # 必须进 index 而不能在 __getitem__ 里现掷骰子：加厚会改变 T，
        # 而 CaseBatchSampler 靠"同一 index 项 ⇒ 同一形状"来保证一个 batch
        # 能 stack。现掷骰子会让同批样本的 z 长度不一致，直接崩。
        self.qaug = tuple(qaug)
        self.dc = {}
        self.rng = np.random.RandomState(seed)
        self.index = ([(c, n, q) for c in cases for n in ns for q in self.qaug]
                      if self.qaug else [(c, n) for c in cases for n in ns])
        # 短病例 × 大 q × 大 n 的组合在 cache 生成端被跳过（加厚后 T'≤n 无区间可
        # 求位移）。索引端必须同步剔除，否则训练中随机采到该组合会
        # FileNotFoundError。判定口径与生成器逐位一致：文件存在即合法
        # （q=1 走常规 cache，q>1 走 QAUG_CACHE）。无 qaug 的老训练所有文件
        # 都在，过滤是恒等操作，不改变历史口径。
        # 文件存在还不够：常规 cache 生成器（prep_flow.py）对 T≤n 的
        # 短病例不 skip，会存 tr=[0] 的退化文件，取位移区间时
        # randint(len(tr)-1)=randint(0) 必崩。qaug 生成器 skip 这类
        # 病例，所以合法口径统一为：文件存在且 len(tr)>=2。
        # ★ 无 qaug 时同样要过滤（A4 消融肺 f0 在 n=13 采到 000037/000057
        #   的 tr=[0] 退化文件夜崩的教训）；无 qaug 的老训练所有文件都在
        #   且 tr 非退化，过滤是恒等操作，不改变历史口径。
        def _ok(c, n, q):
            fp = self._cfp(c, n, q)
            if not os.path.exists(fp):
                return False
            return len(np.load(fp)["tr"]) >= 2
        n0 = len(self.index)
        if self.qaug:
            self.index = [(c, n, q) for c, n, q in self.index if _ok(c, n, q)]
        else:
            self.index = [(c, n) for c, n in self.index if _ok(c, n, 1)]
        if len(self.index) < n0:
            print(f"[FlowDS] 短病例组合剔除 {n0 - len(self.index)}/{n0}"
                  f"（T'≤n 无区间，与生成器 skip 口径一致）", flush=True)
        # NEXT15 均衡：doms 模式下把每个域的索引条目复制到
        # round(最大域条目数/本域条目数) 倍，三域采样量拉平
        # （胰 218 例 vs 脾 26 例，自然池化会让脾≈9% 的梯度份额）。
        if self.doms:
            from collections import Counter
            cnt = Counter(self.doms[ent[0]] for ent in self.index)
            mx = max(cnt.values())
            bal = []
            for ent in self.index:
                m = max(1, int(round(mx / cnt[self.doms[ent[0]]])))
                bal.extend([ent] * m)
            print(f"[FlowDS] 跨域均衡重采样: "
                  f"{dict(cnt)} → 倍数后 {len(bal)} 条目", flush=True)
            self.index = bal
        # 采样器需要按 (case, n) 分块（块内尺寸一致），所以必须把块长存下来。
        self.length_per_case = length_per_case
        self.length = len(self.index) * length_per_case

    def _cfp(self, c, n, q=1):
        """(case, n, q) → 位移缓存路径。doms 模式下按域分流到
        flow_cache_msd_{dom} 子目录（此时 self.cache 是 work 根）。"""
        if q != 1:
            return os.path.join(QAUG_CACHE, f"{c}_q{q}_n{n}.npz")
        if self.doms:
            return os.path.join(self.cache,
                                f"flow_cache_msd_{self.doms[c]}",
                                f"{c.split('_', 1)[1]}_n{n}.npz")
        return os.path.join(self.cache, f"{c}_n{n}.npz")

    def _d(self, c, n, q=1):
        k = (c, n, q)
        if k not in self.dc:
            z = np.load(self._cfp(c, n, q))
            if self.growth:
                assert "G" in z.files, f"{c}_n{n} 缺 G 场（growth=True 需要 wfr_cache）"
                self.dc[k] = (z["D"], z["tr"], z["G"])
            else:
                self.dc[k] = (z["D"], z["tr"], None)
        return self.dc[k]

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        # 每个 (case, n) **连续**占 length_per_case 个下标。
        # 早先用 i % len(index)（交错轮转），原数据集画布恒为 81x118 所以看不出问题；
        # 换到 MSD 后各例尺寸不同，同 batch 混例会直接 stack 失败——而且即使不失败，
        # 交错也让"同例成批"的采样器无从下手。
        ent = self.index[i // self.length_per_case]
        c, n = ent[0], ent[1]
        q = ent[2] if len(ent) > 2 else 1
        img, msk = self.store.get(c)
        if q != 1:
            img, msk = block_reduce_z(img, q), block_reduce_z(msk, q)
        H, W, T = img.shape
        D, tr, G = self._d(c, n, q)
        k = self.rng.randint(len(tr) - 1)
        z0, z1 = int(tr[k]), int(tr[k + 1])
        # 留出切片：z0 < z < z1 中随机取一个
        cand = [z for z in range(z0 + 1, z1)]
        if not cand:
            cand = [z0 + 1]
        zt = cand[self.rng.randint(len(cand))]
        al = (zt - z0) / max(z1 - z0, 1)

        def st(a):                                    # (H,W) → (1,H,W) torch

            return torch.from_numpy(np.ascontiguousarray(a[None]))

        # 跨度通道的 dz：qaug 加厚 q 倍后层距也变成 q 倍，所以乘 q。
        # 这里 store.split 而不是写死 "train"——FlowDS 也用于留出集。
        if self.spanchan:
            if c not in self._dzc:
                from tb_common import load_spacing
                self._dzc[c] = float(load_spacing(c, self.store.split)[2])
            dzc = self._dzc[c] * q
        else:
            dzc = 0.8
        pw = None
        if self.pht:
            pk = (c, n)
            if pk not in self.pht_dc:
                fp = os.path.join(PHT_CACHE, f"{c}_n{n}.npz")
                assert os.path.exists(fp), f"pht 缓存缺失: {fp}"
                z2 = np.load(fp)
                # 防张冠李戴：缓存带 tag 且调用方设了 LAFO_WI_TAG 时必须一致
                # （pht/bfecc 共用本钩，目录取错 = 静默 skew）。
                _wt = os.environ.get("LAFO_WI_TAG")
                if _wt and "tag" in z2.files:
                    assert str(z2["tag"]) == _wt, \
                        f"wi 缓存 tag 不符: {fp} 是 {z2['tag']}，要求 {_wt}"
                self.pht_dc[pk] = (z2["wi0"], z2["wi1"])
            pw = (self.pht_dc[pk][0][zt], self.pht_dc[pk][1][zt])
        X = build_X(img, msk, D, tr, k, zt, al, ablate=self.ablate,
                    extra=self.extra, qval=q, qchan=self.qchan, diff=self.diff,
                    spanchan=self.spanchan, dz=dzc, growth=self.growth, G=G,
                    bridge=self.bridge, bridge_mask=self.bridge_mask,
                    curv=self.curv, curv_mask_only=self.curv_mask_only,
                    mask_ap=self.mask_ap, pht=pw, wide=self.wide)
        Y = torch.cat([st(img[:, :, zt]), st(msk[:, :, zt])], 0)
        if not self.zb:
            return X, Y
        # NEXT10：z 向二阶差分（弯曲能）监督。邻层真值 Y(zt±1) + α 元数据。
        # zt±1 必落在 [z0, z1]（zt 是 inner 切片）；落在端点时用 anchor 真值
        # 顶替网络预测（ap/am 标记），因为端点应精确恒等、不该吃网络误差。
        # transport 消融下邻层输入与 X 只差 α 通道（见 train.py zb 损失块），
        # 这里不必另建 Xp/Xm。
        zp, zm = zt + 1, zt - 1
        Yp = torch.cat([st(img[:, :, zp]), st(msk[:, :, zp])], 0)
        Ym = torch.cat([st(img[:, :, zm]), st(msk[:, :, zm])], 0)
        span = max(z1 - z0, 1)
        meta = torch.tensor([(zp - z0) / span, (zm - z0) / span,
                             float(zp == z1), float(zm == z0)])
        return X, Y, Yp, Ym, meta


# --------------------------------------------------------------------------
# 模型
# --------------------------------------------------------------------------
def conv(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, padding_mode="reflect"),
                         nn.GroupNorm(min(8, o), o), nn.SiLU(inplace=True))


class UNet(nn.Module):
    """film=True：每个编码/解码块后用 FiLM 对条件标量 q 做**逐通道仿射调制**
        x ← γ(q)⊙x + β(q)。

    ★ 为什么要 FiLM 而不是继续用输入通道
    ------------------------------------
    `qchan=True` 把 q 作为**空间常数**通道喂进第一层。常数过 conv 得每通道常数、
    过 GroupNorm 被减掉均值、过 SiLU 只改变每通道的工作点 —— 它能提供的自由度
    基本上是"给每张特征图加一个可学标量"，**无法按空间图样调制**。而 q 改变的
    恰恰是图样（层间位移的幅度、以及输运底座在不同 q 下的失效模式）。
    实测也印证：`qcond` 相对 `qaug`（**完全无条件**、只做增广）只多出
    +0.008 dB @ q=1、+0.19 @ q=8，均值 +0.10 —— 条件通路几乎没有表达力。
    FiLM 是这条解释的直接检验：**若 FiLM 也不能把 q=1 的 −1.9 dB 赚回来，
    那结论就从"条件通路没表达力"升级为"任何条件化都不能消除这个权衡，
    收益全部来自训练分布覆盖"** —— 后者才是能写进论文的强陈述。

    γ/β 的最后一层零初始化 ⇒ 初始时 γ≡1、β≡0，模型**逐位退化**为标准 UNet，
    不从更差的起点出发（否则会把"FiLM 没用"和"FiLM 拖慢了优化"混在一起）。
    """

    def __init__(self, cin, cout=2, base=32, depth=3, film=False, qdim=1):
        super().__init__()
        self.depth = depth
        self.film = film
        ch = [base * (2 ** min(i, 2)) for i in range(depth)]
        self.enc = nn.ModuleList(); prev = cin
        for c in ch:
            self.enc.append(nn.Sequential(conv(prev, c), conv(c, c)))
            prev = c
        self.dec = nn.ModuleList()
        for i in range(depth - 1, 0, -1):
            self.dec.append(nn.Sequential(conv(ch[i] + ch[i - 1], ch[i - 1]),
                                          conv(ch[i - 1], ch[i - 1])))
        self.out = nn.Conv2d(ch[0], cout, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        if film:
            # 每个 enc 块 + 每个 dec 块各一组 (γ,β)。1→16→32 的小 MLP 足够：
            # q 是**标量**，条件函数本身就是一维的，堆深了只是徒增参数。
            # ★ 每个块一个 head，宽度 2*C_i 各不相等（ch = [32,64,64]，各块输出
            # 通道数是 32/64/64/64/32）—— 早先用一个定宽 Linear 再 view 成
            # [B,nblk,2,C]，块宽不齐时直接抛 "shape '[2,5,2,64]' is invalid"。
            self.film_mlp = nn.Sequential(
                nn.Linear(qdim, 16), nn.SiLU(inplace=True), nn.Linear(16, 32),
                nn.SiLU(inplace=True))
            widths = list(ch) + [ch[depth - 2 - j] for j in range(depth - 1)]
            self.film_head = nn.ModuleList([nn.Linear(32, 2 * c) for c in widths])
            for h_ in self.film_head:
                nn.init.zeros_(h_.weight); nn.init.zeros_(h_.bias)
            self._film_ch = widths

    def _coefs(self, q, i):
        """第 i 个块的 (γ, β)，形状 (B,C,1,1)。"""
        if q.dim() == 1:
            q = q[:, None]
        C = self._film_ch[i]
        h = self.film_head[i](self.film_mlp(q))
        g, b = h[:, :C], h[:, C:]
        return 1.0 + g[..., None, None], b[..., None, None]

    def forward(self, x, q=None):
        ndec = len(self.dec)
        sk = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if self.film:
                g, b = self._coefs(q, i)
                x = g * x + b
            sk.append(x)
            if i < self.depth - 1:
                x = F.avg_pool2d(x, 2)
        for j, d in enumerate(self.dec):
            u = F.interpolate(x, size=sk[-2 - j].shape[-2:], mode="nearest")
            x = d(torch.cat([u, sk[-2 - j]], 1))
            if self.film:
                # dec[j] 的输出通道 = ch[depth-2-j]（写成显式下标，不要依赖上面
                # for 循环泄漏出来的 i —— 那种写法能跑对，但改 depth 时会静默错位）
                g, b = self._coefs(q, len(self.enc) + j)
                x = g * x + b
        return self.out(x)


def _warp_torch(u, dy, dx):
    """可微双线性平移：输出(y,x) = u(y-dy, x-dx)，与 `_warp_np` 同约定。
    dy/dx 单位是像素，正 = 内容向 +y/+x 移动。"""
    B, _, H, W = u.shape
    if dy.dim() == 4:                      # (B,1,H,W) → (B,H,W)，避免广播出多余通道维
        dy, dx = dy[:, 0], dx[:, 0]
    gy, gx = torch.meshgrid(
        torch.arange(H, device=u.device, dtype=u.dtype),
        torch.arange(W, device=u.device, dtype=u.dtype), indexing="ij")
    ny = 2 * (gy - dy) / max(H - 1, 1) - 1
    nx = 2 * (gx - dx) / max(W - 1, 1) - 1
    grid = torch.stack([nx, ny], -1)       # (B,H,W,2)
    return F.grid_sample(u, grid, align_corners=True, padding_mode="border")


def _ss_exp(vy, vx, tau, s):
    """scaling-and-squaring：把**稳态**速度场 v 积成 t=tau 时的位移场 exp(tau*v)。

    稳态速度场的真实流是李群指数 exp(tau v)，它满足一参数群律
        exp((s+t)v) = exp(sv) ∘ exp(tv)。
    一次线性 warp（`vy*tau`）只是它的一阶 Euler 近似 Id + tau*v ——
    在区间大跨度时（n=5 一个区间跨 4 帧、位移可达十来个像素）群律被破坏，
    "整条帧族是 Diff 群的一条测地线"这一命题就不再成立。
    这里用 Arsigny 的平方算法：基步 dt=tau/2^s 先 Euler 一次，再 s 次复合自乘，
    截断误差 O(2^-s)。复合 d∘d 的公式是 d_2(x) = d(x) + d(x + d(x))：
    把位移场当作要被自身的逆流搬移的场，即 _warp_torch(d, -d)。
    s=0 时精确退化为原先的单次线性 warp。
    """
    if s <= 0:
        return vy * tau, vx * tau
    ay = vy * (tau * (2.0 ** -s))
    ax = vx * (tau * (2.0 ** -s))
    for _ in range(s):
        wy = _warp_torch(ay, -ay, -ax)      # d(x + d(x))，必须用旧场，故先算后改
        wx = _warp_torch(ax, -ay, -ax)
        ay = ay + wy
        ax = ax + wx
    return ay, ax


class LAFO(nn.Module):
    """轴向流算子。`mode` 决定物理约束的强弱：

    res      : 基线(SW 输运混合) + 学习残差 —— 物理只作**输入**（v1）
    gres     : NEXT8/GateRes —— res 的空间门控版：网络输出 4 通道
               [残差(2), 门 logit(2)]，输出 = base + sigmoid(g)⊙r。
               把 res 的全局标量 λ 升级为逐体素可学习门 g(x)：
               不确定处门自动收缩退回底座（零初始化 ⇒ 初始 g≡0.5、r≡0，
               输出逐位 = 底座，与 res 同一无税起点）。
    flow     : 网络只输出速度场 v，整条帧族由**单一稳态流**积出，无残差，
               但用单步 Euler 线性 warp 积分（v2）
    flow_exp : 同上，但用 **李群指数 exp(αv)** 精确积分（scaling-and-squaring）——
               于是整条帧族严格是 Diff 群上一条一参数子群轨道，即 BB 测地线
    flow_res : 单一稳态流 + 残差 —— 折中

    flow/flow_exp 的关键：把 α 通道置为中值再送进网络，使 v **与 α 无关**。
    否则网络可以对每个 α 各出一个速度场，约束就名存实亡了。
    端点一致性由构造保证：α=0 时位移场为 0，warp 成恒等；α=1 亦然。
    """

    def __init__(self, cin=16, base=32, depth=3, mode="res", ss=4,
                 qchan=False, film=False, spanchan=False,
                 noalpha=False, poolgate=False):
        super().__init__()
        self.mode = mode
        self.ss = ss
        self.noalpha = bool(noalpha)
        self.poolgate = bool(poolgate)
        if self.poolgate and mode != "gres":
            raise ValueError("poolgate=True 仅适用于 mode=gres")
        # res_ax 与 res 共用"输运底 + 残差"的骨架，只是输入多带 12 个通道
        # （EXTRA_OFF 各层的输运图像/掩膜/轴向偏移）。通道布局的前 16 个与
        # res 逐位相同，所以 LAFO.forward 的 baseline 分支可以完全共用。
        if mode == "res_ax" and cin == 16:
            cin = 16 + 3 * len(EXTRA_OFF)
        # q 条件通道**永远是被追加的最后一个通道**（见 build_X 的 qchan 分支），
        # 所以下标可以由 cin 唯一确定，不需要再传一个"它在第几路"的参数。
        self.qidx = cin - 1 if qchan else None
        # span 通道在 build_X 里排在 q 通道**之前**（spanchan 分支注释：
        # "顺序上放在 qchan 之前"），所以 spanchan+qchan 时 sidx=cin-2，
        # 仅 spanchan 时 sidx=cin-1（它自己就是最后一个）。
        self.sidx = (cin - 2 if qchan else cin - 1) if spanchan else None
        # FiLM 的条件是体制向量 (s, q)，维数 = 激活的条件通道数。
        # 没有条件通道就没得调制。这里的断言是必须的：
        # film=True 而没有条件通道时 qidx/sidx 都为 None，forward 里若静默跳过
        # FiLM，θ 里那部分参数收不到任何梯度，训练"跑通"了却什么也没发生。
        cdim = int(bool(qchan)) + int(bool(spanchan))
        if film and cdim == 0:
            raise ValueError("film=True 需要 qchan 或 spanchan（FiLM 的条件通道）")
        self.film = film
        # 残差强度（诊断用；1.0 = 训练时的行为，逐位不变）。见 forward 里的说明。
        self.lam = 1.0
        # dflow（NEXT4c）：网络输出速度场**校正** Δv（2 通道），cout=2；
        # dflow_res 追加 2 通道强度/掩膜残差，cout=4（与 flow_res 同结构）。
        self.net = UNet(cin, 2 if mode in ("res", "res_ax", "dflow") else 4,
                        base, depth, film=film, qdim=max(cdim, 1))

    def _cond(self, X):
        """体制条件向量，形状 (B, cdim)，列序固定 (s, q)。

        条件通道都是**空间常数**（build_X 用 np.full 填的），所以对空间维取均值
        是精确的、不是近似。取均值而不是 X[:, idx, 0, 0]：后者依赖"第 (0,0)
        个像素"这个位置假设，一旦以后引入逐像素条件就会静默取错。"""
        cols = [i for i in (self.sidx, self.qidx) if i is not None]
        if not cols:
            return None
        return torch.stack([X[:, i].mean(dim=(1, 2)) for i in cols], dim=1)

    def forward(self, X, gate_control=None):
        al = X[:, 15:16]
        Xn = X
        if self.noalpha and self.mode in ("res", "res_ax", "gres"):
            # 只消融网络条件，不改变底座。底座始终从原 X 的真实 α 计算。
            Xn = X.clone()
            Xn[:, 15:16] = 0
        if self.mode in ("res", "res_ax"):
            # 基线：左右输运帧按 α 混合（通道 2,3 = 输运后图像；6,7 = 输运后掩膜）
            b_img = (1 - al) * X[:, 2:3] + al * X[:, 3:4]
            b_msk = (1 - al) * X[:, 6:7] + al * X[:, 7:8]
            base = torch.cat([b_img, b_msk], 1)
            # self.lam：**残差强度**，只为诊断扫描而设，默认 1.0 ⇒ 与旧行为逐位相同
            # （乘 1.0 在浮点上是恒等）。λ=0 时输出恰为线性混合底座，于是
            # "λ 扫描"把 `linear`(0) 与现役模型(1) 连成一条连续曲线，
            # 用来回答"跨域时学出来的残差是**部分有害**还是纯有害"。
            return base + self.lam * self.net(Xn, self._cond(X))

        if self.mode == "gres":
            # NEXT8/GateRes：Î = base + g(x)⊙R(x)，g=sigmoid(logit)∈(0,1) 逐体素。
            # 与 res 分支唯一的结构差别 = net 多出的两个门 logit 通道；
            # self.lam 仍可乘在门外做全局诊断扫描（λ 梯协议原样适用）。
            b_img = (1 - al) * X[:, 2:3] + al * X[:, 3:4]
            b_msk = (1 - al) * X[:, 6:7] + al * X[:, 7:8]
            base = torch.cat([b_img, b_msk], 1)
            out = self.net(Xn, self._cond(X))
            if self.poolgate:
                g = torch.sigmoid(out[:, 2:4].mean(dim=(2, 3), keepdim=True))
            else:
                g = torch.sigmoid(out[:, 2:4])
            if gate_control is not None:
                if gate_control == "mean":
                    g = g.mean(dim=(2, 3), keepdim=True)
                elif gate_control == "half":
                    g = torch.full_like(g, 0.5)
                elif gate_control == "one":
                    g = torch.ones_like(g)
                elif gate_control == "shuffle":
                    # 固定的空间置换：保留门的边缘分布，破坏门与残差/解剖位置的对齐。
                    # 不消耗全局 RNG；同一画布尺寸在每次前向中使用同一置换。
                    B, C, H, W = g.shape
                    gen = torch.Generator(device="cpu").manual_seed(0)
                    perm = torch.randperm(H * W, generator=gen).to(g.device)
                    g = g.reshape(B, C, H * W)[:, :, perm].reshape(B, C, H, W)
                else:
                    raise ValueError(f"未知 gate_control={gate_control}")
            return base + self.lam * g * out[:, :2]

        if self.mode in ("dflow", "dflow_res"):
            # NEXT4c 学习速度场校正：D′ = D_SW + Δv_θ，输出 = 校正位移的输运混合。
            # 生成元仍是 ∂z u + v·∇u = 0，只是 v 从纯 SW 变成 SW+学习校正——
            # 网络**只能搬质量、不能合成纹理**（输出像素全部来自观测帧），
            # 正对 E36 的诊断：几何亏损载体是质心/位置而非边界粗糙度。
            # Δv 与 α 无关（同 flow 的论证：α 通道置中值再进网，否则约束名存实亡）。
            # UNet 输出层零初始化 ⇒ 未训练时 Δv≡0、输出逐位 = 现役底座（无税起点）。
            # 端点一致由构造保证：α=0/1 时位移为 0，warp 成恒等。
            Xv = X.clone()
            Xv[:, 15] = 0.5
            o = self.net(Xv, self._cond(X))
            ddy = o[:, 0:1] + X[:, 12:13]      # 通道 12/13 = SW 位移 D（14 是 |D|）
            ddx = o[:, 1:2] + X[:, 13:14]
            w0i = _warp_torch(X[:, 0:1], al * ddy, al * ddx)
            w1i = _warp_torch(X[:, 1:2], -(1 - al) * ddy, -(1 - al) * ddx)
            w0m = _warp_torch(X[:, 4:5], al * ddy, al * ddx)
            w1m = _warp_torch(X[:, 5:6], -(1 - al) * ddy, -(1 - al) * ddx)
            P = torch.cat([(1 - al) * w0i + al * w1i,
                           (1 - al) * w0m + al * w1m], 1)
            if self.mode == "dflow_res":
                P = P + o[:, 2:4]
            return P

        # 把 α 通道置为中值，使 v 与 α 无关（否则网络可以对每个 α 各出一个
        # 速度场，约束就名存实亡）。用 clone+赋值而不是 torch.cat 拼接前缀——
        # 拼接写法把"α 在第 15 通道"这个位置假设焊死在了 forward 里，一加
        # q 条件通道（cin 16→17）就会静默丢掉最后一路、且形状不匹配才报错。
        Xv = X.clone()
        Xv[:, 15] = 0.5
        o = self.net(Xv, self._cond(X))
        vy, vx = o[:, 0:1], o[:, 1:2]
        if self.mode == "flow_exp":
            # 左帧沿 +v 走 α、右帧沿 -v 走 (1-α)；两者都走**指数**而非 Euler 步
            dy0, dx0 = _ss_exp(vy, vx, al, self.ss)
            dy1, dx1 = _ss_exp(vy, vx, -(1 - al), self.ss)
        else:
            dy0, dx0 = al * vy, al * vx
            dy1, dx1 = -(1 - al) * vy, -(1 - al) * vx
        # 稳态流：同一个 v 同时把左帧推 α、把右帧拉回 (1-α)
        w0i = _warp_torch(X[:, 0:1], dy0, dx0)
        w1i = _warp_torch(X[:, 1:2], dy1, dx1)
        w0m = _warp_torch(X[:, 4:5], dy0, dx0)
        w1m = _warp_torch(X[:, 5:6], dy1, dx1)
        P = torch.cat([(1 - al) * w0i + al * w1i, (1 - al) * w0m + al * w1m], 1)
        if self.mode == "flow_res":
            P = P + o[:, 2:4]
        return P


# --------------------------------------------------------------------------
# 损失
# --------------------------------------------------------------------------
def ssim_loss(a, b, win=7, C1=0.01 ** 2, C2=0.03 ** 2, weight=None):
    mu_a = F.avg_pool2d(a, win, 1, win // 2)
    mu_b = F.avg_pool2d(b, win, 1, win // 2)
    va = F.avg_pool2d(a * a, win, 1, win // 2) - mu_a ** 2
    vb = F.avg_pool2d(b * b, win, 1, win // 2) - mu_b ** 2
    vab = F.avg_pool2d(a * b, win, 1, win // 2) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * vab + C2)) / \
        ((mu_a ** 2 + mu_b ** 2 + C1) * (va + vb + C2))
    if weight is None:
        return 1 - s.mean()
    # 器官区域加权 SSIM（Phase 2 候选）：weight 与 s 同形状 (B,1,H,W)。
    # 逐样本归一化，空掩膜样本不参与（否则会被 0/eps 静默放大）。
    w = weight.expand_as(s) if weight.shape != s.shape else weight
    den = w.sum(dim=(1, 2, 3))
    num = (s * w).sum(dim=(1, 2, 3))
    sel = den > 1.0
    if not bool(sel.any()):
        return torch.zeros((), device=s.device, dtype=s.dtype)
    return 1 - (num[sel] / den[sel]).mean()


def tv3d(pred_slices_stack):
    """co-area 意义下的周长正则：相邻切片间 + 面内的 TV。"""
    l1 = (pred_slices_stack[..., 1:] - pred_slices_stack[..., :-1]).abs().mean()
    l2 = (pred_slices_stack[..., 1:, :] - pred_slices_stack[..., :-1, :]).abs().mean()
    l3 = (pred_slices_stack[..., :, 1:] - pred_slices_stack[..., :, :-1]).abs().mean()
    return l1 + l2 + l3
