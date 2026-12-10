"""Train the RATEX residual model or an explicitly selected historical control.

Deployed RATEX recipe: mode=res, ablate=transport, n=2,3,5.
Example:
  python train.py --iters 20000 --bs 32 --gpu 0 --ablate transport --tag ratex
"""
import os, sys, time, json, argparse, random
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fm import FlowDS, build_lafo, ssim_loss, CACHE

def _train_cases():
    """训练病例列表：优先 LAFO_TRAIN_CASES，否则从数据目录自动发现。
    原数据集是 case000000–000064（65 例），自动发现结果与之完全一致，
    所以默认路径下行为不变；换公开数据集时无需改代码。"""
    env = os.environ.get("LAFO_TRAIN_CASES", "").strip()
    if env:
        return env.split(",")
    from tb_common import RAW, DEFAULT_MODALITY
    d = os.path.join(RAW, "train", f"{DEFAULT_MODALITY}_images")
    if not os.path.isdir(d):
        return [f"{i:06d}" for i in range(65)]
    return sorted(f[len("case"):-len(".nii.gz")]
                  for f in os.listdir(d) if f.endswith(".nii.gz"))


TRAIN_CASES = _train_cases()


class CaseBatchSampler(torch.utils.data.Sampler):
    """每个 batch 只从一个 (case, n) 块内取样，块间随机打乱。

    FlowDS 的索引排布是"每个 (case, n) 连续占 length_per_case 个下标"，
    所以只需在块内切片就能保证同批同尺寸。块内剩余不足一个 batch 的尾巴丢掉
    （与原来 drop_last=True 的语义一致）。
    """

    def __init__(self, ds, bs, seed=0):
        self.bs = bs
        self.blocks = [list(range(i * ds.length_per_case, (i + 1) * ds.length_per_case))
                       for i in range(len(ds.index))]
        self.rng = np.random.RandomState(seed)

    def __iter__(self):
        batches = []
        for b in self.blocks:
            for j in range(0, len(b) - self.bs + 1, self.bs):
                batches.append(b[j:j + self.bs])
        order = self.rng.permutation(len(batches))
        for i in order:
            yield batches[i]

    def __len__(self):
        return sum(len(b) // self.bs for b in self.blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--lambda_mask", type=float, default=1.0)
    ap.add_argument("--lambda_ssim", type=float, default=0.3)
    ap.add_argument("--lambda_dice", type=float, default=1.0)
    ap.add_argument("--lambda_centroid", type=float, default=0.0,
                    help="逐切片 2D 软质心 L1（按画布宽高归一化）。默认 0 = 与旧训练逐位相同。"
                         "E36：几何误差与逐层质心错位相关 0.82，故显式惩罚质心漂移。")
    ap.add_argument("--lambda_area", type=float, default=0.0,
                    help="逐切片面积相对 L1。默认 0 = 与旧训练逐位相同。"
                         "E36：体积比与 CD 的相关为负，面积校准是几何亏损的第二候选载体。")
    ap.add_argument("--lambda_org", type=float, default=0.0,
                    help="器官区域加权的图像 L1 权重。默认 0 = 与旧训练逐位相同。"
                         "动机（E38/Phase 2）：公开数据上单模型丢的是**器官口径**"
                         "（肺器官 PSNR/SSIM 输 pchip、胰器官 PSNR 输 flow），"
                         "而现有图像损失是全帧平均。权重取训练目标的掩膜（仅监督用）。")
    ap.add_argument("--lambda_ssim_org", type=float, default=0.0,
                    help="器官区域加权 SSIM 损失的权重（E38 实测卡点是器官 SSIM）。"
                         "默认 0 = 旧训练逐位不变。")
    ap.add_argument("--org_weight", default="mask", choices=["mask", "bbox"],
                    help="器官加权的区域：mask=掩膜像素（E39）；bbox=逐层器官包围盒"
                         "（E39b，与评测 score_frames_ex 的器官口径一致，含边界外 2px/"
                         "内 3px）。默认 mask。")
    ap.add_argument("--lambda_org_rmse", type=float, default=0.0,
                    help="器官区域加权 RMSE 损失的权重（E41）。PSNR 是 RMSE 的单调"
                         "函数 ⇒ 这是 PSNR 的精确代理，且量纲与 L1 可比（0.01~0.1）。"
                         "默认 0 = 旧训练逐位不变。")
    ap.add_argument("--lambda_sg", type=float, default=0.0,
                    help="半群一致性损失权重（NEXT9/论文3）。算子复合律 "
                         "Φ_α(a→b) ≈ Φ_γ(Φ_{α/2}(a→b)→b)，mid detach。"
                         "线性底座精确满足复合律 ⇒ 只约束学习残差。"
                         "默认 0 = 旧训练逐位不变。")
    ap.add_argument("--wide", action="store_true",
                    help="NEXT14 宽模板：build_X 追加 tr[k-2]/tr[k+3] 的 img/msk 共 4 通道（cin 16->20）")
    ap.add_argument("--lambda_zb", type=float, default=0.0,
                    help="z 向弯曲能匹配权重（NEXT10/论文3）："
                         "L += λ‖Δ²_z P − Δ²_z Y‖²，Δ² 为沿 z 的二阶差分"
                         "（邻层 z±1 预测，邻层落端点时以 anchor 真值顶替）。"
                         "物理 = 样条/弯梁最小弯曲能先验（pchip 优势的数学身份）。"
                         "默认 0 = 旧训练逐位不变。")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--mode", default="res",
                    choices=["res", "res_ax", "flow", "flow_exp", "flow_res",
                             "dflow", "dflow_res", "gres"],
                    help="res=v1(物理作输入)  flow=v2(单一稳态流硬约束, Euler 一步积分)  "
                         "flow_exp=同上但用李群指数 exp(αv) 精确积分(scaling-and-squaring)  "
                         "flow_res=流+残差  "
                         "res_ax=res + 沿流复合搬运的多个观测层（轴向上下文，cin=28）  "
                         "dflow=NEXT4c(学习速度场校正 Δv，纯搬运不可合成)  "
                         "dflow_res=同上+强度/掩膜残差")
    ap.add_argument("--ss", type=int, default=4,
                    help="scaling-and-squaring 的平方次数；0 等价于 flow 的单步 Euler。误差 O(2^-ss)")
    ap.add_argument("--qchan", action="store_true",
                    help="把采集各向异性比 q 作为条件通道喂给算子（算子是 Φ_q 一族）")
    ap.add_argument("--noalpha", action="store_true",
                    help="RATEX 消融：线性底座仍使用真实 α，只把残差网络的 α 输入通道置零")
    ap.add_argument("--poolgate", action="store_true",
                    help="GateRes 对照：门 logits 先作空间均值池化再过 sigmoid，得到每样本空间恒定门")
    ap.add_argument("--spanchan", action="store_true",
                    help="把**物理跨度** s=n·Δz(mm) 作为条件通道 log2(s/4mm) 喂给算子"
                         "（算子是 Φ_s 一族）。三条依据：① 实测 |v|∝n^0.781、σ∝n^0.474，"
                         "算子参数本来就随跨度变，现在被学成常数表示不出来；"
                         "② 轴向上下文的信息上限随跨度衰减到 0（s≥8mm），算子必须按跨度"
                         "给上下文折价，否则跨域长跨度被拖成负增益；③ 现在的模型只用"
                         "n∈{2,3,5} 训练却在 n≤25 上被评测——跨度行为整个是外推。"
                         "配合 --ns 放宽训练跨度网格才有效（只加通道不放宽网格 = 该通道"
                         "在训练里几乎恒定，学不到东西）。")
    ap.add_argument("--growth", action="store_true",
                    help="NEXT2/UAT：非平衡输运生灭场。cache 里须有 G（log 质量比场）；"
                         "输运帧乘 exp(±αG) 生灭校正，并追加 G 通道。与 qaug 不兼容。")
    ap.add_argument("--bridge", type=float, default=0.0,
                    help="NEXT3/ASB：薛定谔桥模糊率 r（px/层），σ=r·n·α(1−α) "
                         "在 build_X 内对 wi0/wi1 施加。0 = 关闭（旧行为逐位不变）。"
                         "r 按域冻结，取自 next3/rates.json（仅训练例标定）。")
    ap.add_argument("--bridge_mask", type=float, default=0.0,
                    help="NEXT3/ASB B2 对照臂：掩膜通道也按此率桥模糊。"
                         "默认 0 = 掩膜不模糊（B0 主臂口径）。")
    ap.add_argument("--curv", type=float, default=0.0,
                    help="NEXT4/MCF：平均曲率流率 c（1/层），Δt=c·输运距离，"
                         "在 build_X 内对输运帧施加（掩膜 MBO/图像显式曲率流）。"
                         "0 = 关闭（旧行为逐位不变）。c 按域冻结，取自 "
                         "next4/rates.json（仅训练例标定）。")
    ap.add_argument("--curv_mask_only", action="store_true",
                    help="NEXT4/MCF C2 对照臂：仅掩膜通道演化（MBO），图像不演化。"
                         "默认关 = 图像+掩膜都演化（C0 主臂口径）。")
    ap.add_argument("--pht", action="store_true",
                    help="NEXT6/PHT：图像两路输运槽换频域相位输运底座（LAFO_PHT 缓存）。"
                         "默认关 = 旧行为逐位不变。与 --qaug 互斥。")
    ap.add_argument("--mask_ap", type=float, default=0.0,
                    help="NEXT4b：掩膜保面积 MBO 率 c（1/层），Δt=c·输运距离，"
                         "只动掩膜两路（图像不动——MCF 对图像已证税）。"
                         "0 = 关闭（旧行为逐位不变）。与 --curv 互斥。")
    ap.add_argument("--ns", default="2,3,5",
                    help="训练时的观测步长网格（逗号分隔）。默认 2,3,5 与原设置逐位相同。"
                         "放宽到如 2,3,4,5,6,8,10,12,16 可让算子见到更大的物理跨度，"
                         "代价是每个 n 需要对应的 D cache（prep_flow.py --ns ...）。")
    ap.add_argument("--film", action="store_true",
                    help="除 q 通道外，再用 FiLM 对 q 做**逐通道仿射调制**"
                         "（x ← γ(q)⊙x + β(q)，每个 enc/dec 块一组）。"
                         "需要 --qchan。γ/β 零初始化 ⇒ 初始等价于标准 UNet。"
                         "动机：常数通道 λ 调制特征图样（只相当于加个偏置），"
                         "实测 qcond 相对无条件的 qaug 只多 +0.008 dB @ q=1。")
    ap.add_argument("--qaug", default="",
                    help="各向异性增强：逗号分隔的 q=Δz/Δxy 列表（如 1,2,4,8）。"
                         "训练时随机把体积沿 z 块平均 q 倍，让残差网络见到厚层采集。"
                         "空 = 关闭（即原 v1 训练分布，只在 q=1 上）。"
                         "依据：scripts/aniso_sweep.py 实测 v1 的增益随 q 单调塌陷"
                         "（q=1 +4.40 → q=8 +0.28 dB），而 oracle 显示 q=8 处"
                         "任务仍有 +1.6 dB 可取 ⇒ 失效的是残差而非物理。")
    ap.add_argument("--ablate", default="none",
                    choices=["none", "transport", "transport_noctx"],
                    help="transport: 消融 sliced-Wasserstein 输运底座，base 退化为线性混合；"
                         "transport_noctx: 再额外把轴向上下文四路清零（同容量同预算，"
                         "隔离『跨切片机制』的净贡献）")
    ap.add_argument("--diff", type=float, default=0.0,
                    help="底座的面内高斯模糊 σ（像素）。>0 时底座从纯平流 S_v 变成"
                         "平流-扩散 S_v∘G_σ（配合 --ablate transport 则只剩扩散那一半）。"
                         "0.0 = 旧行为逐位不变。动机：scripts/axial_model_test.py 实测"
                         "相邻层残差里模糊解释的方差多于平移，且 σ_n ∝ √n。")
    ap.add_argument("--seed", type=int, default=0,
                    help="全局随机种子（torch / numpy / random）以及 FlowDS 与采样器的种子。"
                         "★ 本脚本**原先完全没有设种子**：权重初始化走 torch 的全局 RNG "
                         "且从未 seed 过，所以此前所有检查点都是**单次不可复现抽样**，"
                         "报出的数字属于一次抽样而非该配置的期望。加了这个参数之后才能"
                         "回答审稿人必问的'结果对初始化稳不稳'：跑 seed=0,1,2 三个，"
                         "报均值±标准差。注意历史检查点（v1/abl/flow*）**早于**本参数，"
                         "用 --seed 0 重跑**不会**逐位复现它们。")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flowmodel/ckpt"))
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    # 三个 RNG 都要设：权重初始化用 torch、FlowDS 取(病例,切片)用 numpy、
    # DataLoader 的 worker 用 Python random。只设一个等于没设。
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)

    # res_ax 要额外 12 个通道（EXTRA_OFF 各层的输运图像/掩膜/轴向偏移）；
    # 通道是否追加必须与评测端 predict_lafo(extra=...) 一致，两边都从 mode 推。
    ns = tuple(int(x) for x in a.ns.split(",") if x.strip())
    # NEXT15 跨域联合：LAFO_CASE_DOMS="case1=lung,case2=pancreas,..." 时
    # FlowDS 按域解析 raw/缓存并均衡重采样；cache 传 work 根（LAFO_W）。
    _doms = {}
    for kv in os.environ.get("LAFO_CASE_DOMS", "").split(","):
        if "=" in kv:
            c, d = kv.split("=")
            _doms[c] = d
    ds = FlowDS(TRAIN_CASES, ns=ns, split="train", length_per_case=300,
                seed=a.seed, ablate=a.ablate, extra=(a.mode == "res_ax"),
                qaug=tuple(int(x) for x in a.qaug.split(",")) if a.qaug else (),
                qchan=a.qchan, diff=a.diff, spanchan=a.spanchan, growth=a.growth,
                bridge=a.bridge, bridge_mask=a.bridge_mask,
                curv=a.curv, curv_mask_only=a.curv_mask_only,
                mask_ap=a.mask_ap, pht=a.pht, zb=(a.lambda_zb > 0),
                wide=a.wide,
                cache=(os.environ["LAFO_W"] if _doms else
                       os.environ.get("LAFO_CACHE",
                                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flow_cache"))),
                doms=(_doms or None))
    print(f"训练跨度网格 ns={ns}  对应 s={[round(n * 0.8, 1) for n in ns]} mm（原数据集 Δz=0.8）",
          flush=True)
    # 必须用**同例成批**的采样器，不能直接 shuffle=True。
    # 原因：MSD 各例裁剪后的画布尺寸互不相同（146x132 / 128x110 / 122x92 …），
    # 一个 batch 里混进两例，torch.stack 会直接抛
    #   RuntimeError: Trying to resize storage that is not resizable
    # 原数据集全是 81x118，所以这个约束一直没暴露。改成"每个 batch 只从一个
    # (case, n) 块里取"后，跨数据集和原数据集都成立。
    bsampler = CaseBatchSampler(ds, a.bs, seed=a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=bsampler, num_workers=a.workers,
                                     persistent_workers=True, pin_memory=True)
    # ★ 建网只走 fm.build_lafo —— cin 与 mode/ss/ablate/qchan/film 全部从
    # vars(a) 一处推，训练侧不再自己拼这些开关。评测侧读检查点的 args 走同一个
    # 函数（final_table / eval_mesh / aniso_sweep 已改）。两侧同一个来源，
    # 就不存在"训练时开、评测时忘开"这种静默错配。
    net = build_lafo(vars(a), dev)
    print("params %.2fM" % (sum(p.numel() for p in net.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters,
                                              pct_start=0.1)
    log = open(os.path.join(a.out, f"train_{a.tag}.log"), "w")
    t0 = time.time(); it = 0; run = {}
    while it < a.iters:
        for batch in dl:
            X, Y = batch[0], batch[1]
            X = X.to(dev, non_blocking=True); Y = Y.to(dev, non_blocking=True)
            P = net(X)
            l_img = (P[:, :1] - Y[:, :1]).abs().mean()
            l_img = l_img + a.lambda_ssim * ssim_loss(torch.clamp(P[:, :1], 0, 1), Y[:, :1])
            l_msk = (P[:, 1:] - Y[:, 1:]).abs().mean()
            # 掩膜走 0.5 水平集 → 用软 Dice 直接优化真实几何指标（CD/HD95 的代理）
            pm = torch.clamp(P[:, 1:], 0, 1); ym = Y[:, 1:]
            inter = (pm * ym).sum(dim=(1, 2, 3))
            dice = 1 - (2 * inter + 1e-6) / (pm.sum(dim=(1, 2, 3)) + ym.sum(dim=(1, 2, 3)) + 1e-6)
            l_msk = l_msk + a.lambda_dice * dice.mean()
            # Phase 2 候选：器官区域加权图像 L1（默认关 ⇒ 旧训练逐位不变）。
            # 权重用**训练目标**的掩膜，只出现在监督里；推理不读 GT。
            l_org = torch.zeros((), device=dev)
            l_ssim_org = torch.zeros((), device=dev)
            l_org_rmse = torch.zeros((), device=dev)
            if a.lambda_org > 0 or a.lambda_ssim_org > 0:
                wm = Y[:, 1:]
                if a.org_weight == "bbox":
                    # 与 score_frames_ex 的器官口径逐字对齐：逐层包围盒，
                    # 外扩 2px、内扩 3px（即切片 [min-2, max+3)）。全向量化，
                    # 不做 Python 逐样本 bbox（那会在每个 iter 触发 2B 次 GPU 同步）。
                    m = wm > 0.5
                    H, Wd = wm.shape[2], wm.shape[3]
                    iy = torch.arange(H, device=dev).view(1, 1, H, 1)
                    ix = torch.arange(Wd, device=dev).view(1, 1, 1, Wd)
                    ymin = torch.where(m, iy, torch.full_like(iy, H)).amin(dim=(2, 3))
                    ymax = torch.where(m, iy, torch.full_like(iy, -1)).amax(dim=(2, 3))
                    xmin = torch.where(m, ix, torch.full_like(ix, Wd)).amin(dim=(2, 3))
                    xmax = torch.where(m, ix, torch.full_like(ix, -1)).amax(dim=(2, 3))
                    y0 = torch.clamp(ymin - 2, 0, H).view(-1, 1, 1, 1)
                    y1 = torch.clamp(ymax + 3, 0, H).view(-1, 1, 1, 1)
                    x0 = torch.clamp(xmin - 2, 0, Wd).view(-1, 1, 1, 1)
                    x1 = torch.clamp(xmax + 3, 0, Wd).view(-1, 1, 1, 1)
                    wm = (((iy >= y0) & (iy < y1)) &
                          ((ix >= x0) & (ix < x1))).to(Y.dtype)
                den = wm.sum(dim=(1, 2, 3))
                sel = den > 1.0
                if (a.lambda_org > 0 or a.lambda_org_rmse > 0) and bool(sel.any()):
                    dif = P[:, :1] - Y[:, :1]
                    if a.lambda_org > 0:
                        num = (dif.abs() * wm).sum(dim=(1, 2, 3))
                        l_org = (num[sel] / (den[sel] + 1e-6)).mean()
                    if a.lambda_org_rmse > 0:
                        # PSNR = −20 log10(RMSE) ⇒ 最小化器官 RMSE 等价于最大化器官 PSNR
                        mse = ((dif * dif) * wm).sum(dim=(1, 2, 3))
                        rmse = torch.sqrt((mse[sel] / (den[sel] + 1e-6)).clamp_min(1e-12))
                        l_org_rmse = rmse.mean()
                if a.lambda_ssim_org > 0:
                    l_ssim_org = ssim_loss(torch.clamp(P[:, :1], 0, 1), Y[:, :1],
                                           weight=wm)
            # E36：显式几何正则。P/Y 是 (B,C,H,W) —— LAFO 是逐切片 2D 算子，
            # 因此这里的"逐层"就是 batch 维。两项都只在目标面积 >1 像素的样本上算。
            l_cent = torch.zeros((), device=dev)
            l_area = torch.zeros((), device=dev)
            if a.lambda_centroid > 0 or a.lambda_area > 0:
                ym2 = Y[:, 1:]
                ap2 = pm.sum(dim=(2, 3))                       # (B,1)
                ay2 = ym2.sum(dim=(2, 3))                      # (B,1)
                sel = ay2[:, 0] > 1.0
                if bool(sel.any()):
                    yy = torch.arange(P.shape[2], device=dev, dtype=P.dtype).view(1, 1, -1, 1)
                    xx = torch.arange(P.shape[3], device=dev, dtype=P.dtype).view(1, 1, 1, -1)
                    cyp = (pm * yy).sum(dim=(2, 3)) / (ap2 + 1e-6)
                    cxp = (pm * xx).sum(dim=(2, 3)) / (ap2 + 1e-6)
                    cyy = (ym2 * yy).sum(dim=(2, 3)) / (ay2 + 1e-6)
                    cxy = (ym2 * xx).sum(dim=(2, 3)) / (ay2 + 1e-6)
                    if a.lambda_centroid > 0:
                        d = ((cyp - cyy).abs() / P.shape[2]
                             + (cxp - cxy).abs() / P.shape[3])[:, 0]
                        l_cent = d[sel].mean()
                    if a.lambda_area > 0:
                        d = ((ap2 - ay2).abs() / (ay2 + 1.0))[:, 0]
                        l_area = d[sel].mean()
            # NEXT9：半群一致性（论文 3）。直达 P 已算出；复合 = Φ_γ(mid→b)，
            # mid = Φ_{α/2}(a→b) detach（算子自我锚定）。γ = 0.5α/(1-0.5α)。
            l_sg = torch.zeros((), device=dev)
            if a.lambda_sg > 0:
                al = X[:, 15:16]
                X1 = X.clone(); X1[:, 15:16] = 0.5 * al
                with torch.no_grad():
                    mid = net(X1)
                X2 = X.clone()
                X2[:, 2:3] = mid[:, 0:1]; X2[:, 6:7] = mid[:, 1:2]
                X2[:, 15:16] = al * 0.5 / (1 - 0.5 * al)
                l_sg = torch.nn.functional.mse_loss(P, net(X2))
            # NEXT10：z 向弯曲能匹配（论文 3）。transport 消融下邻层输入与 X
            # 仅差 α 通道（位移清零 ⇒ warp 恒等、上下文通道只依赖区间 k），
            # 故 Xp/Xm = 克隆 X 改 ch15。邻层落端点 ⇒ 用 anchor 真值顶替预测
            # （端点恒等，不该吃网络误差）。监督 Δ²P = Pp−2P+Pm 匹配 Δ²Y。
            # 线性底座在 z 上严格线性 ⇒ Δ²base≡0，该项只压学习残差的 z 曲率。
            l_zb = torch.zeros((), device=dev)
            if a.lambda_zb > 0:
                Yp = batch[2].to(dev, non_blocking=True)
                Ym = batch[3].to(dev, non_blocking=True)
                meta = batch[4].to(dev, non_blocking=True)
                B = X.shape[0]
                Xp = X.clone(); Xp[:, 15:16] = meta[:, 0].view(B, 1, 1, 1)
                Xm = X.clone(); Xm[:, 15:16] = meta[:, 1].view(B, 1, 1, 1)
                Pp = net(Xp); Pm = net(Xm)
                ap_ = meta[:, 2].view(B, 1, 1, 1)
                am_ = meta[:, 3].view(B, 1, 1, 1)
                Pp = ap_ * Yp + (1 - ap_) * Pp
                Pm = am_ * Ym + (1 - am_) * Pm
                l_zb = torch.nn.functional.mse_loss(Pp - 2 * P + Pm,
                                                    Yp - 2 * Y + Ym)
            loss = (l_img + a.lambda_mask * l_msk
                    + a.lambda_centroid * l_cent + a.lambda_area * l_area
                    + a.lambda_org * l_org + a.lambda_ssim_org * l_ssim_org
                    + a.lambda_org_rmse * l_org_rmse
                    + a.lambda_sg * l_sg
                    + a.lambda_zb * l_zb)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); sch.step(); it += 1
            for k, v in [("loss", loss), ("img", l_img), ("msk", l_msk),
                         ("cent", l_cent), ("area", l_area), ("org", l_org),
                         ("sorg", l_ssim_org), ("rms", l_org_rmse),
                         ("sg", l_sg), ("zb", l_zb)]:
                run[k] = 0.98 * run.get(k, float(v)) + 0.02 * float(v)
            if it % 200 == 0:
                s = (f"it {it:6d}  loss {run['loss']:.4f}  img {run['img']:.4f} "
                     f"msk {run['msk']:.4f}  cent {run['cent']:.5f}  "
                     f"area {run['area']:.5f}  org {run['org']:.5f}  "
                     f"sorg {run['sorg']:.4f}  rms {run['rms']:.5f}  "
                     f"lr {sch.get_last_lr()[0]:.2e}  "
                     f"sg {run['sg']:.4f}  zb {run['zb']:.5f}  "
                     f"{it / (time.time() - t0):.1f} it/s")
                print(s, flush=True); log.write(s + "\n"); log.flush()
            if it % 4000 == 0 or it == a.iters:
                torch.save({"sd": net.state_dict(), "args": vars(a), "it": it},
                           os.path.join(a.out, f"{a.tag}.pt"))
            if it >= a.iters:
                break
    torch.save({"sd": net.state_dict(), "args": vars(a), "it": it},
               os.path.join(a.out, f"{a.tag}.pt"))
    print("saved", os.path.join(a.out, f"{a.tag}.pt"), flush=True)


if __name__ == "__main__":
    main()
