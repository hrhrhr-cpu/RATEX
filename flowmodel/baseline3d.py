"""通用学习式基线：3D U-Net 稀疏体 → 稠密体。

**为什么必须有这个**：主表里的对照集是 8 个经典手工方法 + MedGS。审稿人第一刀
必砍这里——"你没有跟任何一个现代学习方法比"。LAFO 自身是**逐切片的 2D UNet**
（预测第 zt 层，只看左右两帧 + 外侧两帧的 2D 上下文），所以拿它自己的消融
（`abl_notransport`）当"学习式基线"是不成立的：那只是同一个架构去掉物理通道。

本基线在**归纳偏置上真正不同且更强**：
  - 输入是**整个稀疏体**，网络可以在 z 方向任意传播信息（3D 感受野），
    而 LAFO 的 2D 网络结构上做不到这一点；
  - 输入里**没有任何物理量**（没有输运位移场、没有扭曲帧）——
    只有观测到的切片本身。因此"LAFO 赢"不可能被解释成"多喂了物理特征"。
  - 为了让基线尽可能强，参数量与训练量都**给足**（见下方 BUDGET 说明）。

协议与原表逐位一致：同样的病例划分、同样的 leave-n-out（`tr = range(0,T,n)`）、
同样的评测只在留出帧上做、同样的 PSNR/SSIM 与 `_pipeline` 网格管线。

用法:
  python baseline3d.py --train --iters 8000 --tag b3d
  python baseline3d.py --eval  --ckpt ckpt/b3d.pt --split val --cases 000065,... --out ...
"""
import os, sys, json, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "testbed"))
from fm import CaseStore, CACHE
from physbase import load_base, base_path, transport_base
from train import _train_cases
from tb_common import psnr, ssim, split_inner, predict as tb_predict, cd_hd, load_spacing

# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
TRAIN_CASES = _train_cases()


def make_inputs(img, msk, n, T, base=None):
    """稀疏体 → 网络输入 (5, T, H, W)；给了 base 则 (7, T, H, W)。

    通道：0 稀疏图像（只留观测层，其余置 0）
          1 稀疏掩膜
          2 观测指示（1=该层被观测到）—— 没有它模型无法区分"这层是黑的"和"这层没给"
          3 归一化 z 坐标（逐层常量）—— 给网络显式的轴向位置
          4 归一化的 1/n —— 告诉网络采样密度（LAFO 也通过 α 的分布隐式知道）
          5,6 训练-free 的输运底座（图像/掩膜）—— 仅 --phys 时存在。
              这是**只变输入表示、其余全不变**的对照实验用的通道：
              同架构、同参数量、同训练轮数，唯一差别是有没有物理底座。
    """
    tr = list(range(0, T, n))
    H, W = img.shape[:2]
    obs = np.zeros((T,), np.float32); obs[tr] = 1.0
    nc = 5 if base is None else 7
    X = np.zeros((nc, T, H, W), np.float32)
    X[0] = (img * obs[None, :]).transpose(2, 0, 1)
    X[1] = (msk * obs[None, :]).transpose(2, 0, 1)
    X[2] = np.broadcast_to(obs[:, None, None], (T, H, W))
    X[3] = np.broadcast_to((np.arange(T, dtype=np.float32) / max(T - 1, 1))[:, None, None],
                           (T, H, W))
    X[4] = np.full((T, H, W), 1.0 / n, np.float32)
    if base is not None:
        X[5] = base[0]; X[6] = base[1]
    return X, np.stack([img.transpose(2, 0, 1), msk.transpose(2, 0, 1)], 0)


class VolDS(torch.utils.data.Dataset):
    """一个样本 = 一整例的稀疏体（含全部 n 取值）。"""

    def __init__(self, cases, ns=(2, 3, 5), split="train", TMAX=96, phys=False):
        self.index = [(c, n) for c in cases for n in ns]
        self.phys = phys
        self.store = CaseStore(split)
        # T 必须对齐到 2^depth 才能下采样；TMAX 上限防止 MSD 大画布爆显存。
        self.TMAX = TMAX

    def __len__(self):
        return len(self.index)

    def _pad(self, a, T):
        """把时间轴裁/补到 T。"""
        if a.shape[-3] >= T:
            return a[..., :T, :, :]
        pad = [(0, 0)] * a.ndim
        pad[-3] = (0, T - a.shape[-3])
        return np.pad(a, pad, mode="edge")

    def __getitem__(self, i):
        c, n = self.index[i]
        img, msk = self.store.get(c)
        T = img.shape[2]
        # 对齐到 8 的倍数（3 次下采样需要）
        Tp = min(self.TMAX, ((T + 7) // 8) * 8)
        # 底座缺失时**显式报错**，不要静默回退成 5 通道——那会让 --phys 的实验
        # 悄悄退化成普通 b3d，结果看着正常但结论是错的。
        base = None
        if self.phys:
            base = load_base(c, n)
            if base is None:
                raise FileNotFoundError(
                    f"缺少输运底座 {base_path(c, n)}；先跑 python physbase.py --split {self.split}")
        X, Y = make_inputs(img, msk, n, T, base=base)
        # 必须把**未 padding 的** T 一并返回：T 不是 8 的倍数时时间轴会被 edge
        # 补齐，补出来的层是 T-1 的复制品；若 T-1 恰好是留出层，这些复制品会被
        # 当成有效监督重复计入。训练循环用 T 把 padding 区排除掉。
        return (torch.from_numpy(self._pad(X, Tp)), torch.from_numpy(self._pad(Y, Tp)),
                Tp, T)


def collate_pad_batch(batch):
    """批内把 (T,H,W) edge 补齐到批内最大：MSD 各病例体尺寸不同
    （脾 252×222×31 ~ 512×512×90+），默认 collate 无法堆叠变尺寸张量
    （报 "Trying to resize storage that is not resizable"）。

    补齐区不污染监督：z 方向由 train 里的 zidx < T 掩膜排除（与 _pad 同约定）；
    H/W 方向补的是 edge 复制，网络全卷积、对尺寸不敏感。
    """
    xs, ys, tps, ts = zip(*batch)
    tm = max(x.shape[-3] for x in xs)
    hm = max(x.shape[-2] for x in xs)
    wm = max(x.shape[-1] for x in xs)

    def pad(v):
        for d, tgt in ((-3, tm), (-2, hm), (-1, wm)):
            n = tgt - v.shape[d]
            if n > 0:
                shape = list(v.shape)
                shape[d] = n
                v = torch.cat([v, v.narrow(d, v.shape[d] - 1, 1).expand(shape)], dim=d)
        return v

    X = torch.stack([pad(x) for x in xs])
    Y = torch.stack([pad(y) for y in ys])
    return X, Y, torch.as_tensor(tps), torch.as_tensor(ts)


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
def c3(i, o, s=1):
    return nn.Sequential(
        nn.Conv3d(i, o, 3, s, 1, padding_mode="replicate"),
        nn.GroupNorm(min(8, o), o), nn.SiLU(inplace=True),
        nn.Conv3d(o, o, 3, 1, 1, padding_mode="replicate"),
        nn.GroupNorm(min(8, o), o), nn.SiLU(inplace=True))


class UNet3D(nn.Module):
    """base=48, depth=3 ⇒ 参数量刻意大于 LAFO(0.48M) 一个量级，避免"赢在参数少"。"""

    def __init__(self, cin=5, cout=2, base=48, depth=3):
        super().__init__()
        self.depth = depth
        chs = [base * (2 ** min(i, 2)) for i in range(depth)]
        self.enc = nn.ModuleList()
        c = cin
        for ch in chs:
            self.enc.append(c3(c, ch)); c = ch
        self.bott = c3(c, chs[-1] * 2)
        self.dec = nn.ModuleList()
        c = chs[-1] * 2
        for ch in reversed(chs):
            self.dec.append(c3(c + ch, ch)); c = ch
        self.head = nn.Conv3d(c, cout, 1)
        self.pool = nn.MaxPool3d(2)

    def _run(self, blk, x):
        # 梯度检查点：训练时只存块输入、反向时重算块内中间激活。
        # 数学上与直跑等价（重算的是同一组确定性卷积）；代价约 1/3 重算时间。
        # 必须与训练循环的逐样本微批**同时**使用：单样本 261×302×96 直跑
        # 实测仍需 >23 GB（replicate padding 每 conv 多一份全尺寸拷贝，
        # decoder level-0 一块就 ~10 GB），检查点后只存块级输入（skips）。
        if self.training:
            return torch.utils.checkpoint.checkpoint(blk, x)
        return blk(x)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = self._run(e, x); skips.append(x); x = self.pool(x)
        x = self._run(self.bott, x)
        for d, s in zip(self.dec, reversed(skips)):
            x = nn.functional.interpolate(x, size=s.shape[-3:], mode="nearest")
            x = self._run(d, torch.cat([x, s], 1))
        return self.head(x)


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
def dice_loss(p, y):
    pi = torch.clamp(p, 0, 1)
    inter = (pi * y).sum(dim=(2, 3, 4))
    return (1 - (2 * inter + 1e-6) / (pi.sum(dim=(2, 3, 4)) + y.sum(dim=(2, 3, 4)) + 1e-6)).mean()


def train(a):
    dev = "cuda"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    ds = VolDS(TRAIN_CASES, split="train", TMAX=a.tmax, phys=a.phys)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                                     persistent_workers=True, drop_last=True,
                                     collate_fn=collate_pad_batch)
    net = UNet3D(cin=7 if a.phys else 5, base=a.base, depth=a.depth).to(dev)
    npar = sum(p.numel() for p in net.parameters())
    print(f"params {npar/1e6:.2f}M  （LAFO 0.48M 的 {npar/0.48e6:.0f} 倍；base=48/depth=3 实测 13.14M）", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters,
                                              pct_start=0.1)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, f"train_{a.tag}.log"), "w")
    t0 = time.time(); it = 0; run = {}
    while it < a.iters:
        for X, Y, Tp, T in dl:
            X = X.to(dev, non_blocking=True); Y = Y.to(dev, non_blocking=True)
            # 显存自适应的微批拆分：整批逐样本前向/反向，梯度累加后再 step。
            # 与整批一次 backward 数学等价：GroupNorm 无跨样本统计；
            # l_img 分母用全批 keep.sum()；dice 本来就是按样本平均，逐样本 /B 累加
            # 正好复原。24 GB 卡装不下最坏病例对（261×302×96 ×2）的 bs=2 激活
            # （实测 OOM，replicate padding 每 conv 多一份全尺寸拷贝），而预注册
            # 冻结了 bs=2 的**有效**批量——所以只能拆计算图，不能改批量。
            # 附带好处：逐样本不再向对内最大尺寸补齐，无效 padding 的计算量消失。
            # 只在**留出层**上算损失：观测层是给的，不该拿它刷指标。
            # 这与评测口径一致（评测也只算留出帧），否则基线会退化成自编码器。
            # keep = 留出层（观测指示通道 X[:,2] 为 0 的地方），(B,T,H,W)。
            # 分子是 sum over (B,1,T,H,W) 再被 keep 广播屏蔽，所以**分母就是
            # keep.sum()**——即真正参与的元素个数。早先在这里又乘了 T*H*W/2，
            # 把 l_img 压到 1e-4 量级，等于把图像损失**整个关掉**，模型只学掩膜。
            # 那种情况下 LAFO 赢是假的。归一化必须与求和的实际元素数一致。
            keep = (X[:, 2] < 0.5)                       # (B,T,H,W)
            # 时间轴 padding 区（z >= 该例真实 T）不参与损失
            zidx = torch.arange(keep.shape[1], device=keep.device)[None, :, None, None]
            keep = keep & (zidx < T.to(keep.device).view(-1, 1, 1, 1))
            den = keep.sum().clamp(min=1)
            B = X.shape[0]
            opt.zero_grad(set_to_none=True)
            l_img_v = 0.0; dice_v = 0.0
            for j in range(B):
                Pj = net(X[j:j + 1])
                kj = keep[j:j + 1]
                lj = ((Pj[:, :1] - Y[j:j + 1, :1]).abs() * kj.unsqueeze(1)).sum() / den
                pm = torch.clamp(Pj[:, 1:], 0, 1) * kj.unsqueeze(1)
                ym = Y[j:j + 1, 1:] * kj.unsqueeze(1)
                inter = (pm * ym).sum(dim=(2, 3, 4))
                dj = (1 - (2 * inter + 1e-6) /
                      (pm.sum(dim=(2, 3, 4)) + ym.sum(dim=(2, 3, 4)) + 1e-6)).mean()
                (lj + a.lambda_dice * dj / B).backward()
                l_img_v += float(lj); dice_v += float(dj) / B
            loss_v = l_img_v + a.lambda_dice * dice_v
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); sch.step(); it += 1
            run["loss"] = 0.98 * run.get("loss", loss_v) + 0.02 * loss_v
            if it % 100 == 0:
                s = (f"it {it:6d}  loss {run['loss']:.4f}  img {l_img_v:.4f} "
                     f"dice {dice_v:.4f}  {it/(time.time()-t0):.2f} it/s")
                print(s, flush=True); log.write(s + "\n"); log.flush()
            if it % 2000 == 0 or it >= a.iters:
                torch.save({"sd": net.state_dict(), "args": vars(a), "it": it},
                           os.path.join(a.out, f"{a.tag}.pt"))
            if it >= a.iters:
                break
    print("saved", os.path.join(a.out, f"{a.tag}.pt"), flush=True)


# ---------------------------------------------------------------------------
# 评测：与主表完全同一协议
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_vol(net, img, msk, n, dev, tmax=96, inter=4, base=None):
    """返回 (PSNR, SSIM)，只在留出帧上算。base 非空时必须与训练时同源。"""
    T = img.shape[2]
    Tp = min(tmax, ((T + 7) // 8) * 8)
    X, _ = make_inputs(img, msk, n, T, base=base)
    pad = [(0, 0)] * X.ndim; pad[-3] = (0, max(0, Tp - T))
    X = np.pad(X, pad, mode="edge")[..., :Tp, :, :]
    P = net(torch.from_numpy(X[None]).to(dev))[0].cpu().numpy()
    tr = list(range(0, T, n))
    te = [z for z in range(T) if z not in tr]
    inner, outer = split_inner(tr, te)
    ps, ss = [], []
    for z in inner:
        p = np.clip(P[0, z], 0, 1)
        g = img[:, :, z]
        ps.append(psnr(p, g)); ss.append(ssim(p, g, 1.0))
    # 外推帧（tr=range(0,T,n) 时 volume 尾部有 1~2 帧落在观测区间外）：
    # **必须与表里所有其他方法同口径** —— 它们都经 tb_common.predict / predict_lafo
    # 统一回退 nearest。早先这里只算 inner，等于把对 b3d 最不利的那两帧从
    # 平均里拿掉，与 linear/lafo 的分母不一样，表就不可比了。
    for z in outer:
        p = img[:, :, min(tr, key=lambda t: abs(t - z))]
        g = img[:, :, z]
        ps.append(psnr(p, g)); ss.append(ssim(p, g, 1.0))
    if not ps:
        return float("nan"), float("nan")
    return float(np.mean(ps)), float(np.mean(ss))


@torch.no_grad()
def predict_mask_vol(net, img, msk, n, dev, tmax=96, base=None):
    T = img.shape[2]
    Tp = min(tmax, ((T + 7) // 8) * 8)
    X, _ = make_inputs(img, msk, n, T, base=base)
    pad = [(0, 0)] * X.ndim; pad[-3] = (0, max(0, Tp - T))
    X = np.pad(X, pad, mode="edge")[..., :Tp, :, :]
    P = net(torch.from_numpy(X[None]).to(dev))[0].cpu().numpy()
    # P 的布局是 (C, T, H, W) —— 与 predict_vol 里的 P[0, z] 一致。
    # 必须 transpose 回 (H, W, T)：upsample_z 按 (1.0, 1.0, scale) 缩放，
    # 它认的 z 轴是**最后一维**。直接返回 (T,H,W) 会让 ndimage.zoom 去拉 W 轴，
    # 掩膜几何在两个轴上被搅乱 ⇒ CD 从 ~1.5mm 假性崩到 ~10mm。
    # 这个 bug 只影响几何路径、不影响 PSNR 路径（后者取 P[0, z] 本就是 (H,W)），
    # 所以症状是"图像指标好得离谱、几何指标坏得离谱"这种自相矛盾。
    return np.clip(P[1, :T], 0, 1).transpose(1, 2, 0)


def upsample_z(m, zg, T):
    """把 (H,W,T) 沿 z 线性插值到 zg 网格。

    用 ndimage.zoom 而不是逐像素 np.interp：后者是 H*W 次 Python 调用
    （81*118 ≈ 9.5k 次/例），在网格评测里是主要开销。
    """
    from scipy.ndimage import zoom as ndzoom
    scale = (len(zg) - 1) / max(T - 1, 1)
    out = ndzoom(m, (1.0, 1.0, scale), order=1, mode="nearest")
    # zoom 的输出长度按 int(round(T*scale)) 算，与 len(zg) 可能差一格，裁齐
    k = min(out.shape[2], len(zg))
    if out.shape[2] < len(zg):
        out = np.pad(out, ((0, 0), (0, 0), (0, len(zg) - out.shape[2])), mode="edge")
    return np.ascontiguousarray(out[:, :, :len(zg)])


def evaluate(a):
    from run_mesh import _pipeline
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location=dev)
    _phys = ck["args"].get("phys", False)
    net = UNet3D(cin=7 if _phys else 5, **{k: ck["args"][k] for k in ("base", "depth")}).to(dev)
    net.load_state_dict(ck["sd"]); net.eval()
    store = CaseStore(a.split)
    res = {}
    for case in a.cases.split(","):
        img, msk = store.get(case)
        T = img.shape[2]
        sp = load_spacing(case, a.split)
        zg = np.linspace(0, T - 1, (T - 1) * a.inter + 1)
        gt_mesh = _pipeline(tb_predict("linear", msk, list(range(T)), list(zg)),
                            a.inter, spacing=sp)
        for n in [int(x) for x in a.ns.split(",")]:
            t0 = time.time()
            bse = load_base(case, n) if _phys else None
            p, s = predict_vol(net, img, msk, n, dev, tmax=a.tmax, base=bse)
            row = {"PSNR": p, "SSIM": s, "sec": time.time() - t0}
            if gt_mesh is not None and a.mesh:
                m = predict_mask_vol(net, img, msk, n, dev, tmax=a.tmax, base=bse)
                mesh = _pipeline(upsample_z(m, zg, T), a.inter, spacing=sp)
                if mesh is not None:
                    row.update(cd_hd(mesh, gt_mesh, a.n_samples))
            res[f"{case}_{n}_b3d"] = row
            print(f"  {case} n={n}  PSNR {p:.4f}  SSIM {s:.4f}" +
                  (f"  CD {row['CD']:.4f}  HD95 {row['HD95']:.4f}" if "CD" in row else ""),
                  flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1); print("saved", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", dest="do_eval", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--cases", default="000065,000066,000067,000068,000069,000070")
    ap.add_argument("--split", default="val")
    ap.add_argument("--ns", default="2,3,5")
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--tmax", type=int, default=96)
    ap.add_argument("--lambda_dice", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0,
                    help="训练种子（E43 起加入；默认 0）")
    ap.add_argument("--inter", type=int, default=4)
    ap.add_argument("--n_samples", type=int, default=50000)
    ap.add_argument("--mesh", action="store_true")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--phys", action="store_true",
                    help="输入追加训练-free 的输运底座两通道（cin 5→7）；"
                         "只变输入表示、架构与参数量不变的对照实验")
    ap.add_argument("--tag", default="b3d")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flowmodel/ckpt"))
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.train:
        train(a)
    if a.do_eval:
        evaluate(a)


if __name__ == "__main__":
    main()
