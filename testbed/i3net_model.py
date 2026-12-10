"""I3Net（TMI 2024，官方代码零改动）的 E43 评测封装。

任务映射：上游"upscale=n 的层间超分" == 我们的"tr=range(0,T,n) 观测、合成全部
留出层"。模型一次吃 4 个连续观测切片（[256,256,4]），输出 3n+1 层（观测层
由模型直接拷贝，::n 位置），滑窗 + 深度向 overlap-average（与上游 test.py 同式）。

三个不得不做的适配（都在本文件里，上游代码不动）：
  1. CrossViewBlock 把 PixelShuffle 后的通道数硬编码成 64 ⇒ 输入面内必须恰好
     256×256（basic_model.py:209/219）。我们的体积是器官 bbox 裁剪、尺寸各异
     ⇒ 面内 reflect 填充到 ≥256 后按 256×256 瓦片推理，瓦片间重叠区计数平均。
  2. 观测序列不足 4 个（T 小、n 大时，如前列腺 T=11 n=5 只有 3 个观测）时
     对观测序列做**边缘复制**补齐到 4——这是该方法在边界处的固有局限，
     论文方法学部分需披露（OAR 只需 2 个观测，这是边界处的真实差异）。
  3. 尾部（z > 最后一个观测层）没有右侧上下文，由 final_table 的 fill_outer
     走 nearest 回退，与 linear/transport 等其它方法的尾部口径一致。
"""
import os
import sys

import numpy as np

I3NET_ROOT = os.environ.get("I3NET_ROOT", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ext_baselines/i3net"))
TILE = 256


class I3NetRunner:
    """按 (tag, n) 惰性加载检查点；tag 形如 'spleen_f0'。"""

    def __init__(self, ckpt_dir, tag, dev="cuda"):
        import argparse as _ap
        import torch
        if I3NET_ROOT not in sys.path:
            sys.path.insert(0, I3NET_ROOT)
        self._ap = _ap
        self.torch = torch
        self.dev = dev
        self.dir = ckpt_dir
        self.tag = tag
        self.models = {}

    def _get(self, n):
        if n not in self.models:
            torch = self.torch
            from model_zoo.i3net.basic_model import I3Net
            fp = os.path.join(self.dir, f"{self.tag}_n{n}.pt")
            ck = torch.load(fp, map_location=self.dev)
            a = ck["args"]
            margs = self._ap.Namespace(
                upscale=a["upscale"], n_feats=a["n_feats"],
                kernel_size=a["kernel_size"], res_scale=a["res_scale"],
                num_blocks=a["num_blocks"], lr_slice_patch=a["lr_slice_patch"],
                hr_slice_patch=a["hr_slice_patch"], head_num=a["head_num"],
                win_num_sqrt=a["win_num_sqrt"], window_size=a["window_size"])
            m = I3Net(margs).to(self.dev)
            m.load_state_dict(ck["sd"])
            m.eval()
            self.models[n] = m
            print(f"  [i3net] load {self.tag}_n{n}.pt", flush=True)
        return self.models[n]

    def infer_volume(self, vol, n):
        """vol [H,W,T]（[0,1]）→ 全深度合成 [H,W,T]（观测层=原图拷贝）。"""
        torch = self.torch
        model = self._get(n)
        H, Wd, T = vol.shape
        ph = max(0, TILE - H)
        pw = max(0, TILE - Wd)
        v = np.pad(vol, [(0, ph), (0, pw), (0, 0)], mode="reflect")
        Hp, Wp = v.shape[:2]
        # 瓦片原点：恰好覆盖画布，末端对齐右/下边缘（允许重叠）
        xs = sorted(set(list(range(0, max(Wp - TILE, 0) + 1, TILE))
                        + [max(Wp - TILE, 0)]))
        ys = sorted(set(list(range(0, max(Hp - TILE, 0) + 1, TILE))
                        + [max(Hp - TILE, 0)]))
        obs = v[:, :, ::n]                                   # [Hp,Wp,L]
        L = obs.shape[2]
        if L < 4:                                            # 适配 2：边缘复制补齐
            obs = np.concatenate(
                [obs] + [obs[..., -1:]] * (4 - L), axis=2)
            L = 4
        Tp = (L - 1) * n + 1
        acc = np.zeros((Hp, Wp, Tp), np.float32)
        cnt = np.zeros(Tp, np.float32)                     # 深度向窗计数
        # 面内瓦片重叠计数：只数"一个窗口内"的瓦片覆盖次数（与深度向无关，
        # 不能放进 s 循环里累加，否则多除一个窗数因子）
        tcnt = np.zeros((Hp, Wp, 1), np.float32)
        for y0 in ys:
            for x0 in xs:
                tcnt[y0:y0 + TILE, x0:x0 + TILE] += 1
        with torch.no_grad():
            for s in range(L - 3):
                for y0 in ys:
                    for x0 in xs:
                        # 模型输入 [b,h,w,s]，输出 [b,h,w,3n+1]（见 forward 的
                        # permute(0,3,1,2) 与末尾 permute(0,2,3,1)）
                        tin = torch.from_numpy(np.ascontiguousarray(
                            obs[y0:y0 + TILE, x0:x0 + TILE, s:s + 4]
                            [None])).to(self.dev)
                        out = model(tin)[0].float().cpu().numpy()
                        z0 = s * n
                        acc[y0:y0 + TILE, x0:x0 + TILE,
                            z0:z0 + 3 * n + 1] += np.clip(out, 0, 1)
                cnt[s * n:s * n + 3 * n + 1] += 1
        cnt = np.maximum(cnt, 1)
        sr = acc / (cnt[None, None, :] * np.maximum(tcnt, 1))
        return sr[:H, :Wd, :min(T, Tp)]
