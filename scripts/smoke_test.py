#!/usr/bin/env python3
"""CPU-only checkpoint, architecture, forward, and lambda-zero smoke tests."""
from pathlib import Path
import argparse
import json
import platform
import sys

import numpy as np
import torch

from common import ROOT, checkpoint_path, configs

sys.path.insert(0, str(ROOT / "flowmodel"))
sys.path.insert(0, str(ROOT / "testbed"))
from eval import predict_lafo  # noqa: E402
from fm import build_lafo, lafo_cin, lafo_flags  # noqa: E402
from tb_common import predict  # noqa: E402


def finite_state(state):
    return all(torch.isfinite(tensor).all().item() for tensor in state.values())


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("it") != 20000:
        raise AssertionError(f"{path}: expected it=20000, got {ck.get('it')}")
    if not finite_state(ck["sd"]):
        raise AssertionError(f"{path}: non-finite state tensor")
    net = build_lafo(ck["args"], "cpu")
    net.load_state_dict(ck["sd"])
    net.eval()
    return ck, net


def check_recipe(domain, args):
    expected = {"iters": 20000, "bs": 32, "workers": 3, "mode": "res",
                "ablate": "transport", "seed": 0, "base": 32, "depth": 3,
                "lr": 3e-4, **configs()[domain]["training"]}
    for key, value in expected.items():
        if args.get(key) != value:
            raise AssertionError(f"{domain}: args.{key}={args.get(key)!r}, expected {value!r}")
    ns = tuple(int(x) for x in str(args.get("ns", "2,3,5")).split(","))
    if ns != (2, 3, 5):
        raise AssertionError(f"{domain}: unexpected training rates {ns}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    torch.set_num_threads(1)
    report = {"status": "running", "device": "cpu", "python": platform.python_version(),
              "torch": torch.__version__, "numpy": np.__version__, "main": {}, "controls": {}}
    rng = np.random.default_rng(0)
    img = rng.random((16, 16, 6), dtype=np.float32)
    msk = np.zeros_like(img)
    msk[3:12, 4:13, 1:5] = 1.0
    tr = [0, 2, 4]
    te = [1, 3, 5]
    D = np.zeros((2, 2, 16, 16), dtype=np.float32)
    linear = predict("linear", img, tr, te)
    for domain in configs():
        ck, net = load_model(checkpoint_path(domain, 0))
        check_recipe(domain, ck["args"])
        flags = lafo_flags(ck["args"])
        kwargs = dict(ablate=flags["ablate"], extra=flags["extra"], qchan=flags["qchan"],
                      diff=flags["diff"], spanchan=flags["spanchan"], dz=1.0)
        p0 = predict_lafo(net, img, msk, D, tr, te, dev="cpu", lam=0.0, **kwargs)
        zero_error = float(np.max(np.abs(p0 - linear)))
        if zero_error > 1e-7:
            raise AssertionError(f"{domain}: lambda-zero linear-base error {zero_error}")
        deployed = predict_lafo(net, img, msk, D, tr, te, dev="cpu",
                                lam=configs()[domain]["lambda"], **kwargs)
        if not np.isfinite(deployed).all():
            raise AssertionError(f"{domain}: non-finite deployed output")
        report["main"][domain] = {"lambda_zero_max_abs_error": zero_error,
                                  "deployed_output_finite": True,
                                  "lambda": configs()[domain]["lambda"]}
    main_counts = set()
    for domain in configs():
        for fold in range(5):
            path = checkpoint_path(domain, fold)
            ck, net = load_model(path)
            check_recipe(domain, ck["args"])
            count = sum(p.numel() for p in net.parameters())
            if count != 476610:
                raise AssertionError(f"{path}: params={count}")
            main_counts.add(count)
            x = torch.zeros((1, lafo_cin(ck["args"]), 16, 16), dtype=torch.float32)
            with torch.no_grad():
                y = net(x)
            if not torch.isfinite(y).all():
                raise AssertionError(f"{path}: non-finite direct forward")
            report["main"].setdefault("checkpoints", []).append(
                {"file": str(path.relative_to(ROOT)), "params": count, "forward_finite": True})
    for path in sorted((ROOT / "checkpoints/controls").glob("*.pt")):
        ck, net = load_model(path)
        if ck["args"].get("mode") != "res" or ck["args"].get("ablate") != "transport":
            raise AssertionError(f"{path}: unexpected control recipe")
        count = sum(p.numel() for p in net.parameters())
        report["controls"][path.name] = {"params": count, "state_finite": True}
    if len(report["main"]["checkpoints"]) != 20 or len(report["controls"]) != 30:
        raise AssertionError("Expected 20 main and 30 control checkpoints")
    report["status"] = "passed"
    report["main_parameter_counts"] = sorted(main_counts)
    text = json.dumps(report, indent=2) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
