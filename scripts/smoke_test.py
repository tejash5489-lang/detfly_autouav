"""
Quick check that the three variants build, train one step, and deploy. No data needed.

Run from the D-FINE root (setup_dfine.sh copies this file to D-FINE/tools/):

    python tools/smoke_test.py            # uses the GPU when there is one
    python tools/smoke_test.py --device cpu
"""

import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

from src.core import YAMLConfig

CONFIGS = {
    "base": "configs/dfine/detfly/dfine_m_detfly_base.yml",
    "sr": "configs/dfine/detfly/dfine_m_detfly_sr.yml",
    "sr_mkcd": "configs/dfine/detfly/dfine_m_detfly_sr_mkcd.yml",
}


def fake_targets(n, device):
    targets = []
    for _ in range(n):
        cxcy = torch.rand(2, 2) * 0.6 + 0.2
        wh = torch.rand(2, 2) * 0.05 + 0.01
        targets.append({
            "boxes": torch.cat([cxcy, wh], 1).to(device),  # normalised cx, cy, w, h
            "labels": torch.zeros(2, dtype=torch.long, device=device),
        })
    return targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--variants", nargs="+", default=list(CONFIGS))
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(0)

    for name in a.variants:
        cfg = YAMLConfig(CONFIGS[name], HGNetv2={"pretrained": False})
        model, criterion = cfg.model.to(dev), cfg.criterion.to(dev)
        n_train = sum(p.numel() for p in model.parameters()) / 1e6

        model.train()
        x = torch.rand(2, 3, a.size, a.size, device=dev)
        targets = fake_targets(2, dev)
        out = model(x, targets=targets)
        losses = criterion(out, targets, epoch=0, step=0, global_step=0, epoch_step=1)
        loss = sum(losses.values())
        loss.backward()
        assert torch.isfinite(loss), f"{name}: loss is not finite"
        no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        if name != "base":
            assert "loss_sr" in losses, f"{name}: SR loss missing"
            ratio = (sum(v for k, v in losses.items() if k != "loss_sr") / losses["loss_sr"]).item()
        else:
            ratio = None

        deployed = copy.deepcopy(model).deploy()
        assert getattr(deployed, "sr_head", None) is None, f"{name}: SR branch still present after deploy"
        with torch.no_grad():
            res = cfg.postprocessor.deploy()(deployed(x[:1]), torch.tensor([[a.size, a.size]], device=dev))
        n_dep = sum(p.numel() for p in deployed.parameters()) / 1e6
        print(
            f"[{name}] params train {n_train:.2f} M, deployed {n_dep:.2f} M | loss {loss.item():.2f}"
            + (f" | det:SR loss ratio {ratio:.2f}" if ratio else "")
            + f" | params without grad: {len(no_grad)} | outputs {[tuple(t.shape) for t in res]}"
        )
        if no_grad:
            print("   no grad:", no_grad[:10])
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
