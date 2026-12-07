"""
Export a trained checkpoint to ONNX for inference on the Mac (mac/detect.py).

Run from the D-FINE root (setup_dfine.sh copies this file to D-FINE/tools/):

    python tools/export_onnx.py -c configs/dfine/detfly/dfine_m_detfly_sr_mkcd.yml \
        -r output/detfly_sr_mkcd/best_stg2.pth -o output/detfly_sr_mkcd/model.onnx

The model is put in deploy mode first, so the training-only SR branch is removed.
ONNX inputs:  images [N,3,640,640] float32 RGB in [0,1];  orig_target_sizes [N,2] int64 (w, h)
ONNX outputs: labels [N,300], boxes [N,300,4] (x1,y1,x2,y2 in orig_target_sizes pixels), scores [N,300]
"""

import argparse
import inspect
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
import torch.nn as nn

from src.core import YAMLConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("-r", "--resume", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    cfg = YAMLConfig(args.config, HGNetv2={"pretrained": False})
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    cfg.model.load_state_dict(state)

    class Deployed(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            return self.postprocessor(self.model(images), orig_target_sizes)

    model = Deployed().eval()
    images = torch.rand(1, 3, 640, 640)
    sizes = torch.tensor([[640, 640]], dtype=torch.int64)
    with torch.no_grad():
        model(images, sizes)

    kwargs = dict(
        input_names=["images", "orig_target_sizes"],
        output_names=["labels", "boxes", "scores"],
        dynamic_axes={"images": {0: "N"}, "orig_target_sizes": {0: "N"}},
        opset_version=args.opset,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # the classic TorchScript exporter handles D-FINE reliably
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.onnx.export(model, (images, sizes), args.output, **kwargs)

    meta = {
        "config": args.config,
        "checkpoint": args.resume,
        "classes": ["drone"],
        "input_size": [640, 640],
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
    }
    with open(os.path.splitext(args.output)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2)

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
        out = sess.run(None, {"images": images.numpy(), "orig_target_sizes": sizes.numpy()})
        print("ONNX check passed, output shapes:", [o.shape for o in out])
    except ImportError:
        print("onnxruntime not installed; skipped the ONNX check")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
