"""
Evaluate one trained checkpoint on a Det-Fly split and write the numbers to JSON.

Run from the D-FINE root (setup_dfine.sh copies this file to D-FINE/tools/):

    python tools/evaluate.py -c configs/dfine/detfly/dfine_m_detfly_sr_mkcd.yml \
        -r output/detfly_sr_mkcd/best_stg2.pth --split test --out output/detfly_sr_mkcd/test_metrics.json

Reports what the papers report:
  * COCO mAP@0.5:0.95, mAP@0.5, mAP@0.75, AP for small objects, AR@100
  * precision, recall and F1 at score >= 0.5 and IoU >= 0.5 (D-FINE's own Validator)
  * parameters of the deployed model (SR branch removed), GFLOPs, and FPS at batch 1
"""

import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

from src.core import YAMLConfig
from src.solver.validator import Validator, scale_boxes

COCO_NAMES = [
    "mAP50_95", "mAP50", "mAP75", "AP_small", "AP_medium", "AP_large",
    "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large",
]


def load_model(cfg, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    model = cfg.model
    model.load_state_dict(state)
    return model


@torch.no_grad()
def run_eval(model, postprocessor, loader, evaluator, device):
    model.eval()
    evaluator.cleanup()
    gt, preds = [], []
    for samples, targets in loader:
        samples = samples.to(device)
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
        outputs = model(samples)
        sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessor(outputs, sizes)
        evaluator.update({t["image_id"].item(): r for t, r in zip(targets, results)})
        for i, (t, r) in enumerate(zip(targets, results)):
            gt.append({
                "boxes": scale_boxes(
                    t["boxes"], (t["orig_size"][1], t["orig_size"][0]),
                    (samples[i].shape[-1], samples[i].shape[-2]),
                ),
                "labels": t["labels"],
            })
            preds.append({"boxes": r["boxes"], "labels": r["labels"], "scores": r["scores"]})
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.coco_eval["bbox"].stats.tolist()
    pr = Validator(gt, preds, conf_thresh=0.5, iou_thresh=0.5).compute_metrics()
    return stats, pr


@torch.no_grad()
def speed(deployed, device, size=640, iters=300, warmup=50, half=False):
    x = torch.rand(1, 3, size, size, device=device)
    ctx = torch.autocast("cuda", dtype=torch.float16) if half else torch.autocast("cpu", enabled=False)
    with ctx:
        for _ in range(warmup):
            deployed(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            deployed(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return iters / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("-r", "--resume", required=True, help="checkpoint (.pth) to evaluate")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--data", default="./data/detfly", help="prepared Det-Fly folder")
    ap.add_argument("--out", required=True, help="JSON file to write")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-speed", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    update = {
        "val_dataloader": {"dataset": {
            "img_folder": f"{args.data}/images/{args.split}",
            "ann_file": f"{args.data}/annotations/{args.split}.json",
        }},
        "HGNetv2": {"pretrained": False},
    }
    cfg = YAMLConfig(args.config, **update)

    model = load_model(cfg, args.resume).to(device)
    postprocessor = cfg.postprocessor.to(device)
    stats, pr = run_eval(model, postprocessor, cfg.val_dataloader, cfg.evaluator, device)

    deployed = copy.deepcopy(model).deploy().to(device)
    result = {
        "config": args.config,
        "checkpoint": args.resume,
        "split": args.split,
        "num_images": len(cfg.val_dataloader.dataset),
        **{k: round(v * 100, 2) for k, v in zip(COCO_NAMES, stats)},
        "precision@0.5": round(pr["precision"] * 100, 2),
        "recall@0.5": round(pr["recall"] * 100, 2),
        "f1@0.5": round(pr["f1"] * 100, 2),
        "params_M_deployed": round(sum(p.numel() for p in deployed.parameters()) / 1e6, 2),
        "params_M_training": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
    }
    try:
        from calflops import calculate_flops

        flops, _, _ = calculate_flops(
            model=copy.deepcopy(deployed).cpu(), input_shape=(1, 3, 640, 640),
            output_as_string=False, print_results=False, print_detailed=False,
        )
        result["GFLOPs"] = round(flops / 1e9, 2)
    except Exception as e:  # FLOP counting is a nice-to-have
        result["GFLOPs"] = None
        print(f"GFLOPs not measured: {e}")
    if not args.no_speed:
        result["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
        result["FPS_fp32_bs1"] = round(speed(deployed, device), 1)
        if device.type == "cuda":
            result["FPS_fp16_bs1"] = round(speed(deployed, device, half=True), 1)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
