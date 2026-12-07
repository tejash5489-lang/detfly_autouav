"""
One command per step for the Det-Fly experiments. Run from this package's root.

    python scripts/run_experiments.py train   --variants base sr sr_mkcd
    python scripts/run_experiments.py eval    --variants base sr sr_mkcd
    python scripts/run_experiments.py export  --variants base sr sr_mkcd
    python scripts/run_experiments.py summary
    python scripts/run_experiments.py pack            # -> results_to_send.zip
    python scripts/run_experiments.py all             # all of the above, in order

Variants (all D-FINE-M, same data, same recipe, seed 0):
    base     unmodified D-FINE-M                      (AutoUAVFormer's baseline)
    sr       + training-only super-resolution branch
    sr_mkcd  + super-resolution branch + MKCD-FPN     (our AutoUAVFormer-style model)

Training resumes from output/<variant>/last.pth when it exists, and a variant
whose log already reaches the last epoch is skipped, so after a disconnect you
just run the same command again.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import zipfile
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
DFINE = Path(os.environ.get("DFINE_DIR", PKG / "D-FINE")).resolve()
VARIANTS = {
    "base": "dfine_m_detfly_base.yml",
    "sr": "dfine_m_detfly_sr.yml",
    "sr_mkcd": "dfine_m_detfly_sr_mkcd.yml",
}
COCO_INIT = "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_m_coco.pth"
DEFAULT_EPOCHS = 200

# Published Det-Fly numbers, for the summary table (mAP50, mAP50-95, P, R, params M).
PAPER_ROWS = [
    ("YOLO-DD (2025, paper)", 97.4, 64.0, 97.6, 95.4, 1.8),
    ("D-FINE-M (in AutoUAVFormer, 2026)", 97.1, 66.1, 96.6, 96.1, 19.8),
    ("AutoUAVFormer (2026, paper)", 98.6, 68.1, 99.1, 97.2, 21.2),
]


SUFFIX = ""  # set from --suffix


def out_dir(v):
    return DFINE / "output" / f"detfly_{v}{SUFFIX}"


def cfg_path(v):
    return f"configs/dfine/detfly/{VARIANTS[v]}"


def data_overrides(data):
    d = Path(data).resolve()
    return [
        f"train_dataloader.dataset.img_folder={d}/images/train",
        f"train_dataloader.dataset.ann_file={d}/annotations/train.json",
        f"val_dataloader.dataset.img_folder={d}/images/val",
        f"val_dataloader.dataset.ann_file={d}/annotations/val.json",
    ]


def free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def run(cmd, log_file=None):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    log = open(log_file, "a") if log_file else None
    proc = subprocess.Popen([str(c) for c in cmd], cwd=DFINE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        sys.stdout.write(line)
        if log:
            log.write(line)
    proc.wait()
    if log:
        log.close()
    if proc.returncode != 0:
        sys.exit(f"Command failed with exit code {proc.returncode}")


def epochs_done(v):
    log = out_dir(v) / "log.txt"
    if not log.exists():
        return -1
    last = -1
    for line in log.read_text().splitlines():
        try:
            last = max(last, int(json.loads(line).get("epoch", -1)))
        except (ValueError, json.JSONDecodeError):
            pass
    return last


def best_ckpt(v):
    for name in ("best_stg2.pth", "best_stg1.pth", "last.pth"):
        p = out_dir(v) / name
        if p.exists():
            return p
    sys.exit(f"No checkpoint found in {out_dir(v)}; train '{v}' first.")


def check_setup():
    if not (DFINE / "train.py").exists() or not (DFINE / "src/zoo/dfine/sr_branch.py").exists():
        sys.exit(f"D-FINE is not set up at {DFINE}. Run: bash scripts/setup_dfine.sh")


def cmd_train(a):
    check_setup()
    import torch

    ngpu = max(torch.cuda.device_count(), 1)
    epochs = a.epochs or DEFAULT_EPOCHS
    stop = max(epochs - 12, 1)
    for v in a.variants:
        out = out_dir(v)
        if epochs_done(v) >= epochs - 1:
            print(f"[{v}] already trained for {epochs} epochs, skipping")
            continue
        out.mkdir(parents=True, exist_ok=True)
        if torch.cuda.is_available():
            launcher = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ngpu}",
                        f"--master_port={free_port()}", "train.py", "--use-amp"]
        else:  # CPU-only test run (e.g. a Mac): no process group, no AMP
            launcher = [sys.executable, "train.py", "--device", "cpu"]
        cmd = launcher + ["-c", cfg_path(v), "--seed=0", "--output-dir", out]
        if (out / "last.pth").exists() and not a.fresh:
            cmd += ["-r", out / "last.pth"]
        elif a.init == "coco":
            cmd += ["-t", COCO_INIT]
        updates = data_overrides(a.data) + [
            f"epochs={epochs}",
            f"train_dataloader.dataset.transforms.policy.epoch={stop}",
            f"train_dataloader.collate_fn.stop_epoch={stop}",
        ]
        if a.batch:
            updates.append(f"train_dataloader.total_batch_size={a.batch}")
        if a.workers is not None:
            updates += [f"train_dataloader.num_workers={a.workers}", f"val_dataloader.num_workers={a.workers}"]
        cmd += ["-u", *updates]
        run(cmd, out / "train_stdout.log")


def cmd_eval(a):
    check_setup()
    for v in a.variants:
        for split in a.splits:
            run([sys.executable, "tools/evaluate.py", "-c", cfg_path(v), "-r", best_ckpt(v),
                 "--split", split, "--data", Path(a.data).resolve(),
                 "--out", out_dir(v) / f"{split}_metrics.json"] + (["--no-speed"] if split != "test" else []))


def cmd_export(a):
    check_setup()
    for v in a.variants:
        run([sys.executable, "tools/export_onnx.py", "-c", cfg_path(v), "-r", best_ckpt(v),
             "-o", out_dir(v) / f"dfine_m_detfly_{v}.onnx"])


def cmd_summary(a):
    rows = []
    for v in VARIANTS:
        f = out_dir(v) / "test_metrics.json"
        if f.exists():
            m = json.loads(f.read_text())
            rows.append((f"ours: {v}", m["mAP50"], m["mAP50_95"], m["precision@0.5"], m["recall@0.5"],
                         m["params_M_deployed"], m.get("GFLOPs"), m.get("FPS_fp16_bs1"), m.get("FPS_fp32_bs1")))
    lines = [
        "# Det-Fly results",
        "",
        "Test split: 20% of Det-Fly (seed 0), see data/detfly/summary.json.",
        "Precision and recall are at score >= 0.5, IoU >= 0.5. Params exclude the training-only SR branch.",
        "",
        "| Model | mAP50 | mAP50-95 | P | R | Params (M) | GFLOPs | FPS fp16 | FPS fp32 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| " + " | ".join("-" if x is None else str(x) for x in r) + " |")
    lines += ["", "Published numbers (different random split and recipe, for reference only):", "",
              "| Model | mAP50 | mAP50-95 | P | R | Params (M) |", "|---|---|---|---|---|---|"]
    for r in PAPER_ROWS:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    text = "\n".join(lines) + "\n"
    (PKG / "results.md").write_text(text)
    print(text)


def cmd_pack(a):
    """Small zip with what the Mac needs: ONNX models, slim weights, metrics, logs."""
    import torch

    zpath = PKG / f"results_to_send{SUFFIX}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("results.md",):
            if (PKG / name).exists():
                z.write(PKG / name, name)
        data = Path(a.data)
        for name in ("summary.json", "splits/train.txt", "splits/val.txt", "splits/test.txt"):
            if (data / name).exists():
                z.write(data / name, f"dataset/{name}")
        for v in VARIANTS:
            d = out_dir(v)
            if not d.exists():
                continue
            for f in d.glob("*.onnx"):
                z.write(f, f"{v}/{f.name}")
            for f in list(d.glob("dfine_m_detfly_*.json")) + list(d.glob("*_metrics.json")) + [d / "log.txt"]:
                if f.exists():
                    z.write(f, f"{v}/{f.name}")
            ckpt = next((d / n for n in ("best_stg2.pth", "best_stg1.pth") if (d / n).exists()), None)
            if ckpt:
                state = torch.load(ckpt, map_location="cpu", weights_only=False)
                slim = d / f"{v}_weights.pth"
                torch.save({"model": state["ema"]["module"] if "ema" in state else state["model"],
                            "source": ckpt.name}, slim)
                z.write(slim, f"{v}/{slim.name}")
    print(f"Wrote {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["train", "eval", "export", "summary", "pack", "all"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--data", default=str(PKG / "data/detfly"), help="prepared Det-Fly folder")
    ap.add_argument("--epochs", type=int, default=None, help=f"default {DEFAULT_EPOCHS}")
    ap.add_argument("--batch", type=int, default=None, help="total batch size (default 32 from the config)")
    ap.add_argument("--workers", type=int, default=None, help="data loader workers (default 8)")
    ap.add_argument("--init", choices=["imagenet", "coco"], default="imagenet",
                    help="imagenet: backbone pretrained only (default, same for every variant); "
                         "coco: start from D-FINE-M COCO weights")
    ap.add_argument("--splits", nargs="+", default=["test", "val"])
    ap.add_argument("--fresh", action="store_true", help="ignore last.pth and start over")
    ap.add_argument("--suffix", default="", help="output folder suffix, e.g. _check for a throwaway run")
    a = ap.parse_args()
    global SUFFIX
    SUFFIX = a.suffix

    steps = ["train", "eval", "export", "summary", "pack"] if a.step == "all" else [a.step]
    for s in steps:
        globals()[f"cmd_{s}"](a)


if __name__ == "__main__":
    main()
