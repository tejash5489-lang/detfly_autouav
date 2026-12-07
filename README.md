# AutoUAVFormer-style drone detector on Det-Fly

Training package for the visual drone detector of our B.Tech (IT) Project-I,
**"Intelligent Multi-Sensor Fusion for Real-Time Counter-UAS Detection, Tracking,
and Threat Assessment"**. This folder is self-contained: it is written on a Mac,
trained on a cloud NVIDIA GPU (one A100), and the trained model comes back to
the Mac for inference.

Contents:

1. [What this is](#1-what-this-is)
2. [What is in this folder](#2-what-is-in-this-folder)
3. [Download the Det-Fly dataset](#3-download-the-det-fly-dataset)
4. [Send this folder to the GPU machine](#4-send-this-folder-to-the-gpu-machine)
5. [Train on the GPU](#5-train-on-the-gpu)
6. [What to send back](#6-what-to-send-back)
7. [Run the trained model on the Mac](#7-run-the-trained-model-on-the-mac)
8. [Model details](#8-model-details)
9. [Notes for an AI coding agent](#9-notes-for-an-ai-coding-agent)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. What this is

**The wider project.** A counter-drone (counter-UAS) system that replays recorded
camera, thermal and audio data, detects and tracks drones per sensor, fuses the
detections, scores the threat and shows it on a dashboard. That system lives in
the parent repository (`imp4`) and currently uses stock YOLO weights. This
package produces a much stronger **camera-based drone detector**.

**The papers we compare against** (all numbers on the Det-Fly dataset):

| Role | Paper | mAP50 | mAP50-95 |
|---|---|---|---|
| Base paper (2025) | YOLO-DD, *EURASIP J. Adv. Signal Process.* 2025:44 — lightweight YOLOv11n detector, 1.8 M params | 97.4 | 64.0 |
| Paper that beats it (2026) | AutoUAVFormer, *Remote Sensing* 2026, 18, 1268 — D-FINE-M + architecture search + MKCD-FPN + training-only super-resolution branch, 21.2 M params | 98.6 | 68.1 |

AutoUAVFormer published no code. **This package rebuilds it without the
architecture search** (which costs about 80 GPU-hours in the paper) on top of the
official D-FINE code, and trains three models with one shared split and recipe
so the effect of each part is measured by us, not copied from papers:

| Variant | Model | What it shows |
|---|---|---|
| `base` | D-FINE-M, unmodified | AutoUAVFormer's own starting point |
| `sr` | + training-only super-resolution (SR) branch | effect of the SR branch |
| `sr_mkcd` | + SR branch + MKCD-FPN | **our AutoUAVFormer-style model** |

The SR branch is removed before deployment, so `sr` has exactly the same
inference model and speed as `base`.

## 2. What is in this folder

```
README.md                      this file
train_detfly_autouav.ipynb     the notebook to run on the GPU (Colab or Jupyter)
dfine_ext/sr_branch.py         SR branch, DFINESR model wrapper, DFINECriterionSR loss
dfine_ext/mkcd_fpn.py          MKCD-FPN encoder (HybridEncoderMKCD)
configs/*.yml                  D-FINE configs: Det-Fly data, shared recipe, one file per variant
scripts/setup_dfine.sh         clone D-FINE at a pinned commit, add our modules and configs
scripts/prepare_detfly.py      raw Det-Fly (VOC XML) -> COCO, resize, fixed 70/10/20 split
scripts/run_experiments.py     train / eval / export / summary / pack (the notebook calls this)
scripts/smoke_test.py          builds all variants, one training step, checks deploy (no data)
scripts/evaluate.py            mAP, precision/recall, params, GFLOPs, FPS on one split
scripts/export_onnx.py         checkpoint -> ONNX (SR branch removed)
scripts/make_share_zip.sh      zip this folder for the GPU machine
mac/detect.py                  run the ONNX model on images / folders / video / webcam
mac/requirements-mac.txt       packages for the Mac script
```

Created when you run things (git-ignored): `D-FINE/` (code checkout), `data/detfly/`
(prepared dataset), `detfly_raw/` (raw download), `D-FINE/output/` (checkpoints),
`results.md`, `results_to_send.zip`.

## 3. Download the Det-Fly dataset

Det-Fly (Zheng et al., *IEEE Robotics and Automation Letters* 2021): about 13,271
air-to-air images (3840x2160) of a DJI Mavic, filmed from another drone, with one
box per image in Pascal VOC XML. Official page: https://github.com/Jake-WU/Det-Fly

The two folders are shared on OneDrive (links from the official page):

- Annotations: https://westlakeu-my.sharepoint.com/:f:/g/personal/zhengye_westlake_edu_cn/Em9kWPCMYm1KpFHnhVOTn9UBQfQ25m0lH67xIcULuYXYHw?e=AWZfiw
- JPEGImages: https://westlakeu-my.sharepoint.com/:f:/g/personal/zhengye_westlake_edu_cn/EqFYguroD9lEnVDTRkyoOJQBrHvndTQGa5f8EQurGRFUqQ?e=DXPQxN

Mirror on BaiduNetdisk: Annotations https://pan.baidu.com/s/1v30h53xu0PmgwnarAaFK7A (code `4dcc`),
JPEGImages https://pan.baidu.com/s/1A6D9j_PzcWLeYe9GQttypQ (code `qjyt`).

**Steps.** OneDrive folder links need a browser, so download on a laptop:

1. Open each link, press **Download** (OneDrive zips the folder), and unzip both
   into one folder, e.g. `detfly_raw/`. The script searches subfolders, so the
   exact nesting does not matter. The full-size images are several GB.
2. **Recommended: prepare on the Mac, upload only the small version.** This needs
   only Python and Pillow (`pip install pillow`):

   ```bash
   python scripts/prepare_detfly.py --src detfly_raw --out data/detfly
   ```

   It writes `data/detfly/` (images resized to 1280 px wide, COCO JSON, split
   lists, `summary.json`). That is roughly 2–3 GB instead of the raw size,
   and training at 640x640 loses nothing from it.
3. Check `data/detfly/summary.json`: the splits should be about 9289 / 1327 / 2655
   images (train / val / test), and `skipped` should be empty.

The split is random per image with seed 0, 70% train / 10% val / 20% test, which
gives the same set sizes AutoUAVFormer reports. Do not change the seed between
variants, or the comparison is no longer fair.

## 4. Send this folder to the GPU machine

On the Mac, from this folder:

```bash
bash scripts/make_share_zip.sh --with-data
```

That writes `../detfly_autouav.zip` (code + prepared data; leave out
`--with-data` for code only, if your friend will download and prepare Det-Fly
on their side). Send it by any file-sharing route: Google Drive, WeTransfer,
or `scp` straight to the cloud machine:

```bash
scp ../detfly_autouav.zip USER@GPU_HOST:~/
```

On the GPU machine: `unzip detfly_autouav.zip` gives the folder `detfly_autouav/`.

## 5. Train on the GPU

Expected: one NVIDIA A100 (40 or 80 GB), Linux, Python 3.10+, PyTorch with CUDA
already installed, internet access (to clone D-FINE and download the ImageNet
backbone weights), and about 10 GB of free disk. Training time has not been
measured; plan for several hours per variant, three variants in total.

### Option A: Jupyter on the cloud machine, or Google Colab

Open `train_detfly_autouav.ipynb` and run the cells top to bottom. It does setup,
a smoke test, data preparation (skipped if `data/detfly` exists), an optional
1-epoch check, training of the three variants, testing, ONNX export and packing.

- **Jupyter:** start Jupyter inside `detfly_autouav/` so the notebook finds its files.
- **Colab:** put the unzipped `detfly_autouav` folder at `MyDrive/detfly_autouav`
  (or change `PKG_DIR` in the first cell), choose an A100 runtime, and run. The
  notebook keeps checkpoints on Drive and copies the data to the local disk.

### Option B: terminal (best for long runs on a cloud VM)

Use `tmux` so training survives a closed SSH session:

```bash
cd detfly_autouav
tmux new -s train
bash scripts/setup_dfine.sh                       # clone D-FINE, install packages, add our modules
(cd D-FINE && python tools/smoke_test.py)         # ~1 minute, no data needed
python scripts/run_experiments.py train --variants sr_mkcd --epochs 1 --suffix _check   # optional 1-epoch check
python scripts/run_experiments.py all             # train base, sr, sr_mkcd (200 epochs each), then test, export, pack
```

Detach with `Ctrl-b d`, re-attach with `tmux attach -t train`. If anything stops,
run the same command again: each variant resumes from its `last.pth`, and
finished variants are skipped. Progress per epoch is in
`D-FINE/output/detfly_<variant>/log.txt` and `train_stdout.log`.

Useful options of `run_experiments.py` (see `--help`):

| Option | Meaning |
|---|---|
| `--variants base sr sr_mkcd` | which models (default: all three, in that order) |
| `--epochs 200` | epochs (default 200, as in AutoUAVFormer) |
| `--batch 16` | total batch size, if 32 does not fit in GPU memory |
| `--workers 4` | data-loader processes (default 8) |
| `--init coco` | start from D-FINE-M COCO weights instead of only an ImageNet backbone (not the default; untested) |
| `--data PATH` | prepared Det-Fly folder (default `data/detfly`) |

## 6. What to send back

`results_to_send.zip` (made by the last step; a few hundred MB) contains, per variant:

- `dfine_m_detfly_<variant>.onnx` — the model for the Mac
- `<variant>_weights.pth` — the best weights (EMA), for PyTorch use later
- `test_metrics.json`, `val_metrics.json`, `log.txt` — numbers and the per-epoch log

plus `results.md` (the comparison table) and `dataset/` (split lists and
`summary.json`). Send it back the same way the package came.

## 7. Run the trained model on the Mac

```bash
unzip results_to_send.zip -d results
pip install -r mac/requirements-mac.txt
python mac/detect.py --model results/sr_mkcd/dfine_m_detfly_sr_mkcd.onnx --source some_image.jpg
python mac/detect.py --model results/sr_mkcd/dfine_m_detfly_sr_mkcd.onnx --source clip.mp4
python mac/detect.py --model results/sr_mkcd/dfine_m_detfly_sr_mkcd.onnx --source 0 --show   # webcam
python mac/detect.py --model results/sr_mkcd/dfine_m_detfly_sr_mkcd.onnx --bench             # speed only
```

Outputs go to `runs/detect/`. The script tries Apple's CoreML backend first and
falls back to the CPU. On the CPU of the Mac this was written on, the model runs
at about 5 images per second (measured with an untrained model of the same size).

## 8. Model details

All three variants: D-FINE-M (HGNetv2-B2 backbone, 4 decoder layers), one class
(`drone`), 640x640 input, 200 epochs, AdamW lr 2.5e-4 (backbone 2.5e-5),
weight decay 1.25e-4, total batch 32, AMP, EMA, seed 0; D-FINE's default
augmentation, switched off for the last 12 epochs. Optimizer and model settings
come from D-FINE's `dfine_hgnetv2_m_custom.yml`. Only the ImageNet backbone is
pretrained, so all three variants start from the same weights. The best
checkpoint is chosen on the val split; numbers are reported on the test split.

**SR branch** (`dfine_ext/sr_branch.py`, paper Section 3.4 and Figure 5). It reads the
backbone maps at stride 8 (384 ch) and stride 32 (1536 ch), reduces each to 128 ch,
upsamples, concatenates, applies two 3x3 convs, a 1x1 projection to 64 ch and
channel attention. Then come an EDSR body (3x3 head, 8 residual blocks without BN,
global residual) and two 2x pixel-shuffle stages, and finally 1x1 conv + BN + Tanh.
The output is an RGB image at stride 2 (320x320). The loss is L1 against the input
image resized to 320x320 (mapped to [-1, 1]). It is weighted so the SR term is 1/7.5
of the detection loss (detection : SR = 7.5 : 1, the paper's best, Table 5). The
weight is recomputed every step and detached. `DFINESR.deploy()` deletes the branch.

**MKCD-FPN** (`dfine_ext/mkcd_fpn.py`, paper Section 3.2, Eqs. 3–7). It replaces
D-FINE's FPN/PAN and keeps its input projections and the transformer layer on
stride 32. Each MKCD unit aligns P5 (nearest 2x up, then bilinear, then 1x1 conv) and
P3 (YOLOv9 ADown) to P4 and concatenates them. It then adds depthwise 3x3, 5x5 and
7x7 convs to the concatenation (Eq. 3), applies a pointwise conv with a residual,
and reduces to the new P4. The new P5 is C2f(SCDown(P4), P5) and the new P3 is
C2f(up(P4), P3). Two units run in sequence, and each scale's features from all
depths are fused with a pixel-wise sigmoid weight map (Eqs. 4–7).

**Differences from AutoUAVFormer** (state these in the report):
- No architecture search. The paper searches decoder depth, attention heads and
  the number of MKCD units per dataset. We use D-FINE-M's hand-set sizes and 2 MKCD units.
- Unstated details are our choice: SR channel attention (squeeze-excite, reduction 16),
  the MKCD weight-network width (128), ADown/C2f/SCDown as in YOLOv9/YOLOv8/YOLOv10,
  and 1 C2f bottleneck.
- Recipe: D-FINE's default custom-dataset recipe (batch 32, lr 2.5e-4) instead of
  the paper's batch 2 and lr 1e-4. The same recipe is used for all three variants.
- Different random split from the papers (same sizes), so our numbers compare
  with each other exactly, but only roughly with the published ones.
- Deployed sizes: base 19.2 M params; sr 19.2 M (21.9 M while training); sr_mkcd
  18.4 M (20.9 M while training). The paper's model has 21.2 M.

## 9. Notes for an AI coding agent

- **Goal:** train `base`, `sr` and `sr_mkcd` on the prepared Det-Fly split, evaluate on
  the test split, export ONNX, and produce `results_to_send.zip`. The single
  entry point is `python scripts/run_experiments.py all` from this folder, after
  `bash scripts/setup_dfine.sh`.
- **Keep fixed** so the comparison stays fair: the split (seed 0, 70/10/20), the
  recipe in `configs/detfly_common.yml`, epochs and batch size across variants.
  If you must lower the batch size for memory, lower it for all three variants
  and re-train any variant already trained with the old size.
- **How the pieces connect:** `setup_dfine.sh` copies `dfine_ext/*.py` into
  `D-FINE/src/zoo/dfine/` and appends their imports to that package's
  `__init__.py`, so D-FINE's registry knows `DFINESR`, `DFINECriterionSR` and
  `HybridEncoderMKCD`. Configs go to `D-FINE/configs/dfine/detfly/`, and
  `evaluate.py`, `export_onnx.py` and `smoke_test.py` go to `D-FINE/tools/`. If
  you edit a file in `dfine_ext/`, `configs/` or `scripts/`, run `setup_dfine.sh`
  again to copy it over (or set `SKIP_PIP=1` to skip the package install).
- **Pinned D-FINE commit:** `956d1709314c2c6a4df6f34de232054578a7449f`.
- **Data paths** are passed to D-FINE as absolute `-u` overrides by `run_experiments.py`.
  The `./data/detfly` paths inside the yml files are only defaults.
- **Checkpoints:** `D-FINE/output/detfly_<variant>/`. D-FINE writes `last.pth`
  (until augmentation stops), `best_stg1.pth` (best before the stop epoch),
  `best_stg2.pth` (best after it, only if it improved), and `log.txt` (one JSON
  line per epoch; `test_coco_eval_bbox[0]` is val mAP50-95, `[1]` is val mAP50).
  `eval` uses `best_stg2.pth`, then `best_stg1.pth`, then `last.pth`.
- **Tested** on a Mac CPU with a small synthetic dataset: setup, smoke test
  (all variants), prepare, 2-epoch training of `sr_mkcd`, eval, ONNX export,
  summary, pack and `mac/detect.py`. **Not yet tested:** CUDA/AMP training, the
  full Det-Fly data, resuming, `--init coco` and multi-GPU.

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` | `--batch 16` for every variant (see section 9). |
| `HGNetV2 ... can't be downloaded` | Download `https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B2_stage1.pth` into `D-FINE/weight/hgnetv2/`. |
| `No module named pycocotools` / `faster_coco_eval` | `pip install pycocotools faster-coco-eval` (normally done by `setup_dfine.sh`). |
| `prepare_detfly.py` skips files | See `skipped` in `summary.json`. "no image" means an XML has no image with the same name under `--src`. |
| Data loading is the bottleneck (GPU usage low) | Prepare the data with `--max-side 1280` (the default), and keep it on local disk, not a network mount. |
| `mac/detect.py` prints a CoreML error | Harmless: it falls back to the CPU. Add `--provider CPUExecutionProvider` to skip CoreML entirely. |
| Loss becomes NaN | D-FINE saves `NaN.pth` and stops. Re-run without `--use-amp` by editing `run_experiments.py`, or lower the batch size. |
