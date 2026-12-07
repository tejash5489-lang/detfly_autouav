"""
Training-only super-resolution (SR) branch, model wrapper and loss for D-FINE.

Re-implemented from the description in AutoUAVFormer (Remote Sens. 2026, 18, 1268,
Section 3.4 and Figure 5). The paper releases no code, so layer sizes not stated
in the text are our choice and are marked "ours" below.

How it works
  * The branch reads two backbone outputs: the stride-8 map (detail) and the
    stride-32 map (semantics).
  * It reconstructs the input image at stride 2 (4x the stride-8 map), and an L1
    loss against the input image (resized to that size) is back-propagated into
    the shared backbone.
  * The branch exists only in training. `DFINESR.deploy()` deletes it, so the
    exported model has exactly the D-FINE inference graph.

This file is copied into D-FINE's `src/zoo/dfine/` by `scripts/setup_dfine.sh`,
which is why it uses D-FINE's relative imports.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from .dfine_criterion import DFINECriterion

__all__ = ["SRBranch", "DFINESR", "DFINECriterionSR"]


def _conv(c_in, c_out, k, bn=True, act=True):
    layers = [nn.Conv2d(c_in, c_out, k, 1, k // 2, bias=not bn)]
    if bn:
        layers.append(nn.BatchNorm2d(c_out))
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation channel attention (reduction 16 is ours)."""

    def __init__(self, c, reduction=16):
        super().__init__()
        hidden = max(c // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResBlock(nn.Module):
    """EDSR residual block: conv-ReLU-conv, no BatchNorm (as in the paper)."""

    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(c, c, 3, 1, 1)
        )

    def forward(self, x):
        return x + self.body(x)


class SRBranch(nn.Module):
    """
    Paper, Section 3.4:
      encoder: 1x1 conv P3 -> 128, 1x1 conv P5 -> 128, upsample P5 to P3, concat (256)
      decoder: two 3x3 convs + 1x1 projection to 64, channel attention
      EDSR:    3x3 head, 8 residual blocks (no BN), global residual,
               tail of two 2x pixel-shuffle stages (4x)
      output:  1x1 conv, BatchNorm, Tanh  ("scale normalisation")
    """

    def __init__(self, in_channels=(384, 1536), mid=128, feat=64, n_blocks=8):
        super().__init__()
        c3, c5 = in_channels
        self.reduce3 = _conv(c3, mid, 1)
        self.reduce5 = _conv(c5, mid, 1)
        self.fuse = nn.Sequential(
            _conv(2 * mid, 2 * mid, 3),
            _conv(2 * mid, 2 * mid, 3),
            _conv(2 * mid, feat, 1),
        )
        self.attn = ChannelAttention(feat)
        self.head = nn.Conv2d(feat, feat, 3, 1, 1)
        self.body = nn.Sequential(*[ResBlock(feat) for _ in range(n_blocks)])
        self.body_tail = nn.Conv2d(feat, feat, 3, 1, 1)
        self.upsample = nn.Sequential(
            nn.Conv2d(feat, feat * 4, 3, 1, 1),
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat, feat * 4, 3, 1, 1),
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Sequential(nn.Conv2d(feat, 3, 1), nn.BatchNorm2d(3), nn.Tanh())

    def forward(self, p3, p5):
        a = self.reduce3(p3)
        b = F.interpolate(self.reduce5(p5), size=a.shape[-2:], mode="bilinear", align_corners=False)
        x = self.attn(self.fuse(torch.cat([a, b], dim=1)))
        h = self.head(x)
        h = h + self.body_tail(self.body(h))  # global residual
        return self.out(self.upsample(h))  # in [-1, 1], stride 2 w.r.t. the input


@register()
class DFINESR(nn.Module):
    """D-FINE with an optional training-only SR branch on the backbone."""

    __inject__ = ["backbone", "encoder", "decoder"]

    def __init__(
        self,
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        use_sr=True,
        sr_in_channels=[384, 1536],
        sr_in_idx=[0, 2],
        sr_mid=128,
        sr_feat=64,
        sr_blocks=8,
    ):
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.decoder = decoder
        self.sr_in_idx = list(sr_in_idx)
        self.sr_head = (
            SRBranch(tuple(sr_in_channels), sr_mid, sr_feat, sr_blocks) if use_sr else None
        )

    def forward(self, x, targets=None):
        feats = self.backbone(x)
        out = self.decoder(self.encoder(feats), targets)
        if self.training and self.sr_head is not None:
            i3, i5 = self.sr_in_idx
            out["sr_pred"] = self.sr_head(feats[i3], feats[i5])
            out["sr_target"] = x.detach()
        return out

    def deploy(self):
        self.eval()
        self.sr_head = None  # training-only: not part of the deployed model
        for m in self.modules():
            if hasattr(m, "convert_to_deploy"):
                m.convert_to_deploy()
        return self


@register()
class DFINECriterionSR(DFINECriterion):
    """
    D-FINE loss plus the SR reconstruction L1 loss.

    Weighting. The paper's best setting is a detection:SR loss ratio of 7.5:1
    (Table 5). With `sr_weight: ~` (default) the SR term is rescaled every step so
    that its value is exactly 1/sr_ratio of the total detection loss (the scale
    factor is detached, so it only sets the gradient strength). Set `sr_weight`
    to a number to use a fixed weight instead.
    """

    __share__ = ["num_classes"]
    __inject__ = ["matcher"]

    def __init__(
        self,
        matcher,
        weight_dict,
        losses,
        alpha=0.2,
        gamma=2.0,
        num_classes=80,
        reg_max=32,
        boxes_weight_format=None,
        share_matched_indices=False,
        sr_ratio=7.5,
        sr_weight=None,
    ):
        super().__init__(
            matcher,
            weight_dict,
            losses,
            alpha=alpha,
            gamma=gamma,
            num_classes=num_classes,
            reg_max=reg_max,
            boxes_weight_format=boxes_weight_format,
            share_matched_indices=share_matched_indices,
        )
        self.sr_ratio = float(sr_ratio)
        self.sr_weight = sr_weight

    def forward(self, outputs, targets, **kwargs):
        sr_pred = outputs.get("sr_pred")
        sr_target = outputs.get("sr_target")
        det_outputs = {k: v for k, v in outputs.items() if k not in ("sr_pred", "sr_target")}
        losses = super().forward(det_outputs, targets, **kwargs)

        if sr_pred is not None:
            sr_pred = sr_pred.float()
            target = F.interpolate(
                sr_target.float(), size=sr_pred.shape[-2:], mode="bilinear",
                align_corners=False, antialias=True,
            )
            target = target * 2.0 - 1.0  # images are in [0, 1]; Tanh output is in [-1, 1]
            l1 = F.l1_loss(sr_pred, target)
            if self.sr_weight is not None:
                weight = float(self.sr_weight)
            else:
                det_total = sum(losses.values()).detach()
                weight = det_total / (self.sr_ratio * l1.detach() + 1e-6)
            losses["loss_sr"] = l1 * weight
        return losses
