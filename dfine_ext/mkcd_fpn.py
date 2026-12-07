"""
MKCD-FPN (Multi-Kernel Center-Decoupled FPN) for D-FINE's hybrid encoder.

Re-implemented from AutoUAVFormer (Remote Sens. 2026, 18, 1268, Section 3.2,
Eqs. 3-7, Figures 1a and 3). The paper releases no code; choices it leaves open
are marked "ours".

`HybridEncoderMKCD` keeps D-FINE's input projections and its transformer layer
on the stride-32 map (AIFI), and replaces D-FINE's top-down FPN + bottom-up PAN
with MKCD-FPN:

  Phase 1: `depth` MKCD units in sequence. Each unit takes (P3, P4, P5):
    * P5 -> nearest 2x upsample -> bilinear align to P4 -> 1x1 conv
    * P3 -> ADown (2x down) -> bilinear align to P4
    * F_concat = concat(P3', P4, P5')                        (3C channels)
    * F_improve = F_concat + DW3(F) + DW5(F) + DW7(F)         (Eq. 3)
    * pointwise conv, residual with F_concat, 1x1 reduce to C -> new P4
    * new P5 = C2f(concat(SCDown(new P4), P5))
    * new P3 = C2f(concat(bilinear up(new P4), P3))
  Phase 2: for each scale, the features from every fusion depth (the input plus
    each unit's output, k = depth + 1) are fused with a pixel-wise weight map
    predicted by a two-layer 1x1 conv + sigmoid (Eqs. 4-7).

The paper picks `depth` by architecture search; we default to 2 (ours).

This file is copied into D-FINE's `src/zoo/dfine/` by `scripts/setup_dfine.sh`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from .hybrid_encoder import ConvNormLayer_fuse, HybridEncoder, SCDown
from .utils import get_activation

__all__ = ["HybridEncoderMKCD"]


def _align(x, size):
    if x.shape[-2:] != size:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return x


class ADown(nn.Module):
    """YOLOv9 ADown: avg-pool, then half the channels by stride-2 conv, half by max-pool + 1x1."""

    def __init__(self, c1, c2, act="silu"):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = ConvNormLayer_fuse(c1 // 2, self.c, 3, 2, act=act)
        self.cv2 = ConvNormLayer_fuse(c1 // 2, self.c, 1, 1, act=act)

    def forward(self, x):
        x = F.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = self.cv2(F.max_pool2d(x2, 3, 2, 1))
        return torch.cat((x1, x2), 1)


class Bottleneck(nn.Module):
    def __init__(self, c, act="silu"):
        super().__init__()
        self.cv1 = ConvNormLayer_fuse(c, c, 3, 1, act=act)
        self.cv2 = ConvNormLayer_fuse(c, c, 3, 1, act=act)

    def forward(self, x):
        return x + self.cv2(self.cv1(x))


class C2f(nn.Module):
    """YOLOv8 C2f block."""

    def __init__(self, c1, c2, n=1, e=0.5, act="silu"):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = ConvNormLayer_fuse(c1, 2 * self.c, 1, 1, act=act)
        self.cv2 = ConvNormLayer_fuse((2 + n) * self.c, c2, 1, 1, act=act)
        self.m = nn.ModuleList(Bottleneck(self.c, act) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class MKCDUnit(nn.Module):
    def __init__(self, c, kernels=(3, 5, 7), n_c2f=1, act="silu"):
        super().__init__()
        cc = 3 * c
        self.p5_proj = ConvNormLayer_fuse(c, c, 1, 1, act=act)
        self.p3_down = ADown(c, c, act=act)
        self.dw = nn.ModuleList(ConvNormLayer_fuse(cc, cc, k, 1, g=cc, act=act) for k in kernels)
        self.pw = ConvNormLayer_fuse(cc, cc, 1, 1, act=act)
        self.reduce = ConvNormLayer_fuse(cc, c, 1, 1, act=act)
        self.p5_down = SCDown(c, c, 3, 2)
        self.p5_fuse = C2f(2 * c, c, n_c2f, act=act)
        self.p3_fuse = C2f(2 * c, c, n_c2f, act=act)

    def forward(self, p3, p4, p5):
        size4 = p4.shape[-2:]
        up5 = self.p5_proj(_align(F.interpolate(p5, scale_factor=2.0, mode="nearest"), size4))
        down3 = _align(self.p3_down(p3), size4)
        f = torch.cat([down3, p4, up5], dim=1)
        improve = f
        for conv in self.dw:
            improve = improve + conv(f)  # Eq. 3: Sum(Stack(DW3, DW5, DW7, F_concat))
        improve = self.pw(improve) + f  # pointwise conv + residual
        n4 = self.reduce(improve)
        n5 = self.p5_fuse(torch.cat([_align(self.p5_down(n4), p5.shape[-2:]), p5], dim=1))
        n3 = self.p3_fuse(torch.cat([_align(n4, p3.shape[-2:]), p3], dim=1))
        return n3, n4, n5


class DepthWeightedFusion(nn.Module):
    """Eqs. 4-7: pixel-wise weights over k same-scale features from different fusion depths."""

    def __init__(self, c, k, act="silu"):
        super().__init__()
        self.k = k
        hidden = max(c // 2, 16)  # ours
        self.weight_net = nn.Sequential(
            nn.Conv2d(k * c, hidden, 1),
            get_activation(act),
            nn.Conv2d(hidden, k, 1),
        )
        self.out = ConvNormLayer_fuse(k * c, c, 1, 1, act=act)

    def forward(self, feats):
        cat = torch.cat(feats, dim=1)
        w = torch.sigmoid(self.weight_net(cat))
        weighted = [f * w[:, i : i + 1] for i, f in enumerate(feats)]
        return self.out(torch.cat(weighted, dim=1))


@register()
class HybridEncoderMKCD(HybridEncoder):
    __share__ = ["eval_spatial_size"]

    def __init__(
        self,
        in_channels=[512, 1024, 2048],
        feat_strides=[8, 16, 32],
        hidden_dim=256,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        enc_act="gelu",
        use_encoder_idx=[2],
        num_encoder_layers=1,
        pe_temperature=10000,
        expansion=1.0,
        depth_mult=1.0,
        act="silu",
        eval_spatial_size=None,
        mkcd_depth=2,
        mkcd_kernels=[3, 5, 7],
        mkcd_c2f_blocks=1,
    ):
        super().__init__(
            in_channels=in_channels,
            feat_strides=feat_strides,
            hidden_dim=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            enc_act=enc_act,
            use_encoder_idx=use_encoder_idx,
            num_encoder_layers=num_encoder_layers,
            pe_temperature=pe_temperature,
            expansion=expansion,
            depth_mult=depth_mult,
            act=act,
            eval_spatial_size=eval_spatial_size,
        )
        assert len(in_channels) == 3, "MKCD-FPN is written for three levels (P3, P4, P5)"
        # Drop D-FINE's FPN/PAN; keep input_proj and the AIFI transformer.
        del self.lateral_convs, self.fpn_blocks, self.downsample_convs, self.pan_blocks
        c = hidden_dim
        self.mkcd_units = nn.ModuleList(
            MKCDUnit(c, tuple(mkcd_kernels), mkcd_c2f_blocks, act) for _ in range(mkcd_depth)
        )
        self.depth_fusion = nn.ModuleList(
            DepthWeightedFusion(c, mkcd_depth + 1, act) for _ in range(3)
        )

    def forward(self, feats):
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # Same intra-scale transformer as HybridEncoder.forward
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature
                    ).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f"pos_embed{enc_ind}", None).to(src_flatten.device)
                memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = (
                    memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()
                )

        p3, p4, p5 = proj_feats
        streams = [[p3], [p4], [p5]]
        for unit in self.mkcd_units:  # phase 1
            p3, p4, p5 = unit(p3, p4, p5)
            for s, f in zip(streams, (p3, p4, p5)):
                s.append(f)
        return [fuse(s) for fuse, s in zip(self.depth_fusion, streams)]  # phase 2
