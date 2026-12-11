"""Koume-mini: official RepViT-M0.6 + RSEFPN64 + LEM1, head-selectable ablation base.

The official THU-MIG RepViT implementation is vendored because timm has no
repvit_m0_6 variant. Head kernels: 6 (PSE6), 2 (PSE2 text+smallest kernel),
or 2 (centerline + log-width). The LEM expand path and head stay in FP32 for
the same activation-overflow reason as the main model.
"""

import torch

from torch import nn

import repvit_official

from kaede_model import conv_bn

from amp_detector_mini import MixedPrecisionLayoutBlock

STAGE_INDICES = (2, 5, 15, 17)

STAGE_CHANNELS = (40, 80, 160, 320)

class MiniBackbone(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.model = repvit_official.repvit_m0_6(num_classes=1000, distillation=True)
        if weights is not None:   # ImageNet initialisation; the Orono weights replace it entirely
            state = torch.load(weights, map_location='cpu', weights_only=True)
            if 'state_dict' in state:
                state = state['state_dict']
            elif 'model' in state:
                state = state['model']
            self.model.load_state_dict(state, strict=True)
        self.model.classifier = nn.Identity()
        self.feature_info = [dict(num_chs=c) for c in STAGE_CHANNELS]

    def forward_intermediates(self, image, indices=(0, 1, 2, 3), intermediates_only=True):
        outs = []
        x = image
        for i, f in enumerate(self.model.features):
            x = f(x)
            if i in STAGE_INDICES:
                outs.append(x)
        return outs

class MiniDetector(nn.Module):
    def __init__(self, weights, channels=64, blocks=1, kernels=6, neck='rsefpn'):
        super().__init__()
        from openocr_db_fpn import RSEFPN, DBFPN
        self.backbone = MiniBackbone(weights)
        self.neck = (RSEFPN if neck == 'rsefpn' else DBFPN)(list(STAGE_CHANNELS), channels)
        self.pre = conv_bn(channels, channels, 3)
        self.tokens = nn.Parameter(torch.randn(8, channels) * .02)
        self.blocks = nn.ModuleList([MixedPrecisionLayoutBlock(channels) for _ in range(blocks)])
        self.head = nn.Sequential(nn.ConvTranspose2d(channels, channels // 4, 2, 2),
                                  nn.BatchNorm2d(channels // 4), nn.ReLU(),
                                  nn.ConvTranspose2d(channels // 4, kernels, 2, 2))

    def forward_features(self, image, valid=None):
        features = self.backbone.forward_intermediates(image)
        with torch.autocast(device_type=image.device.type, enabled=False):
            x = self.pre(self.neck([f.float() for f in features]))
        if valid is None:
            valid = torch.ones((x.shape[0], *x.shape[-2:]), device=x.device, dtype=torch.bool)
        else:
            valid = nn.functional.interpolate(valid[:, None].float(), size=x.shape[-2:], mode='nearest')[:, 0].bool()
        z = self.tokens[None].expand(x.shape[0], -1, -1)
        for block in self.blocks:
            x, z = block(x, z, valid)
        self.act_absmax = x.detach().abs().max()
        return x

    def forward(self, image, valid=None):
        x = self.forward_features(image, valid)
        with torch.autocast(device_type=image.device.type, enabled=False):
            return self.head(x.float())
