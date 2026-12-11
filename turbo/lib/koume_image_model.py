"""Koume (Koume-mini E1: RepViT-M0.6 + FPN64 + LEM3, PSE2 head) with a small image-region head.

The detector tensors stay frozen; only `image_head` (a small dilated conv head) is trained, on the same
exact DOM image teachers as Koume's image head. `koume_context` returns the reading-order
visual context with the same keys and layout as `order_features.extract_ume_context`, so the
order model can read the detector's own features instead of running Koume M1.5 separately.
"""

import torch

from torch import nn

import torch.nn.functional as F

from mini_model import MiniDetector

class KoumeImageDetector(MiniDetector):
    def __init__(self, weights, channels=64, blocks=3, kernels=2, neck='fpn'):
        super().__init__(weights, channels=channels, blocks=blocks, kernels=kernels, neck=neck)
        # Koume's 64-channel LEM is too narrow for a linear (1x1) image head (dev IoU 0.20 vs Koume's
        # 0.54), so give the head a little context: two dilated 3x3 convs, then 1x1. ~28k params.
        self.image_head = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(32, 1, 1))
        # Neutral output (sigmoid=.5) until trained, as for Koume's image head.
        nn.init.zeros_(self.image_head[-1].weight)
        nn.init.zeros_(self.image_head[-1].bias)

    @classmethod
    def from_koume(cls, state, backbone_weights):
        cfg = state['config']
        if cfg.get('backbone_name', 'repvit_m0_6.official') != 'repvit_m0_6.official' or cfg.get('head') != 'pse2':
            raise ValueError('not a Koume (RepViT-M0.6, PSE2) checkpoint')
        model = cls(str(backbone_weights), channels=cfg['channels'], blocks=cfg['lem_blocks'], kernels=2,
                    neck=cfg.get('neck', 'rsefpn'))
        missing = model.load_state_dict(state['model'], strict=False)
        if {k for k in missing.missing_keys if not k.startswith('image_head.')} or missing.unexpected_keys:
            raise ValueError(f'Koume checkpoint does not match: {missing}')
        return model

    def forward_features(self, image, valid=None):
        """LEM features and page tokens, on the exact arithmetic path of MiniDetector.forward."""
        features = self.backbone.forward_intermediates(image)
        with torch.autocast(device_type=image.device.type, enabled=False):
            x = self.pre(self.neck([f.float() for f in features]))
        if valid is None:
            valid_q = torch.ones((x.shape[0], *x.shape[-2:]), device=x.device, dtype=torch.bool)
        else:
            valid_q = F.interpolate(valid[:, None].float(), size=x.shape[-2:], mode='nearest')[:, 0].bool()
        z = self.tokens[None].expand(x.shape[0], -1, -1)
        for block in self.blocks:
            x, z = block(x, z, valid_q)
        return x, z, valid_q

    def forward(self, image, valid=None):
        x, _, _ = self.forward_features(image, valid)
        with torch.autocast(device_type=image.device.type, enabled=False):
            return dict(text_logits=self.head(x.float()), image_logits=self.image_head(x.float()))

def koume_context(detector, image, valid=None):
    """Reading-order visual context from frozen Koume, in Koume's context layout.

    lem (B,64,H/4,W/4), page_tokens (B,8,64), img_prob (B,1,H/4,W/4) as in Koume. Koume's PSE2
    head has [text, smallest kernel]; the order model reads six PSE channels ordered from the
    full text region to the core, so they are laid out as [text, text, kernel, kernel, kernel,
    kernel] (index 0 = full text, index 5 = core, as the order model's statistics assume).
    """
    x, z, valid_q = detector.forward_features(image, valid)
    with torch.autocast(device_type=image.device.type, enabled=False):
        text_logits = detector.head(x.float())
        img_logits = detector.image_head(x.float())
    pse2 = F.avg_pool2d(text_logits.float().sigmoid(), kernel_size=4, stride=4) * valid_q[:, None].float()
    pse6 = pse2[:, [0, 0, 1, 1, 1, 1]]
    img_prob = img_logits.float().sigmoid() * valid_q[:, None].float()
    return dict(lem=x.float(), page_tokens=z.float(), pse_prob=pse6, img_prob=img_prob,
                text_logits=text_logits, image_logits=img_logits)
