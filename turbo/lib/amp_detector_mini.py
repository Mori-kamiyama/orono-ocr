"""Fresh ImageNet RepViT detector; AMP convolutions, FP32 sensitive arithmetic."""

import torch

from kaede_model import LayoutBlock

class MixedPrecisionLayoutBlock(LayoutBlock):
    def forward(self, x, z, valid):
        b, c, h, w = x.shape
        # Page/token attention and dynamic affine coefficients overflowed in
        # the old full-FP16 path. Small token arithmetic remains FP32.
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            masked = xf.masked_fill(~valid[:, None], float('-inf'))
            pooled = torch.cat([masked.amax(3).transpose(1, 2), masked.amax(2).transpose(1, 2)], 1)
            keep = torch.cat([valid.any(2), valid.any(1)], 1)
            pooled = pooled.masked_fill(~keep[:, :, None], 0)
            q = self.split(self.zquery(self.znorm(z.float())))
            kv = self.split(pooled)
            a = (q @ kv.transpose(-1, -2) / (c // self.heads)**.5)
            a = a.masked_fill(~keep[:, None, None], float('-inf')).softmax(-1)
            z = self.zffn(z.float() + (a @ kv).transpose(1, 2).reshape(b, z.shape[1], c))
            zn = self.selfnorm(z)
            z = self.selfffn(z + self.selfattn(zn, zn, zn, need_weights=False)[0])
        local = self.reduce(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            q = self.split(local.float().flatten(2).transpose(1, 2))
            k, v = self.split(self.key(z)), self.split(self.value(z))
            a = (q @ k.transpose(-1, -2) / (self.cb // self.heads)**.5).softmax(-1)
            feedback = (a @ v).transpose(1, 2).reshape(b, h*w, self.cb)
            local = self.act1(local.float(), z, a)
        local = self.spatial(local)
        with torch.autocast(device_type=x.device.type, enabled=False):
            local = self.act2(local.float(), z, a)
            local = self.localffn(local.flatten(2).transpose(1, 2) + feedback)
            local = local.transpose(1, 2).reshape(b, self.cb, h, w)
            # The dynamic-affine path can emit activations beyond FP16 range at
            # isolated positions (observed expand conv saturating at 65504).
            # An fp16 expand conv turns those into inf, and the following BN
            # then spreads NaN over every logit. Keep expand in FP32 too.
            return (xf + self.expand(local.float())) * valid[:, None], z
