"""Orono recognizers: reuse Katsuo's blocks, glyph CNN and conditioned CTC.

No image rotation for horizontal text: run the same CNN on upright pixels and
serialize its width axis. Exact-length groups prevent GroupNorm from observing
batch padding. This is deliberately measurable, not a claim of cheap batching.
"""

import torch

from torch import nn

from torch.nn import functional as F

from vertical_rec import Recognizer

class DepthwisePointwiseConv(nn.Module):
    """Factorized 3x3 conv: spatial depthwise mixing, then 1x1 channel mixing."""
    def __init__(self, conv):
        super().__init__()
        if conv.groups != 1 or conv.dilation != (1, 1) or conv.kernel_size != (3, 3):
            raise ValueError('only dense 3x3 stem convolutions can be factorized')
        cin, cout = conv.in_channels, conv.out_channels
        self.depthwise = nn.Conv2d(cin, cin, 3, stride=conv.stride, padding=conv.padding,
                                   groups=cin, bias=False)
        self.pointwise = nn.Conv2d(cin, cout, 1, bias=True)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

def factorize_dense_stem(stem):
    """Keep the cheap 1-channel first conv dense; factorize every later 3x3 conv in-place."""
    for index in (3, 6, 9, 12, 15, 18, 21):
        stem[index] = DepthwisePointwiseConv(stem[index])
    return stem

class DepthwiseSeparableBN(nn.Module):
    """MobileNet-style factorized 3x3 conv: depthwise -> BN -> act -> pointwise 1x1 (BN/act follow outside)."""
    def __init__(self, cin, cout, stride, act):
        super().__init__()
        self.depthwise = nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False)
        self.bn = nn.BatchNorm2d(cin)
        self.act = act()
        self.pointwise = nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.act(self.bn(self.depthwise(x))))

STEM_ACTS = {'silu': nn.SiLU, 'relu': nn.ReLU, 'hardswish': nn.Hardswish}

def deployable_stem(width, dws, act_name):
    """Same geometry as glyph_ae.conv_tower (64 px -> 4, four stages of stride-2 then stride-1 3x3),
    but BatchNorm instead of GroupNorm (foldable into the convs at inference, no per-line statistics)
    and a selectable activation. With dws, every 3x3 conv except the first 1->width one is
    depthwise-separable. Conv biases are dropped before BN."""
    act = STEM_ACTS[act_name]
    layers, cin = [], 1
    for cout in (width, width * 2, width * 4, width * 8):
        for stride, c_in in ((2, cin), (1, cout)):
            if dws and c_in > 1:
                conv = DepthwiseSeparableBN(c_in, cout, stride, act)
            else:
                conv = nn.Conv2d(c_in, cout, 3, stride, 1, bias=False)
            layers += [conv, nn.BatchNorm2d(cout), act()]
        cin = cout
    return nn.Sequential(*layers, nn.Flatten())

SIZES = {
    'tiny': dict(layers=4, d=192, heads=3, ff=512, points=(2,)),
    'small': dict(layers=6, d=256, heads=4, ff=768, points=(2, 4)),
}

class OronoRecognizer(Recognizer):
    def __init__(self, glyph, seen, size='tiny', drop=.1, *, head='dict', mode='full', k=8, rank=64, stem='dense', stem_width=32, stem_norm='group', stem_act='silu'):
        if head not in ('dict', 'linear', 'lowrank'):
            raise ValueError(f'unknown recognizer head: {head}')
        if mode not in ('full', 'retrieve'):
            raise ValueError(f'unknown recognizer head mode: {mode}')
        if not isinstance(k, int) or k < 1:
            raise ValueError('recognizer candidate k must be a positive integer')
        if not isinstance(rank, int) or rank < 1:
            raise ValueError('low-rank head rank must be a positive integer')
        if stem not in ('dense', 'dws'):
            raise ValueError(f'unknown recognizer stem: {stem}')
        if not isinstance(stem_width, int) or stem_width < 8 or stem_width % 8:
            raise ValueError('recognizer stem width must be a positive multiple of 8')
        if stem_norm not in ('group', 'batch'):
            raise ValueError(f'unknown recognizer stem norm: {stem_norm}')
        if stem_act not in STEM_ACTS:
            raise ValueError(f'unknown recognizer stem activation: {stem_act}')
        if stem_norm == 'group' and stem_act != 'silu':
            raise ValueError('the GroupNorm stem keeps SiLU (glyph-prior geometry)')
        super().__init__(len(glyph), glyph, seen, head=head, mode=mode, k=k, rank=rank, stem_width=stem_width, drop=drop, **SIZES[size])
        if stem_norm == 'batch':
            self.stem = deployable_stem(stem_width, stem == 'dws', stem_act)
        elif stem == 'dws':
            factorize_dense_stem(self.stem)
        self.size = size
        self.head_options = dict(head=head, mode=mode, k=k, rank=rank, stem=stem, stem_width=stem_width)
        if stem_norm != 'group' or stem_act != 'silu':
            self.head_options.update(stem_norm=stem_norm, stem_act=stem_act)
        if head == 'dict':
            self.register_buffer('update_seen', seen.float()[:, None].clone())
            self.delta.register_hook(lambda grad: grad * self.update_seen)
        self._horizontal = False

    def initialize(self, state, train_seen):
        # Width-dependent projections and every Transformer block stay fresh.
        own_keys = set(self.state_dict())
        own_state = self.state_dict()
        transfer = {k: v for k, v in state.items()
                    if (k.startswith('stem.') or k in ('glyph', 'delta', 'blank', 'scale')) and k in own_keys
                    and v.shape == own_state[k].shape}
        self.load_state_dict(transfer, strict=False)
        if hasattr(self, 'seen'):
            self.seen.copy_(torch.maximum(state['seen'], train_seen[:, None]))
            self.update_seen.copy_(train_seen[:, None])
        return sorted(transfer)

    def features(self, x):
        h = x
        for module in self.stem:
            if isinstance(module, nn.Flatten):
                break
            h = module(h)
        if self._horizontal:
            h = h.transpose(2, 3)
        b, c, t, w = h.shape
        if w != 4:
            raise ValueError('cross-axis must be 64 pixels')
        return self.stem_proj(h.permute(0, 2, 1, 3).reshape(b, t, c * w))

    def forward(self, x, frames, record=None, direction='vertical'):
        if direction not in ('vertical', 'horizontal'):
            raise ValueError('unknown direction must be resolved before recognition')
        if record is not None:
            raise ValueError('layer diagnostics are not yet implemented for exact-length groups')
        cpu_frames = frames.detach().cpu()
        if len(cpu_frames) != len(x) or (cpu_frames < 1).any():
            raise ValueError('invalid frame lengths')
        horizontal = direction == 'horizontal'
        if x.shape[2 if horizontal else 3] != 64:
            raise ValueError('cross-axis must be 64 pixels')
        maximum = int(cpu_frames.max())
        if maximum * 16 > x.shape[3 if horizontal else 2]:
            raise ValueError('frames exceed available pixels')
        self._horizontal = horizontal
        outputs, mids, indices = [], [], []
        frames = cpu_frames.to(x.device, non_blocking=True)
        for length in sorted(set(cpu_frames.tolist())):
            idx = (cpu_frames == length).nonzero().flatten().to(x.device, non_blocking=True)
            crop = x[idx, :, :, :length * 16] if horizontal else x[idx, :, :length * 16, :]
            final, intermediate, _ = super().forward(crop, frames[idx])
            outputs.append(F.pad(final, (0, 0, 0, maximum - length)))
            mids.append([F.pad(value, (0, 0, 0, maximum - length)) for value in intermediate])
            indices.append(idx)
        order = torch.cat(indices).argsort()
        final = torch.cat(outputs)[order]
        intermediate = [torch.cat([group[j] for group in mids])[order] for j in range(len(self.points))]
        keep = torch.arange(maximum, device=x.device)[None] < frames[:, None]
        return final, intermediate, keep
