"""Fast line recognition: masked mixed-length batches, length buckets and batched GPU rectify.

Three pieces, each built to reproduce the reference path exactly (never resize a line):

* ``MaskedRecognizer`` runs an Orono/Medaka recognizer on a zero-padded batch of lines with
  different frame counts. A per-sample validity mask along the long axis follows the conv stem:
  invalid positions are zeroed before every convolution (so each conv sees the same zero padding
  as an exact-length crop), GroupNorm statistics are taken over valid positions only (same eps
  and affine), and the mask is downsampled with every stride. The Transformer blocks already mask
  attention with ``keep``; Medaka's grouped Conv1d local mixers do not zero their input, so a
  forward pre-hook zeroes padded frames there too. No parameters are added or changed.
* ``plan_batches`` sorts lines by frame count, pads them only up to a bucket length and forms
  batches under a line and a frame budget. Policies: ``exact``, ``mult:N``, ``geom:R[:BASE]``, ``max``.
* ``warp_batch`` reproduces ``orono_contract.rectify`` (cv2.warpPerspective, INTER_LINEAR,
  BORDER_CONSTANT 255) for many lines at once with OpenCV's own fixed-point arithmetic: float64
  source coordinates rounded to 1/32 px, integer bilinear weights, (S + 2^14) >> 15. It is
  bit-exact with cv2 4.11 on the test images (see test_fast_rec.py).
"""

import math

import cv2

import numpy as np

import torch

from torch import nn

FRAME = 16

CROSS = 64

INTER_BITS = 5

INTER_TAB = 1 << INTER_BITS

def masked_group_norm(x, mask, gn):
    """GroupNorm over valid positions only. x [B,C,H,W]; mask [B,1,H,1] or [B,1,1,W] (bool).

    Statistics in FP32 (like autocast's group_norm); returns FP32, two-pass variance.
    """
    b, c = x.shape[:2]
    g = gn.num_groups
    xf = x.float().reshape(b, g, c // g, *x.shape[2:])
    m = mask.to(torch.float32).expand(b, 1, *x.shape[2:]).reshape(b, 1, 1, *x.shape[2:])
    count = m.sum(dim=(2, 3, 4), keepdim=True) * (c // g)
    mean = (xf * m).sum(dim=(2, 3, 4), keepdim=True) / count
    centered = xf - mean
    var = (centered * centered * m).sum(dim=(2, 3, 4), keepdim=True) / count
    y = (centered * torch.rsqrt(var + gn.eps)).reshape(x.shape)
    if gn.affine:
        y = y * gn.weight.float()[None, :, None, None] + gn.bias.float()[None, :, None, None]
    return y

def _conv_geometry(module):
    """(stride, padding, kernel) of a stem conv; supports dense Conv2d and the DWS factorization."""
    conv = getattr(module, 'depthwise', module)
    if not isinstance(conv, nn.Conv2d):
        raise TypeError(f'unsupported stem conv {type(module).__name__}')
    if conv.kernel_size != (3, 3) or conv.padding != (1, 1) or conv.dilation != (1, 1):
        raise ValueError('masked stem expects 3x3 convs with padding 1')
    if conv.stride[0] != conv.stride[1]:
        raise ValueError('masked stem expects square strides')
    return conv.stride[0]

class MaskedRecognizer:
    """Wrap an OronoRecognizer (dense or DWS stem) or MedakaRecognizer for padded mixed-length batches.

    Eval-mode BatchNorm2d (Kibinago's DWS×BN stem) is per-position affine, so it is treated like an activation.

    ``__call__(x, frames, direction)`` returns ``(final, intermediate, keep)`` like the model's own
    forward; logits on each line's first ``frames[i]`` frames match an exact-length forward.
    Inputs: vertical x [B,1,T*16,64], horizontal x [B,1,64,T*16], zero ink beyond each line.
    """

    def __init__(self, model):
        from vertical_rec import Recognizer
        if not isinstance(model, Recognizer):
            raise TypeError('expected a vertical_rec.Recognizer subclass')
        self.model = model
        self._base_forward = Recognizer.forward
        self._seq_convs = []
        for name, module in model.blocks.named_modules():
            if isinstance(module, nn.Conv1d):
                if module.kernel_size[0] > 1:
                    self._seq_convs.append(module)
            elif isinstance(module, (nn.Conv2d, nn.Conv3d)):
                raise TypeError(f'unexpected {type(module).__name__} in sequence blocks: {name}')
        for module in model.stem:
            if isinstance(module, nn.Flatten):
                break
            if isinstance(module, nn.GroupNorm) or isinstance(module, (nn.SiLU, nn.ReLU, nn.GELU, nn.Identity, nn.BatchNorm2d)):
                continue
            _conv_geometry(module)  # raises on anything else

    @property
    def leaks_padding_in_blocks(self):
        """True if the unpatched sequence blocks would mix padded frames into valid ones (Medaka)."""
        return bool(self._seq_convs)

    def stem_features(self, x, frames, horizontal, max_frames=None):
        """``max_frames``: host-side max of ``frames`` (skips the device->host read of the check)."""
        model = self.model
        axis = 3 if horizontal else 2
        if x.shape[2 if horizontal else 3] != CROSS:
            raise ValueError('cross-axis must be 64 pixels')
        valid = frames.to(x.device) * FRAME
        if (int(valid.max()) if max_frames is None else max_frames * FRAME) > x.shape[axis]:
            raise ValueError('frames exceed available pixels')

        def mask_at(n, factor):
            m = torch.arange(n, device=x.device)[None] < (valid // factor)[:, None]
            return m[:, None, None, :] if horizontal else m[:, None, :, None]

        factor, h = 1, x
        m = mask_at(h.shape[axis], 1)
        for module in model.stem:
            if isinstance(module, nn.Flatten):
                break
            if isinstance(module, nn.GroupNorm):
                h = masked_group_norm(h, m, module)
            elif isinstance(module, (nn.SiLU, nn.ReLU, nn.GELU, nn.Identity, nn.BatchNorm2d)):
                h = module(h)
            else:
                stride = _conv_geometry(module)
                h = module(h * m.to(h.dtype))
                factor *= stride
                if h.shape[axis] * factor != x.shape[axis]:
                    raise ValueError('padded length must be a multiple of the stem stride')
                m = mask_at(h.shape[axis], factor)
        h = h * m.to(h.dtype)
        if horizontal:
            h = h.transpose(2, 3)
        b, c, t, w = h.shape
        if w != 4:
            raise ValueError('cross-axis must be 64 pixels')
        return model.stem_proj(h.permute(0, 2, 1, 3).reshape(b, t, c * w))

    def __call__(self, x, frames, direction='vertical', frames_host=None):
        """``frames_host``: the same lengths as a host list; then no check reads the GPU (no sync)."""
        if direction not in ('vertical', 'horizontal'):
            raise ValueError('unknown direction must be resolved before recognition')
        if self.model.training:
            raise RuntimeError('MaskedRecognizer is inference-only (dropout would differ)')
        frames = torch.as_tensor(frames).to(x.device)
        if frames_host is not None:
            if min(frames_host) < 1 or len(frames_host) != len(x) or len(frames) != len(x):
                raise ValueError('invalid frame lengths')
        elif (frames < 1).any() or len(frames) != len(x):
            raise ValueError('invalid frame lengths')
        max_frames = max(frames_host) if frames_host is not None else None
        horizontal = direction == 'horizontal'
        model = self.model
        hooks = []
        holder = {}

        def zero_padded_frames(module, args):
            inp = args[0]
            return (inp * holder['keep'][:, None, :inp.shape[-1]].to(inp.dtype),) + tuple(args[1:])

        model.features = lambda inp: self.stem_features(inp, frames, horizontal, max_frames)
        try:
            if self._seq_convs:
                t = x.shape[3 if horizontal else 2] // FRAME
                holder['keep'] = torch.arange(t, device=x.device)[None] < frames[:, None]
                hooks = [conv.register_forward_pre_hook(zero_padded_frames) for conv in self._seq_convs]
            return self._base_forward(model, x, frames)
        finally:
            del model.features
            for hook in hooks:
                hook.remove()

def parse_policy(policy):
    policy = (policy or 'mult:8').strip()
    if policy in ('exact', 'max'):
        return (policy,)
    kind, _, rest = policy.partition(':')
    if kind == 'mult':
        n = int(rest or 8)
        if n < 1:
            raise ValueError('mult:N needs N >= 1')
        return ('mult', n)
    if kind == 'geom':
        parts = (rest or '1.25').split(':')
        ratio, base = float(parts[0]), int(parts[1]) if len(parts) > 1 else 8
        if ratio <= 1 or base < 1:
            raise ValueError('geom:R[:BASE] needs R > 1 and BASE >= 1')
        return ('geom', ratio, base)
    raise ValueError(f'unknown bucket policy {policy!r}')

def bucket_length(frames, policy):
    """Padded frame count for one line (never shorter than the line)."""
    p = parse_policy(policy) if isinstance(policy, str) else policy
    if p[0] in ('exact', 'max'):
        return frames
    if p[0] == 'mult':
        return -(-frames // p[1]) * p[1]
    ratio, edge = p[1], p[2]
    while edge < frames:
        edge = max(edge + 1, math.ceil(edge * ratio))
    return edge

def plan_batches(frames, directions, policy='mult:8', max_lines=64, max_frames=8192):
    """Return [(direction, padded_frames, [indices])] covering every line once.

    Lines are sorted by frame count; a batch holds lines of one direction and one bucket,
    at most ``max_lines`` lines and ``lines * padded_frames <= max_frames`` (a single line
    longer than the budget still forms its own batch). ``max`` pads to the batch maximum.
    """
    p = parse_policy(policy)
    order = sorted(range(len(frames)), key=lambda i: (directions[i], frames[i], i))
    batches = []
    if p[0] == 'max':
        cur, cur_dir, cur_max = [], None, 0
        for i in order:
            f = frames[i]
            if cur and (directions[i] != cur_dir or len(cur) >= max_lines or max(cur_max, f) * (len(cur) + 1) > max_frames):
                batches.append((cur_dir, cur_max, cur))
                cur, cur_max = [], 0
            cur.append(i)
            cur_dir, cur_max = directions[i], max(cur_max, f)
        if cur:
            batches.append((cur_dir, cur_max, cur))
        return batches
    groups = {}
    for i in order:
        groups.setdefault((directions[i], bucket_length(frames[i], p)), []).append(i)
    for (direction, length), idx in groups.items():
        per = max(1, min(max_lines, max_frames // length))
        for offset in range(0, len(idx), per):
            batches.append((direction, length, idx[offset:offset + per]))
    return batches

def rectify_geometry(line):
    """CPU part of orono_contract.rectify: (inverse 3x3 float64, crop width, crop height)."""
    if line.direction not in ('vertical', 'horizontal'):
        raise ValueError('direction unknown; use the common direction resolver first')
    q = np.asarray(line.quad, dtype=np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all() or abs(cv2.contourArea(q)) < 1:
        raise ValueError('invalid quad')
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    scale = 64 / (w if line.direction == 'vertical' else h)
    width, height = max(2, round(w * scale)), max(2, round(h * scale))
    dest = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(q, dest)
    ok, inverse = cv2.invert(matrix)  # warpPerspective inverts with DECOMP_LU, as cv2.invert does
    if not ok:
        inverse = np.zeros((3, 3))
    return np.asarray(inverse, np.float64), int(width), int(height)

def warp_crops_multi(flat, base, size, inverses, out_h, out_w):
    """``warp_crops`` for lines that come from different pages, in one launch.

    ``flat`` int32 [N]: several ``pad_page`` buffers concatenated; per line ``base`` int64 [B] (offset of
    its page in ``flat``) and ``size`` int64 [B,2] (page H, W). ``inverses`` float64 [B,3,3]. Same
    arithmetic as ``warp_crops`` (the block layout depends only on out_h/out_w), so each crop equals
    ``warp_crops`` of its own page bit for bit (test_gpu_pipeline.py). All inputs may stay on the GPU:
    no host synchronisation.
    """
    dev = flat.device
    m = inverses.to(device=dev, dtype=torch.float64)
    bh = min(16, out_h)
    bw = min(1024 // bh, out_w)
    xs = torch.arange(out_w, device=dev, dtype=torch.float64)
    xb = torch.div(xs, bw, rounding_mode='floor') * bw
    x1 = xs - xb
    ys = torch.arange(out_h, device=dev, dtype=torch.float64)
    M = [m[:, i // 3, i % 3].reshape(-1, 1, 1) for i in range(9)]
    yv, xbv, x1v = ys[None, :, None], xb[None, None, :], x1[None, None, :]
    X0 = M[0] * xbv + M[1] * yv + M[2]
    Y0 = M[3] * xbv + M[4] * yv + M[5]
    W0 = M[6] * xbv + M[7] * yv + M[8]
    Wt = W0 + M[6] * x1v
    Wt = torch.where(Wt != 0, INTER_TAB / torch.where(Wt != 0, Wt, torch.ones_like(Wt)), torch.zeros_like(Wt))
    fx = ((X0 + M[0] * x1v) * Wt).clamp(-2**31, 2**31 - 1)
    fy = ((Y0 + M[3] * x1v) * Wt).clamp(-2**31, 2**31 - 1)
    X = torch.round(fx).to(torch.int64)
    Y = torch.round(fy).to(torch.int64)
    ix = torch.div(X, INTER_TAB, rounding_mode='floor').clamp(-32768, 32767)
    iy = torch.div(Y, INTER_TAB, rounding_mode='floor').clamp(-32768, 32767)
    ax = (X & (INTER_TAB - 1)).to(torch.int32)
    ay = (Y & (INTER_TAB - 1)).to(torch.int32)
    size = size.to(device=dev, dtype=torch.int64)
    h = size[:, 0].reshape(-1, 1, 1)
    w = size[:, 1].reshape(-1, 1, 1)
    b0 = base.to(device=dev, dtype=torch.int64).reshape(-1, 1, 1)
    stride = w + 2
    cx0 = torch.minimum((ix + 1).clamp_min(0), w + 1)
    cx1 = torch.minimum((ix + 2).clamp_min(0), w + 1)
    cy0 = torch.minimum((iy + 1).clamp_min(0), h + 1)
    cy1 = torch.minimum((iy + 2).clamp_min(0), h + 1)
    p00 = flat[b0 + cy0 * stride + cx0]
    p01 = flat[b0 + cy0 * stride + cx1]
    p10 = flat[b0 + cy1 * stride + cx0]
    p11 = flat[b0 + cy1 * stride + cx1]
    bx, by = INTER_TAB - ax, INTER_TAB - ay
    s = by * (bx * p00 + ax * p01) + ay * (bx * p10 + ax * p11)
    return ((s * 32 + (1 << 14)) >> 15).clamp(0, 255)

def warp_batch_multi(flat, base, size, inverses, crop_w, crop_h, padded_frames, direction):
    """``warp_batch`` for lines from several pages (see ``warp_crops_multi``); all tensors on one device.

    crop_w / crop_h int64 [B] are each line's rectified width / height (``rectify_geometry``); the
    caller checks on the CPU that the cross axis is 64 px and the line fits its bucket.
    """
    long_px = padded_frames * FRAME
    out_h, out_w = (long_px, CROSS) if direction == 'vertical' else (CROSS, long_px)
    crops = warp_crops_multi(flat, base, size, inverses, out_h, out_w)
    dev = flat.device
    inside = (torch.arange(out_h, device=dev)[None, :, None] < crop_h.to(dev)[:, None, None]) & \
             (torch.arange(out_w, device=dev)[None, None, :] < crop_w.to(dev)[:, None, None])
    ink = 1 - crops.to(torch.float32) / 255
    return torch.where(inside, ink, torch.zeros_like(ink))[:, None]

def line_frames(geometry, direction):
    _, width, height = geometry
    return ((height if direction == 'vertical' else width) + FRAME - 1) // FRAME
