"""From-scratch vertical line recognizer with a glyph dictionary and self-conditioned CTC.

A column image (width 64) becomes one frame per 16 px of height. A Transformer
encoder reads the frames top to bottom. At "scoring points" the hidden state is
projected into the 64-d glyph space and compared with the glyph dictionary
(autoencoder embeddings of every character, plus a learned residual for characters
seen in training). Intermediate scoring points add a CTC loss and feed the expected
glyph vector back into the residual stream (self-conditioned CTC). In "retrieve"
mode the first scoring point fixes the top-k candidates per frame and later
intermediate points re-score only those candidates.
"""

import math

import torch

from torch import nn

from torch.nn import functional as F

from glyph_ae import GlyphAE

def rope(x, base=10000.0):
    """x: [B, heads, T, d]."""
    t, d = x.shape[-2], x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    ang = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * inv[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)

class Block(nn.Module):
    def __init__(self, d, heads, ff, drop):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.heads, self.drop = heads, drop

    def forward(self, x, keep):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        mask = keep[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0)
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(b, t, d)), self.drop, self.training)
        return x + F.dropout(self.ff(self.n2(x)), self.drop, self.training)

class Recognizer(nn.Module):
    def __init__(self, n_chars, glyph=None, seen=None, *, head='dict', layers=12, d=384, heads=6, ff=1536,
                 drop=0.1, points=(4, 8), mode='full', k=8, stem_width=32, rank=64):
        super().__init__()
        ae = GlyphAE(dim=64, width=stem_width)
        self.stem = ae.content[0]  # conv tower: [B,1,H,64] -> flattened per-row features below
        self.stem_proj = nn.Linear(stem_width * 8 * 4, d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head, self.points, self.mode, self.k = head, set(points), mode, k
        self.n = n_chars
        if head in ('linear', 'lowrank'):
            if head == 'lowrank':
                self.cls = nn.Sequential(nn.Linear(d, rank, bias=False), nn.Linear(rank, n_chars + 1))
            else:
                self.cls = nn.Linear(d, n_chars + 1)
            self.points = set()
        else:
            self.register_buffer('glyph', F.normalize(glyph.float(), dim=1))
            self.register_buffer('seen', seen.float()[:, None])
            self.delta = nn.Parameter(torch.zeros(n_chars, 64))
            self.blank = nn.Parameter(torch.randn(64) * 0.1)
            self.q = nn.ModuleDict({str(p): nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64))
                                    for p in sorted(self.points) + [layers]})
            self.scale = nn.Parameter(torch.tensor(math.log(16.0)))
            self.back = nn.Linear(64, d)  # shared across conditioning points, as in self-conditioned CTC

    def table(self):
        return F.normalize(self.glyph + self.delta * self.seen, dim=1)

    def features(self, x):
        h = x
        for m in self.stem:
            if isinstance(m, nn.Flatten):
                break
            h = m(h)
        # h: [B, C, H/16, 4] -> per frame features
        b, c, t, w = h.shape
        return self.stem_proj(h.permute(0, 2, 1, 3).reshape(b, t, c * w))

    def score(self, z, table, cand=None):
        """z: [B,T,64] -> logits over blank + chars (or blank + candidates), always fp32."""
        with torch.autocast('cuda', enabled=False):
            return self._score(z.float(), table.float(), cand)

    def _score(self, z, table, cand):
        z = F.normalize(z, dim=-1)
        s = self.scale.exp()
        blank = (z @ F.normalize(self.blank, dim=0))[..., None] * s
        if cand is None:
            return torch.cat([blank, z @ table.T * s], -1)
        return torch.cat([blank, torch.einsum('btd,btkd->btk', z, table[cand]) * s], -1)

    def forward(self, x, frames, record=None):
        h = self.features(x)
        keep = torch.arange(h.shape[1], device=h.device)[None] < frames[:, None]
        outs, cand = [], None
        table = None if self.head in ('linear', 'lowrank') else self.table()
        for li, blk in enumerate(self.blocks, 1):
            h = blk(h, keep)
            if li in self.points:
                z = self.q[str(li)](h)
                if self.mode == 'retrieve' and cand is not None:
                    sub = self.score(z, table, cand)
                    p = sub.softmax(-1)
                    cond = torch.einsum('btk,btkd->btd', p[..., 1:], table[cand].float()) + p[..., :1] * F.normalize(self.blank, dim=0)
                    full = self.score(z, table) if self.training else None
                else:
                    full = self.score(z, table)
                    p = full.softmax(-1)
                    cond = p[..., 1:] @ table.float() + p[..., :1] * F.normalize(self.blank, dim=0)
                    if self.mode == 'retrieve':
                        cand = full[..., 1:].topk(self.k, -1).indices
                outs.append(full)
                if record is not None:
                    record[li] = full.detach() if full is not None else None
                h = h + self.back(cond.to(h.dtype))
        h = self.norm(h)
        if self.head in ('linear', 'lowrank'):
            final = self.cls(h).float()
        else:
            final = self.score(self.q[str(len(self.blocks))](h), table)
        if record is not None:
            record[len(self.blocks)] = final.detach()
        return final, outs, keep
