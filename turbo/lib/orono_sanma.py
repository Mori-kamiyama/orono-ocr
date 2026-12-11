"""Sanma: a compact SVTR-inspired recognizer for upright vertical/horizontal lines.

The visual stem, glyph table and self-conditioned CTC head stay compatible with
OronoRec.  The sequence encoder is new: four grouped 1-D convolution mixers
model local character components, then two global SDPA blocks model long-range
context.  There is no LayerDrop or stochastic depth.
"""

from torch import nn

from torch.nn import functional as F

from vertical_rec import rope

class FeedForward(nn.Module):
    def __init__(self, width, hidden, drop):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, width),
        )

    def forward(self, x):
        return self.net(x)

class LocalMixerBlock(nn.Module):
    """SVTR-style grouped convolution over the long text axis."""
    def __init__(self, width=256, heads=4, hidden=768, kernel=5, drop=.1):
        super().__init__()
        if width % heads:
            raise ValueError('width must be divisible by heads')
        if kernel % 2 != 1:
            raise ValueError('local kernel must be odd')
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.mixer = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=heads)
        self.ff = FeedForward(width, hidden, drop)
        self.drop = drop

    def forward(self, x, keep):
        # Exact-length training batches avoid padded convolution.  The mask also
        # keeps the block safe for mixed-length inference through Orono grouping.
        y = self.mixer(self.n1(x).transpose(1, 2)).transpose(1, 2)
        y = y * keep.unsqueeze(-1).to(y.dtype)
        x = x + F.dropout(y, self.drop, self.training)
        return x + F.dropout(self.ff(self.n2(x)), self.drop, self.training)

class GlobalMixerBlock(nn.Module):
    """Global RoPE attention expressed with SDPA so CUDA can select Flash."""
    def __init__(self, width=256, heads=4, hidden=768, drop=.1):
        super().__init__()
        if width % heads:
            raise ValueError('width must be divisible by heads')
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = FeedForward(width, hidden, drop)
        self.heads, self.drop = heads, drop

    def forward(self, x, keep):
        b, t, width = x.shape
        q, k, v = self.qkv(self.n1(x)).view(
            b, t, 3, self.heads, width // self.heads
        ).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=keep[:, None, None, :],
            dropout_p=self.drop if self.training else 0,
        )
        x = x + F.dropout(
            self.out(attended.transpose(1, 2).reshape(b, t, width)),
            self.drop,
            self.training,
        )
        return x + F.dropout(self.ff(self.n2(x)), self.drop, self.training)
