"""Cross-font glyph autoencoder: a content code z per character, usable as a lookup dictionary.

The content encoder sees an augmented rendering of a character in font A. The
decoder must reconstruct the clean rendering of the same character in font B,
whose style arrives only through a style code computed from other characters in
font B. Identity therefore has to live in z and style in s. An InfoNCE term
pulls the z of the same character in two fonts together. Only the training
fonts and training characters are ever seen here; held-out fonts and characters
are left for evaluation by the caller.
"""

import torch

from torch import nn

def conv_tower(width):
    layers, cin = [], 1
    for cout in (width, width * 2, width * 4, width * 8):  # 64 -> 32 -> 16 -> 8 -> 4
        layers += [nn.Conv2d(cin, cout, 3, 2, 1), nn.GroupNorm(8, cout), nn.SiLU(),
                   nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(8, cout), nn.SiLU()]
        cin = cout
    return nn.Sequential(*layers, nn.Flatten())

class GlyphAE(nn.Module):
    def __init__(self, dim=64, style_dim=64, width=32):
        super().__init__()
        flat = width * 8 * 4 * 4
        self.content = nn.Sequential(conv_tower(width), nn.Linear(flat, dim))
        self.style = nn.Sequential(conv_tower(width), nn.Linear(flat, style_dim))
        self.width = width
        self.inp = nn.Linear(dim + style_dim, flat)
        layers, cin = [], width * 8
        for cout in (width * 4, width * 2, width, width):  # 4 -> 8 -> 16 -> 32 -> 64
            layers += [nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.GroupNorm(8, cout), nn.SiLU(),
                       nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(8, cout), nn.SiLU()]
            cin = cout
        self.dec = nn.Sequential(*layers, nn.Conv2d(cin, 1, 3, 1, 1))

    def encode(self, x):
        return self.content(x)

    def decode(self, z, s):
        h = self.inp(torch.cat([z, s], 1)).view(-1, self.width * 8, 4, 4)
        return self.dec(h)
