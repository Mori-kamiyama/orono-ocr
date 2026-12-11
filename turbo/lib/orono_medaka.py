"""Medaka: the Tiny member of the SVTR-inspired OronoRec family.

Medaka keeps Sanma's local-before-global sequence design, but uses the native
OronoRec-Tiny width and depth: three grouped-convolution local mixers followed
by one global SDPA mixer.  The glyph table, CNN stem and self-conditioned CTC
head remain compatible with the other Orono recognizers.  There is no
LayerDrop, stochastic depth, direction expert, or language adapter.
"""

from torch import nn

from orono_rec import OronoRecognizer

from orono_sanma import GlobalMixerBlock, LocalMixerBlock

class MedakaRecognizer(OronoRecognizer):
    """Orono-compatible Tiny with a 3-local/1-global shared encoder."""

    def __init__(self, glyph, seen, drop=.1, local_layers=3, global_layers=1,
                 width=192, heads=3, hidden=512, kernel=5, head_options=None):
        if local_layers + global_layers != 4:
            raise ValueError('Medaka keeps the four-block Tiny contract')
        if width != 192:
            raise ValueError('Medaka keeps the d=192 Tiny stem/head contract')
        super().__init__(glyph, seen, 'tiny', drop=drop, **(head_options or {}))
        self.blocks = nn.ModuleList(
            [LocalMixerBlock(width, heads, hidden, kernel, drop) for _ in range(local_layers)]
            + [GlobalMixerBlock(width, heads, hidden, drop) for _ in range(global_layers)]
        )
        self.architecture = dict(
            local_layers=local_layers,
            global_layers=global_layers,
            width=width,
            heads=heads,
            hidden=hidden,
            local_kernel=kernel,
            layerdrop=0.,
            drop_path=0.,
            direction_experts=0,
            language_adapter=0,
        )

    @classmethod
    def from_glyph_prior(cls, state, train_seen, **kwargs):
        """Load only the reusable glyph/CNN prior, never an old sequence encoder."""
        model = cls(state['glyph'], state['seen'].squeeze(1), **kwargs)
        transferred = model.initialize(state, train_seen)
        if any(key.startswith('blocks.') for key in transferred):
            raise ValueError('sequence block unexpectedly transferred')
        return model, transferred
