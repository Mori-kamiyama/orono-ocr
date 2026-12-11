"""KoruriNet: PointerOrder + a region-hint path chosen by a learned trust gate + region DAG precedence.

Transition model (next pointer; prev mirrors it):

    P(j | i) = (1 - g_i) P_local(j | i)
             + g_i [ (1 - h_i) P_block(j | i) + h_i P_hint(j | i) ]

- P_local / P_block / g_i are PointerOrder's local pointer, soft-block far pointer and jump gate.
- P_hint is the same far pointer but with the *hint regions* (external region boxes,
  possibly noisy) used as hard blocks, plus a region-level precedence bias.
- h_i (hint gate) sees the source line, the trust of its region and page-level hint
  statistics.  Region trust t_k is predicted from the region token (box geometry +
  members) and coherence statistics against PointerOrder's own same-block head, so a split,
  merged or dust region can be recognised and ignored.
- With no hint regions h_i = 0 and the model is exactly PointerOrder.

Region tokens are built from ``region_member`` (R, N) hard memberships and
``region_geo`` (R, REGION_GEO_DIM) features supplied by the data pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import torch

from torch import nn

import torch.nn.functional as F

from order_features import PointerOrder, PointerOrderConfig

REGION_GEO_DIM = 10

@dataclass
class KoruriConfig(PointerOrderConfig):
    region_width: int = 128
    region_layers: int = 2
    hint_gate_prior: float = 0.05
    precedence_scale_init: float = 0.0

class KoruriNet(PointerOrder):
    CHECKPOINT_FORMAT = 'koruri-v1'

    def __init__(self, config: KoruriConfig | None = None):
        config = config or KoruriConfig()
        super().__init__(config)
        d, r = config.width, config.region_width
        self.region_geo = nn.Sequential(nn.Linear(REGION_GEO_DIM, r), nn.LayerNorm(r), nn.GELU(), nn.Linear(r, r))
        self.region_member_proj = nn.Linear(d, r)
        self.region_norm = nn.LayerNorm(r)
        layer = nn.TransformerEncoderLayer(r, nhead=4, dim_feedforward=2 * r, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.region_encoder = nn.TransformerEncoder(layer, num_layers=config.region_layers)
        # trust: region token + 4 coherence statistics against the learned same-block head
        self.trust_head = nn.Sequential(nn.LayerNorm(r + 4), nn.Linear(r + 4, r // 2), nn.GELU(), nn.Linear(r // 2, 1))
        self.prec_head = nn.Sequential(nn.LayerNorm(3 * r + 4), nn.Linear(3 * r + 4, r), nn.GELU(), nn.Linear(r, 1))
        self.prec_scale = nn.Parameter(torch.tensor(float(config.precedence_scale_init)))
        # hint gate: source line + [own-region trust, has-region, max trust, mean trust, n_regions/10]
        self.hint_next_gate = nn.Sequential(nn.Linear(d + 5, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.hint_prev_gate = nn.Sequential(nn.Linear(d + 5, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        prior = min(max(float(config.hint_gate_prior), 1e-4), 1 - 1e-4)
        with torch.no_grad():
            for g in (self.hint_next_gate, self.hint_prev_gate):
                g[-1].weight.zero_()
                g[-1].bias.fill_(math.log(prior / (1 - prior)))

    @classmethod
    def from_oruri_state(cls, state_dict: dict, config: KoruriConfig) -> 'KoruriNet':
        model = cls(config)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        new = ('region_', 'trust_head.', 'prec_head.', 'prec_scale', 'hint_next_gate.', 'hint_prev_gate.')
        bad = [k for k in missing if not k.startswith(new)]
        if bad or unexpected:
            raise ValueError(f'PointerOrder->KoruriNet warm start mismatch: missing={bad} unexpected={list(unexpected)}')
        return model

    # ------------------------------------------------------------------ regions
    def encode_regions(self, h_lines: torch.Tensor, same_prob: torch.Tensor, member: torch.Tensor,
                       geo: torch.Tensor) -> dict:
        """member: (R, n) {0,1}; geo: (R, REGION_GEO_DIM). Returns region tokens, trust, precedence."""
        r_cnt = member.shape[0]
        m = member.float()
        size = m.sum(dim=1).clamp_min(1.0)
        pooled = (m @ self.region_member_proj(h_lines).float()) / size[:, None]
        tok = self.region_norm(self.region_geo(geo.float()) + pooled)
        tok = self.region_encoder(tok[None])[0]
        # coherence vs the learned same-block probabilities (detached: trust must not bend S)
        s = same_prob.detach().float()
        n = s.shape[0]
        eye = torch.eye(n, device=s.device, dtype=torch.bool)
        s_off = s.masked_fill(eye, 0.0)
        pair_in = m[:, :, None] * m[:, None, :] * (~eye).float()[None]
        in_mean = (pair_in * s_off[None]).sum(dim=(1, 2)) / pair_in.sum(dim=(1, 2)).clamp_min(1.0)
        outside = 1.0 - m
        leak = (m @ (s_off * 1.0)) * outside  # (R, n): affinity from members to each outside line
        leak_max = (leak.max(dim=1).values / size).clamp(0, 1)
        out_frac = ((m[:, :, None] * s_off[None] * outside[:, None, :]) > 0.5).any(dim=2).float().sum(dim=1) / size
        coh = torch.stack([in_mean, leak_max, out_frac, torch.log1p(size) / 5.0], dim=1)
        trust_logit = self.trust_head(torch.cat([tok, coh.to(tok.dtype)], dim=1)).squeeze(-1).float()
        a = tok[:, None, :].expand(r_cnt, r_cnt, -1)
        b = tok[None, :, :].expand(r_cnt, r_cnt, -1)
        dgeo = (geo[:, None, :4] - geo[None, :, :4]).float()
        prec_logit = self.prec_head(torch.cat([a, b, a * b, dgeo.to(tok.dtype)], dim=-1)).squeeze(-1).float()
        prec_logit = 0.5 * (prec_logit - prec_logit.T)  # antisymmetric: P(k<l) = 1 - P(l<k)
        return dict(tokens=tok, trust_logit=trust_logit, prec_logit=prec_logit)

    def _hint_gate(self, gate: nn.Module, h_src: torch.Tensor, line_trust: torch.Tensor, has_region: torch.Tensor,
                   page_stats: torch.Tensor) -> torch.Tensor:
        m = h_src.shape[0]
        feats = torch.cat([
            self.gate_norm(h_src).float(),
            line_trust[:, None], has_region[:, None],
            page_stats[None, :].expand(m, -1),
        ], dim=1)
        return gate(feats.to(h_src.dtype)).squeeze(-1).float()

    def forward(self, page_inputs: dict, ume_ctx: dict | None = None, *, drop_vis: bool = False,
                drop_text: bool = False, block_override: torch.Tensor | None = None) -> dict:
        enc = self.encode(page_inputs, ume_ctx=ume_ctx, drop_vis=drop_vis, drop_text=drop_text)
        if enc is None:
            return self._empty_outputs(page_inputs['line_geo'].device)
        h, p = enc['h'], enc['p']
        n = h.shape[0] - 2
        device = h.device
        local_next = self.next_head(h, p, reverse=False)
        local_prev = self.prev_head(h, p, reverse=True)
        far_next_full = self.far_next_head(h, p, reverse=False)
        far_prev_full = self.far_prev_head(h, p, reverse=True)

        same = self.same_block_head(p[:n, :n]).squeeze(-1).float()
        same = 0.5 * (same + same.T)
        eye = torch.eye(n, device=device, dtype=torch.bool)
        same_prob = torch.where(eye, torch.ones_like(same), torch.sigmoid(same))
        s_mat = same_prob
        if block_override is not None:
            s_mat = block_override.to(device=device, dtype=torch.float32)
            s_mat = torch.where(eye, torch.ones_like(s_mat), s_mat)
        weights = s_mat / s_mat.sum(dim=1, keepdim=True)
        s_log = torch.log(s_mat.clamp_min(1e-12))
        boundary = self.boundary_head(h[:n]).float()
        far_next = self._far_logits(far_next_full, weights, boundary[:, 0], s_log)
        far_prev = self._far_logits(far_prev_full, weights, boundary[:, 1], s_log)

        src_next = h[:-1]
        src_prev = torch.cat([h[:-2], h[-1:]], dim=0)
        gate_next = self._gate_logits(self.next_gate, src_next, local_next)
        gate_prev = self._gate_logits(self.prev_gate, src_prev, local_prev)
        out = dict(
            retain_logits=self.retain_head(h[:-2]),
            jump_logits=self.jump_head(p[:-2, :-2]).squeeze(-1),
            text_logits=enc['text_logits'], vis_logits=enc['vis_logits'],
            local_next_logits=local_next, local_prev_logits=local_prev,
            far_next_logits=far_next, far_prev_logits=far_prev,
            next_gate_logits=gate_next, prev_gate_logits=gate_prev,
            same_block_logits=same, entry_logits=boundary[:, 0], exit_logits=boundary[:, 1],
        )
        member = page_inputs.get('region_member')
        r_cnt = 0 if member is None else int(member.shape[0])
        if r_cnt == 0:
            out.update(next_logits=self._mix(local_next, far_next, gate_next),
                       prev_logits=self._mix(local_prev, far_prev, gate_prev),
                       trust_logits=torch.zeros((0,), device=device),
                       prec_logits=torch.zeros((0, 0), device=device),
                       hint_next_gate_logits=torch.full((n + 1,), -30.0, device=device),
                       hint_prev_gate_logits=torch.full((n + 1,), -30.0, device=device))
            return out

        member = member.to(device=device).float()
        reg = self.encode_regions(h[:n], same_prob, member, page_inputs['region_geo'].to(device))
        trust = torch.sigmoid(reg['trust_logit'])
        # hard hint blocks: lines sharing a hint region; lines in no region stay singletons
        line_region = torch.where(member.sum(0) > 0, member.argmax(0), torch.full((n,), -1, device=device))
        has_region = (line_region >= 0).float()
        same_hint = (line_region[:, None] == line_region[None, :]) & (line_region[:, None] >= 0)
        h_mat = (same_hint | eye).float()
        h_weights = h_mat / h_mat.sum(dim=1, keepdim=True)
        h_log = torch.log(h_mat.clamp_min(1e-12))
        # region precedence as a bias on cross-region jumps: log P(region(i) < region(j))
        reg_of = line_region.clamp_min(0)
        prec_lp = F.logsigmoid(reg['prec_logit'])[reg_of][:, reg_of]          # (n, n)
        cross = (line_region[:, None] >= 0) & (line_region[None, :] >= 0) & (line_region[:, None] != line_region[None, :])
        bias = torch.where(cross, prec_lp, torch.zeros_like(prec_lp)) * self.prec_scale
        bias_next = F.pad(bias, (0, 1, 0, 1))                                 # BOS row / EOS col untouched
        bias_prev = F.pad(bias.T, (0, 1, 0, 1))
        hint_next = self._far_logits(far_next_full, h_weights, boundary[:, 0], h_log) + bias_next
        hint_prev = self._far_logits(far_prev_full, h_weights, boundary[:, 1], h_log) + bias_prev

        line_trust = torch.where(line_region >= 0, trust[reg_of], torch.zeros_like(has_region))
        stats = torch.stack([trust.max(), trust.mean(), torch.tensor(r_cnt / 10.0, device=device)])
        lt = torch.cat([line_trust, line_trust.new_zeros(1)])
        hr = torch.cat([has_region, has_region.new_zeros(1)])
        hint_g_next = self._hint_gate(self.hint_next_gate, src_next, lt, hr, stats)
        hint_g_prev = self._hint_gate(self.hint_prev_gate, src_prev, lt, hr, stats)
        far_mix_next = self._mix(far_next, hint_next, hint_g_next)
        far_mix_prev = self._mix(far_prev, hint_prev, hint_g_prev)
        out.update(
            next_logits=self._mix(local_next, far_mix_next, gate_next),
            prev_logits=self._mix(local_prev, far_mix_prev, gate_prev),
            hint_next_logits=hint_next, hint_prev_logits=hint_prev,
            hint_next_gate_logits=hint_g_next, hint_prev_gate_logits=hint_g_prev,
            trust_logits=reg['trust_logit'], prec_logits=reg['prec_logit'],
        )
        return out
