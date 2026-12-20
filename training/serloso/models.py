"""Models: statistics baselines, token transformer, and the CASPER head.

Design note
-----------
Whisper layers differ sharply for paralinguistics: on EmoDB a frozen linear
probe gives 65% UAR from layer 32 but 90% from layer 16.  We therefore fuse all
cached layers by projecting each layer to dim/K and concatenating.  This has the
same parameter count and FLOPs as a single layer (K * d_in * dim/K = d_in * dim)
while keeping layer-specific structure.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import grad_reverse


class MLP(nn.Sequential):
    def __init__(self, d_in, d_hidden, d_out, dropout=0.3, n_layers=2):
        layers = []
        d = d_in
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d, d_hidden), nn.GELU(), nn.Dropout(dropout)]
            d = d_hidden
        layers += [nn.Linear(d, d_out)]
        super().__init__(*layers)


class StatsMLP(nn.Module):
    """Baseline on pooled Whisper statistics (mean/std of every layer)."""

    def __init__(
        self,
        n_layers: int,
        d_in: int = 1280,
        hidden: int = 256,
        num_classes: int = 4,
        dropout: float = 0.3,
        last_layer_only: bool = False,
        use_prosody: bool = False,
        prosody_dim: int = 163,
    ):
        super().__init__()
        self.last_layer_only = last_layer_only
        self.use_prosody = use_prosody
        k = 1 if last_layer_only else n_layers
        assert hidden % k == 0
        self.layer_dim = hidden // k
        self.proj = nn.Linear(2 * d_in, self.layer_dim)
        self.norm = nn.LayerNorm(hidden)
        self.mlp = MLP(hidden, hidden, num_classes, dropout=dropout, n_layers=2)
        if use_prosody:
            self.p_mlp = nn.Sequential(
                nn.LayerNorm(prosody_dim), nn.Linear(prosody_dim, hidden), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden, hidden),
            )
            self.p_gate = nn.Parameter(torch.tensor(-4.0))

    def forward(self, tokens=None, stats=None, prosody=None, alpha_grl=0.0, **kw):
        st = stats[:, -1:, :2, :] if self.last_layer_only else stats[:, :, :2, :]
        x = F.gelu(self.proj(st.flatten(2)))  # [B,K,layer_dim]
        z = x.flatten(1)                    # [B,hidden]
        z = self.norm(z)
        if self.use_prosody and prosody is not None:
            z = self.norm(z + torch.sigmoid(self.p_gate) * self.p_mlp(prosody))
        logits = self.mlp(z)
        return {"z": z, "logits": logits, "head_logits": logits}


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.ln1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h
        x = x + self.mlp(self.ln2(x))
        return x


class TokenBackbone(nn.Module):
    """Layer-concatenated Whisper tokens + partial CMVN + CLS + stats branch."""

    def __init__(
        self,
        n_token_layers: int,
        n_stat_layers: int,
        token_layers: list[int] | None = None,
        d_in: int = 1280,
        dim: int = 256,
        heads: int = 4,
        enc_layers: int = 2,
        dropout: float = 0.3,
        token_pool: int = 32,
        input_norm: str = "partial",
        use_stats: bool = True,
    ):
        super().__init__()
        self.input_norm = input_norm
        self.use_stats = use_stats
        self.dim = dim
        self.token_layers = list(token_layers) if token_layers is not None else list(range(n_token_layers))
        self.n_token_layers = len(self.token_layers)
        assert dim % self.n_token_layers == 0
        assert dim % n_stat_layers == 0
        self.token_layer_dim = dim // self.n_token_layers
        self.stat_layer_dim = dim // n_stat_layers

        self.proj = nn.ModuleList([nn.Linear(d_in, self.token_layer_dim) for _ in self.token_layers])
        self.cmvn_logit = nn.Parameter(torch.tensor(0.0))
        self.in_ln = nn.LayerNorm(dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, token_pool, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(enc_layers)])

        self.stats_proj = nn.Linear(2 * d_in, self.stat_layer_dim)
        self.stats_mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.fuse = nn.Linear(2 * dim, dim) if use_stats else nn.Linear(dim, dim)
        self.out_ln = nn.LayerNorm(dim)

    def forward(self, tokens, stats=None, alpha_grl=0.0, **kw):
        B, _, T, _ = tokens.shape
        xs = torch.cat(
            [self.proj[i](tokens[:, li]) for i, li in enumerate(self.token_layers)], dim=-1
        )  # [B,T,dim]

        if self.input_norm != "none":
            mu = xs.mean(dim=1, keepdim=True)
            sd = xs.std(dim=1, keepdim=True) + 1e-5
            alpha = 1.0 if self.input_norm == "full" else torch.sigmoid(self.cmvn_logit)
            xs = (1 - alpha) * xs + alpha * (xs - mu) / sd
        xs = self.in_ln(xs)
        h = torch.cat([self.cls.expand(B, -1, -1), xs + self.pos[:, :T]], dim=1)
        for blk in self.blocks:
            h = blk(h)
        cls = h[:, 0]

        if self.use_stats and stats is not None:
            st = stats[:, :, :2, :].flatten(2)          # [B,L,2D] (mean,std)
            s = torch.cat(
                [self.stats_proj(st[:, i]) for i in range(st.shape[1])], dim=-1
            )  # [B,dim]
            s = self.stats_mlp(s)
            z = self.out_ln(self.fuse(torch.cat([cls, s], dim=-1)))
            return {"z": z, "z_cls": cls, "z_stats": s}
        return {"z": self.out_ln(self.fuse(cls)), "z_cls": cls}


class StyleEncoder(nn.Module):
    """Style/speaker-aware embedding from utterance-level mean/std statistics."""

    def __init__(self, n_stat_layers: int, d_in: int = 1280, dim: int = 256, dropout: float = 0.2):
        super().__init__()
        assert dim % n_stat_layers == 0
        self.stat_layer_dim = dim // n_stat_layers
        self.proj = nn.Linear(2 * d_in, self.stat_layer_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim, dim),
        )

    def forward(self, stats: torch.Tensor) -> torch.Tensor:
        st = stats[:, :, :2, :].flatten(2)
        s = torch.cat([self.proj(st[:, i]) for i in range(st.shape[1])], dim=-1)
        return self.net(s)


class CASPERSER(nn.Module):
    """Counterfactual Affect-Style-invariant Prototypical Emotion Recogniser.

    Core components (switchable for ablation):
      * layer-concatenated Whisper tokens + mean/std statistics branch
      * partial instance normalisation (CMVN gate)
      * linear head + angular prototypical head with additive margin
      * gradient-reversed speaker adversary on the emotion embedding
      * explicit style encoder, speaker style head, cross-covariance penalty
    """

    def __init__(
        self,
        n_layers: int,
        num_classes: int,
        num_speakers: int,
        n_stat_layers: int | None = None,
        token_layers: list[int] | None = None,
        d_in: int = 1280,
        dim: int = 256,
        heads: int = 4,
        enc_layers: int = 2,
        dropout: float = 0.3,
        token_pool: int = 32,
        input_norm: str = "partial",
        use_stats: bool = True,
        use_proto: bool = True,
        use_adv: bool = True,
        use_style: bool = True,
        use_prosody: bool = False,
        prosody_dim: int = 163,
        use_va: bool = False,
        dual_branch: bool = False,
        margin: float = 0.15,
    ):
        super().__init__()
        if n_stat_layers is None:
            n_stat_layers = n_layers
        self.dual_branch = dual_branch
        backbone_stat_layers = 4 if dual_branch else n_stat_layers
        self.backbone = TokenBackbone(
            n_token_layers=len(token_layers) if token_layers is not None else n_layers,
            n_stat_layers=backbone_stat_layers,
            token_layers=token_layers,
            d_in=d_in,
            dim=dim,
            heads=heads,
            enc_layers=enc_layers,
            dropout=dropout,
            token_pool=token_pool,
            input_norm=input_norm,
            use_stats=use_stats,
        )
        self.use_proto = use_proto
        self.use_adv = use_adv
        self.use_style = use_style
        self.use_prosody = use_prosody
        self.use_va = use_va
        self.margin = margin
        self.num_classes = num_classes
        self.head = nn.Linear(dim, num_classes)
        self.proto = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.proto_raw = nn.Parameter(torch.tensor(2.3))
        if use_adv:
            self.spk_head = nn.Linear(dim, max(2, num_speakers))
        if use_style:
            self.style_encoder = StyleEncoder(n_stat_layers, d_in=d_in, dim=dim, dropout=dropout)
            self.style_head = nn.Linear(dim, max(2, num_speakers))
        if dual_branch:
            self.wavlm_branch = StatsMLP(4, d_in=d_in, hidden=dim, num_classes=num_classes, dropout=dropout)
            self.dual_fuse = nn.Linear(2 * dim, dim)
            self.dual_ln = nn.LayerNorm(dim)
        if use_va:
            self.va_head = nn.Linear(dim, 2)
        if use_prosody:
            self.prosody_mlp = nn.Sequential(
                nn.LayerNorm(prosody_dim), nn.Linear(prosody_dim, dim // 2), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(dim // 2, dim),
            )
            self.prosody_fuse = nn.Linear(2 * dim, dim)
            self.post_ln = nn.LayerNorm(dim)
            self.prosody_gate = nn.Parameter(torch.tensor(-4.0))

    def proto_scale(self):
        return F.softplus(self.proto_raw) + 1.0

    def forward(self, tokens, stats=None, prosody=None, alpha_grl=0.0, cf_branch: bool = False):
        if self.dual_branch and stats is not None and stats.shape[1] >= 8:
            out = self.backbone(tokens, stats[:, :4])
            wout = self.wavlm_branch(stats=stats[:, 4:])
            z = self.dual_ln(self.dual_fuse(torch.cat([out["z"], wout["z"]], dim=-1)))
        else:
            out = self.backbone(tokens, stats)
            z = out["z"]
        if self.use_prosody and prosody is not None:
            p = torch.sigmoid(self.prosody_gate) * self.prosody_mlp(prosody)
            z = self.post_ln(self.prosody_fuse(torch.cat([z, p], dim=-1)))
        head_logits = self.head(z)
        if self.use_proto:
            cos = F.normalize(z, dim=-1) @ F.normalize(self.proto, dim=-1).T
            proto_logits = self.proto_scale() * cos
        else:
            cos = None
            proto_logits = None
        logits = head_logits if proto_logits is None else head_logits + proto_logits

        res = {
            "z": z,
            "head_logits": head_logits,
            "proto_logits": proto_logits,
            "logits": logits,
            "cos": cos,
        }
        if self.use_va:
            res["va"] = self.va_head(z)
        if not cf_branch:
            if self.use_adv:
                res["spk_logits"] = self.spk_head(grad_reverse(z, alpha_grl))
            if self.use_style:
                s = self.style_encoder(stats)
                res["style"] = s
                res["style_logits"] = self.style_head(s)
        return res
