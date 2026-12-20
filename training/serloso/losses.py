"""Losses for speaker-invariant, affect-geometry-aware prototypical SER."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Gradient reversal
# ---------------------------------------------------------------------------
class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


def grad_reverse(x, alpha: float):
    return _GradientReversal.apply(x, alpha)


# ---------------------------------------------------------------------------
# Supervised contrastive loss with cross-speaker hard positives
# ---------------------------------------------------------------------------
def supcon_loss(
    z: torch.Tensor,
    y: torch.Tensor,
    speakers: torch.Tensor | None = None,
    tau: float = 0.1,
    cross_speaker_boost: float = 0.5,
) -> torch.Tensor:
    z = F.normalize(z, dim=-1)
    B = z.shape[0]
    if B < 2:
        return z.sum() * 0.0
    sim = z @ z.T / tau
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    pos = (y[:, None] == y[None, :]) & ~eye
    if speakers is not None and cross_speaker_boost > 0:
        diff_spk = (speakers[:, None] != speakers[None, :]).float()
        weights = 1.0 + cross_speaker_boost * diff_spk
    else:
        weights = torch.ones_like(sim)
    logits = sim.masked_fill(eye, -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_w = pos.float() * weights
    denom = pos_w.sum(dim=1).clamp(min=1e-6)
    loss = -(pos_w * log_prob).sum(dim=1) / denom
    valid = pos.any(dim=1)
    if not valid.any():
        return z.sum() * 0.0
    return loss[valid].mean()


def variance_loss(z: torch.Tensor, target: float = 1.0) -> torch.Tensor:
    std = z.std(dim=0, unbiased=False)
    return F.relu(target - std).mean()


def cross_cov_loss(z: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Penalise linear dependence between emotion and style embeddings."""
    if z.shape[0] < 4:
        return z.sum() * 0.0
    zc = z - z.mean(0, keepdim=True)
    sc = s - s.mean(0, keepdim=True)
    zc = zc / (zc.std(0, keepdim=True) + 1e-5)
    sc = sc / (sc.std(0, keepdim=True) + 1e-5)
    cov = zc.T @ sc / (z.shape[0] - 1)
    return (cov**2).mean()


# ---------------------------------------------------------------------------
# Counterfactual style consistency
# ---------------------------------------------------------------------------
def counterfactual_loss(logits_a, logits_b, z_a=None, z_b=None, tau_cos: float = 0.1):
    pa = F.log_softmax(logits_a / 1.0, dim=-1)
    pb = F.log_softmax(logits_b / 1.0, dim=-1)
    kl = 0.5 * (
        F.kl_div(pa, pb.exp(), reduction="batchmean")
        + F.kl_div(pb, pa.exp(), reduction="batchmean")
    )
    if z_a is not None and z_b is not None:
        cos = 1.0 - F.cosine_similarity(z_a, z_b, dim=-1).mean()
        kl = kl + tau_cos * cos
    return kl


# ---------------------------------------------------------------------------
# Affect geometry prior
# ---------------------------------------------------------------------------
def affect_geometry_loss(prototypes: torch.Tensor, sim_target: torch.Tensor, eps=1e-6):
    """Align pairwise prototype cosine structure with valence-arousal geometry."""
    p = F.normalize(prototypes, dim=-1)
    sim = (p @ p.T + 1.0) / 2.0  # [0,1]
    C = sim.shape[0]
    mask = ~torch.eye(C, dtype=torch.bool, device=sim.device)
    return F.mse_loss(sim[mask], sim_target[mask])


def va_similarity(va: torch.Tensor, sigma: float = 0.6) -> torch.Tensor:
    dist2 = torch.cdist(va, va) ** 2
    return torch.exp(-dist2 / (2 * sigma**2))


# ---------------------------------------------------------------------------
# Speaker-class prototype bank + emotion direction consistency
# ---------------------------------------------------------------------------
class SpeakerClassBank:
    """EMA prototypes per (training speaker, class).

    Used for the Emotion-Direction Consistency (EDC) regulariser and for
    diagnostics.  Never touched by validation/test data.
    """

    def __init__(self, n_speakers: int, n_classes: int, dim: int, momentum: float = 0.9, min_count: int = 3):
        self.vec = torch.zeros(n_speakers, n_classes, dim)
        self.count = torch.zeros(n_speakers, n_classes)
        self.fill = torch.zeros(n_speakers, n_classes, dtype=torch.bool)
        self.momentum = momentum
        self.min_count = min_count
        self._filled = torch.zeros(n_speakers, n_classes, dtype=torch.bool)

    @torch.no_grad()
    def update(self, z: torch.Tensor, speakers: torch.Tensor, y: torch.Tensor):
        if z.numel() == 0:
            return
        z = F.normalize(z.detach().float().cpu(), dim=-1)
        spk = speakers.detach().cpu()
        y = y.detach().cpu()
        for s in spk.unique().tolist():
            if s < 0:
                continue
            for c in y[spk == s].unique().tolist():
                m = z[(spk == s) & (y == c)]
                mean = F.normalize(m.mean(0), dim=-1)
                if not self._filled[s, c]:
                    self.vec[s, c] = mean
                    self._filled[s, c] = True
                else:
                    self.vec[s, c] = self.momentum * self.vec[s, c] + (1 - self.momentum) * mean
                    self.vec[s, c] = F.normalize(self.vec[s, c], dim=-1)
                self.count[s, c] += m.shape[0]

    @torch.no_grad()
    def direction_loss(self, neutral_idx: int, temp: float = 0.1):
        """Cross-speaker consistency of neutral-anchored emotion directions.

        For every training speaker s and emotion c, d(s,c) = normalize(mu(s,c) -
        mu(s,neutral)).  The loss (a) aligns d(s,c) to the cross-speaker mean
        direction g(c) and (b) classifies d(s,c) against all g's, which prevents
        the trivial collapse of all directions.
        """
        S, C, d = self.vec.shape
        classes = [c for c in range(C) if c != neutral_idx]
        if len(classes) == 0:
            return None
        neutral_ok = self.count[:, neutral_idx] >= self.min_count
        dirs, masks = [], []
        for c in classes:
            v = self.vec[:, c] - self.vec[:, neutral_idx]
            dirs.append(F.normalize(v, dim=-1))
            masks.append((self.count[:, c] >= self.min_count) & neutral_ok)
        D = torch.stack(dirs, dim=1)                # [S, C-1, d]
        M = torch.stack(masks, dim=1).float()       # [S, C-1]
        if M.sum() < 2:
            return None
        G = F.normalize((D * M[..., None]).sum(0) / M.sum(0).unsqueeze(-1).clamp(min=1), dim=-1)
        G = G.detach()
        align = 1.0 - (D * G.unsqueeze(0)).sum(-1)  # [S, C-1]
        align = (align * M).sum() / M.sum().clamp(min=1)
        logits = (D @ G.T) / temp                   # [S, C-1, C-1]
        tgt = torch.arange(len(classes)).unsqueeze(0).expand(S, -1)
        ce = F.cross_entropy(logits[M.bool()], tgt[M.bool()])
        return align + ce


def edc_sample_loss(
    z: torch.Tensor,
    y: torch.Tensor,
    speakers: torch.Tensor,
    bank: "SpeakerClassBank",
    neutral_idx: int,
    temp: float = 0.1,
):
    """Differentiable neutral-anchored emotion-direction consistency.

    The bank supplies a *detached* neutral anchor for each training speaker and
    detached global emotion directions g_c.  Each sample is pushed to have
    normalize(z - mu_neutral(s)) aligned with g_y, and classified against all
    g_c (which prevents direction collapse).
    """
    if z.numel() == 0 or bank is None:
        return None
    S, C, d = bank.vec.shape
    classes = [c for c in range(C) if c != neutral_idx]
    if not classes:
        return None
    device = z.device
    neutral_ok = bank.count[:, neutral_idx] >= bank.min_count
    dirs, masks = [], []
    for c in classes:
        v = bank.vec[:, c] - bank.vec[:, neutral_idx]
        dirs.append(F.normalize(v, dim=-1))
        masks.append(((bank.count[:, c] >= bank.min_count) & neutral_ok).float())
    D = torch.stack(dirs, dim=1).to(device)          # [S, C-1, d]
    M = torch.stack(masks, dim=1).to(device)         # [S, C-1]
    if M.sum() < 2:
        return None
    G = F.normalize((D * M[..., None]).sum(0) / M.sum(0).unsqueeze(-1).clamp(min=1), dim=-1)
    G = G.detach()                                   # [C-1, d]

    class_pos = torch.full((C,), -1, dtype=torch.long, device=device)
    for i, c in enumerate(classes):
        class_pos[c] = i

    valid = (y != neutral_idx) & (speakers >= 0) & (speakers < S)
    if valid.sum() < 2:
        return None
    s_idx = speakers[valid]
    c_idx = y[valid]
    ok = neutral_ok.to(device)[s_idx]
    if ok.sum() < 2:
        return None
    mu_n = bank.vec[s_idx.cpu(), neutral_idx].to(device).detach()
    v = F.normalize(z[valid] - mu_n, dim=-1)
    g = G[class_pos[c_idx]]
    align = 1.0 - (v * g).sum(-1)
    logits = (v @ G.T) / temp
    ce = F.cross_entropy(logits[ok], class_pos[c_idx][ok])
    return align[ok].mean() + ce


def sinkhorn_log(log_alpha: torch.Tensor, n_iters: int = 20) -> torch.Tensor:
    """Log-domain Sinkhorn; rows/cols approximately sum to one."""
    for _ in range(n_iters):
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=2, keepdim=True)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
    return log_alpha


def group_ot_loss(logits: torch.Tensor, y: torch.Tensor, group_size: int = 6,
                  tau: float = 1.0, n_iters: int = 20) -> torch.Tensor:
    """Force each sentence group's utterances to the distinct classes.

    logits: [G*group_size, C]; y: [G*group_size].  Each group contains exactly
    one sample per class.  Sinkhorn makes the group's assignment doubly
    stochastic; the CE-like term maximises the correct permutation's probability.
    """
    G = logits.shape[0] // group_size
    la = logits.view(G, group_size, -1) / tau
    logP = sinkhorn_log(la, n_iters)
    yg = y.view(G, group_size)
    return -logP.gather(2, yg.unsqueeze(-1)).squeeze(-1).mean()
