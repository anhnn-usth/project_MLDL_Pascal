# -*- coding: utf-8 -*-
"""
Training-only parts of LA-Net (Wu & Cui, ICCV 2023, arXiv:2307.09023), re-implemented from the
paper: the authors released no code. At test time LA-Net is just its expression ResNet-18.

Paper values: K=8, EMA decay 0.9, temperature 0.1, confidence 0.7, loss = CE + MSE_landmark
+ 1.0 * KL + 0.1 * EL. Choices the paper leaves open (queue size, MoCo momentum, MLP widths,
EMA start, gradient paths) are ours.
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn

K_NEIGHBOURS, EMA_DECAY, TAU, CONFIDENCE = 8, 0.9, 0.1, 0.7
QUEUE_SIZE, MOMENTUM, PROJ_DIM = 512, 0.99, 128


def mirror_index_68():
    """Landmark permutation that goes with a horizontal flip (iBUG 68-point layout)."""
    idx = list(range(68))
    pairs = [(i, 16 - i) for i in range(8)]  # jaw
    pairs += [(17 + i, 26 - i) for i in range(5)]  # brows
    pairs += [(31, 35), (32, 34)]  # nostrils
    pairs += [(36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46)]  # eyes
    pairs += [(48, 54), (49, 53), (50, 52), (55, 59), (56, 58)]  # outer lips
    pairs += [(60, 64), (61, 63), (65, 67)]  # inner lips
    for a, b in pairs:
        idx[a], idx[b] = b, a
    return idx


class NeighbourAggregator(nn.Module):
    """Eq. 2-4 for one feature space: contribution-weighted mean of the K neighbours' predictions."""

    def __init__(self, dim=512, hidden=PROJ_DIM):
        super().__init__()
        self.g1, self.g2 = nn.Linear(dim, hidden), nn.Linear(dim, hidden)
        self.f = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, feat, probs, k=K_NEIGHBOURS):
        # Inputs are detached: the targets train only these MLPs, not the backbones or neighbours.
        feat, probs = feat.detach(), probs.detach()
        unit = F.normalize(feat, dim=1)
        sim = (unit @ unit.T).fill_diagonal_(-2.0)
        nb = sim.topk(min(k, len(feat) - 1), dim=1).indices
        a = self.g1(feat)[:, None, :].expand(-1, nb.shape[1], -1)
        c = torch.sigmoid(self.f(torch.cat([a, self.g2(feat)[nb]], dim=-1)))
        return (c * probs[nb]).sum(1) / c.sum(1)


def el_loss(query, keys, q_labels, k_labels, tau=TAU):
    """Eq. 11 / 12. keys[i] is query i's own pair; label -1 (ambiguous) is positive only with itself."""
    n = len(query)
    logits = query @ keys.T / tau
    pos = (q_labels[:, None] == k_labels[None, :]) & (q_labels[:, None] >= 0)
    pos[torch.arange(n), torch.arange(n)] = True
    negatives = logits.masked_fill(pos, -1e4).logsumexp(1, keepdim=True)
    log_prob = logits - torch.logaddexp(logits, negatives)  # denominator: negatives plus j
    return -((log_prob * pos).sum(1) / pos.sum(1)).mean()


def projector(dim=512):
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, PROJ_DIM))


class LANetHead(nn.Module):
    """
    Landmark branch, label distribution estimation and expression-landmark contrastive loss.

    `backbone` maps images to 512-d features; `landmark_backbone` is a second one for landmarks.
    """

    def __init__(self, backbone, landmark_backbone, targets_one_hot):
        super().__init__()
        self.lm_backbone = landmark_backbone
        self.lm_head = nn.Linear(512, 136)
        self.agg_expr, self.agg_lm = NeighbourAggregator(), NeighbourAggregator()
        self.proj_expr, self.proj_lm = projector(), projector()
        self._online_expr = [backbone]  # in a list: the classifier owns and optimises it, not this head
        self.tgt_expr, self.tgt_lm = (copy.deepcopy(m).requires_grad_(False).eval() for m in self._online())
        # EMA of each sample's target distribution, started from its one-hot label.
        self.register_buffer('ema', targets_one_hot.clone())
        self.register_buffer('q_expr', torch.zeros(0, PROJ_DIM))
        self.register_buffer('q_lm', torch.zeros(0, PROJ_DIM))
        self.register_buffer('q_label', torch.zeros(0, dtype=torch.long))

    def _online(self):
        return (
            nn.Sequential(self._online_expr[0], self.proj_expr),
            nn.Sequential(self.lm_backbone, self.proj_lm),
        )

    def train(self, mode=True):
        super().train(mode)
        self.tgt_expr.eval()
        self.tgt_lm.eval()
        return self

    @torch.no_grad()
    def _momentum_update(self):
        for online, target in zip(self._online(), (self.tgt_expr, self.tgt_lm)):
            for p_t, p in zip(target.parameters(), online.parameters()):
                p_t.lerp_(p, 1.0 - MOMENTUM)
            for b_t, b in zip(target.buffers(), online.buffers()):
                b_t.copy_(b)

    def forward(self, images, feat, logits, landmarks, sample_idx):
        """Extra training loss for one batch; `landmarks` are (n, 68, 2) in [-1, 1]."""
        lm_feat = self.lm_backbone(images)
        loss_lm = F.mse_loss(self.lm_head(lm_feat), landmarks.flatten(1))

        probs = logits.softmax(1)
        d_now = 0.5 * (self.agg_expr(feat, probs) + self.agg_lm(lm_feat, probs))
        d = EMA_DECAY * self.ema[sample_idx] + (1.0 - EMA_DECAY) * d_now
        self.ema[sample_idx] = d.detach()
        loss_kl = (d * (d.clamp_min(1e-8).log() - logits.log_softmax(1))).sum(1).mean()

        conf, label = d.detach().max(1)
        label = torch.where(conf > CONFIDENCE, label, torch.full_like(label, -1))
        qu = F.normalize(self.proj_expr(feat), dim=1)
        qv = F.normalize(self.proj_lm(lm_feat), dim=1)
        with torch.no_grad():
            self._momentum_update()
            ku = F.normalize(self.tgt_expr(images), dim=1)
            kv = F.normalize(self.tgt_lm(images), dim=1)
            keys_u, keys_v = torch.cat([ku, self.q_expr]), torch.cat([kv, self.q_lm])
            key_labels = torch.cat([label, self.q_label])
        loss_el = el_loss(qu, keys_v, label, key_labels) + el_loss(qv, keys_u, label, key_labels)
        self.q_expr, self.q_lm = keys_u[:QUEUE_SIZE], keys_v[:QUEUE_SIZE]
        self.q_label = key_labels[:QUEUE_SIZE]

        return loss_lm + 1.0 * loss_kl + 0.1 * loss_el
