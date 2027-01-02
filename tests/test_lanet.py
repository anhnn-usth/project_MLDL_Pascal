# -*- coding: utf-8 -*-
"""Checks for the LA-Net re-implementation and the landmark-aware augmentation."""

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from lanet import NeighbourAggregator, el_loss, mirror_index_68  # noqa: E402
from run_cnn_pretrained import augment  # noqa: E402


def test_mirror_index_is_an_involution():
    idx = mirror_index_68()
    assert sorted(idx) == list(range(68))
    assert [idx[i] for i in idx] == list(range(68))


def test_augment_moves_landmarks_with_pixels():
    n, size = 32, 64
    images = torch.zeros(n, 1, size, size)
    images[:, :, 20:25, 10:15] = 0.9  # blob centred on pixel (x=12.5, y=22.5)
    points = torch.full((n, 68, 2), 0.0)
    points[:] = torch.tensor([12.5, 22.5]) / size * 2 - 1
    out, moved = augment(images, points, torch.as_tensor(mirror_index_68()), torch.Generator().manual_seed(0))
    for img, pts in zip(out[:, 0], moved):
        bright = (img > img.min() + 0.4).nonzero().float().mean(0)  # (y, x)
        expected = (pts[0] + 1) / 2 * size - 0.5
        assert torch.allclose(bright.flip(0), expected, atol=1.0)


def test_label_distribution_sums_to_one():
    probs = torch.softmax(torch.randn(12, 7), 1)
    d = NeighbourAggregator()(torch.randn(12, 512), probs)
    assert d.shape == (12, 7)
    assert torch.allclose(d.sum(1), torch.ones(12))


def test_el_loss_rewards_matching_pairs():
    feats = torch.eye(4)
    labels = torch.tensor([0, 1, 2, -1])
    good = el_loss(feats, feats, labels, labels)
    bad = el_loss(feats, feats[[1, 2, 3, 0]], labels, labels)
    assert np.isfinite(good.item()) and good < bad
