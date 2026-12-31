# -*- coding: utf-8 -*-

"""Procrustes analysis (bug-fixed version of lecturer's procrustes.py)."""

import numpy as np
import skimage.transform


def ComputeProcrustesAnalysis(X, Y):
    """
    Procrustes analysis determines a linear similarity transformation
    (translation, reflection/orthogonal rotation, and uniform scaling) of the
    points in Y to best conform them to the points in target matrix X,
    minimizing the sum of squared errors::

        Z, tform = ComputeProcrustesAnalysis(X, Y)

    :param X: (n_points, ndim) array of target coordinates.
    :param Y: (n_points, my) array of input coordinates (my <= ndim).

    :return: (Z, tform) tuple
        - Z: (n_points, ndim) array of transformed Y coordinates aligned to X.
        - tform: skimage.transform.AffineTransform mapping Y --> X.
    """
    n, m = X.shape
    ny, my = Y.shape
    assert n == ny, f'Point count mismatch: {n} != {ny}'

    muX = X.mean(0)
    muY = Y.mean(0)

    X0 = X - muX
    Y0 = Y - muY

    ssX = (X0 ** 2.0).sum()
    ssY = (Y0 ** 2.0).sum()

    # Centered Frobenius norm
    normX = np.sqrt(ssX)
    normY = np.sqrt(ssY)

    # Scale to equal (unit) norm
    X0 /= normX
    Y0 /= normY

    # BUG FIX: np.zeros((n, m - my)) tuple shape and axis=1 (columns, not rows)
    if my < m:
        Y0 = np.concatenate((Y0, np.zeros((n, m - my))), axis=1)

    # Optimum orthogonal matrix for Y
    A = np.dot(X0.T, Y0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    V = Vt.T
    rotation = np.dot(V, U.T)

    traceTA = s.sum()

    # Optimum scaling of Y
    scale = traceTA * normX / normY

    # Transformed coordinates
    Z = normX * traceTA * np.dot(Y0, rotation) + muX

    # Affine transformation matrix mapping Y --> X
    if my < m:
        rotation = rotation[:my, :]
    translation = muX - scale * np.dot(muY, rotation)

    if m == 2 and my == 2:
        affine_matrix = np.zeros((3, 3))
        affine_matrix[0:2, 0:2] = np.transpose(rotation)
        affine_matrix *= scale
        affine_matrix[:2, 2:] = np.transpose(translation.reshape(1, -1))
        affine_matrix[2, 2] = 1.0
        tform = skimage.transform.AffineTransform(affine_matrix)
    else:
        tform = {'rotation': rotation, 'scale': scale, 'translation': translation}

    return Z, tform
