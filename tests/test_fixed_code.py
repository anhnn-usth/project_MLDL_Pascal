# -*- coding: utf-8 -*-
"""Unit tests verifying bug fixes in the provided AAM and CNN source code."""

import os
import sys
import tempfile

import numpy as np
import pytest

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_folder', 'cohn-kanade-organised'))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from procrustes import ComputeProcrustesAnalysis
from shape import Shape
from shape_list import ShapeList
from aam_pca import AamModel


def test_procrustes_lower_dim_Y_and_transform_direction():
    """Verify fixed my < m zero-padding and that tform maps Y -> X."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 2))
    theta = 0.3
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    Y = (X @ R.T) * 1.5 + np.array([10.0, -5.0])
    Z, tform = ComputeProcrustesAnalysis(X, Y)
    np.testing.assert_allclose(Z, X, atol=1e-6)
    np.testing.assert_allclose(tform(Y), Z, atol=1e-6)

    # Test my < m case that crashed in original procrustes.py
    X3 = rng.normal(size=(10, 3))
    Y2 = rng.normal(size=(10, 2))
    Z3, _ = ComputeProcrustesAnalysis(X3, Y2)
    assert Z3.shape == (10, 3)


def test_shape_load_and_display_title():
    """Verify frame_id is preserved and display(title=...) works."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lm_path = os.path.join(DATA_DIR, 'S005_001_00000001_landmarks.txt')
    s = Shape.loadCohnKanade(lm_path)
    assert s.subject_id == 5
    assert s.session_id == 1
    assert s.frame_id == 1
    assert s.emotion_label == 'Neutral'
    assert s.getNumPoints() == 68
    img = s.loadImg()
    assert s.img_shape == img.shape
    fig = s.display(background_img=img, title='Test title')
    assert fig.gca().get_title() == 'Test title'
    plt.close(fig)


def test_shape_list_sampling_without_replacement_and_save_load():
    """Verify sampling without replacement and fixed save()/load() type assertion."""
    sl = ShapeList()
    sl.loadDirCohnKanade(DATA_DIR, num_shapes=20, seed=42)
    assert len(sl) == 20
    names = [s.name for s in sl]
    assert len(set(names)) == 20, 'Sampling with replacement produced duplicate shapes!'

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, 'test_shapes.pkl')
        sl.filename = out_path
        sl.save()  # filename=None previously crashed os.path.abspath(None)
        loaded = ShapeList.load(out_path)
        assert isinstance(loaded, ShapeList)
        assert len(loaded) == 20

        # Invalid type should raise AssertionError
        bad_path = os.path.join(tmpdir, 'bad.pkl')
        import joblib
        joblib.dump({'not': 'a_shape_list'}, bad_path)
        with pytest.raises(AssertionError):
            ShapeList.load(bad_path)


def test_aam_build_and_render_small():
    """Verify AAM builds and renders cleanly without NaN artifacts."""
    model = AamModel(n_components_shape=0.95, n_components_texture=0.95)
    model.loadDirCohnKanade(DATA_DIR, num_shapes=25, seed=42)
    model.buildModel()
    assert model.getNumShapeParams() > 0
    assert model.getNumTextureParams() > 0

    sp = np.zeros(model.getNumShapeParams())
    tp = np.zeros(model.getNumTextureParams())
    img_rec, shape_rec, tex_rec = model.render(sp, tp)
    assert not np.isnan(img_rec).any()
    assert img_rec.min() >= 0.0 and img_rec.max() <= 1.0
    assert shape_rec.shape == (68, 2)


def test_cnn_emotion_model_builds():
    """Verify fixed MyKerasFaceAnalyzer builds and accepts (N, 64, 64, 1)."""
    from cnn_emotion import MyKerasFaceAnalyzer
    analyzer = MyKerasFaceAnalyzer(img_dim=(64, 64))
    model = analyzer._build_train_model()
    analyzer._compile_train_model(model)
    dummy = np.zeros((2, 64, 64, 1), dtype=np.float32)
    out = model(dummy, training=False).numpy()
    assert out.shape == (2, 7)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-5)
