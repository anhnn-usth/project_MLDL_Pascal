"""Checks of the bugs fixed in the lecturer's AAM code."""

import os

import joblib
import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')

from procrustes import ComputeProcrustesAnalysis
from shape import Shape
from shape_list import ShapeList

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data_folder', 'cohn-kanade-organised')
FIRST_FACE = os.path.join(DATA_DIR, 'S005_001_00000001_landmarks.txt')


def test_procrustes_finds_the_transform_from_y_to_x():
    X = np.random.default_rng(0).normal(size=(20, 2))
    rotation = np.array([[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]])
    Y = 1.5 * X @ rotation + [10, -5]
    Z, tform = ComputeProcrustesAnalysis(X, Y)
    np.testing.assert_allclose(Z, X, atol=1e-9)
    np.testing.assert_allclose(tform(Y), X, atol=1e-9)


def test_procrustes_accepts_y_with_fewer_dimensions():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(10, 3)), rng.normal(size=(10, 2))
    Z, tform = ComputeProcrustesAnalysis(X, Y)
    np.testing.assert_allclose(tform(np.column_stack([Y, np.zeros(10)])), Z, atol=1e-9)


def test_shape_keeps_frame_id_and_displays_a_title():
    shape = Shape.loadCohnKanade(FIRST_FACE)
    assert (shape.subject_id, shape.session_id, shape.frame_id) == (5, 1, 1)
    assert shape.display(title='face').gca().get_title() == 'face'


def test_random_faces_are_all_different():
    shapes = ShapeList()
    shapes.loadDirCohnKanade(DATA_DIR, num_shapes=200)
    assert len({shape.name for shape in shapes}) == 200


def test_save_without_filename_then_load(tmp_path):
    shapes = ShapeList()
    shapes.append(Shape.loadCohnKanade(FIRST_FACE))
    shapes.filename = str(tmp_path / 'shapes.pkl')
    shapes.save()
    assert len(ShapeList.load(shapes.filename)) == 1


def test_load_refuses_another_type(tmp_path):
    joblib.dump({'not': 'shapes'}, tmp_path / 'bad.pkl')
    with pytest.raises(AssertionError):
        ShapeList.load(str(tmp_path / 'bad.pkl'))
