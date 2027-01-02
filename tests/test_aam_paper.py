"""Checks of the AAM of the paper, on a small model."""

import os

import numpy as np
import pytest

from aam_paper import PaperAam, apply_pose, fit_pose, remove_pose
from shape_list import ShapeList

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data_folder', 'cohn-kanade-organised')


@pytest.fixture(scope='module')
def faces():
    shapes = ShapeList()
    shapes.loadDirCohnKanade(DATA_DIR)
    return shapes


@pytest.fixture(scope='module')
def aam(faces):
    training = ShapeList()
    training.extend(faces[100:700:10])
    return PaperAam(training)


def test_pose_is_recovered_and_removed():
    points = np.random.default_rng(0).normal(size=(68, 2))
    pose = np.array([0.9, 0.2, 5.0, -3.0])
    np.testing.assert_allclose(fit_pose(points, apply_pose(pose, points)), pose)
    np.testing.assert_allclose(remove_pose(pose, apply_pose(pose, points)), points)


def test_model_rebuilds_a_training_face(faces, aam):
    face, level = faces[100], aam.levels[0]
    image = aam._pyramid(face.loadImg())[0]
    points, grey = level.decode(*level.encode(image, face.points * aam.scale))
    assert np.linalg.norm(points / aam.scale - face.points, axis=1).mean() < 3
    true_grey = level._normalise(level._sample(image, face.points * aam.scale))
    assert np.corrcoef(grey, true_grey)[0, 1] > 0.95


def test_lighting_does_not_change_the_parameters(faces, aam):
    image, points = faces[0].loadImg(), faces[0].points
    np.testing.assert_allclose(aam.encode(image, points), aam.encode(0.5 * image + 0.2, points), atol=0.1)


def test_search_gets_closer_to_unseen_faces(faces, aam):
    before, after = [], []
    for face in faces[:20]:     # people who are not in the training faces
        start = aam.place_on_eyes(face.points) + [10, -10]
        found = aam.search(face.loadImg(), start)
        before.append(np.linalg.norm(start - face.points, axis=1).mean())
        after.append(np.linalg.norm(found - face.points, axis=1).mean())
    assert np.mean(after) < 0.6 * np.mean(before)
