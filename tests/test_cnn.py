"""Checks of the CNN models and of the split by person."""

import numpy as np
import pytest

from cnn_emotion import MyKerasFaceAnalyzer
from cnn_models import build_simple_cnn, build_vgg_cnn
from evaluation import load_genders, split_by_person

FACES = np.zeros((2, 64, 64, 1), dtype='float32')


@pytest.mark.parametrize('build', [build_simple_cnn, build_vgg_cnn])
@pytest.mark.parametrize('num_classes', [2, 7])
def test_models_give_one_probability_per_class(build, num_classes):
    output = build((64, 64, 1), num_classes)(FACES, training=False).numpy()
    assert output.shape == (2, num_classes)
    np.testing.assert_allclose(output.sum(axis=1), 1, atol=1e-5)


def test_fixed_cnn_emotion_model():
    model = MyKerasFaceAnalyzer()._build_train_model()
    assert model(FACES, training=False).shape == (2, 7)


def test_nobody_is_in_both_train_and_test():
    people = np.array(sorted(load_genders()) * 4)
    y = np.arange(len(people)) % 2
    for train, test in split_by_person(y, people):
        assert not set(people[train]) & set(people[test])


def test_every_person_has_a_gender():
    genders = load_genders()
    assert len(genders) == 123
    assert set(genders.values()) == {'Female', 'Male'}
