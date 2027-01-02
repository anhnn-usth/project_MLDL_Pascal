"""Baseline of the papers: AAM of Cootes et al. (aam_paper.py), then a linear classifier on its parameters.

    python src/paper_baseline.py emotion
    python src/paper_baseline.py gender

For each fold, the AAM and the classifiers are built from the training people only.
The parameters of a face are obtained in two ways, as in the paper of Edwards et al.:
- landmarks: the 68 landmarks are given
- search: only the eyes are given, the AAM finds the face by itself
Two classifiers are compared: LDA (Edwards et al., section 4) and the linear SVM of the lecturer.
"""

import argparse

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from aam_paper import PaperAam
from evaluation import DATA_DIR, LABELS, load_genders, save_scores, split_by_person
from shape_list import ShapeList


def build_classifiers(n_classes: int) -> dict:
    return {
        # Same weight for each class: this is the nearest class centre with the Mahalanobis distance (equation 5)
        'lda': LinearDiscriminantAnalysis(priors=np.full(n_classes, 1 / n_classes)),
        'svm': make_pipeline(StandardScaler(), SVC(kernel='linear')),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='AAM of the paper + linear classifier')
    parser.add_argument('task', choices=LABELS)
    task = parser.parse_args().task

    genders = load_genders()
    shapes = ShapeList()
    shapes.loadDirCohnKanade(DATA_DIR)
    labels = [shape.emotion_label if task == 'emotion' else genders[shape.subject_id] for shape in shapes]
    faces = [shape for shape, label in zip(shapes, labels) if label in LABELS[task]]    # drops the 18 '???' emotions
    y = np.array([LABELS[task].index(label) for label in labels if label in LABELS[task]])
    people = np.array([face.subject_id for face in faces])

    predictions = {(way, name): np.zeros_like(y) for way in ('landmarks', 'search') for name in ('lda', 'svm')}
    errors = np.zeros(len(y))       # mean distance between the points found by the search and the landmarks
    for fold, (train, test) in enumerate(split_by_person(y, people)):
        training_faces = ShapeList()
        training_faces.extend(faces[i] for i in train)
        aam = PaperAam(training_faces)

        images = [face.loadImg() for face in faces]
        found = [aam.search(image, aam.place_on_eyes(face.points)) for image, face in zip(images, faces)]
        errors[test] = [np.linalg.norm(found[i] - faces[i].points, axis=1).mean() for i in test]
        parameters = {
            'landmarks': np.array([aam.encode(image, face.points) for image, face in zip(images, faces)]),
            'search': np.array([aam.encode(image, points) for image, points in zip(images, found)]),
        }
        for way, X in parameters.items():
            for name, classifier in build_classifiers(len(LABELS[task])).items():
                predictions[way, name][test] = classifier.fit(X[train], y[train]).predict(X[test])
        print(f'fold {fold}: {X.shape[1]} parameters, landmarks + svm accuracy '
              f'{np.mean(predictions["landmarks", "svm"][test] == y[test]):.3f}', flush=True)

    # The paper counts a search as good below 7.5 pixels, on faces 200 pixels wide like ours
    print(f'search: median error {np.median(errors):.1f} pixels, {np.mean(errors < 7.5):.1%} below 7.5 pixels')
    for (way, name), y_pred in predictions.items():
        save_scores(f'paper_{way}_{name}', task, y, y_pred)


if __name__ == '__main__':
    main()
