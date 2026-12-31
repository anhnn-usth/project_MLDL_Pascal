"""Train and evaluate one CNN on one task, with the same 5 folds as the SVM baseline.

    python src/train_cnn.py emotion vgg
    python src/train_cnn.py gender mobilenet
    python src/train_cnn.py emotion vgg --no_oversampling
    python src/train_cnn.py emotion simple --quick          (2 epochs on 1 fold, to check that it runs)
"""

import argparse
import glob
import os

os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')     # as in cnn_emotion.py

import cv2
import keras
import numpy as np

from cnn_emotion import KerasFaceAnalyzerBase
from cnn_models import build_augmentation, build_mobilenet, build_simple_cnn, build_vgg_cnn
from evaluation import DATA_DIR, LABELS, RESULTS_DIR, load_genders, save_scores, split_by_person

IMG_SIZE = 64
MODELS = {'simple': build_simple_cnn, 'vgg': build_vgg_cnn, 'mobilenet': build_mobilenet}
LEARNING_RATES = {'simple': 1e-3, 'vgg': 1e-3, 'mobilenet': 1e-4}   # small steps to keep the ImageNet weights


def load_faces(task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the face images, their labels and the person on each image."""
    genders = load_genders()
    X, y, people = [], [], []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, '*_landmarks.txt'))):
        img, landmarks, _, emotion = KerasFaceAnalyzerBase._load_ck_sample(path)
        person = int(os.path.basename(path)[1:4])
        label = emotion if task == 'emotion' else genders[person]
        if label not in LABELS[task]:       # the 18 '???' emotions
            continue
        x_min, y_min = landmarks.min(axis=0).astype(int)
        x_max, y_max = landmarks.max(axis=0).astype(int)
        X.append(cv2.resize(img[y_min:y_max, x_min:x_max], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA))
        y.append(LABELS[task].index(label))
        people.append(person)
    return np.array(X, dtype='float32')[..., np.newaxis], np.array(y), np.array(people)


def oversample(idx: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Class imbalance: repeat the images of the rare classes, at most 5 times.

    The random augmentation makes each copy a bit different.
    """
    counts = np.bincount(y[idx])
    repeats = np.minimum(np.round(counts.max() / counts), 5).astype(int)
    return np.repeat(idx, repeats[y[idx]])


def train(model_name: str, X: np.ndarray, y: np.ndarray, people: np.ndarray,
          use_oversampling: bool, epochs: int) -> keras.Model:
    """Train one model. Some people are kept aside to decide when to stop."""
    n_classes = len(np.unique(y))
    fit, val = split_by_person(y, people)[0]
    if use_oversampling:
        fit = oversample(fit, y)

    model = keras.Sequential([
        keras.Input(shape=X.shape[1:]),
        build_augmentation(),
        MODELS[model_name](X.shape[1:], n_classes),
    ])
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATES[model_name]),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(X[fit], y[fit], validation_data=(X[val], y[val]), epochs=epochs, batch_size=32,
              verbose=2, callbacks=[
                  keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5),
                  keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True),
              ])
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description='Train and evaluate a CNN on the Cohn-Kanade faces')
    parser.add_argument('task', choices=LABELS)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--no_oversampling', action='store_true', help='ignore class imbalance')
    parser.add_argument('--quick', action='store_true', help='2 epochs on 1 fold, nothing is saved')
    args = parser.parse_args()

    X, y, people = load_faces(args.task)
    print(f'{len(X)} faces of {len(set(people))} people')
    name = args.model + ('_no_oversampling' if args.no_oversampling else '')

    y_pred = np.zeros_like(y)
    for fold, (train_idx, test_idx) in enumerate(split_by_person(y, people)):
        keras.utils.set_random_seed(fold)
        model = train(args.model, X[train_idx], y[train_idx], people[train_idx],
                      use_oversampling=not args.no_oversampling, epochs=2 if args.quick else 60)
        y_pred[test_idx] = model.predict(X[test_idx], verbose=0).argmax(axis=1)
        print(f'fold {fold}: accuracy {np.mean(y_pred[test_idx] == y[test_idx]):.3f}', flush=True)
        if args.quick:
            return
        if fold == 0:       # used by demo.py on the people of this test fold
            model.save(os.path.join(RESULTS_DIR, f'{args.task}_{name}.keras'), include_optimizer=False)
    save_scores(name, args.task, y, y_pred)


if __name__ == '__main__':
    main()
