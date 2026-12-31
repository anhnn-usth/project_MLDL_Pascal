"""Labels, folds and metrics shared by the SVM baseline and the CNNs, so that scores are comparable."""

import csv
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SRC_DIR, '..', 'data_folder', 'cohn-kanade-organised')
RESULTS_DIR = os.path.join(SRC_DIR, '..', 'results')

LABELS = {
    'emotion': ['Neutral', 'Anger', 'Disgust', 'Fear', 'Happiness', 'Sadness', 'Surprise'],
    'gender': ['Female', 'Male'],
}


def load_genders() -> dict[int, str]:
    """Gender of each person. The dataset has no gender label, so it comes from our own CSV file."""
    with open(os.path.join(SRC_DIR, 'subject_genders.csv')) as f:
        return {int(row['subject_id']): row['gender'] for row in csv.DictReader(f)}


def split_by_person(y: np.ndarray, people: np.ndarray, n_folds: int = 5) -> list:
    """Folds with similar class proportions where nobody is in both the training and the test part."""
    return list(StratifiedGroupKFold(n_folds).split(y, y, groups=people))


def save_scores(name: str, task: str, y: np.ndarray, y_pred: np.ndarray) -> None:
    """Print the scores and write them to results/<task>_<name>.json."""
    scores = {
        'accuracy': accuracy_score(y, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y, y_pred),
        'macro_f1': f1_score(y, y_pred, average='macro'),
        'labels': LABELS[task],
        'confusion_matrix': confusion_matrix(y, y_pred).tolist(),
    }
    print(f"{task} {name}: accuracy {scores['accuracy']:.3f} | "
          f"balanced accuracy {scores['balanced_accuracy']:.3f} | macro F1 {scores['macro_f1']:.3f}")
    with open(os.path.join(RESULTS_DIR, f'{task}_{name}.json'), 'w') as f:
        json.dump(scores, f, indent=2)
