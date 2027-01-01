# -*- coding: utf-8 -*-
"""
Shared deterministic data loader and cross-validation utilities for Cohn-Kanade
facial expression recognition and gender recognition experiments.
"""

import csv
import glob
import os
import re

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from cohn_kanade_gender_update import (
    _g_ck_gender_dict,
    _g_ck_genders,
    _g_gender_labels,
)

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(ROOT_DIR, 'data_folder', 'cohn-kanade-organised')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')

CK_EMOTION_DICT = {
    0: 'Neutral',
    1: 'Anger',
    2: '???',
    3: 'Disgust',
    4: 'Fear',
    5: 'Happiness',
    6: 'Sadness',
    7: 'Surprise',
}
EMOTION_LABELS = ['Neutral', 'Anger', 'Disgust', 'Fear', 'Happiness', 'Sadness', 'Surprise']
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTION_LABELS)}
GENDER_LABELS = list(_g_gender_labels)  # ['Male', 'Female'] matching {0: 'Male', 1: 'Female'}
GENDER_TO_IDX = {g: i for i, g in enumerate(GENDER_LABELS)}


def load_gender_map(csv_path=None):
    """Load official Cohn-Kanade gender mapping from cohn_kanade_gender_update.py (or optional CSV)."""
    if csv_path is None:
        return {int(sid): _g_ck_gender_dict[code] for sid, code in _g_ck_genders.items()}
    gmap = {}
    with open(csv_path, 'r', newline='') as f:
        for row in csv.DictReader(f):
            gmap[int(row['subject_id'])] = row['gender']
    return gmap


def crop_face(img, landmarks, margin_x=0.0, margin_top=0.0, margin_bottom=0.0):
    """Crop grayscale face image using 68 landmarks with optional proportional margins."""
    H, W = img.shape[:2]
    x_min_r, x_max_r = float(np.min(landmarks[:, 0])), float(np.max(landmarks[:, 0]))
    y_min_r, y_max_r = float(np.min(landmarks[:, 1])), float(np.max(landmarks[:, 1]))
    bw = x_max_r - x_min_r
    bh = y_max_r - y_min_r

    x0 = max(0, int(round(x_min_r - margin_x * bw)))
    x1 = min(W, int(round(x_max_r + margin_x * bw)))
    y0 = max(0, int(round(y_min_r - margin_top * bh)))
    y1 = min(H, int(round(y_max_r + margin_bottom * bh)))
    return img[y0:y1, x0:x1]


def load_ck_images(
    img_size=96,
    crop_mode='tight',
    apply_clahe=False,
    filter_7_emotions=False,
    data_dir=DATA_DIR,
    gender_csv=None,
):
    """
    Load all Cohn-Kanade images in deterministic sorted filename order (matching AAM/ShapeList).

    crop_mode:
        - 'tight': exact min/max landmark bbox (matches lecturer's cnn_emotion.py)
        - 'face_margin': 10% left/right, 20% top (forehead/brows), 8% bottom
        - 'head_context': 40% left/right, 60% top (hair/head), 25% bottom (jaw/neck) for gender
    """
    gmap = load_gender_map(gender_csv)
    pattern = os.path.join(
        data_dir, 'S[0-9][0-9][0-9]_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_landmarks.txt'
    )
    files = sorted(glob.glob(pattern))
    assert len(files) > 0, f'No landmark files found in {data_dir}'

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if apply_clahe else None
    rx = re.compile(r'S(\d+)_(\d+)_(\d+)_landmarks.txt')

    imgs, names, subjects, emotions, genders = [], [], [], [], []
    for lm_path in files:
        bn = os.path.basename(lm_path)
        sid, _, _ = map(int, rx.findall(bn)[0])
        emo_path = lm_path.replace('_landmarks.txt', '_emotion.txt')
        with open(emo_path, 'r') as f:
            code = int(round(float(f.readline())))
        emo_label = CK_EMOTION_DICT.get(code, '???')
        if filter_7_emotions and emo_label not in EMOTION_LABELS:
            continue

        img_path = lm_path.replace('_landmarks.txt', '.png')
        img_u8 = cv2.imread(img_path, flags=cv2.IMREAD_GRAYSCALE)
        with open(lm_path, 'r') as f:
            landmarks = np.array([[float(x) for x in line.split()] for line in f if line.strip()])

        if crop_mode == 'tight':
            crop = crop_face(img_u8, landmarks, 0.0, 0.0, 0.0)
        elif crop_mode == 'face_margin':
            crop = crop_face(img_u8, landmarks, 0.10, 0.20, 0.08)
        elif crop_mode == 'head_context':
            crop = crop_face(img_u8, landmarks, 0.40, 0.60, 0.25)
        else:
            raise ValueError(f'Unknown crop_mode: {crop_mode}')

        if clahe is not None:
            crop = clahe.apply(crop)

        resized = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)
        imgs.append(resized.astype(np.float32) / 255.0)
        names.append(bn.replace('_landmarks.txt', ''))
        subjects.append(sid)
        emotions.append(emo_label)
        genders.append(gmap[sid])

    X = np.asarray(imgs, dtype=np.float32)[..., np.newaxis]
    return {
        'X': X,
        'names': np.array(names),
        'subjects': np.array(subjects, dtype=np.int64),
        'emotions': np.array(emotions),
        'y_emotion': np.array([EMOTION_TO_IDX.get(e, -1) for e in emotions], dtype=np.int64),
        'genders': np.array(genders),
        'y_gender': np.array([GENDER_TO_IDX[g] for g in genders], dtype=np.int64),
    }


def compute_metrics(y_true, y_pred, labels_idx, label_names, y_prob=None, binary=False):
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    res = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'macro_precision': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_recall': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'confusion_matrix': cm.tolist(),
        'per_class': classification_report(
            y_true, y_pred, labels=labels_idx, target_names=label_names, output_dict=True, zero_division=0
        ),
    }
    if binary and y_prob is not None:
        res['roc_auc'] = float(roc_auc_score(y_true, y_prob))
    return res
