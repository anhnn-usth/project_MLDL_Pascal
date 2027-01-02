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


CROP_MARGINS = {  # margin_x, margin_top, margin_bottom
    'tight': (0.0, 0.0, 0.0),
    'face_margin': (0.10, 0.20, 0.08),
    'head_context': (0.40, 0.60, 0.25),
}


def load_gender_map(csv_path=None):
    """Load official Cohn-Kanade gender mapping from cohn_kanade_gender_update.py (or optional CSV)."""
    if csv_path is None:
        return {int(sid): _g_ck_gender_dict[code] for sid, code in _g_ck_genders.items()}
    gmap = {}
    with open(csv_path, 'r', newline='') as f:
        for row in csv.DictReader(f):
            gmap[int(row['subject_id'])] = row['gender']
    return gmap


def crop_box(img, landmarks, margin_x=0.0, margin_top=0.0, margin_bottom=0.0):
    """(x0, x1, y0, y1) of the 68-landmark bounding box with optional proportional margins."""
    H, W = img.shape[:2]
    x_min_r, x_max_r = float(np.min(landmarks[:, 0])), float(np.max(landmarks[:, 0]))
    y_min_r, y_max_r = float(np.min(landmarks[:, 1])), float(np.max(landmarks[:, 1]))
    bw = x_max_r - x_min_r
    bh = y_max_r - y_min_r

    x0 = max(0, int(round(x_min_r - margin_x * bw)))
    x1 = min(W, int(round(x_max_r + margin_x * bw)))
    y0 = max(0, int(round(y_min_r - margin_top * bh)))
    y1 = min(H, int(round(y_max_r + margin_bottom * bh)))
    return x0, x1, y0, y1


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

    imgs, names, subjects, emotions, genders, points = [], [], [], [], [], []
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

        if crop_mode not in CROP_MARGINS:
            raise ValueError(f'Unknown crop_mode: {crop_mode}')
        x0, x1, y0, y1 = crop_box(img_u8, landmarks, *CROP_MARGINS[crop_mode])
        crop = img_u8[y0:y1, x0:x1]
        points.append((landmarks - [x0, y0]) / [x1 - x0, y1 - y0])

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
        'landmarks': np.asarray(points, dtype=np.float32),  # (n, 68, 2), fractions of the crop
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


def compute_class_weights(y, num_classes=7, alpha=1.0):
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    total = float(len(y))
    weights = {}
    for c in range(num_classes):
        weights[c] = float((total / (num_classes * counts[c])) ** alpha) if counts[c] > 0 else 1.0
    mean_w = np.mean(list(weights.values()))
    return {k: v / mean_w for k, v in weights.items()}


def random_affine_cv2(img_hw1, rng):
    """Fast OpenCV small rotation (+/- 8 deg), scale (+/- 6%), and shift (+/- 5%)."""
    h, w = img_hw1.shape[:2]
    angle = rng.uniform(-8.0, 8.0)
    scale = rng.uniform(0.94, 1.06)
    tx = rng.uniform(-0.05 * w, 0.05 * w)
    ty = rng.uniform(-0.05 * h, 0.05 * h)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(img_hw1[:, :, 0], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    return out[..., np.newaxis].astype(np.float32)


def prepare_training_fold(X_full, y_full, tr_idx, imbalance_mode, use_aug, S_full=None, seed=42):
    rng = np.random.default_rng(seed)
    X_base = X_full[tr_idx]
    y_base = y_full[tr_idx]
    S_base = S_full[tr_idx] if S_full is not None else None
    num_classes = len(EMOTION_LABELS)

    if imbalance_mode == 'none':
        X_out, y_out, S_out = X_base, y_base, S_base
        sw = None
    elif imbalance_mode == 'undersample_neutral':
        idx_all = np.arange(len(y_base))
        neut = idx_all[y_base == 0]
        other = idx_all[y_base != 0]
        n_pick = max(1, int(round(len(neut) * 0.16)))
        picked = rng.choice(neut, size=n_pick, replace=False)
        sel = np.concatenate([other, picked])
        rng.shuffle(sel)
        X_out, y_out = X_base[sel], y_base[sel]
        S_out = S_base[sel] if S_base is not None else None
        sw = None
    elif imbalance_mode == 'class_weight_full':
        X_out, y_out, S_out = X_base, y_base, S_base
        cw = compute_class_weights(y_out, num_classes, alpha=1.0)
        sw = np.array([cw[int(c)] for c in y_out], dtype=np.float32)
    elif imbalance_mode == 'oversample_smooth':
        X_list, y_list = [X_base], [y_base]
        S_list = [S_base] if S_base is not None else None
        idx_all = np.arange(len(y_base))
        for c in range(1, num_classes):
            c_idx = idx_all[y_base == c]
            if len(c_idx) == 0:
                continue
            target = min(max(len(c_idx), 140), len(c_idx) * 5)
            n_extra = target - len(c_idx)
            if n_extra > 0:
                chosen = rng.choice(c_idx, size=n_extra, replace=True)
                if use_aug:
                    X_extra = np.stack([random_affine_cv2(X_base[i], rng) for i in chosen], axis=0)
                else:
                    X_extra = X_base[chosen].copy()
                X_list.append(X_extra)
                y_list.append(y_base[chosen])
                if S_list is not None:
                    S_list.append(
                        S_base[chosen] + rng.normal(0.0, 0.03, size=S_base[chosen].shape).astype(np.float32)
                    )
        X_out = np.concatenate(X_list, axis=0)
        y_out = np.concatenate(y_list, axis=0)
        S_out = np.concatenate(S_list, axis=0) if S_list is not None else None
        cw = compute_class_weights(y_out, num_classes, alpha=0.35)
        sw = np.array([cw[int(c)] for c in y_out], dtype=np.float32)
    else:
        raise ValueError(imbalance_mode)

    return X_out, y_out, S_out, sw


def compute_subject_aggregated_metrics(y, probs, subjects):
    uniq_s = np.unique(subjects)
    s_true, s_prob = [], []
    for sid in uniq_s:
        mask = subjects == sid
        s_true.append(int(y[mask][0]))
        s_prob.append(float(np.mean(probs[mask])))
    s_true = np.array(s_true)
    s_prob = np.array(s_prob)
    s_pred = (s_prob >= 0.5).astype(int)
    return compute_metrics(s_true, s_pred, [0, 1], GENDER_LABELS, y_prob=s_prob, binary=True)
