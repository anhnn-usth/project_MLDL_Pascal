# -*- coding: utf-8 -*-
"""
Build the full Active Appearance Model (AAM) on the Cohn-Kanade dataset (920 images),
generate Orange .tab datasets, save AAM shape-normalized textures for CNN experiments,
reproduce the lecturer's Orange Data Mining workflows via Orange3 API, and run
comprehensive scikit-learn baseline benchmarks for Emotion, Subject, and Gender.
"""

import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import Orange
from Orange.classification import (
    NNClassificationLearner,
    SVMLearner,
    TreeLearner,
)
from Orange.data import Domain, Table
from Orange.evaluation import CA, AUC, F1, Precision, Recall, CrossValidation
from Orange.modelling import SklAdaBoostLearner

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from aam_orange_data_builder import AamCreateOrangeData, load_gender_map
from aam_pca import AamModel
from cohn_kanade_gender_update import _g_gender_labels

DATA_DIR = os.path.join(ROOT_DIR, 'data_folder', 'cohn-kanade-organised')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

EMOTION_LABELS = ['Neutral', 'Anger', 'Disgust', 'Fear', 'Happiness', 'Sadness', 'Surprise']


def eval_cv_sklearn(X, y, groups, clf_fn, cv_splitter, labels, binary_pos=None):
    """Run cross-validation and collect exact out-of-fold metrics and confusion matrix."""
    y_true_all, y_pred_all, y_prob_all = [], [], []
    fold_accs, fold_baccs, fold_f1s = [], [], []

    splits = (
        cv_splitter.split(X, y, groups)
        if isinstance(cv_splitter, StratifiedGroupKFold)
        else cv_splitter.split(X, y)
    )
    for tr_idx, te_idx in splits:
        clf = clf_fn()
        clf.fit(X[tr_idx], y[tr_idx])
        preds = clf.predict(X[te_idx])
        y_true_all.extend(y[te_idx])
        y_pred_all.extend(preds)
        fold_accs.append(accuracy_score(y[te_idx], preds))
        fold_baccs.append(balanced_accuracy_score(y[te_idx], preds))
        fold_f1s.append(f1_score(y[te_idx], preds, average='macro', zero_division=0))
        if binary_pos is not None:
            if hasattr(clf, 'predict_proba'):
                classes = list(clf.classes_)
                y_prob_all.extend(clf.predict_proba(X[te_idx])[:, classes.index(binary_pos)])
            elif hasattr(clf, 'decision_function'):
                y_prob_all.extend(clf.decision_function(X[te_idx]))

    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    cm = confusion_matrix(y_true_all, y_pred_all, labels=labels)
    res = {
        'accuracy': float(accuracy_score(y_true_all, y_pred_all)),
        'accuracy_std': float(np.std(fold_accs)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true_all, y_pred_all)),
        'balanced_accuracy_std': float(np.std(fold_baccs)),
        'macro_f1': float(f1_score(y_true_all, y_pred_all, average='macro', zero_division=0)),
        'macro_f1_std': float(np.std(fold_f1s)),
        'weighted_f1': float(f1_score(y_true_all, y_pred_all, average='weighted', zero_division=0)),
        'confusion_matrix': cm.tolist(),
        'per_class_report': classification_report(
            y_true_all, y_pred_all, labels=labels, output_dict=True, zero_division=0
        ),
    }
    if binary_pos is not None and len(y_prob_all) == len(y_true_all):
        y_bin = (y_true_all == binary_pos).astype(int)
        res['roc_auc'] = float(roc_auc_score(y_bin, y_prob_all))
    return res


def eval_orange_workflow(tab_path, n_folds=2, balance_neutral_frac=None, features='all', target='emotion', seed=42):
    """Reproduce the lecturer's Orange3 workflows programmatically using Orange3 API."""
    table = Table(tab_path)

    # Filter out '???' when target is emotion (matches Select Rows in .ows)
    if target == 'emotion':
        emo_var = table.domain['emotion']
        q_idx = emo_var.values.index('???') if '???' in emo_var.values else -1
        keep = [i for i, row in enumerate(table) if int(row['emotion']) != q_idx]
        table = table[keep]
        # Purge unused '???' class value (matches purge_classes=True)
        new_emo_vals = [v for v in emo_var.values if v != '???']
        if balance_neutral_frac is not None:
            rng = np.random.default_rng(seed)
            neut_idx = emo_var.values.index('Neutral')
            neut_rows = [i for i, row in enumerate(table) if int(row['emotion']) == neut_idx]
            other_rows = [i for i, row in enumerate(table) if int(row['emotion']) != neut_idx]
            n_pick = max(1, int(round(len(neut_rows) * balance_neutral_frac)))
            picked_neut = sorted(rng.choice(neut_rows, size=n_pick, replace=False).tolist())
            table = table[sorted(other_rows + picked_neut)]

    all_vars = list(table.domain.attributes) + list(table.domain.class_vars) + list(table.domain.metas)
    if features == 'all':
        attrs = [v for v in table.domain.attributes if v.name.startswith(('s', 't')) and v.name[1:].isdigit()]
    elif features == 'shape':
        attrs = [v for v in table.domain.attributes if v.name.startswith('s') and v.name[1:].isdigit()]
    elif features == 'texture':
        attrs = [v for v in table.domain.attributes if v.name.startswith('t') and v.name[1:].isdigit()]
    else:
        raise ValueError(features)

    target_var = table.domain[target]
    new_domain = Domain(attrs, class_vars=target_var)
    sub = table.transform(new_domain)
    # Remove unused class values
    if target == 'emotion':
        sub = Orange.data.filter.HasClass()(sub)
        from Orange.preprocess import Remove
        sub = Remove(class_flags=Remove.RemoveUnusedValues)(sub)

    learners = [
        ('SVM (Linear, Orange)', SVMLearner(C=1.0, kernel='linear', max_iter=100, tol=0.001, probability=True)),
        ('SVM (RBF, Orange)', SVMLearner(C=1.0, kernel='rbf', max_iter=1000, tol=0.001, probability=True)),
        ('Tree (Orange)', TreeLearner(max_depth=100, min_samples_split=5, min_samples_leaf=2, sufficient_majority=0.95)),
        ('AdaBoost (Orange)', SklAdaBoostLearner(n_estimators=50, learning_rate=1.0, random_state=42)),
        ('Neural Network (Orange)', NNClassificationLearner(hidden_layer_sizes=(100,), activation='relu', alpha=0.0, solver='adam', max_iter=200, random_state=42)),
    ]
    if target == 'subject':
        learners = learners[:2]

    cv = CrossValidation(k=n_folds, stratified=True, random_state=seed)
    res_obj = cv(sub, [l for _, l in learners])
    ca = CA(res_obj)
    f1 = F1(res_obj, average='macro')
    prec = Precision(res_obj, average='macro')
    rec = Recall(res_obj, average='macro')
    try:
        auc = AUC(res_obj)
    except Exception:
        auc = [None] * len(learners)

    out = {'n_instances': len(sub), 'n_features': len(attrs), 'n_folds': n_folds, 'models': {}}
    for i, (name, _) in enumerate(learners):
        out['models'][name] = {
            'CA': float(ca[i]),
            'macro_F1': float(f1[i]),
            'macro_Precision': float(prec[i]),
            'macro_Recall': float(rec[i]),
            'AUC': float(auc[i]) if auc[i] is not None else None,
        }
    return out


def main():
    t0 = time.time()
    model_path = os.path.join(RESULTS_DIR, 'ck_aam_98.pkl')
    tab_path = os.path.join(RESULTS_DIR, 'cohn-kanade-organised-aam.tab')
    tex_npz_path = os.path.join(RESULTS_DIR, 'aam_warped_textures.npz')

    print('=== Step 1: Training Full AAM Model (98% variance for shape & texture) ===')
    model = AamModel(n_components_shape=0.98, n_components_texture=0.98)
    model.loadDirCohnKanade(DATA_DIR)
    model.buildModel()
    model.save(model_path)
    t_aam = time.time() - t0
    print(f'AAM built in {t_aam:.1f}s | shape params: {model.getNumShapeParams()} | texture params: {model.getNumTextureParams()}')
    print(f'Mean texture mask shape: {model.a0_mask.shape}, active pixels: {int(model.a0_mask.sum())}')

    # Extract shape parameters, texture parameters, and shape-normalized textures for all 920 samples
    print('=== Step 2: Building Orange .tab dataset and caching AAM features & warped textures ===')
    gender_map = load_gender_map()
    AamCreateOrangeData(model, tab_path, gender_map=gender_map)

    n_samples = len(model)
    n_sp = model.getNumShapeParams()
    n_tp = model.getNumTextureParams()
    X_shape = np.zeros((n_samples, n_sp), dtype=np.float32)
    X_texture = np.zeros((n_samples, n_tp), dtype=np.float32)
    warped_imgs_96 = np.zeros((n_samples, 96, 96), dtype=np.float32)
    warped_imgs_64 = np.zeros((n_samples, 64, 64), dtype=np.float32)
    names, subjects, emotions, genders = [], [], [], []

    for k in range(n_samples):
        aligned_pts, _ = model.getAlignedPoints(k, dst_shape=model.mean_shape_centered)
        X_shape[k] = model.shapeDataVecToParams(aligned_pts.flatten())
        tex_ma = model._computeMeanShapeAlignedTexture(k)
        X_texture[k] = model.textureDataVecToParams(tex_ma.compressed())

        tex_clean = np.where(model.a0_mask, tex_ma.data, 0.0).astype(np.float32)
        warped_imgs_96[k] = cv2.resize(tex_clean, (96, 96), interpolation=cv2.INTER_AREA)
        warped_imgs_64[k] = cv2.resize(tex_clean, (64, 64), interpolation=cv2.INTER_AREA)

        names.append(model[k].name)
        subjects.append(model[k].subject_id)
        emotions.append(model[k].emotion_label)
        genders.append(gender_map[model[k].subject_id])

    np.savez_compressed(
        tex_npz_path,
        X_shape=X_shape,
        X_texture=X_texture,
        warped_imgs_64=warped_imgs_64,
        warped_imgs_96=warped_imgs_96,
        names=np.array(names),
        subjects=np.array(subjects),
        emotions=np.array(emotions),
        genders=np.array(genders),
    )

    # Also save AAM PCA variance diagnostics and sample reconstructions for the report
    aam_summary = {
        'n_samples': n_samples,
        'n_subjects': int(len(set(subjects))),
        'n_landmarks': int(model.getNumPoints()),
        'n_shape_params_98': int(n_sp),
        'n_texture_params_98': int(n_tp),
        'a0_mask_shape': list(model.a0_mask.shape),
        'a0_active_pixels': int(model.a0_mask.sum()),
        'build_time_sec': float(t_aam),
        'shape_explained_variance_ratio': model.pca_shape.explained_variance_ratio_.tolist(),
        'texture_explained_variance_ratio': model.pca_texture.explained_variance_ratio_.tolist(),
        'shape_cumvar': np.cumsum(model.pca_shape.explained_variance_ratio_).tolist(),
        'texture_cumvar': np.cumsum(model.pca_texture.explained_variance_ratio_).tolist(),
    }

    print('=== Step 3: Reproducing Orange3 Workflows ===')
    orange_results = {}
    # Workflow 1: cohn-kanade-organised-aam-emotion.ows (2-fold stratified, all features) + 5-fold and 10-fold
    orange_results['emotion_unbalanced_2fold_all'] = eval_orange_workflow(
        tab_path, n_folds=2, balance_neutral_frac=None, features='all', target='emotion'
    )
    orange_results['emotion_unbalanced_5fold_all'] = eval_orange_workflow(
        tab_path, n_folds=5, balance_neutral_frac=None, features='all', target='emotion'
    )
    orange_results['emotion_unbalanced_10fold_all'] = eval_orange_workflow(
        tab_path, n_folds=10, balance_neutral_frac=None, features='all', target='emotion'
    )
    # Workflow 2: cohn-kanade-organised-aam-emotion-balanced.ows (Neutral 16% downsampled, texture-only & all)
    orange_results['emotion_balanced_2fold_texture'] = eval_orange_workflow(
        tab_path, n_folds=2, balance_neutral_frac=0.16, features='texture', target='emotion'
    )
    orange_results['emotion_balanced_2fold_all'] = eval_orange_workflow(
        tab_path, n_folds=2, balance_neutral_frac=0.16, features='all', target='emotion'
    )
    orange_results['emotion_balanced_5fold_all'] = eval_orange_workflow(
        tab_path, n_folds=5, balance_neutral_frac=0.16, features='all', target='emotion'
    )
    # Workflow 3: cohn-kanade-organised-aam-subject.ows (2-fold stratified, all features)
    orange_results['subject_2fold_all'] = eval_orange_workflow(
        tab_path, n_folds=2, balance_neutral_frac=None, features='all', target='subject'
    )
    # Workflow 4: Gender in Orange (5-fold stratified)
    orange_results['gender_5fold_all'] = eval_orange_workflow(
        tab_path, n_folds=5, balance_neutral_frac=None, features='all', target='gender'
    )

    print('Orange workflow summary:')
    for k, v in orange_results.items():
        svm_lin = v['models'].get('SVM (Linear, Orange)', {})
        svm_rbf = v['models'].get('SVM (RBF, Orange)', {})
        print(f"  {k} (n={v['n_instances']}, d={v['n_features']}): "
              f"LinSVM CA={svm_lin.get('CA',0)*100:.2f}% F1={svm_lin.get('macro_F1',0):.3f} | "
              f"RBFSVM CA={svm_rbf.get('CA',0)*100:.2f}% F1={svm_rbf.get('macro_F1',0):.3f}")

    print('=== Step 4: Comprehensive Scikit-Learn Baselines (Stratified & Subject-Disjoint) ===')
    X_all = np.hstack([X_shape, X_texture])
    subjects_arr = np.array(subjects)
    emotions_arr = np.array(emotions)
    genders_arr = np.array(genders)

    # Emotion mask (exclude '???', leaving 902 samples across 7 emotions)
    emo_mask = np.isin(emotions_arr, EMOTION_LABELS)
    X_emo_shape = X_shape[emo_mask]
    X_emo_tex = X_texture[emo_mask]
    X_emo_all = X_all[emo_mask]
    y_emo = emotions_arr[emo_mask]
    g_emo = subjects_arr[emo_mask]

    feature_sets_emo = {
        'Shape only': X_emo_shape,
        'Texture only': X_emo_tex,
        'Shape + Texture': X_emo_all,
    }

    emotion_models = {
        'SVM (Linear, C=1)': lambda: make_pipeline(StandardScaler(), SVC(kernel='linear', C=1.0)),
        'SVM (Linear, balanced)': lambda: make_pipeline(StandardScaler(), SVC(kernel='linear', C=1.0, class_weight='balanced')),
        'SVM (RBF, C=10)': lambda: make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10.0, gamma='scale')),
        'SVM (RBF, balanced, C=10)': lambda: make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10.0, gamma='scale', class_weight='balanced')),
        'MLP (100, ReLU)': lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)),
        'Decision Tree': lambda: DecisionTreeClassifier(max_depth=100, min_samples_split=5, min_samples_leaf=2, random_state=42),
        'AdaBoost': lambda: AdaBoostClassifier(n_estimators=50, random_state=42),
    }

    sklearn_emo = {'stratified_5fold': {}, 'subject_disjoint_5fold': {}, 'stratified_70_30': {}}
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sgkf5 = StratifiedGroupKFold(n_splits=5)

    for feat_name, Xf in feature_sets_emo.items():
        sklearn_emo['stratified_5fold'][feat_name] = {}
        sklearn_emo['subject_disjoint_5fold'][feat_name] = {}
        for mname, fn in emotion_models.items():
            # Run full suite on Shape + Texture, and SVMs on Shape only / Texture only
            if feat_name != 'Shape + Texture' and not mname.startswith('SVM'):
                continue
            r_skf = eval_cv_sklearn(Xf, y_emo, g_emo, fn, skf5, EMOTION_LABELS)
            r_sgkf = eval_cv_sklearn(Xf, y_emo, g_emo, fn, sgkf5, EMOTION_LABELS)
            sklearn_emo['stratified_5fold'][feat_name][mname] = r_skf
            sklearn_emo['subject_disjoint_5fold'][feat_name][mname] = r_sgkf
            print(f"  [EMO] {feat_name:15s} | {mname:26s} | "
                  f"5F-Strat Acc={r_skf['accuracy']*100:.2f}% BAcc={r_skf['balanced_accuracy']*100:.2f}% MF1={r_skf['macro_f1']:.3f} | "
                  f"5F-SubjDisj Acc={r_sgkf['accuracy']*100:.2f}% BAcc={r_sgkf['balanced_accuracy']*100:.2f}% MF1={r_sgkf['macro_f1']:.3f}")

    # Also evaluate exact 70/30 stratified split matching cnn_emotion.py
    tr_idx, te_idx = train_test_split(np.arange(len(y_emo)), test_size=0.3, random_state=42, stratify=y_emo)
    for mname in ('SVM (Linear, C=1)', 'SVM (Linear, balanced)', 'SVM (RBF, C=10)', 'SVM (RBF, balanced, C=10)'):
        clf = emotion_models[mname]()
        clf.fit(X_emo_all[tr_idx], y_emo[tr_idx])
        preds = clf.predict(X_emo_all[te_idx])
        sklearn_emo['stratified_70_30'][mname] = {
            'accuracy': float(accuracy_score(y_emo[te_idx], preds)),
            'balanced_accuracy': float(balanced_accuracy_score(y_emo[te_idx], preds)),
            'macro_f1': float(f1_score(y_emo[te_idx], preds, average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(y_emo[te_idx], preds, labels=EMOTION_LABELS).tolist(),
        }

    # Gender recognition baselines (all 920 samples, 123 subjects)
    print('=== Step 5: AAM Gender Recognition Baselines (Stratified vs Subject-Disjoint) ===')
    GENDER_LABELS = list(_g_gender_labels)  # ['Male', 'Female'] matching cohn_kanade_gender_update.py
    feature_sets_gen = {
        'Shape only': X_shape,
        'Texture only': X_texture,
        'Shape + Texture': X_all,
    }
    gender_models = {
        'SVM (Linear, C=1)': lambda: make_pipeline(StandardScaler(), SVC(kernel='linear', C=1.0, probability=True, random_state=42)),
        'SVM (Linear, balanced)': lambda: make_pipeline(StandardScaler(), SVC(kernel='linear', C=1.0, class_weight='balanced', probability=True, random_state=42)),
        'SVM (RBF, C=10)': lambda: make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10.0, gamma='scale', probability=True, random_state=42)),
        'SVM (RBF, balanced, C=10)': lambda: make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10.0, gamma='scale', class_weight='balanced', probability=True, random_state=42)),
        'MLP (100, ReLU)': lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)),
        'Decision Tree': lambda: DecisionTreeClassifier(max_depth=100, min_samples_split=5, min_samples_leaf=2, random_state=42),
        'AdaBoost': lambda: AdaBoostClassifier(n_estimators=50, random_state=42),
    }

    sklearn_gen = {'stratified_5fold': {}, 'subject_disjoint_5fold': {}}
    for feat_name, Xf in feature_sets_gen.items():
        sklearn_gen['stratified_5fold'][feat_name] = {}
        sklearn_gen['subject_disjoint_5fold'][feat_name] = {}
        for mname, fn in gender_models.items():
            if feat_name != 'Shape + Texture' and not mname.startswith('SVM'):
                continue
            r_skf = eval_cv_sklearn(Xf, genders_arr, subjects_arr, fn, skf5, GENDER_LABELS, binary_pos='Female')
            r_sgkf = eval_cv_sklearn(Xf, genders_arr, subjects_arr, fn, sgkf5, GENDER_LABELS, binary_pos='Female')
            sklearn_gen['stratified_5fold'][feat_name][mname] = r_skf
            sklearn_gen['subject_disjoint_5fold'][feat_name][mname] = r_sgkf
            print(f"  [GEN] {feat_name:15s} | {mname:26s} | "
                  f"5F-Strat Acc={r_skf['accuracy']*100:.2f}% BAcc={r_skf['balanced_accuracy']*100:.2f}% AUC={r_skf.get('roc_auc',0):.3f} | "
                  f"5F-SubjDisj Acc={r_sgkf['accuracy']*100:.2f}% BAcc={r_sgkf['balanced_accuracy']*100:.2f}% AUC={r_sgkf.get('roc_auc',0):.3f}")

    # Save complete baseline JSON
    out_json = os.path.join(RESULTS_DIR, 'aam_baselines.json')
    with open(out_json, 'w') as f:
        json.dump(
            {
                'aam_summary': aam_summary,
                'orange_workflows': orange_results,
                'sklearn_emotion': sklearn_emo,
                'sklearn_gender': sklearn_gen,
            },
            f,
            indent=2,
        )
    print(f'Saved all AAM baseline results to {out_json} (total elapsed {time.time() - t0:.1f}s)')


if __name__ == '__main__':
    main()
