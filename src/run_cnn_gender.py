# -*- coding: utf-8 -*-
"""
Comprehensive Keras 3 CNN & Transfer Learning benchmark for Gender Recognition
(Female vs Male) on the Cohn-Kanade dataset (920 images, 123 subjects).

Optimized with asynchronous tf.data augmentation + fast GPU batches.
Primary evaluation protocol: Strict 5-fold Subject-Disjoint StratifiedGroupKFold
(matching run_aam_baselines.py splits), with inner subject-disjoint validation for
early stopping so models optimize genuine cross-subject generalization.
"""

import argparse
import gc
import json
import os
import sys
import time

os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import keras
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cnn_architectures import (
    build_levi_hassner_cnn,
    build_mini_xception,
    build_simple_cnn,
    build_transfer_model,
    build_vgg_fer_cnn,
    unfreeze_top_layers,
)
from dataset_utils import (
    GENDER_LABELS,
    RESULTS_DIR,
    compute_metrics,
    compute_subject_aggregated_metrics,
    load_ck_images,
)

for gpu in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass


def set_seeds(seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def compute_binary_sample_weights(y):
    n = len(y)
    n0 = max(1, int(np.sum(y == 0)))
    n1 = max(1, int(np.sum(y == 1)))
    w0, w1 = float(n / (2.0 * n0)), float(n / (2.0 * n1))
    return np.where(y == 0, w0, w1).astype(np.float32)


def make_gender_dataset(X_tr, y_tr, sw, batch_size=64, use_aug=True, seed=42):
    h, w = X_tr.shape[1], X_tr.shape[2]
    pad_h, pad_w = max(2, int(round(h * 0.08))), max(2, int(round(w * 0.08)))

    def aug_img(img):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.resize_with_crop_or_pad(img, h + 2 * pad_h, w + 2 * pad_w)
        img = tf.image.random_crop(img, size=[h, w, 1])
        img = tf.image.random_brightness(img, max_delta=0.10)
        img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img

    ds = tf.data.Dataset.from_tensor_slices((X_tr, y_tr.astype(np.float32), sw))
    ds = ds.shuffle(len(X_tr), seed=seed, reshuffle_each_iteration=True)
    if use_aug:
        ds = ds.map(lambda x, y, w_: (aug_img(x), y, w_), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def run_gender_cv(
    exp_name,
    X,
    y,
    groups,
    model_type,
    cv_mode='subject_disjoint',
    epochs_scratch=50,
    epochs_stage1=16,
    epochs_stage2=30,
    batch_size=32,
    use_tta=True,
    save_fold0_history=False,
    seed=42,
):
    set_seeds(seed)
    t_start = time.time()

    if cv_mode == 'subject_disjoint':
        splitter = StratifiedGroupKFold(n_splits=5)
        folds = list(splitter.split(X, y, groups))
    elif cv_mode == 'stratified':
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(splitter.split(X, y))
    else:
        raise ValueError(cv_mode)

    oof_probs = np.zeros(len(y), dtype=np.float32)
    fold_accs, fold_baccs, fold_aucs = [], [], []
    fold0_history = None
    param_count = None
    infer_ms_per_img = None

    for fold_idx, (tr_full, te_idx) in enumerate(folds):
        keras.backend.clear_session()
        gc.collect()
        set_seeds(seed + fold_idx)

        if cv_mode == 'subject_disjoint':
            inner_sgkf = StratifiedGroupKFold(n_splits=6)
            tr_rel, val_rel = next(inner_sgkf.split(X[tr_full], y[tr_full], groups[tr_full]))
            tr_idx = tr_full[tr_rel]
            val_idx = tr_full[val_rel]
        else:
            tr_rel, val_rel = train_test_split(
                np.arange(len(tr_full)), test_size=0.15, random_state=seed + fold_idx, stratify=y[tr_full]
            )
            tr_idx = tr_full[tr_rel]
            val_idx = tr_full[val_rel]

        sw = compute_binary_sample_weights(y[tr_idx])
        train_ds = make_gender_dataset(X[tr_idx], y[tr_idx], sw, batch_size=batch_size, use_aug=True, seed=seed + fold_idx)
        val_data = (X[val_idx], y[val_idx].astype(np.float32))
        X_te = X[te_idx]

        input_shape = X.shape[1:]
        loss_fn = keras.losses.BinaryCrossentropy(label_smoothing=0.05)

        if model_type == 'simple_cnn':
            model = build_simple_cnn(input_shape, 2, use_aug=False)
            base = None
        elif model_type == 'levi_hassner':
            model = build_levi_hassner_cnn(input_shape, 2, use_aug=False)
            base = None
        elif model_type == 'vgg_fer':
            model = build_vgg_fer_cnn(input_shape, 2, use_aug=False)
            base = None
        elif model_type == 'mini_xception':
            model = build_mini_xception(input_shape, 2, use_aug=False)
            base = None
        elif model_type in ('tl_mobilenetv2', 'tl_vgg16', 'tl_efficientnetb0'):
            bb = model_type.replace('tl_', '')
            model, base = build_transfer_model(bb, input_shape, 2, use_aug=False)
        else:
            raise ValueError(model_type)

        if param_count is None:
            param_count = int(model.count_params())

        hist_combined = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}

        if base is None:
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                loss=loss_fn,
                metrics=['accuracy'],
            )
            h = model.fit(
                train_ds,
                validation_data=val_data,
                epochs=epochs_scratch,
                shuffle=False,
                callbacks=[
                    keras.callbacks.ReduceLROnPlateau(
                        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5, verbose=0
                    ),
                    keras.callbacks.EarlyStopping(
                        monitor='val_loss', patience=12, start_from_epoch=10, restore_best_weights=True, verbose=0
                    ),
                ],
                verbose=0,
            )
            for k in hist_combined:
                hist_combined[k].extend([float(v) for v in h.history[k]])
        else:
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                loss=loss_fn,
                metrics=['accuracy'],
            )
            h1 = model.fit(
                train_ds,
                validation_data=val_data,
                epochs=epochs_stage1,
                shuffle=False,
                callbacks=[
                    keras.callbacks.EarlyStopping(
                        monitor='val_loss', patience=6, start_from_epoch=5, restore_best_weights=True, verbose=0
                    )
                ],
                verbose=0,
            )
            for k in hist_combined:
                hist_combined[k].extend([float(v) for v in h1.history[k]])

            if 'vgg16' in model_type:
                n_unfreeze, lr_ft = 6, 5e-5
            elif 'mobilenetv2' in model_type:
                n_unfreeze, lr_ft = 45, 1e-4
            else:
                n_unfreeze, lr_ft = 50, 1e-4

            unfreeze_top_layers(base, n_unfreeze_layers=n_unfreeze)
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=lr_ft),
                loss=loss_fn,
                metrics=['accuracy'],
            )
            h2 = model.fit(
                train_ds,
                validation_data=val_data,
                epochs=epochs_stage2,
                shuffle=False,
                callbacks=[
                    keras.callbacks.ReduceLROnPlateau(
                        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=0
                    ),
                    keras.callbacks.EarlyStopping(
                        monitor='val_loss', patience=10, start_from_epoch=6, restore_best_weights=True, verbose=0
                    ),
                ],
                verbose=0,
            )
            for k in hist_combined:
                hist_combined[k].extend([float(v) for v in h2.history[k]])

        if save_fold0_history and fold_idx == 0:
            fold0_history = hist_combined

        if fold_idx == 0:
            _ = model.predict(X_te, batch_size=64, verbose=0)
            t_inf = time.time()
            _ = model.predict(X_te, batch_size=64, verbose=0)
            infer_ms_per_img = float((time.time() - t_inf) * 1000.0 / len(te_idx))

        if use_tta:
            p1 = model.predict(X_te, batch_size=64, verbose=0).flatten()
            p2 = model.predict(X_te[:, :, ::-1, :], batch_size=64, verbose=0).flatten()
            probs = 0.5 * (p1 + p2)
        else:
            probs = model.predict(X_te, batch_size=64, verbose=0).flatten()

        oof_probs[te_idx] = probs
        preds = (probs >= 0.5).astype(int)
        mf = compute_metrics(y[te_idx], preds, [0, 1], GENDER_LABELS, y_prob=probs, binary=True)
        fold_accs.append(mf['accuracy'])
        fold_baccs.append(mf['balanced_accuracy'])
        fold_aucs.append(mf['roc_auc'])

    oof_preds = (oof_probs >= 0.5).astype(int)
    overall = compute_metrics(y, oof_preds, [0, 1], GENDER_LABELS, y_prob=oof_probs, binary=True)
    overall['accuracy_std'] = float(np.std(fold_accs))
    overall['balanced_accuracy_std'] = float(np.std(fold_baccs))
    overall['roc_auc_std'] = float(np.std(fold_aucs))
    overall['subject_level'] = compute_subject_aggregated_metrics(y, oof_probs, groups)
    fpr, tpr, _ = roc_curve(y, oof_probs)
    overall['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
    overall['param_count'] = param_count
    overall['elapsed_sec'] = float(time.time() - t_start)
    overall['infer_ms_per_img'] = infer_ms_per_img
    if fold0_history is not None:
        overall['fold0_history'] = fold0_history

    print(
        f'  [{exp_name:38s}] Img Acc={overall["accuracy"]*100:6.2f}% BAcc={overall["balanced_accuracy"]*100:6.2f}% '
        f'AUC={overall["roc_auc"]:.4f} | Subj Acc={overall["subject_level"]["accuracy"]*100:6.2f}% '
        f'BAcc={overall["subject_level"]["balanced_accuracy"]*100:6.2f}% | {overall["elapsed_sec"]:.1f}s'
    )
    return overall, oof_probs


def save_json(results, out_path):
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)


VGG_FER_NAME = 'VGG-FER CNN (Face 96x96)'


def run_vgg_fer_only(out_path):
    """Run only VGG-FER on the inner face and merge it into the results JSON."""
    d = load_ck_images(img_size=96, crop_mode='tight', filter_7_emotions=False)
    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
    res, _ = run_gender_cv(
        exp_name=VGG_FER_NAME, X=d['X'], y=d['y_gender'], groups=d['subjects'],
        model_type='vgg_fer', cv_mode='subject_disjoint',
    )
    results.setdefault('suite_G2_inner_face_subj_disjoint', {})[VGG_FER_NAME] = res
    save_json(results, out_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vgg-fer-only', action='store_true', help='run only VGG-FER and merge it into the JSON')
    args = parser.parse_args(argv)
    t_global = time.time()
    out_path = os.path.join(RESULTS_DIR, 'cnn_gender_results.json')
    if args.vgg_fer_only:
        return run_vgg_fer_only(out_path)

    print('=== Loading Cohn-Kanade datasets for Gender Recognition (n=920, 123 subjects) ===')
    d_tight96 = load_ck_images(img_size=96, crop_mode='tight', apply_clahe=False, filter_7_emotions=False)
    d_face128 = load_ck_images(img_size=128, crop_mode='face_margin', apply_clahe=False, filter_7_emotions=False)
    d_head96 = load_ck_images(img_size=96, crop_mode='head_context', apply_clahe=False, filter_7_emotions=False)
    d_head128 = load_ck_images(img_size=128, crop_mode='head_context', apply_clahe=False, filter_7_emotions=False)

    aam_npz = np.load(os.path.join(RESULTS_DIR, 'aam_warped_textures.npz'), allow_pickle=False)
    assert np.array_equal(aam_npz['names'], d_head128['names']), 'Sample ordering mismatch with AAM!'
    X_warped96 = aam_npz['warped_imgs_96'][..., np.newaxis].astype(np.float32)

    y = d_head128['y_gender']
    groups = d_head128['subjects']
    print(
        f'Loaded {len(y)} images: {GENDER_LABELS[0]}={int(np.sum(y==0))}, '
        f'{GENDER_LABELS[1]}={int(np.sum(y==1))}, Subjects={len(np.unique(groups))}'
    )

    results = {
        'suite_G1_spatial_context': {},
        'suite_G2_inner_face_subj_disjoint': {},
        'suite_G2_head_context_subj_disjoint': {},
        'suite_G3_stratified_vs_subj_disjoint': {},
    }

    # SUITE G1: Spatial Context Ablation (TL: MobileNetV2, 5F Subject-Disjoint)
    print('\n=== SUITE G1: Spatial Context Ablation (TL: MobileNetV2, 5F Subject-Disjoint) ===')
    for cname, X_c in [
        ('AAM Warped Texture (96x96)', X_warped96),
        ('Tight Landmark Crop (96x96)', d_tight96['X']),
        ('Face+Margin Crop (128x128)', d_face128['X']),
        ('Head+Hair Context (128x128)', d_head128['X']),
    ]:
        res, _ = run_gender_cv(
            exp_name=f'Ctx: {cname}',
            X=X_c, y=y, groups=groups,
            model_type='tl_mobilenetv2',
            cv_mode='subject_disjoint',
        )
        results['suite_G1_spatial_context'][cname] = res
        save_json(results, out_path)

    # SUITE G2a: Inner-Face Architecture Benchmark (fair comparison with inner-face AAM)
    print('\n=== SUITE G2a: Inner-Face Architecture Benchmark (Face+Margin 128x128, 5F Subj-Disjoint) ===')
    for aname, X_in, mtype in [
        ('Mini-Xception (Face 96x96)', d_tight96['X'], 'mini_xception'),
        (VGG_FER_NAME, d_tight96['X'], 'vgg_fer'),
        ('TL: MobileNetV2 (Face 128x128)', d_face128['X'], 'tl_mobilenetv2'),
        ('TL: VGG16 (Face 128x128)', d_face128['X'], 'tl_vgg16'),
        ('TL: EfficientNetB0 (Face 128x128)', d_face128['X'], 'tl_efficientnetb0'),
    ]:
        res, _ = run_gender_cv(
            exp_name=aname,
            X=X_in, y=y, groups=groups,
            model_type=mtype,
            cv_mode='subject_disjoint',
        )
        results['suite_G2_inner_face_subj_disjoint'][aname] = res
        save_json(results, out_path)

    # SUITE G2b: Head+Hair Context Architecture Benchmark (5F Subject-Disjoint)
    print('\n=== SUITE G2b: Head+Hair Context Architecture Benchmark (5F Subject-Disjoint) ===')
    oof_head = {}
    for aname, X_in, mtype in [
        ('SimpleCNN (Head 96x96)', d_head96['X'], 'simple_cnn'),
        ('Levi-Hassner CNN (Head 96x96)', d_head96['X'], 'levi_hassner'),
        ('Mini-Xception (Head 96x96)', d_head96['X'], 'mini_xception'),
        ('TL: MobileNetV2 (Head 128x128)', d_head128['X'], 'tl_mobilenetv2'),
        ('TL: VGG16 (Head 128x128)', d_head128['X'], 'tl_vgg16'),
        ('TL: EfficientNetB0 (Head 128x128)', d_head128['X'], 'tl_efficientnetb0'),
    ]:
        res, probs = run_gender_cv(
            exp_name=aname,
            X=X_in, y=y, groups=groups,
            model_type=mtype,
            cv_mode='subject_disjoint',
            save_fold0_history=True,
        )
        results['suite_G2_head_context_subj_disjoint'][aname] = res
        oof_head[aname] = probs
        save_json(results, out_path)

    # 3-CNN Transfer Ensemble on Head Context
    ens_probs = (
        oof_head['TL: MobileNetV2 (Head 128x128)']
        + oof_head['TL: VGG16 (Head 128x128)']
        + oof_head['TL: EfficientNetB0 (Head 128x128)']
    ) / 3.0
    ens_preds = (ens_probs >= 0.5).astype(int)
    res_ens = compute_metrics(y, ens_preds, [0, 1], GENDER_LABELS, y_prob=ens_probs, binary=True)
    res_ens['subject_level'] = compute_subject_aggregated_metrics(y, ens_probs, groups)
    fpr, tpr, _ = roc_curve(y, ens_probs)
    res_ens['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
    results['suite_G2_head_context_subj_disjoint']['Ensemble: 3-CNN Transfer (Head)'] = res_ens
    print(
        f'  [Ensemble: 3-CNN Transfer (Head)       ] Img Acc={res_ens["accuracy"]*100:6.2f}% '
        f'BAcc={res_ens["balanced_accuracy"]*100:6.2f}% AUC={res_ens["roc_auc"]:.4f} | '
        f'Subj Acc={res_ens["subject_level"]["accuracy"]*100:6.2f}% BAcc={res_ens["subject_level"]["balanced_accuracy"]*100:6.2f}%'
    )

    # AAM+LinearSVM ROC reference on exact same 5 subject-disjoint folds
    X_aam_all = np.hstack([aam_npz['X_shape'], aam_npz['X_texture']])
    sgkf5 = StratifiedGroupKFold(n_splits=5)
    aam_probs = np.zeros(len(y), dtype=np.float32)
    for tr_idx, te_idx in sgkf5.split(X_aam_all, y, groups):
        svm = make_pipeline(StandardScaler(), SVC(kernel='linear', C=1.0, probability=True, random_state=42))
        svm.fit(X_aam_all[tr_idx], y[tr_idx])
        aam_probs[te_idx] = svm.predict_proba(X_aam_all[te_idx])[:, 1]
    fpr_a, tpr_a, _ = roc_curve(y, aam_probs)
    res_aam_sub = compute_metrics(y, (aam_probs >= 0.5).astype(int), [0, 1], GENDER_LABELS, y_prob=aam_probs, binary=True)
    res_aam_sub['subject_level'] = compute_subject_aggregated_metrics(y, aam_probs, groups)
    res_aam_sub['roc_curve'] = {'fpr': fpr_a.tolist(), 'tpr': tpr_a.tolist()}
    results['aam_svm_subject_disjoint_roc'] = res_aam_sub
    print(
        f'  [AAM+LinearSVM (Reference)             ] Img Acc={res_aam_sub["accuracy"]*100:6.2f}% '
        f'BAcc={res_aam_sub["balanced_accuracy"]*100:6.2f}% AUC={res_aam_sub["roc_auc"]:.4f} | '
        f'Subj Acc={res_aam_sub["subject_level"]["accuracy"]*100:6.2f}%'
    )
    save_json(results, out_path)

    # SUITE G3: Frame-Level Stratified CV (Identity-Leakage Comparison)
    print('\n=== SUITE G3: Stratified Frame-Level 5F CV (Quantifying Subject Identity Leakage) ===')
    for aname, X_in, mtype in [
        ('Mini-Xception (Head, Strat5F)', d_head96['X'], 'mini_xception'),
        ('TL: MobileNetV2 (Head, Strat5F)', d_head128['X'], 'tl_mobilenetv2'),
    ]:
        res, _ = run_gender_cv(
            exp_name=aname,
            X=X_in, y=y, groups=groups,
            model_type=mtype,
            cv_mode='stratified',
        )
        results['suite_G3_stratified_vs_subj_disjoint'][aname] = res
        save_json(results, out_path)

    print(f'\nSaved complete CNN gender results to {out_path} (total elapsed {(time.time() - t_global)/60:.1f} min)')


if __name__ == '__main__':
    main()
