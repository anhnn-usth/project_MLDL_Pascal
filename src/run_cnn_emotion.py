# -*- coding: utf-8 -*-
"""
Comprehensive Keras 3 CNN & Transfer Learning benchmark for Facial Expression
Recognition (7 classes) on the Cohn-Kanade dataset (902 samples, 123 subjects).

Uses asynchronous tf.data augmentation + fast OpenCV geometric augmentation for
oversampled minority copies + BatchNormalization(momentum=0.9) + EarlyStopping
warmup (start_from_epoch) for fast, stable GPU training.

Suites:
  A. Input Representation & Resolution Ablation (Mini-Xception, 5F Subj-Disjoint)
  B. Class Imbalance Mitigation Study (VGG-FER CNN, 5F Subj-Disjoint)
  C. Architecture & Transfer Learning Benchmark (5F Subj-Disjoint)
  D. Stratified 5-Fold CV Benchmark (direct comparison with Orange AAM+SVM)
"""

import gc
import json
import os
import sys
import time

os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import keras
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cnn_architectures import (
    build_hybrid_cnn_aam,
    build_mini_xception,
    build_simple_cnn,
    build_transfer_model,
    build_vgg_fer_cnn,
    unfreeze_top_layers,
)
from dataset_utils import (
    EMOTION_LABELS,
    RESULTS_DIR,
    compute_metrics,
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


def make_train_dataset(X_tr, y_tr_oh, batch_size=32, use_aug=True, sample_weights=None, S_tr=None, seed=42):
    """High-throughput asynchronous tf.data pipeline with fast native TF ops."""
    h, w = X_tr.shape[1], X_tr.shape[2]
    pad_h, pad_w = max(2, int(round(h * 0.06))), max(2, int(round(w * 0.06)))

    def aug_img(img):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.resize_with_crop_or_pad(img, h + 2 * pad_h, w + 2 * pad_w)
        img = tf.image.random_crop(img, size=[h, w, 1])
        img = tf.image.random_brightness(img, max_delta=0.10)
        img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img

    if S_tr is not None:
        if sample_weights is not None:
            ds = tf.data.Dataset.from_tensor_slices(((X_tr, S_tr), y_tr_oh, sample_weights))
        else:
            ds = tf.data.Dataset.from_tensor_slices(((X_tr, S_tr), y_tr_oh))
        ds = ds.shuffle(len(X_tr), seed=seed, reshuffle_each_iteration=True)
        if use_aug:
            if sample_weights is not None:
                ds = ds.map(lambda inp, y, sw: ((aug_img(inp[0]), inp[1]), y, sw), num_parallel_calls=tf.data.AUTOTUNE)
            else:
                ds = ds.map(lambda inp, y: ((aug_img(inp[0]), inp[1]), y), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        if sample_weights is not None:
            ds = tf.data.Dataset.from_tensor_slices((X_tr, y_tr_oh, sample_weights))
        else:
            ds = tf.data.Dataset.from_tensor_slices((X_tr, y_tr_oh))
        ds = ds.shuffle(len(X_tr), seed=seed, reshuffle_each_iteration=True)
        if use_aug:
            if sample_weights is not None:
                ds = ds.map(lambda x, y, sw: (aug_img(x), y, sw), num_parallel_calls=tf.data.AUTOTUNE)
            else:
                ds = ds.map(lambda x, y: (aug_img(x), y), num_parallel_calls=tf.data.AUTOTUNE)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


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


def predict_with_tta(model, X_input, is_multimodal=False):
    if is_multimodal:
        X_img, X_shape = X_input
        p1 = model.predict([X_img, X_shape], batch_size=64, verbose=0)
        p2 = model.predict([X_img[:, :, ::-1, :], X_shape], batch_size=64, verbose=0)
    else:
        p1 = model.predict(X_input, batch_size=64, verbose=0)
        p2 = model.predict(X_input[:, :, ::-1, :], batch_size=64, verbose=0)
    return 0.5 * (p1 + p2)


def run_cv_experiment(
    exp_name,
    X,
    y,
    groups,
    model_type,
    cv_mode='subject_disjoint',
    imbalance_mode='oversample_smooth',
    use_aug=True,
    epochs_scratch=55,
    epochs_stage1=16,
    epochs_stage2=36,
    batch_size=32,
    use_tta=True,
    X_aam_shape=None,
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

    num_classes = len(EMOTION_LABELS)
    oof_probs = np.zeros((len(y), num_classes), dtype=np.float32)
    fold_accs, fold_baccs, fold_f1s = [], [], []
    fold0_history = None
    param_count = None
    infer_ms_per_img = None

    for fold_idx, (tr_full, te_idx) in enumerate(folds):
        keras.backend.clear_session()
        gc.collect()
        set_seeds(seed + fold_idx)

        tr_rel, val_rel = train_test_split(
            np.arange(len(tr_full)), test_size=0.15, random_state=seed + fold_idx, stratify=y[tr_full]
        )
        tr_idx = tr_full[tr_rel]
        val_idx = tr_full[val_rel]

        is_multimodal = model_type.startswith('hybrid_')
        S_scaled = None
        if is_multimodal:
            scaler = StandardScaler()
            scaler.fit(X_aam_shape[tr_idx])
            S_scaled = scaler.transform(X_aam_shape).astype(np.float32)

        X_tr, y_tr_idx, S_tr, sw = prepare_training_fold(
            X, y, tr_idx, imbalance_mode=imbalance_mode, use_aug=use_aug, S_full=S_scaled, seed=seed + fold_idx
        )
        y_tr_oh = keras.utils.to_categorical(y_tr_idx, num_classes).astype(np.float32)
        X_val = X[val_idx]
        y_val_oh = keras.utils.to_categorical(y[val_idx], num_classes).astype(np.float32)
        X_te = X[te_idx]

        train_ds = make_train_dataset(
            X_tr, y_tr_oh, batch_size=batch_size, use_aug=use_aug, sample_weights=sw, S_tr=S_tr, seed=seed + fold_idx
        )
        if is_multimodal:
            val_data = ([X_val, S_scaled[val_idx]], y_val_oh)
            test_in = [X_te, S_scaled[te_idx]]
        else:
            val_data = (X_val, y_val_oh)
            test_in = X_te

        input_shape = X.shape[1:]
        loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

        if model_type == 'simple_cnn':
            model = build_simple_cnn(input_shape, num_classes, use_aug=False)
            base = None
        elif model_type == 'vgg_fer':
            model = build_vgg_fer_cnn(input_shape, num_classes, use_aug=False)
            base = None
        elif model_type == 'mini_xception':
            model = build_mini_xception(input_shape, num_classes, use_aug=False)
            base = None
        elif model_type in ('tl_mobilenetv2', 'tl_vgg16', 'tl_efficientnetb0'):
            bb = model_type.replace('tl_', '')
            model, base = build_transfer_model(bb, input_shape, num_classes, use_aug=False)
        elif model_type == 'hybrid_vgg16_aam':
            model, base = build_hybrid_cnn_aam('vgg16', input_shape, X_aam_shape.shape[1], num_classes, use_aug=False)
        elif model_type == 'hybrid_mobilenetv2_aam':
            model, base = build_hybrid_cnn_aam('mobilenetv2', input_shape, X_aam_shape.shape[1], num_classes, use_aug=False)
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
            cbs = [
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss', factor=0.5, patience=6, min_lr=1e-5, verbose=0
                ),
                keras.callbacks.EarlyStopping(
                    monitor='val_loss', patience=13, start_from_epoch=12, restore_best_weights=True, verbose=0
                ),
            ]
            h = model.fit(train_ds, validation_data=val_data, epochs=epochs_scratch, shuffle=False, callbacks=cbs, verbose=0)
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
                        monitor='val_loss', patience=11, start_from_epoch=6, restore_best_weights=True, verbose=0
                    ),
                ],
                verbose=0,
            )
            for k in hist_combined:
                hist_combined[k].extend([float(v) for v in h2.history[k]])

        if save_fold0_history and fold_idx == 0:
            fold0_history = hist_combined

        if fold_idx == 0:
            _ = model.predict(test_in, batch_size=64, verbose=0)
            t_inf = time.time()
            _ = model.predict(test_in, batch_size=64, verbose=0)
            infer_ms_per_img = float((time.time() - t_inf) * 1000.0 / len(te_idx))

        probs = predict_with_tta(model, test_in, is_multimodal=is_multimodal) if use_tta else model.predict(test_in, batch_size=64, verbose=0)
        oof_probs[te_idx] = probs
        preds = np.argmax(probs, axis=1)
        m_fold = compute_metrics(y[te_idx], preds, list(range(num_classes)), EMOTION_LABELS)
        fold_accs.append(m_fold['accuracy'])
        fold_baccs.append(m_fold['balanced_accuracy'])
        fold_f1s.append(m_fold['macro_f1'])

    oof_preds = np.argmax(oof_probs, axis=1)
    overall = compute_metrics(y, oof_preds, list(range(num_classes)), EMOTION_LABELS)
    overall['accuracy_std'] = float(np.std(fold_accs))
    overall['balanced_accuracy_std'] = float(np.std(fold_baccs))
    overall['macro_f1_std'] = float(np.std(fold_f1s))
    overall['fold_accs'] = [float(v) for v in fold_accs]
    overall['fold_baccs'] = [float(v) for v in fold_baccs]
    overall['fold_macro_f1s'] = [float(v) for v in fold_f1s]
    overall['param_count'] = param_count
    overall['elapsed_sec'] = float(time.time() - t_start)
    overall['infer_ms_per_img'] = infer_ms_per_img
    if fold0_history is not None:
        overall['fold0_history'] = fold0_history

    print(
        f'  [{exp_name:38s}] Acc={overall["accuracy"]*100:6.2f}% (+/-{overall["accuracy_std"]*100:.2f}%) | '
        f'BAcc={overall["balanced_accuracy"]*100:6.2f}% | MacroF1={overall["macro_f1"]:.4f} | '
        f'Params={param_count:,} | {overall["elapsed_sec"]:.1f}s'
    )
    return overall, oof_probs


def save_json(results, out_path):
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)


def main():
    t_global = time.time()
    out_path = os.path.join(RESULTS_DIR, 'cnn_emotion_results.json')

    print('=== Loading Cohn-Kanade datasets (7 emotion classes, n=902) ===')
    d_tight64 = load_ck_images(img_size=64, crop_mode='tight', apply_clahe=False, filter_7_emotions=True)
    d_tight96 = load_ck_images(img_size=96, crop_mode='tight', apply_clahe=False, filter_7_emotions=True)
    d_tight128 = load_ck_images(img_size=128, crop_mode='tight', apply_clahe=False, filter_7_emotions=True)
    d_tight96_clahe = load_ck_images(img_size=96, crop_mode='tight', apply_clahe=True, filter_7_emotions=True)
    d_marg96 = load_ck_images(img_size=96, crop_mode='face_margin', apply_clahe=False, filter_7_emotions=True)

    aam_npz = np.load(os.path.join(RESULTS_DIR, 'aam_warped_textures.npz'), allow_pickle=False)
    emo_mask = np.isin(aam_npz['emotions'], EMOTION_LABELS)
    assert np.array_equal(aam_npz['names'][emo_mask], d_tight96['names']), 'Sample ordering mismatch with AAM!'

    X_aam_shape = aam_npz['X_shape'][emo_mask]
    X_aam_tex = aam_npz['X_texture'][emo_mask]
    X_aam_all = np.hstack([X_aam_shape, X_aam_tex])
    X_warped96 = aam_npz['warped_imgs_96'][emo_mask][..., np.newaxis].astype(np.float32)

    y = d_tight96['y_emotion']
    groups = d_tight96['subjects']
    print(f'Loaded {len(y)} samples across {len(np.unique(groups))} subjects.')

    results = {
        'suite_A_representation': {},
        'suite_B_imbalance': {},
        'suite_C_architectures_subj_disjoint': {},
        'suite_D_stratified_5fold': {},
    }
    oof_store = {}

    # ------------------------------------------------------------------
    # SUITE C FIRST: Full Architecture & Transfer Learning Benchmark
    # (Results for Mini-Xception 96x96 & VGG-FER 96x96 are reused in Suites A & B!)
    # ------------------------------------------------------------------
    print('\n=== SUITE C: Architecture & Transfer Learning Benchmark (5F Subject-Disjoint CV) ===')
    arch_configs = [
        ('SimpleCNN (64x64)', d_tight64['X'], 'simple_cnn', None),
        ('VGG-FER CNN (96x96)', d_tight96['X'], 'vgg_fer', None),
        ('Mini-Xception (96x96)', d_tight96['X'], 'mini_xception', None),
        ('TL: MobileNetV2 (128x128)', d_tight128['X'], 'tl_mobilenetv2', None),
        ('TL: VGG16 (128x128)', d_tight128['X'], 'tl_vgg16', None),
        ('TL: EfficientNetB0 (128x128)', d_tight128['X'], 'tl_efficientnetb0', None),
        ('Hybrid: VGG16 + AAM Shape', d_tight128['X'], 'hybrid_vgg16_aam', X_aam_shape),
        ('Hybrid: MobileNetV2 + AAM Shape', d_tight128['X'], 'hybrid_mobilenetv2_aam', X_aam_shape),
    ]
    for aname, X_in, mtype, S_in in arch_configs:
        res, probs = run_cv_experiment(
            exp_name=aname,
            X=X_in, y=y, groups=groups,
            model_type=mtype,
            cv_mode='subject_disjoint',
            imbalance_mode='oversample_smooth',
            use_aug=True,
            epochs_scratch=55,
            epochs_stage1=16,
            epochs_stage2=36,
            X_aam_shape=S_in,
            save_fold0_history=True,
        )
        results['suite_C_architectures_subj_disjoint'][aname] = res
        oof_store[aname] = probs
        save_json(results, out_path)

    # Ensembles & Late Fusion (zero extra GPU cost, computed from saved OOF probabilities!)
    print('\n=== Computing Ensembles & Late Fusion (5F Subject-Disjoint) ===')
    sgkf5 = StratifiedGroupKFold(n_splits=5)
    aam_oof_probs = np.zeros((len(y), len(EMOTION_LABELS)), dtype=np.float32)
    for tr_idx, te_idx in sgkf5.split(X_aam_all, y, groups):
        svm = make_pipeline(StandardScaler(), SVC(kernel='linear', C=1.0, probability=True, random_state=42))
        svm.fit(X_aam_all[tr_idx], y[tr_idx])
        aam_oof_probs[te_idx] = svm.predict_proba(X_aam_all[te_idx])

    # Landmark-free CNN Ensemble (Mini-Xception + VGG-FER + VGG16 + MobileNetV2 + EfficientNetB0)
    ens_all_cnn = (
        oof_store['Mini-Xception (96x96)']
        + oof_store['VGG-FER CNN (96x96)']
        + oof_store['TL: VGG16 (128x128)']
        + oof_store['TL: MobileNetV2 (128x128)']
        + oof_store['TL: EfficientNetB0 (128x128)']
    ) / 5.0
    res_ens_cnn = compute_metrics(y, np.argmax(ens_all_cnn, axis=1), list(range(7)), EMOTION_LABELS)
    res_ens_cnn['note'] = 'Landmark-free 5-CNN Ensemble (Mini-Xception + VGG-FER + VGG16 + MobileNetV2 + EfficientNetB0)'
    results['suite_C_architectures_subj_disjoint']['Ensemble: 5-CNN (No Landmarks)'] = res_ens_cnn
    print(f'  [Ensemble: 5-CNN (No Landmarks)        ] Acc={res_ens_cnn["accuracy"]*100:6.2f}% | BAcc={res_ens_cnn["balanced_accuracy"]*100:6.2f}% | MacroF1={res_ens_cnn["macro_f1"]:.4f}')

    tl_keys = ['TL: VGG16 (128x128)', 'TL: MobileNetV2 (128x128)', 'TL: EfficientNetB0 (128x128)', 'Mini-Xception (96x96)']
    best_cnn_key = max(tl_keys, key=lambda k: results['suite_C_architectures_subj_disjoint'][k]['macro_f1'])
    best_cnn_probs = oof_store[best_cnn_key]

    fused_best = 0.5 * aam_oof_probs + 0.5 * best_cnn_probs
    res_fused = compute_metrics(y, np.argmax(fused_best, axis=1), list(range(7)), EMOTION_LABELS)
    res_fused['note'] = f'50/50 probability fusion of AAM+LinearSVM and {best_cnn_key}'
    results['suite_C_architectures_subj_disjoint']['Late Fusion: AAM-SVM + Best CNN'] = res_fused
    print(f'  [Late Fusion: AAM-SVM + Best CNN       ] Acc={res_fused["accuracy"]*100:6.2f}% | BAcc={res_fused["balanced_accuracy"]*100:6.2f}% | MacroF1={res_fused["macro_f1"]:.4f}')

    fused_ens = 0.45 * aam_oof_probs + 0.55 * ens_all_cnn
    res_fused_ens = compute_metrics(y, np.argmax(fused_ens, axis=1), list(range(7)), EMOTION_LABELS)
    res_fused_ens['note'] = '45/55 probability fusion of AAM+LinearSVM and 5-CNN Ensemble'
    results['suite_C_architectures_subj_disjoint']['Late Fusion: AAM-SVM + 5-CNN Ens'] = res_fused_ens
    print(f'  [Late Fusion: AAM-SVM + 5-CNN Ens      ] Acc={res_fused_ens["accuracy"]*100:6.2f}% | BAcc={res_fused_ens["balanced_accuracy"]*100:6.2f}% | MacroF1={res_fused_ens["macro_f1"]:.4f}')
    save_json(results, out_path)

    # ------------------------------------------------------------------
    # SUITE A: Input Representation, Resolution & Preprocessing Ablation
    # ------------------------------------------------------------------
    print('\n=== SUITE A: Input Representation & Resolution Ablation (Mini-Xception, 5F Subj-Disjoint) ===')
    results['suite_A_representation']['Tight Crop 96x96'] = results['suite_C_architectures_subj_disjoint']['Mini-Xception (96x96)']
    for rname, X_rep in [
        ('Tight Crop 64x64', d_tight64['X']),
        ('Tight Crop 128x128', d_tight128['X']),
        ('Tight Crop + CLAHE 96x96', d_tight96_clahe['X']),
        ('Face Margin Crop 96x96', d_marg96['X']),
        ('AAM Warped Texture 96x96', X_warped96),
    ]:
        res, _ = run_cv_experiment(
            exp_name=f'Rep: {rname}',
            X=X_rep, y=y, groups=groups,
            model_type='mini_xception',
            cv_mode='subject_disjoint',
            imbalance_mode='oversample_smooth',
            use_aug=True,
            epochs_scratch=55,
        )
        results['suite_A_representation'][rname] = res
        save_json(results, out_path)

    # ------------------------------------------------------------------
    # SUITE B: Class Imbalance Mitigation Study
    # ------------------------------------------------------------------
    print('\n=== SUITE B: Class Imbalance Mitigation Study (VGG-FER CNN 96x96, 5F Subj-Disjoint) ===')
    results['suite_B_imbalance']['Oversample Minority + Smooth CW + Aug'] = results['suite_C_architectures_subj_disjoint']['VGG-FER CNN (96x96)']
    for iname, imode, aug_flag in [
        ('Unweighted (No Aug)', 'none', False),
        ('Unweighted + Aug', 'none', True),
        ('Undersample Neutral (16%) + Aug', 'undersample_neutral', True),
        ('Class Weights (Balanced) + Aug', 'class_weight_full', True),
    ]:
        res, _ = run_cv_experiment(
            exp_name=f'Imb: {iname}',
            X=d_tight96['X'], y=y, groups=groups,
            model_type='vgg_fer',
            cv_mode='subject_disjoint',
            imbalance_mode=imode,
            use_aug=aug_flag,
            epochs_scratch=55,
        )
        results['suite_B_imbalance'][iname] = res
        save_json(results, out_path)

    # ------------------------------------------------------------------
    # SUITE D: Stratified 5-Fold CV (Direct comparison with Orange AAM+SVM)
    # ------------------------------------------------------------------
    print('\n=== SUITE D: Stratified 5-Fold CV (Direct Comparison with Orange Protocol) ===')
    for aname, X_in, mtype in [
        ('Mini-Xception (96x96)', d_tight96['X'], 'mini_xception'),
        ('TL: MobileNetV2 (128x128)', d_tight128['X'], 'tl_mobilenetv2'),
        ('TL: VGG16 (128x128)', d_tight128['X'], 'tl_vgg16'),
    ]:
        res, _ = run_cv_experiment(
            exp_name=f'Strat5F: {aname}',
            X=X_in, y=y, groups=groups,
            model_type=mtype,
            cv_mode='stratified',
            imbalance_mode='oversample_smooth',
            use_aug=True,
            epochs_scratch=55,
            epochs_stage1=16,
            epochs_stage2=36,
        )
        results['suite_D_stratified_5fold'][aname] = res
        save_json(results, out_path)

    print(f'\nSaved complete CNN emotion results to {out_path} (total elapsed {(time.time() - t_global)/60:.1f} min)')


if __name__ == '__main__':
    main()
