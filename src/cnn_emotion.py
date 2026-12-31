# -*- coding: utf-8 -*-
"""
Bug-fixed and extended version of lecturer's cnn_emotion.py.

Key bugs fixed from the original snippet:
1. main() instantiated abstract KerasFaceAnalyzerBase instead of MyKerasFaceAnalyzer.
2. MyKerasFaceAnalyzer._build_train_model applied Dense(7) directly to a 4D (H, W, 1) input
   without Conv2D/Pooling/Flatten layers, causing a shape mismatch.
3. data_generator was created in train() but never passed into model.fit().
4. MinMaxScaler was fit on the entire dataset before train_test_split (data leakage and
   per-pixel cross-sample distortion); grayscale images are already normalized to [0, 1].
5. train_test_split lacked stratification (and subject-group splitting option) and glob.glob()
   was unsorted (non-deterministic ordering).
6. _plot_confusion_matrix normalized cm AFTER plt.imshow(cm), so heatmap colors still reflected
   unnormalized counts dominated by Neutral; also unprotected against zero row sums.
7. ModelCheckpoint saved every epoch without save_best_only=True, and model.save() saved the
   final epoch rather than the best validation checkpoint.
8. Optimizer was default Adadelta (lr=0.001 in Keras 3), which barely converges; replaced with Adam.
9. output_dir was not created automatically before np.save().
10. Landmark crop bounds were not clamped to image dimensions.
11. Class imbalance was unaddressed; added inverse-frequency class_weight support.
"""

import argparse
import glob
import itertools
import os
import re
import sys

os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import cv2
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.metrics
import sklearn.model_selection
import sklearn.utils.class_weight


class KerasFaceAnalyzerBase:
    _g_ck_emotion_dict = {
        None: '???',
        0: 'Neutral',
        1: 'Anger',
        2: '???',
        3: 'Disgust',
        4: 'Fear',
        5: 'Happiness',
        6: 'Sadness',
        7: 'Surprise',
    }
    _g_emotion_labels = ['Neutral', 'Anger', 'Disgust', 'Fear', 'Happiness', 'Sadness', 'Surprise']
    _g_emotion_map = {e: idx for idx, e in enumerate(_g_emotion_labels)}
    _g_fname_ext_model_weights = '.weights.h5'
    _g_fname_ext_model_history = '.history.csv'
    _g_fname_ext_model_keras = '.keras'

    def __init__(self, img_dim=(64, 64), crop_margin=0.0):
        self._img_dim = img_dim
        self._crop_margin = crop_margin
        self._data_generator_preproc = None
        self._X_train_fname = 'X_train.npy'
        self._Y_train_fname = 'Y_train.npy'
        self._X_test_fname = 'X_test.npy'
        self._Y_test_fname = 'Y_test.npy'

    @classmethod
    def _load_ck_sample(cls, path):
        basename = os.path.basename(path)
        r = re.compile(r'S(\d+)_(\d+)_(\d+)_landmarks.txt')
        res = r.findall(basename)
        assert len(res) == 1, 'File does not match Cohn-Kanade pattern'
        subject_id, session_id, frame_id = map(int, res[0])

        assert os.path.exists(path), f'Landmarks file {path} does not exist'
        img_path = path.replace('_landmarks.txt', '.png')
        assert os.path.exists(img_path), f'Image file {img_path} does not exist'
        img = cv2.imread(img_path, flags=cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        emotion_path = path.replace('_landmarks.txt', '_emotion.txt')
        assert os.path.exists(emotion_path), f'Emotion label file {emotion_path} does not exist'

        with open(path, 'r') as f:
            landmarks = np.array([[float(x) for x in line.split()] for line in f if line.strip()])
        assert landmarks.shape[0] != 0, f'No landmark found in file {path}'

        with open(emotion_path, 'r') as f:
            code = int(round(float(f.readline())))
            emotion_label = cls._g_ck_emotion_dict.get(code, '???')
            emotion_index = cls._g_emotion_map.get(emotion_label)

        return img, landmarks, emotion_index, emotion_label, subject_id

    def _load_ck_data(self, input_dir):
        search_pattern = os.path.join(
            input_dir, 'S[0-9][0-9][0-9]_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_landmarks.txt'
        )
        # BUG FIX: sort files deterministically
        files = sorted(glob.glob(search_pattern))
        assert len(files) > 0, 'No file found in input directory'

        ck_data_dict = {'img': [], 'emotion_index': [], 'emotion_label': [], 'subject_id': []}

        n_landmarks = None
        for path in files:
            img, landmarks, emotion_index, emotion_label, subject_id = self._load_ck_sample(path)
            if emotion_label not in self._g_emotion_labels:
                continue

            H, W = img.shape[:2]
            x_min_raw, x_max_raw = np.min(landmarks[:, 0]), np.max(landmarks[:, 0])
            y_min_raw, y_max_raw = np.min(landmarks[:, 1]), np.max(landmarks[:, 1])
            bw, bh = x_max_raw - x_min_raw, y_max_raw - y_min_raw
            # BUG FIX: clamp crop bounds inside [0, W] x [0, H]
            x_min = max(0, int(round(x_min_raw - self._crop_margin * bw)))
            x_max = min(W, int(round(x_max_raw + self._crop_margin * bw)))
            y_min = max(0, int(round(y_min_raw - self._crop_margin * bh)))
            y_max = min(H, int(round(y_max_raw + self._crop_margin * bh)))

            img_crop = img[y_min:y_max, x_min:x_max]
            img_crop = cv2.resize(img_crop, self._img_dim, interpolation=cv2.INTER_AREA)

            if n_landmarks is None:
                n_landmarks = landmarks.shape[0]
            assert landmarks.shape[0] == n_landmarks, 'Mismatch in number of landmarks'

            if keras.backend.image_data_format() == 'channels_last':
                img_crop = img_crop.reshape(self._img_dim[1], self._img_dim[0], 1)
            else:
                img_crop = img_crop.reshape(1, self._img_dim[1], self._img_dim[0])
            ck_data_dict['img'].append(img_crop)
            ck_data_dict['emotion_index'].append(emotion_index)
            ck_data_dict['emotion_label'].append(emotion_label)
            ck_data_dict['subject_id'].append(subject_id)

        return ck_data_dict

    def prepare_data(self, input_dir, output_dir, subject_disjoint=False):
        os.makedirs(output_dir, exist_ok=True)
        print('Loading data...')
        ck_data = self._load_ck_data(input_dir)
        ck_data_df = pd.DataFrame.from_dict(ck_data)
        print(f'Found {len(ck_data_df)} samples')
        print(ck_data_df['emotion_label'].value_counts().apply(lambda x: f'{x / len(ck_data_df) * 100:.2f}%'))

        # BUG FIX: avoid global MinMaxScaler leakage; images are already normalized in [0, 1]
        X = np.asarray(ck_data_df['img'].values.tolist(), dtype=np.float32)
        y = np.asarray(ck_data_df['emotion_index'].values.tolist(), dtype=np.int64)
        groups = np.asarray(ck_data_df['subject_id'].values.tolist(), dtype=np.int64)
        assert len(X) == len(y), 'Groundtruth error'

        if subject_disjoint:
            sgkf = sklearn.model_selection.StratifiedGroupKFold(n_splits=5)
            train_idx, test_idx = next(sgkf.split(X, y, groups))
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
        else:
            # BUG FIX: stratified train/test split
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
        print(f'Training Set: {len(X_train)} samples')
        print(f'Test Set: {len(X_test)} samples')

        Y_train = keras.utils.to_categorical(y_train, num_classes=len(self._g_emotion_labels))
        Y_test = keras.utils.to_categorical(y_test, num_classes=len(self._g_emotion_labels))

        for arr, fn in (
            (X_train, self._X_train_fname),
            (Y_train, self._Y_train_fname),
            (X_test, self._X_test_fname),
            (Y_test, self._Y_test_fname),
        ):
            path = os.path.join(output_dir, fn)
            np.save(path, arr)

    def _load_training_data(self, output_dir):
        X_train = np.load(os.path.join(output_dir, self._X_train_fname))
        Y_train = np.load(os.path.join(output_dir, self._Y_train_fname))
        return X_train, Y_train

    def _load_test_data(self, output_dir):
        X_test = np.load(os.path.join(output_dir, self._X_test_fname))
        Y_test = np.load(os.path.join(output_dir, self._Y_test_fname))
        return X_test, Y_test

    def _build_data_generator(self):
        data_generator = keras.Sequential(
            [
                keras.layers.RandomFlip('horizontal'),
                keras.layers.RandomRotation(10.0 / 360.0),
                keras.layers.RandomTranslation(0.08, 0.08),
                keras.layers.RandomZoom(0.10),
            ],
            name='data_augmentation',
        )
        return data_generator

    def _build_train_model(self):
        raise NotImplementedError('Keras model architecture needs to be implemented')

    def _compile_train_model(self, model):
        raise NotImplementedError('Keras model compilation needs to be implemented')

    def train(self, output_dir, model_fname, epochs=40, batch_size=32, use_class_weights=True):
        X_train, Y_train = self._load_training_data(output_dir)
        y_train_idx = np.argmax(Y_train, axis=1)
        for i, e in enumerate(self._g_emotion_labels):
            print(f'{e}: {100.0 * np.mean(y_train_idx == i):.2f}%')

        # Stratified validation split (instead of unstratified tail slice)
        X_tr, X_val, Y_tr, Y_val = sklearn.model_selection.train_test_split(
            X_train, Y_train, test_size=0.2, random_state=42, stratify=y_train_idx
        )

        class_weight = None
        if use_class_weights:
            y_tr_idx = np.argmax(Y_tr, axis=1)
            weights = sklearn.utils.class_weight.compute_class_weight(
                class_weight='balanced',
                classes=np.arange(len(self._g_emotion_labels)),
                y=y_tr_idx,
            )
            class_weight = {i: float(w) for i, w in enumerate(weights)}

        model = self._build_train_model()
        self._compile_train_model(model)
        model.summary()

        model_path = os.path.join(output_dir, model_fname)
        history_path = model_path + self._g_fname_ext_model_history
        best_path = model_path + self._g_fname_ext_model_keras

        # BUG FIX: save best validation model rather than every epoch and final epoch
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                filepath=best_path, monitor='val_loss', save_best_only=True, verbose=0
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=6, min_lr=1e-5, verbose=0
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=15, restore_best_weights=True, verbose=0
            ),
            keras.callbacks.CSVLogger(history_path, separator=',', append=False),
        ]

        model.fit(
            X_tr, Y_tr,
            validation_data=(X_val, Y_val),
            batch_size=batch_size,
            epochs=epochs,
            shuffle=True,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1,
        )
        model.save(best_path)

    def _plot_confusion_matrix(self, cm, classes, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
        # BUG FIX: normalize BEFORE plt.imshow so color scale matches percentages
        cm_plot = cm.astype(float)
        if normalize:
            row_sums = cm_plot.sum(axis=1, keepdims=True)
            cm_plot = np.divide(cm_plot, row_sums, out=np.zeros_like(cm_plot), where=row_sums != 0)

        fig = plt.figure(figsize=(7, 6))
        plt.imshow(cm_plot, interpolation='nearest', cmap=cmap, vmin=0.0 if normalize else None, vmax=1.0 if normalize else None)
        plt.title(title if not normalize else title + ' (normalized)')
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45, ha='right')
        plt.yticks(tick_marks, classes)

        thresh = cm_plot.max() / 2.0
        for i, j in itertools.product(range(cm_plot.shape[0]), range(cm_plot.shape[1])):
            value = f'{int(cm[i, j])}' if not normalize else f'{100.0 * cm_plot[i, j]:.1f}%'
            plt.text(
                j, i, value, horizontalalignment='center',
                color='white' if cm_plot[i, j] > thresh else 'black'
            )

        plt.tight_layout()
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        return fig

    def display_results(self, output_dir, model_fname, save_figs=False):
        model_path = os.path.join(output_dir, model_fname)
        history_path = model_path + self._g_fname_ext_model_history
        model = keras.models.load_model(model_path + self._g_fname_ext_model_keras)
        history = pd.read_csv(history_path)

        fig1 = plt.figure()
        plt.plot(history['epoch'], history['accuracy'], label='train')
        plt.plot(history['epoch'], history['val_accuracy'], label='validation')
        plt.title('Model accuracy')
        plt.ylabel('Accuracy')
        plt.xlabel('Epoch')
        plt.legend(loc='lower right')

        fig2 = plt.figure()
        plt.plot(history['epoch'], history['loss'], label='train')
        plt.plot(history['epoch'], history['val_loss'], label='validation')
        plt.title('Model loss')
        plt.ylabel('Loss')
        plt.xlabel('Epoch')
        plt.legend(loc='upper right')

        if save_figs:
            fig1.savefig(model_path + '_accuracy.png', dpi=150, bbox_inches='tight')
            fig2.savefig(model_path + '_loss.png', dpi=150, bbox_inches='tight')
            plt.close('all')
        else:
            plt.show()

        X_train, Y_train = self._load_training_data(output_dir)
        score = model.evaluate(X_train, Y_train, verbose=0)
        print(f'Train accuracy: {score[1] * 100:.2f}%')

    def test(self, output_dir, model_fname, save_figs=False):
        model_path = os.path.join(output_dir, model_fname)
        model = keras.models.load_model(model_path + self._g_fname_ext_model_keras)

        X_test, Y_test = self._load_test_data(output_dir)
        Y_test_pred_probs = model.predict(X_test, verbose=0)
        y_pred = np.argmax(Y_test_pred_probs, axis=1)
        y_true = np.argmax(Y_test, axis=1)

        acc = sklearn.metrics.accuracy_score(y_true, y_pred)
        bal_acc = sklearn.metrics.balanced_accuracy_score(y_true, y_pred)
        macro_f1 = sklearn.metrics.f1_score(y_true, y_pred, average='macro', zero_division=0)
        print(f'Test accuracy: {acc * 100:.2f}% | Balanced Acc: {bal_acc * 100:.2f}% | Macro F1: {macro_f1:.4f}')

        cm = sklearn.metrics.confusion_matrix(y_true, y_pred, labels=list(range(len(self._g_emotion_labels))))
        print('Confusion matrix:\n', cm)
        fig1 = self._plot_confusion_matrix(cm, self._g_emotion_labels, normalize=False)
        fig2 = self._plot_confusion_matrix(cm, self._g_emotion_labels, normalize=True)
        if save_figs:
            fig1.savefig(model_path + '_cm_raw.png', dpi=150, bbox_inches='tight')
            fig2.savefig(model_path + '_cm_norm.png', dpi=150, bbox_inches='tight')
            plt.close('all')
        else:
            plt.show()
        return acc, bal_acc, macro_f1, cm


class MyKerasFaceAnalyzer(KerasFaceAnalyzerBase):
    """Fixed Keras CNN classifier integrating data augmentation inside the model graph."""

    def _build_train_model(self):
        input_shape = (self._img_dim[1], self._img_dim[0], 1)
        aug = self._build_data_generator()

        inputs = keras.Input(shape=input_shape)
        x = aug(inputs)

        for filters in (32, 64, 128):
            x = keras.layers.Conv2D(filters, (3, 3), padding='same', use_bias=False)(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Activation('relu')(x)
            x = keras.layers.Conv2D(filters, (3, 3), padding='same', use_bias=False)(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Activation('relu')(x)
            x = keras.layers.MaxPooling2D((2, 2))(x)
            x = keras.layers.Dropout(0.25)(x)

        x = keras.layers.GlobalAveragePooling2D()(x)
        x = keras.layers.Dense(128, activation='relu')(x)
        x = keras.layers.Dropout(0.4)(x)
        outputs = keras.layers.Dense(len(self._g_emotion_labels), activation='softmax')(x)
        return keras.Model(inputs, outputs, name='custom_fer_cnn')

    def _compile_train_model(self, model):
        model.compile(
            loss='categorical_crossentropy',
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            metrics=['accuracy'],
        )


def main(argv):
    plt.close('all')

    parser = argparse.ArgumentParser(description='CNN facial expression analysis (bug-fixed)')
    parser.add_argument('input_dir', help='input directory')
    parser.add_argument('-O', '--output_dir', type=str, default='.', help='output directory')
    parser.add_argument('-M', '--model_fname', type=str, default='cnn_face_emotion', help='model filename prefix')
    parser.add_argument('-E', '--epochs', type=int, default=40, help='number of epochs (default: 40)')
    parser.add_argument('--img_size', type=int, default=64, help='square image size (default: 64)')
    parser.add_argument('--subject_disjoint', action='store_true', help='split train/test by subject')
    parser.add_argument('--save_figs', action='store_true', help='save figures instead of blocking plt.show()')

    if len(argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args(argv[1:])
    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)

    # BUG FIX: instantiate concrete MyKerasFaceAnalyzer instead of abstract KerasFaceAnalyzerBase
    analyzer = MyKerasFaceAnalyzer(img_dim=(args.img_size, args.img_size))
    analyzer.prepare_data(input_dir, output_dir, subject_disjoint=args.subject_disjoint)
    analyzer.train(output_dir, args.model_fname, epochs=args.epochs)
    analyzer.display_results(output_dir, args.model_fname, save_figs=args.save_figs)
    analyzer.test(output_dir, args.model_fname, save_figs=args.save_figs)


if __name__ == '__main__':
    main(sys.argv)
