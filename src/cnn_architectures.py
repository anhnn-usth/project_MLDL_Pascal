# -*- coding: utf-8 -*-
"""
Keras 3 CNN and Transfer Learning architectures for Facial Expression Recognition
and Gender Classification on the Cohn-Kanade dataset.

References:
- Simonyan & Zisserman (2015), VGGNet
- Khorrami et al. (2015), Do Deep Neural Networks Learn Facial Action Units?
- Arriaga et al. (2017), Real-time CNNs for Emotion and Gender Classification (Mini-Xception)
- Sandler et al. (2018), MobileNetV2
- Tan & Le (2019), EfficientNet
- Levi & Hassner (2015), Age and Gender Classification Using CNNs
"""

import os

os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import keras
from keras import layers, regularizers


def build_augmentation_block(name='data_augmentation'):
    """In-graph Keras 3 augmentation (active only during training=True)."""
    return keras.Sequential(
        [
            layers.RandomFlip('horizontal'),
            layers.RandomRotation(0.03),          # ~ +/- 11 degrees
            layers.RandomTranslation(0.06, 0.06),
            layers.RandomZoom(0.08),
            layers.RandomContrast(0.15),
        ],
        name=name,
    )


def build_simple_cnn(input_shape, num_classes, use_aug=True):
    """Lightweight 2-block baseline CNN (fixed starter architecture)."""
    inputs = keras.Input(shape=input_shape)
    x = build_augmentation_block()(inputs) if use_aug else inputs

    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation='sigmoid')(x)
    else:
        outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs, name='SimpleCNN')


def build_vgg_fer_cnn(input_shape, num_classes, use_aug=True, l2_reg=1e-4):
    """4-block VGG-style CNN with BatchNorm, Dropout, and GlobalAveragePooling."""
    reg = regularizers.l2(l2_reg)
    inputs = keras.Input(shape=input_shape)
    x = build_augmentation_block()(inputs) if use_aug else inputs

    for filters, drop in ((32, 0.2), (64, 0.25), (128, 0.3), (256, 0.35)):
        x = layers.Conv2D(filters, (3, 3), padding='same', use_bias=False, kernel_regularizer=reg)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(filters, (3, 3), padding='same', use_bias=False, kernel_regularizer=reg)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(drop)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=reg)(x)
    x = layers.Dropout(0.4)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation='sigmoid')(x)
    else:
        outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs, name='VGG_FER_CNN')


def build_mini_xception(input_shape, num_classes, use_aug=True, l2_reg=1e-4):
    """
    Mini-Xception architecture adapted from Arriaga et al. (2017):
    Residual depthwise-separable convolutional blocks + GlobalAveragePooling.
    Extremely parameter-efficient (~65K-100K parameters).
    """
    reg = regularizers.l2(l2_reg)
    inputs = keras.Input(shape=input_shape)
    x = build_augmentation_block()(inputs) if use_aug else inputs

    # Stem
    x = layers.Conv2D(8, (3, 3), strides=(1, 1), padding='same', use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(16, (3, 3), strides=(1, 1), padding='same', use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Activation('relu')(x)

    # 4 residual depthwise-separable blocks
    for filters in (32, 64, 128, 256):
        residual = layers.Conv2D(filters, (1, 1), strides=(2, 2), padding='same', use_bias=False)(x)
        residual = layers.BatchNormalization(momentum=0.9)(residual)

        x = layers.SeparableConv2D(filters, (3, 3), padding='same', use_bias=False, depthwise_regularizer=reg, pointwise_regularizer=reg)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation('relu')(x)
        x = layers.SeparableConv2D(filters, (3, 3), padding='same', use_bias=False, depthwise_regularizer=reg, pointwise_regularizer=reg)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)
        x = layers.Add()([x, residual])
        x = layers.Dropout(0.2)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    if num_classes == 2:
        outputs = layers.Dense(1, activation='sigmoid')(x)
    else:
        outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs, name='MiniXception')


def build_levi_hassner_cnn(input_shape, num_classes, use_aug=True, l2_reg=1e-4):
    """
    Compact 3-conv-layer CNN inspired by Levi & Hassner (CVPR 2015) for gender recognition,
    modernized with BatchNormalization and Dropout.
    """
    reg = regularizers.l2(l2_reg)
    inputs = keras.Input(shape=input_shape)
    x = build_augmentation_block()(inputs) if use_aug else inputs

    x = layers.Conv2D(48, (7, 7), strides=(2, 2), padding='same', use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)

    x = layers.Conv2D(128, (5, 5), padding='same', use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)

    x = layers.Conv2D(256, (3, 3), padding='same', use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu', kernel_regularizer=reg)(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=reg)(x)
    x = layers.Dropout(0.4)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation='sigmoid')(x)
    else:
        outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs, name='LeviHassnerCNN')


def _gray_to_rgb_and_preprocess(x, backbone_name):
    """Convert [0, 1] 1-channel image to 3-channel tensor with exact backbone preprocessing."""
    rgb = layers.Concatenate(axis=-1)([x, x, x])
    if backbone_name == 'mobilenetv2':
        # MobileNetV2 expects [-1, 1]
        return layers.Rescaling(2.0, offset=-1.0)(rgb)
    elif backbone_name == 'efficientnetb0':
        # EfficientNetB0 includes internal normalization expecting [0, 255]
        return layers.Rescaling(255.0)(rgb)
    elif backbone_name == 'vgg16':
        # VGG16 caffe preprocessing: RGB->BGR and subtract ImageNet channel means
        rgb255 = layers.Rescaling(255.0)(rgb)
        # Grayscale has R=G=B, so subtracting [103.939, 116.779, 123.68] directly in BGR matches caffe
        return layers.Normalization(
            mean=[103.939, 116.779, 123.68],
            variance=[1.0, 1.0, 1.0],
            invert=False,
        )(rgb255)
    elif backbone_name == 'resnet50':
        rgb255 = layers.Rescaling(255.0)(rgb)
        return layers.Normalization(
            mean=[103.939, 116.779, 123.68],
            variance=[1.0, 1.0, 1.0],
            invert=False,
        )(rgb255)
    else:
        raise ValueError(f'Unknown backbone: {backbone_name}')


def build_transfer_model(backbone_name, input_shape, num_classes, use_aug=True, dropout=0.4):
    """
    Build a transfer learning model (Stage 1: frozen ImageNet backbone).
    Returns (model, base_model) so caller can unfreeze top layers for Stage 2 fine-tuning.
    """
    rgb_shape = (input_shape[0], input_shape[1], 3)
    if backbone_name == 'mobilenetv2':
        base = keras.applications.MobileNetV2(include_top=False, weights='imagenet', input_shape=rgb_shape)
    elif backbone_name == 'efficientnetb0':
        base = keras.applications.EfficientNetB0(include_top=False, weights='imagenet', input_shape=rgb_shape)
    elif backbone_name == 'vgg16':
        base = keras.applications.VGG16(include_top=False, weights='imagenet', input_shape=rgb_shape)
    elif backbone_name == 'resnet50':
        base = keras.applications.ResNet50(include_top=False, weights='imagenet', input_shape=rgb_shape)
    else:
        raise ValueError(f'Unknown backbone: {backbone_name}')

    base.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = build_augmentation_block()(inputs) if use_aug else inputs
    x = _gray_to_rgb_and_preprocess(x, backbone_name)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation='sigmoid')(x)
    else:
        outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inputs, outputs, name=f'TL_{backbone_name}')
    return model, base


def unfreeze_top_layers(base_model, n_unfreeze_layers=40):
    """
    Unfreeze the last n_unfreeze_layers of base_model while keeping all
    BatchNormalization layers frozen (Keras transfer-learning best practice).
    """
    base_model.trainable = True
    cutoff = max(0, len(base_model.layers) - n_unfreeze_layers)
    for i, layer in enumerate(base_model.layers):
        if i < cutoff or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def build_hybrid_cnn_aam(backbone_name, img_shape, aam_shape_dim, num_classes, use_aug=True):
    """
    Multimodal hybrid model fusing a CNN/Transfer Learning appearance branch with
    explicit AAM Procrustes shape PCA parameters.
    """
    rgb_shape = (img_shape[0], img_shape[1], 3)
    if backbone_name == 'mobilenetv2':
        base = keras.applications.MobileNetV2(include_top=False, weights='imagenet', input_shape=rgb_shape)
    elif backbone_name == 'vgg16':
        base = keras.applications.VGG16(include_top=False, weights='imagenet', input_shape=rgb_shape)
    else:
        raise ValueError(backbone_name)
    base.trainable = False

    img_in = keras.Input(shape=img_shape, name='img_input')
    shape_in = keras.Input(shape=(aam_shape_dim,), name='aam_shape_input')

    x = build_augmentation_block()(img_in) if use_aug else img_in
    x = _gray_to_rgb_and_preprocess(x, backbone_name)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)

    s = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-3))(shape_in)
    s = layers.BatchNormalization(momentum=0.9)(s)
    s = layers.Dropout(0.3)(s)
    s = layers.Dense(32, activation='relu')(s)

    fused = layers.Concatenate()([x, s])
    fused = layers.Dropout(0.35)(fused)
    fused = layers.Dense(96, activation='relu')(fused)
    fused = layers.Dropout(0.25)(fused)

    if num_classes == 2:
        outputs = layers.Dense(1, activation='sigmoid')(fused)
    else:
        outputs = layers.Dense(num_classes, activation='softmax')(fused)

    model = keras.Model([img_in, shape_in], outputs, name=f'Hybrid_{backbone_name}_AAMShape')
    return model, base
