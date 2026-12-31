"""The three CNNs we compare. They all take a (64, 64, 1) face with pixels between 0 and 1."""

import keras
from keras import layers


def build_augmentation() -> keras.Sequential:
    """Small random changes of the face, only active during training."""
    return keras.Sequential([
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.03),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomZoom(0.1),
    ], name='augmentation')


def build_simple_cnn(input_shape: tuple, num_classes: int) -> keras.Model:
    """Two convolution layers."""
    return keras.Sequential([
        keras.Input(shape=input_shape),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.4),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax'),
    ])


def build_vgg_cnn(input_shape: tuple, num_classes: int) -> keras.Model:
    """Deeper network in the style of VGG: blocks of two convolutions, twice as many filters each time."""
    model = keras.Sequential([keras.Input(shape=input_shape)])
    for filters in (16, 32, 64, 128):
        for _ in range(2):
            model.add(layers.Conv2D(filters, 3, padding='same', use_bias=False))
            # Default momentum (0.99) is too slow here: an epoch has less than 50 batches.
            model.add(layers.BatchNormalization(momentum=0.9))
            model.add(layers.Activation('relu'))
        model.add(layers.MaxPooling2D())
        model.add(layers.Dropout(0.25))
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(num_classes, activation='softmax'))
    return model


def build_mobilenet(input_shape: tuple, num_classes: int) -> keras.Model:
    """Transfer learning: MobileNetV2 trained on ImageNet, we only retrain its last layers."""
    base = keras.applications.MobileNetV2(include_top=False, weights='imagenet', input_shape=(160, 160, 3))
    for layer in base.layers[:-30]:
        layer.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = layers.Resizing(160, 160)(inputs)
    x = layers.Concatenate()([x, x, x])             # gray -> 3 channels
    x = layers.Rescaling(2.0, offset=-1.0)(x)       # MobileNetV2 expects pixels in [-1, 1]
    x = base(x, training=False)                     # keeps the ImageNet BatchNorm statistics
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs)
