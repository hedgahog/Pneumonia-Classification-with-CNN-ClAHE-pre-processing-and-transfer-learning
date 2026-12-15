"""Model architectures, copied layer-for-layer from the notebooks."""
import keras
import tensorflow as tf
from keras.layers import (BatchNormalization, Conv2D, Dense, Dropout, Flatten,
                          Input, MaxPool2D)
from keras.models import Sequential

from . import config


def build_custom_cnn(img_size=config.CUSTOM_IMG_SIZE, learning_rate=1e-4):
    """5-block CNN used by both the vanilla and the intermediate (CLAHE) model.

    Output: sigmoid = P(PNEUMONIA).
    """
    model = Sequential([
        Input(shape=(img_size, img_size, 1)),
        # Block 1
        Conv2D(32, (3, 3), strides=1, padding="same", activation="relu"),
        BatchNormalization(),
        MaxPool2D((2, 2), strides=2, padding="same"),
        # Block 2
        Conv2D(64, (3, 3), strides=1, padding="same", activation="relu"),
        Dropout(0.1),
        BatchNormalization(),
        MaxPool2D((2, 2), strides=2, padding="same"),
        # Block 3
        Conv2D(64, (3, 3), strides=1, padding="same", activation="relu"),
        BatchNormalization(),
        MaxPool2D((2, 2), strides=2, padding="same"),
        # Block 4
        Conv2D(128, (3, 3), strides=1, padding="same", activation="relu"),
        Dropout(0.2),
        BatchNormalization(),
        MaxPool2D((2, 2), strides=2, padding="same"),
        # Block 5
        Conv2D(256, (3, 3), strides=1, padding="same", activation="relu"),
        Dropout(0.2),
        BatchNormalization(),
        MaxPool2D((2, 2), strides=2, padding="same"),
        # Head
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_transfer_model(backbone, dropout, learning_rate,
                         img_size=config.TRANSFER_IMG_SIZE, trainable_last=30,
                         weights="imagenet"):
    """ImageNet backbone with the last `trainable_last` layers unfrozen.

    backbone: "resnet50" or "densenet121".
    Output: sigmoid = P(PNEUMONIA).
    """
    builders = {
        "resnet50": tf.keras.applications.ResNet50,
        "densenet121": tf.keras.applications.DenseNet121,
    }
    base = builders[backbone](weights=weights, include_top=False,
                              input_shape=(img_size, img_size, 3))
    for layer in base.layers[:-trainable_last]:
        layer.trainable = False

    model = tf.keras.Sequential([
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
