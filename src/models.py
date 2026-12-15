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


# ---------------------------------------------------------------------------
# Two-stage transfer learning (used by scripts 03 and 04)
# ---------------------------------------------------------------------------
# keras.applications preprocess_input conventions, for inputs already in [0, 1]:
#   densenet121 ("torch" mode): (x - mean) / std with ImageNet RGB mean/std
#   resnet50    ("caffe" mode): x * 255, RGB -> BGR, minus ImageNet BGR means
# Our images are grayscale copied to 3 identical channels, so the RGB -> BGR
# flip changes nothing and is left out; subtracting the BGR means per channel
# is then exactly what preprocess_input does.
_IMAGENET_PREPROCESSING = {
    "densenet121": dict(scale=1.0, mean=[0.485, 0.456, 0.406],
                        variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2]),
    "resnet50": dict(scale=255.0, mean=[103.939, 116.779, 123.68],
                     variance=[1.0, 1.0, 1.0]),
}


def imagenet_preprocessing(backbone):
    """Fixed (non-trainable) layers mapping [0, 1] inputs to the backbone's
    expected ImageNet input scale. Built from standard Keras layers, so the
    saved model loads without custom code."""
    p = _IMAGENET_PREPROCESSING[backbone]
    return tf.keras.Sequential([
        tf.keras.layers.Rescaling(p["scale"]),
        tf.keras.layers.Normalization(mean=p["mean"], variance=p["variance"]),
    ], name=f"{backbone}_imagenet_preprocessing")


def build_two_stage_model(backbone, dropout=config.TRANSFER_DROPOUT,
                          img_size=config.TRANSFER_IMG_SIZE, weights="imagenet"):
    """ImageNet backbone + the notebooks' classification head, for two-stage training.

    Input: images scaled to [0, 1] (the data generators' rescale=1/255). The
    model itself converts them to the input scale its ImageNet weights were
    trained with (see imagenet_preprocessing), so training, test and external
    evaluation all get identical preprocessing from the saved .keras file.

    The base is called with training=False, so its BatchNorm layers always use
    their stored ImageNet statistics (inference mode), in both stages and even
    after layers are unfrozen. The whole base starts frozen (stage 1).
    Returns (model, base); compile with compile_binary() before fitting.
    """
    builders = {
        "resnet50": tf.keras.applications.ResNet50,
        "densenet121": tf.keras.applications.DenseNet121,
    }
    base = builders[backbone](weights=weights, include_top=False,
                              input_shape=(img_size, img_size, 3))
    base.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = imagenet_preprocessing(backbone)(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name=f"{backbone}_two_stage"), base


def unfreeze_top_fraction(base, fraction=config.UNFREEZE_FRACTION):
    """Make the top `fraction` of the base's layers trainable, except BatchNorm.

    Counting by fraction (not a fixed number of layers) unfreezes a comparable
    share of each architecture: the old "last 30 layers" was ~17% of ResNet-50
    but only ~7% of DenseNet-121. Returns (n_unfrozen, n_layers).
    """
    layers = base.layers
    n_top = int(round(len(layers) * fraction))
    first = len(layers) - n_top
    base.trainable = True
    for i, layer in enumerate(layers):
        layer.trainable = i >= first and not isinstance(layer, tf.keras.layers.BatchNormalization)
    return n_top, len(layers)


def compile_binary(model, learning_rate):
    """(Re)compile; required after changing which layers are trainable."""
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
