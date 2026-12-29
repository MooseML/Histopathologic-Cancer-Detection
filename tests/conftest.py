import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CROP_SIZE

HEMATOXYLIN, EOSIN = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])


def stained_tile(seed=0, strength=2.0):
    """A synthetic 96 x 96 tile: smooth random amounts of two stains on a white background"""
    rng = np.random.default_rng(seed)
    amounts = np.stack([cv2.GaussianBlur(rng.random((96, 96)), (15, 15), 3) for _ in range(2)], axis=-1)
    amounts = strength * (amounts - amounts.min()) / (amounts.max() - amounts.min())
    density = amounts @ np.stack([HEMATOXYLIN, EOSIN])
    return (255 * np.exp(-density)).astype(np.uint8)


@pytest.fixture
def tile():
    return stained_tile()


@pytest.fixture
def tile_files(tmp_path):
    paths = []
    for i in range(12):
        path = tmp_path / f'tile{i}.png'
        cv2.imwrite(str(path), stained_tile(i))
        paths.append(path)
    return paths


@pytest.fixture
def tiny_cnn():
    """Small stand-in for EfficientNetV2S with the same kind of layers: scaling, convolution, batch norm, pooling"""
    inputs = keras.Input((CROP_SIZE, CROP_SIZE, 3))
    x = keras.layers.Rescaling(1 / 128, offset=-1)(inputs)
    x = keras.layers.Conv2D(8, 5, strides=30, padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    return keras.Model(inputs, keras.layers.Dense(1, activation='sigmoid')(x))
