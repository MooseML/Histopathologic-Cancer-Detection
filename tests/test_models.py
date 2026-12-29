import numpy as np
import pytest
from tensorflow import keras

from src.dataset import make_dataset
from src.models import (IMAGENET_MEAN, IMAGENET_STD, INPUT_SHAPE, PositionalEmbedding, build_cnn, build_hybrid,
                        load_model, with_imagenet_scaling)


@pytest.fixture(scope='module')
def cnn():
    return build_cnn(weights=None)


def test_backbone_sees_the_full_input_range(cnn, tmp_path):
    """Black and white pixels must arrive at the first convolution as about -1 and 1"""
    import cv2
    img = np.zeros((96, 96, 3), np.uint8)
    img[:, 48:] = 255
    cv2.imwrite(str(tmp_path / 'tile.png'), img)
    batch, _ = next(iter(make_dataset([tmp_path / 'tile.png'])))
    assert batch.dtype == 'float32' and batch.shape == (1, *INPUT_SHAPE)

    first_conv = next(layer for layer in cnn.layers if isinstance(layer, keras.layers.Conv2D))
    seen = keras.Model(cnn.input, first_conv.input)(batch).numpy()
    assert seen.min() == pytest.approx(-1, abs=0.02)
    assert seen.max() == pytest.approx(1, abs=0.02)


def test_published_weights_wrapper_standardizes_its_input():
    inner = keras.Sequential([keras.layers.InputLayer(INPUT_SHAPE), keras.layers.Activation('linear')])
    img = np.random.default_rng(0).uniform(0, 255, (2, *INPUT_SHAPE)).astype('float32')
    expected = (img / 255 - IMAGENET_MEAN) / IMAGENET_STD
    np.testing.assert_allclose(with_imagenet_scaling(inner)(img).numpy(), expected, atol=1e-4)


def test_hybrid_attends_over_nine_positions(cnn):
    model, backbone_layers = build_hybrid(cnn)
    embedding = next(layer for layer in model.layers if type(layer).__name__ == 'PositionalEmbedding')
    assert embedding.pos_embedding.shape == (1, 9, 1280)
    assert backbone_layers[-1].name == 'top_activation'


@pytest.mark.parametrize('suffix', ['.keras', '.h5'])
def test_hybrid_survives_saving_and_loading(tiny_cnn, tmp_path, suffix):
    model, _ = build_hybrid(tiny_cnn)
    img = np.random.default_rng(0).uniform(0, 255, (3, *INPUT_SHAPE)).astype('float32')
    model.save(tmp_path / f'model{suffix}')
    np.testing.assert_allclose(load_model(tmp_path / f'model{suffix}').predict(img, verbose=0),
                               model.predict(img, verbose=0), atol=1e-6)


def test_layer_config_of_the_published_file_loads():
    config = {'name': 'positional_embedding', 'trainable': True, 'dtype': 'float32',
              'num_patches': 9, 'embedding_dim': 1280}
    layer = PositionalEmbedding.from_config(config)
    assert layer(np.zeros((1, 9, 1280), 'float32')).shape == (1, 9, 1280)
