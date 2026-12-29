"""
The two classifiers, and a loader for the published weights.

Every model here takes RGB crops with values from 0 to 255. Keras' EfficientNetV2 rescales its own input.
"""
from tensorflow import keras
from tensorflow.keras import layers

from src.config import CROP_SIZE

INPUT_SHAPE = (CROP_SIZE, CROP_SIZE, 3)
HUB_REPO = 'MooseML/EfficientNet-Cancer-Detection'
PUBLISHED = {'cnn': 'efficientnet_cancer_model.h5', 'hybrid': 'ViT_hybrid_cancer_model.h5'}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@keras.saving.register_keras_serializable('histopathologic')
class PositionalEmbedding(layers.Layer):
    """Adds a learned vector for each position in the sequence. The arguments are only read from older saved files."""

    def __init__(self, num_patches=None, embedding_dim=None, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.pos_embedding = self.add_weight(name='pos_embedding', shape=(1, *input_shape[1:]),
                                             initializer='random_normal')
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.pos_embedding


def build_cnn(weights='imagenet', dropout=0.15):
    """EfficientNetV2S, average pooling and a small dense head"""
    backbone = keras.applications.EfficientNetV2S(weights=weights, include_top=False, input_shape=INPUT_SHAPE)
    x = layers.GlobalAveragePooling2D()(backbone.output)
    x = layers.Dense(128, activation='gelu')(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    return keras.Model(backbone.input, x, name='cnn')


def feature_map(cnn):
    """The last convolutional output: 3 x 3 positions with 1280 channels"""
    return next(layer.output for layer in reversed(cnn.layers) if len(layer.output_shape) == 4)


def build_hybrid(cnn, dropout=0.3):
    """
    One self-attention layer over the 9 positions of a trained CNN's feature map, with a new head.
    Returns the model and the CNN layers it shares, so training can freeze them.
    """
    features = feature_map(cnn)
    backbone = keras.Model(cnn.input, features)
    x = layers.Reshape((-1, features.shape[-1]))(features)
    x = PositionalEmbedding()(x)
    x = layers.LayerNormalization()(x)
    x = layers.Add()([x, layers.MultiHeadAttention(num_heads=8, key_dim=64)(x, x)])
    x = layers.Flatten()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation='gelu')(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    return keras.Model(cnn.input, x, name='hybrid'), backbone.layers


def load_model(path):
    return keras.models.load_model(path, compile=False, custom_objects={'PositionalEmbedding': PositionalEmbedding})


def with_imagenet_scaling(model):
    """Wrap a model trained on ImageNet-standardized inputs so that it takes 0-255 images like the others"""
    inputs = keras.Input(INPUT_SHAPE, dtype='float32')
    x = layers.Rescaling(1 / 255, dtype='float32')(inputs)
    x = layers.Normalization(mean=IMAGENET_MEAN, variance=[s ** 2 for s in IMAGENET_STD], dtype='float32')(x)
    return keras.Model(inputs, model(x), name=f'{model.name}_0_255')


def load_published(name):
    """Download 'cnn' or 'hybrid' from the Hugging Face Hub. They were trained on ImageNet-standardized inputs."""
    from huggingface_hub import hf_hub_download

    return with_imagenet_scaling(load_model(hf_hub_download(HUB_REPO, PUBLISHED[name])))
