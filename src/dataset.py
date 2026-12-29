"""tf.data input pipeline"""
import numpy as np
import tensorflow as tf

from src.config import BATCH_SIZE, CROP_SIZE, SEED
from src.tiles import augment, center_crop, read_tile


def _load(path, seed):
    """seed < 0 means no augmentation"""
    img = read_tile(path.decode())
    return augment(img, np.random.default_rng(seed)) if seed >= 0 else center_crop(img)


def make_dataset(paths, labels=None, training=False, augmented=None, batch_size=BATCH_SIZE, seed=SEED):
    """
    Batches of float32 RGB crops with values from 0 to 255, which is what Keras' EfficientNetV2 expects: it
    rescales its own input. With training=True tiles are shuffled and augmented, differently in every epoch but
    identically for the same seed. augmented=True without training gives a test-time augmentation pass.
    """
    augmented = training if augmented is None else augmented
    paths = np.asarray([str(p) for p in paths])
    labels = np.zeros(len(paths), np.float32) if labels is None else np.asarray(labels, np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    if augmented:
        seeds = tf.data.Dataset.random(seed=seed, rerandomize_each_iteration=training)
    else:
        seeds = tf.data.Dataset.from_tensors(tf.constant(-1, tf.int64)).repeat()

    def load(item, tile_seed):
        path, label = item
        img = tf.numpy_function(_load, [path, tile_seed], tf.float32)
        img.set_shape((CROP_SIZE, CROP_SIZE, 3))
        return img, label

    ds = tf.data.Dataset.zip((ds, seeds)).map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
