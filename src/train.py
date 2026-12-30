"""
Train both models on a slide-level split.

    python -m src.train                          # full run, needs a GPU
    python -m src.train --limit 512 --epochs 1   # quick check that everything works
"""
import argparse
import json
import math

import tensorflow as tf
from tensorflow import keras

from src.config import BATCH_SIZE, DATA_DIR, MODEL_DIR, SEED
from src.dataset import make_dataset
from src.models import build_cnn, build_hybrid
from src.split import load_split

CNN_EPOCHS = 4
CNN_LR = (0.0017, 0.0040)   # chosen with a learning rate range test
CNN_WEIGHT_DECAY = 5.76e-05   # this and the dropout rate were tuned with Optuna
HYBRID_LR = 1e-4
# name, epochs, learning rate, weight decay, how many of the CNN's layers are trained
HYBRID_PHASES = [
    ('head', 7, HYBRID_LR, 0.015, 0),
    ('head, lower rate', 7, HYBRID_LR / 3, 0.015, 0),
    ('last 100 layers', 5, HYBRID_LR / 5, 0.004, 100),
    ('all layers', 15, HYBRID_LR, 0.004, None),
]


class OneCycle(keras.optimizers.schedules.LearningRateSchedule):
    """Climb linearly from low to high over half the steps, then back down"""

    def __init__(self, low, high, total_steps):
        self.low, self.high, self.total_steps = low, high, total_steps

    def __call__(self, step):
        half = self.total_steps / 2
        height = 1 - tf.abs(tf.cast(step, tf.float32) / half - 1)
        return self.low + (self.high - self.low) * tf.maximum(height, 0)

    def get_config(self):
        return {'low': self.low, 'high': self.high, 'total_steps': self.total_steps}


def cosine_rate(epoch, epochs, start=HYBRID_LR, floor=HYBRID_LR / 20):
    return max(start * 0.5 * (1 + math.cos(math.pi * epoch / epochs)), floor)


def cosine_schedule(epochs):
    """Keras calls the function with the epoch and the current rate, which isn't needed here"""
    return keras.callbacks.LearningRateScheduler(lambda epoch, _: cosine_rate(epoch, epochs))


def train_cnn(train_ds, val_ds, epochs=CNN_EPOCHS, weights='imagenet'):
    """Fine-tune the whole network with SGD and a one-cycle learning rate"""
    model = build_cnn(weights)
    schedule = OneCycle(*CNN_LR, total_steps=epochs * len(train_ds))
    model.compile(
        optimizer=keras.optimizers.SGD(schedule, momentum=0.9, nesterov=True, weight_decay=CNN_WEIGHT_DECAY),
        loss='binary_crossentropy', metrics=['accuracy', keras.metrics.AUC(name='auc')])
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=2).history
    return model, history


def set_trainable(backbone_layers, count):
    """Train the last `count` layers of the CNN, or all of them except batch normalization if count is None"""
    for i, layer in enumerate(backbone_layers):
        if count is None:
            layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)
        else:
            layer.trainable = i >= len(backbone_layers) - count


def train_hybrid(cnn, train_ds, val_ds, best_weights, max_epochs=None):
    """
    Add attention to a trained CNN, then unfreeze it in stages. The best epoch of the last stage is kept,
    and its weights are also written to the best_weights file during training.
    """
    model, backbone_layers = build_hybrid(cnn)
    histories = {}
    for name, epochs, rate, weight_decay, unfrozen in HYBRID_PHASES:
        epochs = min(epochs, max_epochs or epochs)
        set_trainable(backbone_layers, unfrozen)
        model.compile(
            optimizer=keras.optimizers.AdamW(rate, weight_decay=weight_decay, clipnorm=1.0),
            loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
            metrics=[keras.metrics.BinaryCrossentropy(name='bce'), 'accuracy', keras.metrics.AUC(name='auc')])
        callbacks = [keras.callbacks.EarlyStopping(monitor='val_bce', mode='min', patience=6,
                                                   restore_best_weights=True)]
        if unfrozen is None:
            callbacks += [
                cosine_schedule(epochs),
                keras.callbacks.ModelCheckpoint(str(best_weights), monitor='val_bce', mode='min', save_best_only=True,
                                                save_weights_only=True)]
        else:
            callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor='val_bce', mode='min', factor=0.2,
                                                               patience=3, min_lr=1e-6))
        print(f'Hybrid, {name}: {epochs} epochs')
        histories[name] = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks,
                                    verbose=2).history
    model.load_weights(best_weights)
    return model, histories


def tile_paths(ids, normalized=True, split='train'):
    folder, suffix = (DATA_DIR / 'macenko' / split, 'png') if normalized else (DATA_DIR / split, 'tif')
    paths = [folder / f'{i}.{suffix}' for i in ids]
    if not paths or not paths[0].exists():
        raise SystemExit(f'No tiles in {folder}. Run python -m src.data, then python -m src.stain.')
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--limit', type=int, help='use only this many tiles, a fifth of them for validation')
    parser.add_argument('--epochs', type=int, help='at most this many epochs in each stage')
    args = parser.parse_args()

    keras.utils.set_random_seed(SEED)
    if tf.config.list_physical_devices('GPU'):
        keras.mixed_precision.set_global_policy('mixed_float16')

    train, val = load_split()
    if args.limit:
        train = train.sample(args.limit * 4 // 5, random_state=SEED)
        val = val.sample(args.limit // 5, random_state=SEED)
    print(f'{len(train)} training tiles from {train.wsi.nunique()} slides, '
          f'{len(val)} validation tiles from {val.wsi.nunique()} slides')
    train_ds = make_dataset(tile_paths(train['id']), train['label'], training=True)
    val_ds = make_dataset(tile_paths(val['id']), val['label'])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cnn, cnn_history = train_cnn(train_ds, val_ds, min(CNN_EPOCHS, args.epochs or CNN_EPOCHS))
    cnn.save(MODEL_DIR / 'cnn.keras')
    hybrid, hybrid_history = train_hybrid(cnn, train_ds, val_ds, MODEL_DIR / 'hybrid.weights.h5', args.epochs)
    hybrid.save(MODEL_DIR / 'hybrid.keras')
    history = {'batch_size': BATCH_SIZE, 'cnn': cnn_history, 'hybrid': hybrid_history}
    (MODEL_DIR / 'history.json').write_text(json.dumps(history, indent=2, default=float))
    print(f'Saved both models and their training history to {MODEL_DIR}')


if __name__ == '__main__':
    main()
