import platform

import numpy as np
import pytest
from tensorflow import keras

from src import train
from src.dataset import make_dataset


def test_one_cycle_climbs_and_returns():
    schedule = train.OneCycle(0.0017, 0.0040, total_steps=100)
    assert float(schedule(0)) == pytest.approx(0.0017)
    assert float(schedule(50)) == pytest.approx(0.0040)
    assert float(schedule(100)) == pytest.approx(0.0017)


def test_cosine_rate_falls_to_its_floor():
    rates = [train.cosine_rate(epoch, 15) for epoch in range(15)]
    assert rates[0] == pytest.approx(1e-4) and rates[-1] == pytest.approx(5e-6)
    assert rates == sorted(rates, reverse=True)


def test_keras_applies_the_cosine_rate(tiny_cnn):
    tiny_cnn.compile(optimizer=keras.optimizers.SGD(1e-4), loss='binary_crossentropy')
    schedule = train.cosine_schedule(15)
    schedule.set_model(tiny_cnn)
    for epoch in range(15):
        schedule.on_epoch_begin(epoch)
        assert float(tiny_cnn.optimizer.learning_rate) == pytest.approx(train.cosine_rate(epoch, 15))


def test_unfreezing_the_whole_backbone_keeps_batch_norm_frozen(tiny_cnn):
    train.set_trainable(tiny_cnn.layers, None)
    frozen = [layer for layer in tiny_cnn.layers if not layer.trainable]
    assert frozen and all(isinstance(layer, keras.layers.BatchNormalization) for layer in frozen)
    train.set_trainable(tiny_cnn.layers, 0)
    assert not any(layer.trainable for layer in tiny_cnn.layers)


@pytest.mark.skipif(platform.system() == 'Darwin', reason='TensorFlow 2.13 has no working AdamW on Apple Silicon')
def test_hybrid_training_runs_every_stage(tiny_cnn, tile_files, tmp_path):
    ds = make_dataset(tile_files, np.arange(12) % 2, training=True, batch_size=4)
    before = [w.copy() for w in tiny_cnn.get_weights()]
    model, histories = train.train_hybrid(tiny_cnn, ds, ds, tmp_path / 'best.weights.h5', max_epochs=1)
    assert list(histories) == [phase[0] for phase in train.HYBRID_PHASES]
    assert all(np.isfinite(h['val_bce'][0]) for h in histories.values())
    assert any(not np.array_equal(a, b) for a, b in zip(before, tiny_cnn.get_weights()))
    assert model.predict(ds, verbose=0).shape == (12, 1)
    assert (tmp_path / 'best.weights.h5').exists()
