import numpy as np
import pandas as pd
import pytest

from src.predict import make_submission, predict

SAMPLE = pd.DataFrame({'id': ['c', 'a', 'b'], 'label': 0})


def test_submission_follows_the_sample_file():
    out = make_submission(['a', 'b', 'c'], [0.1, 0.2, 0.3], SAMPLE)
    assert list(out.columns) == ['id', 'label']
    assert list(out['id']) == ['c', 'a', 'b']
    assert list(out['label']) == [0.3, 0.1, 0.2]


@pytest.mark.parametrize('ids, probabilities', [
    (['a', 'b'], [0.1, 0.2]),                  # a tile is missing
    (['a', 'b', 'd'], [0.1, 0.2, 0.3]),        # an unknown tile
    (['a', 'b', 'b', 'c'], [0.1, 0.2, 0.2, 0.3]),
    (['a', 'b', 'c'], [0.1, 0.2, np.nan]),
    (['a', 'b', 'c'], [0.1, 0.2, 1.2]),
])
def test_bad_submissions_are_rejected(ids, probabilities):
    with pytest.raises(ValueError):
        make_submission(ids, probabilities, SAMPLE)


def test_tta_averages_reproducible_passes(tiny_cnn, tile_files):
    plain, tta = predict(tiny_cnn, tile_files), predict(tiny_cnn, tile_files, tta=3)
    assert plain.shape == tta.shape == (12,)
    assert not np.allclose(plain, tta)
    np.testing.assert_allclose(tta, predict(tiny_cnn, tile_files, tta=3), atol=1e-6)
