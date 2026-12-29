import numpy as np
import pandas as pd
import pytest

from src.split import slide_split


@pytest.fixture
def tables():
    rng = np.random.default_rng(0)
    ids = [f'tile{i}' for i in range(2000)]
    labels = pd.DataFrame({'id': ids, 'label': rng.integers(0, 2, len(ids))})
    slides = pd.DataFrame({'id': ids, 'wsi': [f'slide{n}' for n in rng.integers(0, 40, len(ids))]})
    return labels, slides.iloc[100:]   # the first 100 tiles have no known slide


@pytest.mark.parametrize('fold', range(5))
def test_no_slide_is_shared(tables, fold):
    train, val = slide_split(*tables, fold=fold)
    assert not set(train['wsi']) & set(val['wsi'])
    assert not set(train['id']) & set(val['id'])
    assert 0.1 < len(val) / (len(train) + len(val)) < 0.3


def test_tiles_without_a_slide_are_left_out(tables):
    train, val = slide_split(*tables)
    used = set(train['id']) | set(val['id'])
    assert used == set(tables[1]['id'])


def test_split_is_reproducible(tables):
    first, second = slide_split(*tables), slide_split(*tables)
    pd.testing.assert_frame_equal(first[1], second[1])
