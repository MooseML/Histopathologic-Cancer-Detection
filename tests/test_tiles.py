import numpy as np
import pytest

from src.config import CROP_SIZE
from src.dataset import make_dataset
from src.stain import (SPARSITY, StainNormalizer, concentrations, pick_reference, rgb_to_od, stain_matrix,
                       standardize_luminosity)
from src.tiles import augment, read_tile
from tests.conftest import stained_tile


def test_augmented_tiles_keep_their_shape_and_range(tile):
    for seed in range(20):
        out = augment(tile, np.random.default_rng(seed))
        assert out.shape == (CROP_SIZE, CROP_SIZE, 3) and out.dtype == np.float32
        assert 0 <= out.min() and 1 < out.max() <= 255


def test_dataset_is_reproducible_but_changes_every_epoch(tile_files):
    def epochs(seed):
        ds = make_dataset(tile_files, range(12), training=True, batch_size=5, seed=seed)
        return [[np.concatenate(part) for part in zip(*((x.numpy(), y.numpy()) for x, y in ds))] for _ in range(2)]

    first, again = epochs(1), epochs(1)
    np.testing.assert_array_equal(first[0][0], again[0][0])
    np.testing.assert_array_equal(first[1][0], again[1][0])
    assert not np.array_equal(first[0][0], first[1][0])
    assert sorted(first[0][1]) == list(range(12))


def test_missing_tile_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_tile(tmp_path / 'missing.tif')


def test_stain_amounts_solve_the_lasso(tile):
    """At the optimum the gradient is zero for stains in use, and not negative for unused ones"""
    img = standardize_luminosity(tile)
    stains = stain_matrix(img)
    amounts = concentrations(img, stains)
    gradient = (amounts @ stains - rgb_to_od(img).reshape(-1, 3)) @ stains.T + SPARSITY
    assert (amounts >= 0).all()
    assert np.abs(gradient[amounts > 0]).max() < 1e-9
    assert gradient[amounts == 0].min(initial=0) > -1e-9


def test_normalized_tile_has_the_stain_strength_of_the_reference():
    normalizer = StainNormalizer(stained_tile(0))
    pale = stained_tile(1, strength=1.0)
    out = normalizer(pale)
    assert out.dtype == np.uint8 and out.shape == pale.shape
    strongest = np.percentile(concentrations(out, normalizer.stains), 99, axis=0)
    np.testing.assert_allclose(strongest, normalizer.max_concentration, rtol=0.05)


@pytest.mark.parametrize('value', [0, 235, 255])
def test_tiles_without_tissue_are_left_alone(tile, value):
    blank = np.full_like(tile, value)
    if value == 235:   # nearly blank, with slight sensor noise
        blank += np.random.default_rng(0).integers(0, 4, blank.shape, dtype=np.uint8)
    out = StainNormalizer(tile)(blank)
    np.testing.assert_array_equal(out, blank)


def test_reference_choice_is_reproducible(tile_files):
    assert pick_reference(tile_files, sample=6) == pick_reference(tile_files[::-1], sample=6)
