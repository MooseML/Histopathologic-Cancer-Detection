"""
Macenko stain normalization (Macenko et al., 2009): re-express each tile's hematoxylin and eosin in the stain
colors of one reference tile, so slides stained on different days look alike.

    python -m src.stain     # writes normalized copies of every tile to data/macenko/

Adapted from StainTools (https://github.com/Peter554/StainTools).
"""
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
from tqdm import tqdm

from src.config import DATA_DIR, SEED
from src.tiles import read_tile

LUMINOSITY_THRESHOLD = 0.8   # pixels lighter than this are background
ANGULAR_PERCENTILE = 99
MIN_TISSUE_PIXELS = 100
SPARSITY = 0.01


def standardize_luminosity(img, percentile=95):
    """Stretch lightness so the given percentile becomes white"""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lightness = lab[:, :, 0].astype(float)
    white = np.percentile(lightness, percentile)
    if white == 0:   # all-black tile
        return img
    lab[:, :, 0] = np.clip(255 * lightness / white, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def tissue_mask(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[:, :, 0] / 255 < LUMINOSITY_THRESHOLD


def rgb_to_od(img):
    """Optical density, which is linear in the amount of stain"""
    return np.maximum(-np.log(np.maximum(img, 1).astype(np.float64) / 255), 1e-6)


def od_to_rgb(od):
    return (255 * np.exp(-np.maximum(od, 1e-6))).astype(np.uint8)


def stain_matrix(img):
    """Unit-length optical density of hematoxylin (row 0) and eosin (row 1)"""
    od = rgb_to_od(img)[tissue_mask(img)]
    _, vectors = np.linalg.eigh(np.cov(od, rowvar=False))
    plane = vectors[:, [2, 1]]
    plane = plane * np.where(plane[0] < 0, -1, 1)
    angles = np.arctan2(od @ plane[:, 1], od @ plane[:, 0])
    low, high = np.percentile(angles, [100 - ANGULAR_PERCENTILE, ANGULAR_PERCENTILE])
    first, second = (plane @ [np.cos(a), np.sin(a)] for a in (low, high))
    stains = np.array([first, second] if first[0] > second[0] else [second, first])
    return stains / np.linalg.norm(stains, axis=1, keepdims=True)


def concentrations(img, stains):
    """
    Amount of each stain in each pixel: a non-negative lasso, which has an exact solution for two stains.
    Solve for both stains together, and fall back to the better single stain where that goes negative.
    """
    target = rgb_to_od(img).reshape(-1, 3) @ stains.T - SPARSITY
    overlap = stains[0] @ stains[1]
    both = (target - overlap * target[:, ::-1]) / (1 - overlap ** 2)
    single = np.maximum(target, 0)
    single[np.arange(len(single)), both.argmin(axis=1)] = 0
    return np.where((both < 0).any(axis=1, keepdims=True), single, both)


class StainNormalizer:
    def __init__(self, reference):
        reference = standardize_luminosity(reference)
        self.stains = stain_matrix(reference)
        self.max_concentration = np.percentile(concentrations(reference, self.stains), 99, axis=0)

    def __call__(self, img):
        """Tiles that are nearly all background, or a single color, hold no stain to measure and are left alone"""
        bright = standardize_luminosity(img)
        tissue = bright[tissue_mask(bright)]
        if len(tissue) < MIN_TISSUE_PIXELS or not tissue.std(axis=0).any():
            return img
        amounts = concentrations(bright, stain_matrix(bright))
        amounts *= self.max_concentration / (np.percentile(amounts, 99, axis=0) + 1e-8)
        return od_to_rgb(amounts @ self.stains).reshape(img.shape)


def pick_reference(paths, sample=10_000, seed=SEED):
    """The tile whose mean color is closest to the median mean color of a random sample"""
    paths = sorted(paths)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(paths), min(sample, len(paths)), replace=False)
    means = np.array([read_tile(paths[i]).mean(axis=(0, 1)) for i in chosen])
    return paths[chosen[np.linalg.norm(means - np.median(means, axis=0), axis=1).argmin()]]


def _normalize_file(path, normalizer, out_dir):
    out = out_dir / f'{path.stem}.png'
    if not out.exists():
        cv2.imwrite(str(out), cv2.cvtColor(normalizer(read_tile(path)), cv2.COLOR_RGB2BGR))


def main():
    train = sorted((DATA_DIR / 'train').glob('*.tif'))
    if not train:
        raise SystemExit(f'No tiles in {DATA_DIR / "train"}. Run python -m src.data first.')
    reference = pick_reference(train)
    normalizer = StainNormalizer(read_tile(reference))
    out_root = DATA_DIR / 'macenko'
    for split in ('train', 'test'):
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = sorted((DATA_DIR / split).glob('*.tif'))
        with ProcessPoolExecutor() as pool:
            work = pool.map(partial(_normalize_file, normalizer=normalizer, out_dir=out_dir), paths, chunksize=256)
            list(tqdm(work, total=len(paths), desc=split))
    (out_root / 'reference.json').write_text(json.dumps({'reference_tile': reference.stem, 'seed': SEED}, indent=2))


if __name__ == '__main__':
    main()
