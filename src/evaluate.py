"""
Score the published weights on PCam's test split, which is openly licensed and comes from slides no model here
was trained on. Downloads 0.8 GB, then takes about 10 minutes on a laptop CPU.

    python -m src.evaluate

PCam: Veeling et al., 2018, https://zenodo.org/records/2546921
"""
import gzip
import hashlib
import json
import shutil
import urllib.request

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from src.config import DATA_DIR, RESULTS_DIR
from src.models import PUBLISHED, load_published
from src.tiles import MARGIN

PCAM_URL = 'https://zenodo.org/records/2546921/files/camelyonpatch_level_2_split_test_{}?download=1'
PCAM_MD5 = {'x.h5.gz': 'd8c2d60d490dbd479f8199bdfa0cf6ec', 'y.h5.gz': '60a7035772fbdb7f34eb86d4420cf66a',
            'meta.csv': '3455fd69135b66734e1008f3af684566'}


def load_pcam_test(data_dir=DATA_DIR / 'pcam'):
    """Tiles (an open HDF5 dataset), labels, and the slide each tile came from"""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, md5 in PCAM_MD5.items():
        path = data_dir / f'test_{name}'
        unpacked = path.with_suffix('') if path.suffix == '.gz' else path
        if unpacked.exists():
            continue
        print(f'Downloading {path.name}', flush=True)
        partial = path.with_name(path.name + '.part')
        urllib.request.urlretrieve(PCAM_URL.format(name), partial)
        if hashlib.md5(partial.read_bytes()).hexdigest() != md5:
            raise RuntimeError(f'The download of {path.name} was damaged. Please try again.')
        if unpacked == path:
            partial.rename(path)
        else:
            with gzip.open(partial) as src, open(path, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            path.rename(unpacked)
            partial.unlink()
    tiles = h5py.File(data_dir / 'test_x.h5')['x']
    labels = h5py.File(data_dir / 'test_y.h5')['y'][:].ravel()
    return tiles, labels, pd.read_csv(data_dir / 'test_meta.csv')['wsi']


def predict_pcam(model, tiles, chunk=2048):
    crop = slice(MARGIN, -MARGIN)
    return np.concatenate([
        model.predict(tiles[i:i + chunk, crop, crop].astype(np.float32), batch_size=256, verbose=0).ravel()
        for i in range(0, len(tiles), chunk)])


def summarize(labels, probabilities, threshold=0.5):
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(labels, probabilities >= threshold).ravel())
    return {'tiles': len(labels), 'auc': round(float(roc_auc_score(labels, probabilities)), 4),
            'threshold': threshold, 'accuracy': round((tp + tn) / len(labels), 4),
            'sensitivity': round(tp / (tp + fn), 4), 'specificity': round(tn / (tn + fp), 4),
            'true_negatives': tn, 'false_positives': fp, 'false_negatives': fn, 'true_positives': tp}


def misses_by_slide(labels, probabilities, slides, threshold=0.5):
    """How unevenly missed tumor tiles are spread over the slides that contain tumor"""
    tumor = labels == 1
    miss_rate = pd.Series(probabilities[tumor] < threshold).groupby(np.asarray(slides)[tumor]).mean()
    return {'slides': int(pd.Series(slides).nunique()), 'slides_with_tumor': len(miss_rate),
            'slides_missing_under_10_percent': int((miss_rate < 0.1).sum()),
            'slides_missing_over_half': int((miss_rate > 0.5).sum())}


def main():
    tiles, labels, slides = load_pcam_test()
    scores = {}
    for name in PUBLISHED:
        probabilities = predict_pcam(load_published(name), tiles)
        np.save(DATA_DIR / 'pcam' / f'predictions_{name}.npy', probabilities)
        scores[name] = {**summarize(labels, probabilities), **misses_by_slide(labels, probabilities, slides)}
        print(name, scores[name])
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / 'pcam_test.json').write_text(json.dumps(scores, indent=2) + '\n')


if __name__ == '__main__':
    main()
