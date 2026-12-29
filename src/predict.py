"""
Write a Kaggle submission.

    python -m src.predict --model cnn                            # published CNN weights
    python -m src.predict --model hybrid                         # published CNN + attention weights
    python -m src.predict --model models/hybrid.keras --tta 30   # a model you trained
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.dataset import make_dataset
from src.models import PUBLISHED, load_model, load_published
from src.train import tile_paths


def predict(model, paths, tta=0):
    """Tumor probability for each tile. With tta > 0, the average over that many augmented copies."""
    if not tta:
        return model.predict(make_dataset(paths), verbose=0).ravel()
    passes = [model.predict(make_dataset(paths, augmented=True, seed=i), verbose=0).ravel() for i in range(tta)]
    return np.mean(passes, axis=0)


def make_submission(ids, probabilities, sample_submission):
    """Predictions in the order Kaggle's sample file lists them, after checking they would be accepted"""
    predictions = pd.Series(np.asarray(probabilities, dtype=float), index=list(ids))
    if not predictions.index.is_unique or set(predictions.index) != set(sample_submission['id']):
        raise ValueError('The predictions must cover every tile in the sample submission exactly once')
    if not predictions.between(0, 1).all():
        raise ValueError('Every prediction must be a probability between 0 and 1')
    return pd.DataFrame({'id': sample_submission['id'], 'label': predictions.loc[sample_submission['id']].to_numpy()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default='hybrid', help="'cnn' or 'hybrid' for published weights, or a file")
    parser.add_argument('--tta', type=int, default=0, help='number of augmented copies to average')
    parser.add_argument('--out', type=Path, default=Path('submission.csv'))
    args = parser.parse_args()

    published = args.model in PUBLISHED
    model = load_published(args.model) if published else load_model(args.model)
    sample = pd.read_csv(DATA_DIR / 'sample_submission.csv')
    # the published models predict on tiles as they come, models from src.train on stain-normalized ones
    paths = tile_paths(sample['id'], normalized=not published, split='test')
    make_submission(sample['id'], predict(model, paths, args.tta), sample).to_csv(args.out, index=False)
    print(f'Wrote {len(sample)} predictions to {args.out}')


if __name__ == '__main__':
    main()
