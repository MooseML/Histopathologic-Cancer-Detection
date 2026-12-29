"""
Split training tiles so that no slide appears on both sides.

Tiles from one slide share a patient, a scanner and a stain batch, so a random split over tiles lets a model
score well by recognizing slides. The competition's test set comes from slides that are not in the training set,
and holding out whole slides imitates that.
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import DATA_DIR, SEED
from src.data import SLIDE_FILE


def slide_split(labels, slides, n_splits=5, fold=0, seed=SEED):
    """
    labels: id, label. slides: id, wsi. Returns (train, val), each with id, label and wsi.
    Tiles without a known slide are left out, because they could belong to a slide on the other side.
    """
    tiles = labels.merge(slides[['id', 'wsi']], on='id', how='inner', validate='one_to_one')
    folds = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    train, val = list(folds.split(tiles['id'], tiles['label'], groups=tiles['wsi']))[fold]
    return tiles.iloc[train].reset_index(drop=True), tiles.iloc[val].reset_index(drop=True)


def load_split(data_dir=DATA_DIR, **kwargs):
    return slide_split(pd.read_csv(data_dir / 'train_labels.csv'), pd.read_csv(data_dir / SLIDE_FILE), **kwargs)
