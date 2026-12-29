"""Paths and constants shared by the whole package"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get('HCD_DATA_DIR', ROOT / 'data'))
MODEL_DIR = Path(os.environ.get('HCD_MODEL_DIR', ROOT / 'models'))
RESULTS_DIR = ROOT / 'results'
ASSETS_DIR = ROOT / 'assets'

SEED = 100
TILE_SIZE = 96   # side of a competition tile, in pixels
CROP_SIZE = 90   # side of the crop the models see
BATCH_SIZE = 128
