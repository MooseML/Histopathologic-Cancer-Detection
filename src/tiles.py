"""Read, crop and augment tiles. Images are RGB arrays with values from 0 to 255 throughout."""
import cv2
import numpy as np

from src.config import CROP_SIZE, TILE_SIZE

MARGIN = (TILE_SIZE - CROP_SIZE) // 2


def read_tile(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'Could not read an image from {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def center_crop(img):
    return img[MARGIN:MARGIN + CROP_SIZE, MARGIN:MARGIN + CROP_SIZE].astype(np.float32)


def augment(img, rng):
    """Random rotation, shift, flips, hue, elastic warp, brightness, contrast and noise, cropped to CROP_SIZE"""
    angle = rng.integers(-3, 4) + rng.choice([0, 90, -90, 180])
    rotation = cv2.getRotationMatrix2D((TILE_SIZE // 2, TILE_SIZE // 2), float(angle), 1.0)
    img = cv2.warpAffine(img, rotation, (TILE_SIZE, TILE_SIZE), borderMode=cv2.BORDER_REFLECT_101)

    top, left = MARGIN + rng.integers(-MARGIN, MARGIN + 1, size=2)
    img = img[top:top + CROP_SIZE, left:left + CROP_SIZE]
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    if rng.random() < 0.2:
        img = cv2.flip(img, 0)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = np.clip(hsv[..., 0].astype(np.int16) + rng.integers(-5, 6), 0, 179).astype(np.uint8)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # elastic warp: random displacements smoothed with a Gaussian
    dx, dy = (cv2.GaussianBlur(rng.uniform(-1, 1, (CROP_SIZE, CROP_SIZE)), (17, 17), 0.05 * CROP_SIZE) * 2.0
              for _ in range(2))
    x, y = np.meshgrid(np.arange(CROP_SIZE), np.arange(CROP_SIZE))
    img = cv2.remap(img, (x + dx).astype(np.float32), (y + dy).astype(np.float32),
                    interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    img = np.clip(rng.uniform(0.9, 1.1) * img.astype(np.float32) + 255 * rng.uniform(-0.1, 0.1), 0, 255)
    noise = rng.standard_normal(img.shape, dtype=np.float32) * max(5.0, 0.05 * float(img.mean()))
    return np.clip(img + noise, 0, 255).astype(np.float32)
