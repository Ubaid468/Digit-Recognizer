"""Predict a digit from an image file."""
import joblib
import numpy as np
from PIL import Image, ImageOps

from .train import MODEL_PATH


def preprocess(path):
    """Turn an image into the 8x8, 0-16, light-on-dark format of the dataset."""
    img = Image.open(path).convert("L")
    if np.asarray(img).mean() > 127:  # dark ink on light paper
        img = ImageOps.invert(img)
    img = img.point(lambda p: p if p > 60 else 0)  # remove background noise
    box = img.getbbox()
    if box is None:
        raise ValueError("No digit found in the image")
    img = img.crop(box)
    side = max(img.size)
    square = Image.new("L", (side, side), 0)
    square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    small = square.resize((8, 8), Image.LANCZOS)
    pixels = np.asarray(small, dtype=float)
    return (pixels / pixels.max() * 16).reshape(1, -1)


def predict(path):
    if not MODEL_PATH.exists():
        raise SystemExit("No model found. Run: python main.py train")
    return int(joblib.load(MODEL_PATH).predict(preprocess(path))[0])
