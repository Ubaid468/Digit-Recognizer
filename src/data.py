"""Dataset loading and splitting."""
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42


def load_split():
    digits = load_digits()
    return train_test_split(
        digits.data, digits.target, test_size=0.2,
        stratify=digits.target, random_state=SEED)
