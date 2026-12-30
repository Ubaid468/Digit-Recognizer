"""Compare models by cross-validation, then test the best one."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import cross_val_score

from .data import load_split
from .models import candidates

MODEL_PATH = Path("model.joblib")
RESULTS = Path("results")


def train():
    X_train, X_test, y_train, y_test = load_split()
    scores = {}
    for name, model in candidates().items():
        cv = cross_val_score(model, X_train, y_train, cv=5)
        scores[name] = cv.mean()
        print(f"{name:22s} CV accuracy: {cv.mean():.4f} (+/- {cv.std():.4f})")

    best = max(scores, key=scores.get)
    model = candidates()[best].fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"\nBest model: {best}")
    print(f"Test accuracy: {accuracy_score(y_test, pred):.4f} "
          f"({(pred == y_test).sum()}/{len(y_test)})")
    print(classification_report(y_test, pred, digits=3))

    RESULTS.mkdir(exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues")
    plt.title(f"Confusion matrix: {best}")
    plt.savefig(RESULTS / "confusion_matrix.png", dpi=150)
    plt.close()
    joblib.dump(model, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")
