"""Candidate models, each wrapped in a pipeline."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from .data import SEED


def candidates():
    return {
        "Logistic Regression": make_pipeline(MinMaxScaler(), LogisticRegression(max_iter=2000)),
        "K-Nearest Neighbors": make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=3)),
        "Random Forest": make_pipeline(RandomForestClassifier(n_estimators=200, random_state=SEED)),
        "SVM (RBF)": make_pipeline(MinMaxScaler(), SVC(C=10, gamma="scale")),
    }
