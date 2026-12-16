import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score


def evaluate(model, X, y, n_classes):
    p = model.predict(X)
    labels = np.arange(n_classes)
    return {
        "acc": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=labels, zero_division=0)),
        "per_class_recall": recall_score(y, p, average=None, labels=labels, zero_division=0).tolist(),
    }
