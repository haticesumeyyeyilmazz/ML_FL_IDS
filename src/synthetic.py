"""Hızlı duman testi için sentetik, Edge-IIoTset benzeri tablo üretir (GERÇEK SONUÇ DEĞİLDİR)."""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from .data import LABEL_COL, BINARY_LABEL_COL


def make_synthetic(n=20000, n_features=30, n_classes=8, seed=0) -> pd.DataFrame:
    X, y = make_classification(n_samples=n, n_features=n_features, n_informative=18,
                               n_redundant=4, n_classes=n_classes, n_clusters_per_class=1,
                               weights=[0.4] + [0.6 / (n_classes - 1)] * (n_classes - 1),
                               class_sep=1.5, random_state=seed)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_features)])
    rng = np.random.default_rng(seed)
    df["proto"] = rng.choice(["tcp", "udp", "icmp"], size=n)       # kategorik örnek
    df["mqtt.topic"] = rng.choice(["a", "b", "c", "d"], size=n)    # kategorik örnek
    names = np.array(["Normal"] + [f"Attack_{i}" for i in range(1, n_classes)])
    df[LABEL_COL] = names[y]
    df[BINARY_LABEL_COL] = (y != 0).astype(int)
    return df
