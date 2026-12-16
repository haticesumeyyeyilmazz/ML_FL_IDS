"""İstemcilere veri bölümleme: IID ve Dirichlet tabanlı non-IID."""
import numpy as np


def iid_partition(y, n_clients, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    return [np.sort(p) for p in np.array_split(idx, n_clients)]


def dirichlet_partition(y, n_clients, alpha, seed=0, min_size=20):
    """Her sınıfı istemcilere Dir(alpha) oranlarıyla dağıtır. Küçük alpha => şiddetli non-IID."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    while True:
        parts = [[] for _ in range(n_clients)]
        for c in classes:
            idx_c = rng.permutation(np.where(y == c)[0])
            props = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx_c, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:  # boş/çok küçük istemciyi engelle
            return [np.sort(np.array(p)) for p in parts]
