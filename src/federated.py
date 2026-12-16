"""Merkezi, yerel ve federated (FedAvg / FedProx) eğitim rutinleri."""
import numpy as np
from .model import MLP
from .metrics import evaluate


def train_centralized(train, val, n_classes, epochs, lr, seed):
    X, y = train
    m = MLP(X.shape[1], n_classes, seed=seed)
    m.fit(X, y, epochs=epochs, lr=lr, seed=seed)
    return m, evaluate(m, *val, n_classes)["macro_f1"]


def train_local(train, parts, test, n_classes, epochs, lr, seed):
    """Her istemci yalnızca kendi verisiyle eğitilir; global test üzerinde ortalama alınır."""
    X, y = train
    res = []
    for k, idx in enumerate(parts):
        m = MLP(X.shape[1], n_classes, seed=seed)
        m.fit(X[idx], y[idx], epochs=epochs, lr=lr, seed=seed + k)
        res.append(evaluate(m, *test, n_classes))
    return {"acc": float(np.mean([r["acc"] for r in res])),
            "macro_f1": float(np.mean([r["macro_f1"] for r in res])),
            "per_class_recall": np.mean([r["per_class_recall"] for r in res], axis=0).tolist()}


def local_class_weights(y_local, n_classes, wmax=5.0, power=0.5):
    """Her istemci YALNIZCA kendi etiket dağılımından sınıf ağırlığı hesaplar (ek iletişim/gizlilik maliyeti yok).
    Yerel veride bol olan sınıf ağırlığı düşer, nadir olan artar. power=0.5 (karekök) tam ters-frekanstan daha yumuşaktır:
    çoğunluk sınıfını (Normal) aşırı bastırıp yanlış alarmı artırmasın diye. Üst sınır wmax."""
    counts = np.bincount(y_local, minlength=n_classes).astype(np.float64)
    w = np.ones(n_classes)
    present = counts > 0
    w[present] = (len(y_local) / (present.sum() * counts[present])) ** power
    return np.clip(w, 0.0, wmax).astype(np.float32)


def train_federated(algo, train, parts, val, test, n_classes, rounds, local_epochs, lr, mu, seed):
    """algo: 'fedavg' | 'fedprox' (mu>0) | 'fedbal' (önerilen: FedAvg + yerel sınıf-dengeli kayıp).
    Tüm istemciler her turda katılır."""
    X, y = train
    glob = MLP(X.shape[1], n_classes, seed=seed)
    sizes = np.array([len(p) for p in parts], dtype=np.float64)
    weights = sizes / sizes.sum()
    mu_eff = mu if algo == "fedprox" else 0.0
    hist = []
    for r in range(rounds):
        gp = glob.get_params()
        new = [np.zeros_like(p) for p in gp]
        for k, idx in enumerate(parts):
            local = MLP(X.shape[1], n_classes, seed=seed)
            local.set_params(gp)
            cw = local_class_weights(y[idx], n_classes) if algo == "fedbal" else None
            local.fit(X[idx], y[idx], epochs=local_epochs, lr=lr, mu=mu_eff,
                      global_params=gp, class_w=cw, clip=(5.0 if algo == "fedbal" else None),
                      seed=seed * 1000 + r * 50 + k)
            if not all(np.isfinite(p).all() for p in local.params):   # ıraksayan istemci güncellemesini at
                print(f"  [uyarı] tur {r+1}, istemci {k}: sonlu olmayan parametre, güncelleme atlandı", flush=True)
                local.set_params(gp)
            for j, p in enumerate(local.params):
                new[j] += weights[k] * p          # örnek sayısına göre ağırlıklı ortalama
        glob.set_params(new)
        hist.append(evaluate(glob, *val, n_classes)["macro_f1"])  # tur seçimi val ile yapılır
    final = evaluate(glob, *test, n_classes)
    bytes_per_round = len(parts) * 2 * glob.n_params() * 4        # yukarı+aşağı, float32
    return final, hist, bytes_per_round


def rounds_to_target(hist, target):
    for i, v in enumerate(hist):
        if v >= target:
            return i + 1
    return None
