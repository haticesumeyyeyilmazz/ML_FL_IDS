"""NumPy ile yazılmış çok katmanlı algılayıcı (DNN): giriş -> 128 -> 64 -> sınıf sayısı.

FedAvg/FedProx için parametreler düz bir liste olarak alınıp verilebilir.
"""
import numpy as np


class MLP:
    def __init__(self, n_in, n_out, hidden=(128, 64), seed=0):
        rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, n_out]
        self.params = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.params += [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32),
                            np.zeros(b, dtype=np.float32)]

    # --- parametre alışverişi (federated için) ---
    def get_params(self):
        return [p.copy() for p in self.params]

    def set_params(self, params):
        self.params = [p.copy() for p in params]

    def n_params(self):
        return int(sum(p.size for p in self.params))

    # --- ileri / geri yayılım ---
    def _forward(self, X):
        acts, a = [X], X
        L = len(self.params) // 2
        for i in range(L):
            z = a @ self.params[2 * i] + self.params[2 * i + 1]
            a = np.maximum(z, 0) if i < L - 1 else z
            acts.append(a)
        return acts

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X, batch=8192):
        out = [self._forward(X[i:i + batch])[-1].argmax(1) for i in range(0, len(X), batch)]
        return np.concatenate(out)

    def fit(self, X, y, epochs=1, lr=0.05, batch=256, momentum=0.9, mu=0.0, global_params=None, class_w=None, clip=None, seed=0):
        """Mini-batch SGD. mu>0 ve global_params verilirse FedProx proksimal terimi eklenir.
        class_w verilirse (sınıf başına ağırlık) kayıp sınıf-dengeli hale gelir (FedBal)."""
        rng = np.random.default_rng(seed)
        vel = [np.zeros_like(p) for p in self.params]
        L = len(self.params) // 2
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                b = perm[s:s + batch]
                acts = self._forward(X[b])
                delta = self._softmax(acts[-1])
                delta[np.arange(len(b)), y[b]] -= 1.0
                if class_w is not None:
                    delta *= class_w[y[b]][:, None]   # nadir sınıfların gradyanını büyüt
                delta /= len(b)
                grads = [None] * len(self.params)
                for i in reversed(range(L)):
                    grads[2 * i] = acts[i].T @ delta
                    grads[2 * i + 1] = delta.sum(0)
                    if i > 0:
                        delta = (delta @ self.params[2 * i].T) * (acts[i] > 0)
                if clip is not None:                      # global gradyan normu kırpma (kararlılık)
                    gn = np.sqrt(sum(float((g * g).sum()) for g in grads))
                    if gn > clip:
                        grads = [g * (clip / gn) for g in grads]
                for j in range(len(self.params)):
                    g = grads[j]
                    if mu > 0 and global_params is not None:
                        g = g + mu * (self.params[j] - global_params[j])  # FedProx
                    vel[j] = momentum * vel[j] - lr * g
                    self.params[j] = self.params[j] + vel[j]
