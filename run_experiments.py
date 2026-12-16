"""Uçtan uca deney: merkezi / yerel / FedAvg / FedProx / FedBal (önerilen) x (IID + Dirichlet alpha'lar) x tohumlar.

Örnek (gerçek veri):
  python run_experiments.py --data data/DNN-EdgeIIoT-dataset.csv --max_rows 300000
Hızlı duman testi (sentetik veri, GERÇEK SONUÇ DEĞİL):
  python run_experiments.py --synthetic --rounds 5 --seeds 0
"""
import argparse, json, os
import numpy as np, pandas as pd
from src.data import load_and_clean, split_and_preprocess
from src.synthetic import make_synthetic
from src.partition import iid_partition, dirichlet_partition
from src.federated import train_centralized, train_local, train_federated, rounds_to_target
from src.metrics import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=str, default=None)
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--max_rows", type=int, default=300000)
ap.add_argument("--clients", type=int, default=5)
ap.add_argument("--rounds", type=int, default=30)
ap.add_argument("--local_epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--mu", type=float, default=0.01)
ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.5, 1.0])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--target_ratio", type=float, default=0.95, help="Merkezi val F1'in bu oranına ulaşılan tur")
ap.add_argument("--algos", type=str, nargs="+", default=["fedavg", "fedprox", "fedbal"])
ap.add_argument("--skip_local", action="store_true")
ap.add_argument("--target_abs", type=float, default=None, help="Mutlak val makro-F1 hedefi (verilirse oran yerine kullanılır)")
ap.add_argument("--out", type=str, default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

raw = make_synthetic() if a.synthetic else pd.read_csv(a.data, low_memory=False)
rows, pcs, hists, cen_vals = [], [], {}, {}
for seed in a.seeds:
    df = load_and_clean(raw, None if a.synthetic else a.max_rows, seed)
    train, val, test, classes = split_and_preprocess(df, seed)
    C = len(classes)
    print(f"[seed {seed}] train={len(train[0])} val={len(val[0])} test={len(test[0])} sınıf={C}", flush=True)

    # Merkezi referans: aynı toplam hesap bütçesi (tur x yerel epoch)
    cen_model, cen_val = train_centralized(train, val, C, a.rounds * a.local_epochs, a.lr, seed)
    cen = evaluate(cen_model, *test, C)
    rows.append(dict(seed=seed, setting="-", method="centralized", acc=cen["acc"], macro_f1=cen["macro_f1"],
                     rounds_to_target=None, comm_mb=None))
    pcs.append(dict(seed=seed, setting="-", method="centralized", **{f"c{i}": v for i, v in enumerate(cen["per_class_recall"])}))
    cen_vals[seed] = cen_val
    target = a.target_abs if a.target_abs else a.target_ratio * cen_val

    settings = [("IID", iid_partition(train[1], a.clients, seed))] + \
               [(f"alpha={al}", dirichlet_partition(train[1], a.clients, al, seed)) for al in a.alphas]
    for name, parts in settings:
        if not a.skip_local:
          loc = train_local(train, parts, test, C, a.rounds * a.local_epochs, a.lr, seed)
          rows.append(dict(seed=seed, setting=name, method="local", acc=loc["acc"], macro_f1=loc["macro_f1"],
                         rounds_to_target=None, comm_mb=0.0))
          pcs.append(dict(seed=seed, setting=name, method="local", **{f"c{i}": v for i, v in enumerate(loc["per_class_recall"])}))
        for algo in a.algos:
            fin, hist, bpr = train_federated(algo, train, parts, val, test, C, a.rounds, a.local_epochs, a.lr, a.mu, seed)
            rt = rounds_to_target(hist, target)
            rows.append(dict(seed=seed, setting=name, method=algo, acc=fin["acc"], macro_f1=fin["macro_f1"],
                             rounds_to_target=rt, comm_mb=(rt * bpr / 1e6) if rt else None))
            pcs.append(dict(seed=seed, setting=name, method=algo, **{f"c{i}": v for i, v in enumerate(fin["per_class_recall"])}))
            hists[f"{seed}|{name}|{algo}"] = hist
            print(f"  {name:10s} {algo:8s} macroF1={fin['macro_f1']:.4f} rounds_to_target={rt}", flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"{a.out}/results.csv", index=False)
pd.DataFrame(pcs).to_csv(f"{a.out}/per_class_recall.csv", index=False)
json.dump({"central_val_f1": cen_vals, "classes": classes, "histories": hists, "args": vars(a)}, open(f"{a.out}/meta.json", "w"), indent=1)
summ = res.groupby(["setting", "method"], dropna=False)[["acc", "macro_f1", "rounds_to_target", "comm_mb"]].agg(["mean", "std"]).round(4)
summ.to_csv(f"{a.out}/summary.csv")
print("\n", summ)
