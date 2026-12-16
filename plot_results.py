"""results/ klasöründeki çıktılardan rapora girecek grafikleri üretir."""
import json, sys
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1] if len(sys.argv) > 1 else "results"
res = pd.read_csv(f"{d}/results.csv")
meta = json.load(open(f"{d}/meta.json"))

# 1) Makro-F1: yöntem x veri dağılımı (ortalama ± std)
g = res[res.method != "centralized"].groupby(["setting", "method"]).macro_f1.agg(["mean", "std"]).unstack("method")
ax = g["mean"].plot.bar(yerr=g["std"], capsize=3, figsize=(7, 3.6))
cen = res[res.method == "centralized"].macro_f1.mean()
ax.axhline(cen, color="k", ls="--", lw=1, label="merkezi")
ax.set_ylabel("Makro-F1"); ax.set_xlabel("Veri dağılımı"); ax.legend(fontsize=8)
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(f"{d}/fig_macro_f1.png", dpi=200); plt.close()

# 2) Yakınsama eğrisi (ilk tohum, her ayar için FedAvg vs FedProx)
seed0 = str(meta["args"]["seeds"][0])
plt.figure(figsize=(7, 3.6))
for key, h in meta["histories"].items():
    s, name, algo = key.split("|")
    if s == seed0:
        plt.plot(range(1, len(h) + 1), h, ls="-" if algo == "fedavg" else "--", label=f"{name} {algo}")
plt.xlabel("İletişim turu"); plt.ylabel("Doğrulama makro-F1"); plt.legend(fontsize=6, ncol=2)
plt.tight_layout(); plt.savefig(f"{d}/fig_convergence.png", dpi=200); plt.close()
print("Grafikler kaydedildi:", d)
