# YZL-405 Part 2 — Federated Learning ile Saldırı Tespiti (Edge-IIoTset)

Edge-IIoTset veri seti üzerinde, istemci verilerinin **non-IID** (Dirichlet) dağıldığı durumda federated learning yöntemlerini karşılaştıran deney deposu. Tüm model ve federasyon kodu yalnızca NumPy ile yazılmıştır.

## Yöntemler

| Yöntem | Açıklama |
|---|---|
| `centralized` | Merkezi eğitim (referans, aynı toplam hesap bütçesi) |
| `local` | Federasyonsuz, her istemci kendi verisiyle eğitir |
| `fedavg` | FedAvg |
| `fedprox` | FedProx (proximal terim `mu`) |
| `fedbal` (**önerilen**) | FedAvg + her istemcinin yalnızca kendi etiket dağılımından hesapladığı sınıf-dengeli yerel kayıp (ek iletişim yok) |

## Kurulum

```bash
git clone https://github.com/haticesumeyyeyilmazz/ML_FL_IDS.git
cd ML_FL_IDS
pip install -r requirements.txt
```

## Veri

Veri seti (~1.2 GB) GitHub sınırını aştığı için depoda **yoktur**. Edge-IIoTset'i IEEE DataPort veya Kaggle'dan indirip `data/DNN-EdgeIIoT-dataset.csv` olarak koyun (bkz. [`data/README.md`](data/README.md)).

## Çalıştırma

```bash
# Tam deney
python run_experiments.py --data data/DNN-EdgeIIoT-dataset.csv --max_rows 300000 \
  --clients 5 --rounds 30 --local_epochs 2 --alphas 0.1 0.5 1.0 --seeds 0 1 2 \
  --target_ratio 0.9 --out results/final

# Grafikler
python plot_results.py results/final

# Hızlı duman testi (sentetik veri, GERÇEK SONUÇ DEĞİLDİR)
python run_experiments.py --synthetic --rounds 5 --seeds 0 --out results_smoke
```

Google Colab için: [`notebooks/yzl405_colab.ipynb`](notebooks/yzl405_colab.ipynb)
(not: notebook, kodun `yzl405_fl_ids.zip` olarak Drive'a yüklendiği orijinal düzene göre yazılmıştır).

## Depo yapısı

```
run_experiments.py      # uçtan uca deney
plot_results.py         # grafikler
src/
  data.py               # temizleme, sızıntısız bölme/ölçekleme
  partition.py          # IID ve Dirichlet bölümleme
  model.py              # DNN (NumPy)
  federated.py          # merkezi, yerel, FedAvg, FedProx, FedBal
  metrics.py
  synthetic.py          # duman testi için sentetik veri
notebooks/              # Colab defteri
results/
  final/                # nihai deney (tüm yöntemler) + grafikler
  fedprox_mu0.001/      # FedProx duyarlılık: mu = 0.001
  fedprox_mu0.1/        # FedProx duyarlılık: mu = 0.1
  archive/              # önceki çalıştırmalar (nihai sonuçlarla değiştirildi)
data/                   # veri seti buraya konur (git'e eklenmez)
```

## Nihai sonuçlar (`results/final`, test makro-F1, 3 tohum ortalaması)

Merkezi referans: **0.634** (doğruluk 0.896)

| Veri dağılımı | local | FedAvg | FedProx (mu=0.01) | FedBal |
|---|---|---|---|---|
| IID | 0.562 | 0.571 | 0.559 | **0.598** |
| alpha=1.0 | 0.526 | 0.571 | 0.555 | **0.599** |
| alpha=0.5 | 0.453 | 0.547 | 0.517 | **0.566** |
| alpha=0.1 | 0.266 | 0.502 | 0.476 | **0.521** |

Ayrıntılar: `results/final/summary.csv`, `results.csv`, `per_class_recall.csv`; grafikler `fig_macro_f1.png`, `fig_convergence.png`.

## Deney ayarları

5 istemci · 30 tur · 2 yerel epoch · lr 0.05 · `max_rows` 300000 · tohumlar 0, 1, 2 · Dirichlet alpha ∈ {0.1, 0.5, 1.0} · 15 sınıf (`Attack_type`).
