"""Veri yükleme ve ön işleme (Edge-IIoTset).

Veri sızıntısını önlemek için SIRA önemlidir:
  1) temizle -> 2) train/val/test böl -> 3) encoder ve scaler'ı SADECE train'e fit et.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, LabelEncoder

LABEL_COL = "Attack_type"      # çok sınıflı etiket (15 sınıf)
BINARY_LABEL_COL = "Attack_label"  # ikili etiket: öznitelik OLARAK KULLANILMAZ (sızıntı)

# Literatürde Edge-IIoTset için yaygın biçimde elenen kimlik/ham yük sütunları
DROP_COLS = [
    "frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4",
    "arp.dst.proto_ipv4", "http.file_data", "http.request.full_uri",
    "icmp.transmit_timestamp", "http.request.uri.query", "tcp.options",
    "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg",
]


def load_and_clean(df: pd.DataFrame, max_rows=None, seed=0) -> pd.DataFrame:
    """Gereksiz sütunları at, NaN/inf/yinelenen satırları temizle, isteğe bağlı alt örnekle."""
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
    if max_rows and len(df) > max_rows:  # sınıf oranlarını koruyarak alt örnekleme
        frac = max_rows / len(df)
        df = df.groupby(LABEL_COL, group_keys=False).sample(frac=frac, random_state=seed)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_and_preprocess(df: pd.DataFrame, seed=0, val_size=0.1, test_size=0.2):
    """Stratified böl, sonra encode + ölçekle (fit yalnızca train)."""
    y_raw = df[LABEL_COL].astype(str)
    X = df.drop(columns=[c for c in (LABEL_COL, BINARY_LABEL_COL) if c in df.columns])

    # Sayısal görünen 'object' sütunları sayıya çevir, kalanlar kategorik kalır
    non_num = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in non_num:
        conv = pd.to_numeric(X[c], errors="coerce")
        if conv.notna().mean() > 0.95:
            X[c] = conv.fillna(0.0)
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]

    idx = np.arange(len(X))
    idx_tr, idx_te = train_test_split(idx, test_size=test_size, stratify=y_raw, random_state=seed)
    rel_val = val_size / (1 - test_size)
    idx_tr, idx_va = train_test_split(idx_tr, test_size=rel_val, stratify=y_raw.iloc[idx_tr], random_state=seed)

    le = LabelEncoder().fit(y_raw.iloc[idx_tr])
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1) if cat_cols else None
    if enc is not None:
        enc.fit(X.iloc[idx_tr][cat_cols].astype(str))

    def transform(ids):
        part = X.iloc[ids]
        num = part[num_cols].astype(float).to_numpy()
        cat = enc.transform(part[cat_cols].astype(str)) if enc is not None else np.empty((len(ids), 0))
        return np.hstack([num, cat])

    Xtr, Xva, Xte = transform(idx_tr), transform(idx_va), transform(idx_te)
    scaler = StandardScaler().fit(Xtr)  # yalnızca train
    Xtr, Xva, Xte = [scaler.transform(a).astype(np.float32) for a in (Xtr, Xva, Xte)]
    ytr, yva, yte = [le.transform(y_raw.iloc[i]) for i in (idx_tr, idx_va, idx_te)]
    # val/test'te train'de hiç görülmeyen sınıf varsa LabelEncoder hata verir (stratified bölme bunu engeller)
    return (Xtr, ytr), (Xva, yva), (Xte, yte), list(le.classes_)
