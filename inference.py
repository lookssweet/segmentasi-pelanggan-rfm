"""Pipeline inferensi RFM -> segmen persona (tanpa dependensi Streamlit, mudah diuji)."""
from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent
FEATURES = ["Recency", "Frequency", "Monetary"]  # urutan = feature_names_in_ saat training

# Rekomendasi kampanye dari Anggota 4 (Modul 4), dikunci pada nama persona berbahasa Inggris
# yang ada di dalam tanda kurung pada persona_mapping.csv.
RECOMMENDATIONS = {
    "Champions": {
        "promo": "Program loyalitas, akses awal produk baru, hadiah eksklusif",
        "kanal": "Email personal, WhatsApp",
        "metrik": "Pertahankan retensi, naikkan frekuensi pembelian ulang",
    },
    "At-Risk Loyal": {
        "promo": 'Voucher win-back berbatas waktu, pesan "kami merindukanmu" dengan rekomendasi produk favorit',
        "kanal": "Email personal, WhatsApp",
        "metrik": "Tingkat reaktivasi, kembalinya pelanggan bernilai tinggi sebelum hilang",
    },
    "Promising / Low-Spend": {
        "promo": "Diskon bundling atau kuantitas, voucher pembelian berikutnya",
        "kanal": "Email, notifikasi aplikasi",
        "metrik": "Naikkan nilai keranjang dan frekuensi belanja",
    },
    "Hibernating / Lost": {
        "promo": "Kampanye otomatis berbiaya rendah, voucher penawaran terakhir",
        "kanal": "Email massal otomatis",
        "metrik": "Tingkat respons dan reaktivasi, tanpa anggaran besar",
    },
}

# Warna tiap persona (kunci = nama Inggris di dalam kurung).
COLORS = {
    "Champions": "#1b7f5c",
    "At-Risk Loyal": "#d98a1f",
    "Promising / Low-Spend": "#2f6fb0",
    "Hibernating / Lost": "#8a8f98",
}


def short_name(persona: str) -> str:
    """'Pelanggan Terbaik (Champions)' -> 'Champions'."""
    m = re.search(r"\(([^)]+)\)\s*$", persona)
    return m.group(1).strip() if m else persona


def load_artifacts(base_dir: Path = BASE_DIR):
    model = joblib.load(base_dir / "models" / "model_kmeans.pkl")
    scaler = joblib.load(base_dir / "models" / "scaler.pkl")
    mapping = pd.read_csv(base_dir / "data" / "persona_mapping.csv").dropna()
    profile = pd.read_csv(base_dir / "data" / "cluster_profile.csv").dropna(subset=["Cluster"])
    mapping["Cluster"] = mapping["Cluster"].astype(int)
    profile["Cluster"] = profile["Cluster"].astype(int)
    persona_by_cluster = dict(zip(mapping["Cluster"], mapping["Persona"]))
    return model, scaler, persona_by_cluster, profile.set_index("Cluster")


def preprocess(df_raw: pd.DataFrame, scaler) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw R,F,M -> log1p -> StandardScaler. Mengembalikan (log, scaled) sebagai DataFrame."""
    df_raw = df_raw[FEATURES].astype(float)
    if (df_raw < 0).any().any():
        raise ValueError("Recency, Frequency, dan Monetary tidak boleh negatif.")
    df_log = pd.DataFrame(np.log1p(df_raw.to_numpy()), columns=FEATURES, index=df_raw.index)
    df_scaled = pd.DataFrame(scaler.transform(df_log), columns=FEATURES, index=df_raw.index)
    return df_log, df_scaled


def predict_one(recency: float, frequency: float, monetary: float, model, scaler) -> dict:
    raw = pd.DataFrame([[recency, frequency, monetary]], columns=FEATURES)
    log_, scaled = preprocess(raw, scaler)
    cluster_id = int(model.predict(scaled)[0])
    distances = model.transform(scaled)[0]  # jarak Euclidean ke tiap centroid (ruang ter-scale)
    return {
        "cluster": cluster_id,
        "distances": distances,
        "raw": raw.iloc[0],
        "log": log_.iloc[0],
        "scaled": scaled.iloc[0],
    }


def predict_batch(df: pd.DataFrame, model, scaler, persona_by_cluster: dict) -> pd.DataFrame:
    _, scaled = preprocess(df, scaler)
    out = df[FEATURES].copy()
    out["Cluster"] = model.predict(scaled).astype(int)
    out["Persona"] = out["Cluster"].map(persona_by_cluster)
    out["Jarak_ke_Centroid"] = model.transform(scaled).min(axis=1).round(4)
    return out


def load_reference(model, scaler, base_dir: Path = BASE_DIR):
    """Sampel 3.000 pelanggan + label cluster + koordinat PCA 2D (untuk scatter latar)."""
    df = pd.read_csv(base_dir / "data" / "rfm_sample.csv")
    _, scaled = preprocess(df, scaler)
    pca = PCA(n_components=2, svd_solver="full").fit(scaled)
    pcs = pca.transform(scaled)
    ref = pd.DataFrame({"PC1": pcs[:, 0], "PC2": pcs[:, 1], "Cluster": model.predict(scaled)})
    centroids = pca.transform(model.cluster_centers_)
    return ref, pca, centroids
