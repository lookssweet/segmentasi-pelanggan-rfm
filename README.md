# Segmentasi Pelanggan Ritel — RFM + K-Means (Kelompok 3, SI-5203)

Aplikasi: https://segmentasi-pelanggan-rfm-qomq274pirn35zl4nvdfep.streamlit.app/

Aplikasi Streamlit yang menerima nilai **Recency, Frequency, Monetary** pelanggan baru, lalu
menampilkan persona/segmen, jarak ke centroid, rekomendasi kampanye, dan posisi pelanggan
terhadap median tiap segmen. Dataset: Online Retail (UCI). Sampel model: 3.000 pelanggan, K=4.

## Alur inferensi (training-serving parity)
```
input R,F,M -> np.log1p -> scaler.transform -> model_kmeans.predict() -> persona_mapping.csv
```
Nama persona dibaca dari `data/persona_mapping.csv` berdasarkan cluster id hasil `predict()`,
tidak di-hardcode berdasarkan urutan.

## Struktur repo
```
app.py                  # UI Streamlit
inference.py            # pipeline inferensi + rekomendasi kampanye (tanpa dependensi UI)
charts.py               # grafik posisi pelanggan vs median segmen
models/model_kmeans.pkl # K-Means K=4 (Anggota 3)
models/scaler.pkl       # StandardScaler pada fitur ter-log (Anggota 2)
data/persona_mapping.csv, cluster_profile.csv, rfm_sample.csv   # Anggota 4 & 2
notebook_kelompok3.ipynb  # (tambahkan: notebook gabungan kelompok)
requirements.txt
```

## Menjalankan
Disarankan Python 3.12 (scikit-learn 1.6.1 belum punya paket siap pakai untuk Python 3.14).
```
pip install -r requirements.txt
streamlit run app.py
```
Versi `scikit-learn==1.6.1` harus sama dengan versi saat model dilatih, supaya file `.pkl`
dapat dimuat tanpa peringatan/ketidakcocokan.

## Persona
| Cluster | Persona | % Pelanggan | % Omzet |
|---|---|---|---|
| 0 | Pelanggan Terbaik (Champions) | 16,9 | 66,5 |
| 1 | Pelanggan Baru / Belanja Kecil (Promising / Low-Spend) | 19,3 | 5,0 |
| 2 | Pelanggan Setia Mulai Menurun (At-Risk Loyal) | 26,8 | 22,4 |
| 3 | Pelanggan Tidak Aktif (Hibernating / Lost) | 37,0 | 6,1 |

Target metrik kampanye bersifat kualitatif (asumsi perencanaan), bukan hasil prediksi model.
