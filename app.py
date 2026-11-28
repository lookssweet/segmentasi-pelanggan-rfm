"""Streamlit: Segmentasi Pelanggan Ritel (RFM + K-Means) — Kelompok 3, SI-5203."""
import io

import pandas as pd
import streamlit as st

from charts import pca_chart, position_chart
from inference import (
    COLORS, FEATURES, RECOMMENDATIONS, load_artifacts, load_reference, predict_batch, predict_one, short_name,
)

st.set_page_config(page_title="Segmentasi Pelanggan RFM", page_icon="🛍️", layout="wide")

# Rentang data training: 2010-12-01 s.d. 2011-12-09 (~373 hari).
MAX_RECENCY_TRAIN = 374
NEAR_BORDER_GAP = 0.3  # selisih jarak (ruang ter-scale) di bawah ini = dekat batas segmen


@st.cache_resource
def get_artifacts():
    return load_artifacts()


try:
    model, scaler, persona_by_cluster, profile = get_artifacts()
except Exception as e:  # file hilang / versi sklearn tidak cocok
    st.error(f"Gagal memuat model/scaler/CSV: {e}")
    st.stop()

@st.cache_resource
def get_reference():
    return load_reference(model, scaler)


# ---------------------------------------------------------------- Sidebar (input)
DEFAULTS = {"recency": 30, "frequency": 3, "monetary": 800.0}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def load_example(cluster_id: int):
    row = profile.loc[cluster_id]
    st.session_state.recency = int(row["Median_Recency"])
    st.session_state.frequency = int(row["Median_Frequency"])
    st.session_state.monetary = float(round(row["Median_Monetary"], 2))


with st.sidebar:
    st.header("Input pelanggan")
    st.number_input("Recency (hari sejak transaksi terakhir)", min_value=0, step=1, key="recency")
    st.number_input("Frequency (jumlah transaksi)", min_value=0, step=1, key="frequency")
    st.number_input("Monetary (total belanja, £)", min_value=0.0, step=50.0, format="%.2f", key="monetary")

    st.caption("Isi cepat dengan median tiap segmen:")
    for cid in profile.index:
        st.button(
            short_name(persona_by_cluster[cid]), key=f"ex{cid}",
            on_click=load_example, args=(cid,), use_container_width=True,
        )

st.title("🛍️ Segmentasi Pelanggan Ritel")
st.caption("Analisis RFM + K-Means (K=4) · Online Retail Dataset · Kelompok 3 · SI-5203")

tab_pred, tab_seg, tab_batch, tab_arch = st.tabs(
    ["Prediksi Pelanggan", "Profil Segmen", "Prediksi Batch (CSV)", "Alur Pipeline"]
)

# ---------------------------------------------------------------- Tab 1: prediksi
with tab_pred:
    r, f, m = st.session_state.recency, st.session_state.frequency, st.session_state.monetary
    res = predict_one(r, f, m, model, scaler)
    cid = res["cluster"]
    persona = persona_by_cluster[cid]  # dari persona_mapping.csv, bukan urutan hardcode
    key = short_name(persona)
    color = COLORS.get(key, "#444")
    rec = RECOMMENDATIONS.get(key)
    prow = profile.loc[cid]

    left, right = st.columns([1, 1.4])
    with left:
        st.markdown(
            f"""<div style="border-left:6px solid {color};padding:14px 18px;border-radius:6px;
            background:rgba(128,128,128,0.08)">
            <div style="font-size:0.85rem;opacity:.7">Segmen pelanggan (Cluster {cid})</div>
            <div style="font-size:1.5rem;font-weight:700;color:{color}">{persona}</div></div>""",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        c1.metric("Porsi pelanggan", f"{prow['Pct_Pelanggan']:.1f}%")
        c2.metric("Kontribusi omzet", f"{prow['Pct_Omzet']:.1f}%")

        order = res["distances"].argsort()
        d1, d2 = res["distances"][order[0]], res["distances"][order[1]]
        st.metric("Jarak ke centroid segmen ini", f"{d1:.3f}", help="Jarak Euclidean pada ruang ter-log dan ter-scale.")
        if d2 - d1 < NEAR_BORDER_GAP:
            st.info(
                f"Pelanggan ini dekat batas segmen: hanya selisih {d2 - d1:.2f} dari centroid "
                f"{short_name(persona_by_cluster[int(order[1])])}. Heuristik sederhana, bukan probabilitas."
            )
        if r > MAX_RECENCY_TRAIN:
            st.warning(f"Recency {r} hari melebihi rentang data training (~{MAX_RECENCY_TRAIN} hari); hasil kurang andal.")
        if f == 0 or m == 0:
            st.warning("Frequency atau Monetary bernilai 0: pelanggan nyata minimal punya 1 transaksi. Hasil hanya ilustrasi.")

    with right:
        st.subheader("Rekomendasi kampanye")
        if rec:
            with st.container(border=True):
                st.markdown(f"**Jenis promo**  \n{rec['promo']}")
                st.markdown(f"**Kanal**  \n{rec['kanal']}")
                st.markdown(f"**Target metrik**  \n{rec['metrik']}")
            st.caption("Target metrik bersifat kualitatif dan merupakan asumsi perencanaan, bukan hasil prediksi model.")
        else:
            st.warning("Rekomendasi untuk persona ini belum didefinisikan.")

    st.subheader("Posisi pelanggan vs median tiap segmen")
    st.pyplot(position_chart(res["raw"], profile, cid), clear_figure=True)
    st.caption("Skala simetris-log agar nilai kecil dan besar sama-sama terbaca. Bar berwarna = segmen hasil prediksi; garis merah = pelanggan ini.")

    st.subheader("Posisi pelanggan pada peta segmen (PCA 2D)")
    try:
        ref, pca, centroids = get_reference()
        st.pyplot(pca_chart(ref, pca, centroids, persona_by_cluster, res["scaled"], cid), clear_figure=True)
        st.caption("Tiap titik = satu pelanggan dari 3.000 sampel training. PCA hanya untuk visualisasi; prediksi tetap dari K-Means pada 3 fitur ter-scale.")
    except FileNotFoundError:
        st.caption("Tambahkan data/rfm_sample.csv untuk menampilkan peta PCA.")

    with st.expander("Lihat langkah praproses (training-serving parity)"):
        steps = pd.DataFrame(
            {"Input mentah": res["raw"], "np.log1p": res["log"], "scaler.transform": res["scaled"]}
        ).T
        st.dataframe(steps.style.format("{:.4f}"), use_container_width=True)
        dist = pd.DataFrame(
            {
                "Cluster": profile.index,
                "Persona": [persona_by_cluster[c] for c in profile.index],
                "Jarak ke centroid": res["distances"],
            }
        ).sort_values("Jarak ke centroid")
        st.dataframe(dist.style.format({"Jarak ke centroid": "{:.4f}"}), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- Tab 2: profil segmen
with tab_seg:
    st.subheader("Profil 4 persona pelanggan")
    show = profile.rename(
        columns={
            "Jumlah_Pelanggan": "Jumlah pelanggan", "Median_Recency": "Median Recency (hari)",
            "Median_Frequency": "Median Frequency", "Median_Monetary": "Median Monetary (£)",
            "Total_Monetary": "Total Monetary (£)", "Pct_Pelanggan": "% Pelanggan", "Pct_Omzet": "% Omzet",
        }
    )
    st.dataframe(
        show.style.format(
            {"Median Monetary (£)": "{:,.2f}", "Total Monetary (£)": "{:,.0f}", "% Pelanggan": "{:.1f}", "% Omzet": "{:.1f}"}
        ),
        use_container_width=True,
    )
    st.markdown(
        f"**Insight utama:** {profile.loc[0, 'Pct_Pelanggan']:.1f}% pelanggan (Champions) menyumbang "
        f"{profile.loc[0, 'Pct_Omzet']:.1f}% omzet, sehingga mempertahankan segmen ini adalah prioritas."
        if 0 in profile.index else ""
    )
    cmp_df = profile[["Pct_Pelanggan", "Pct_Omzet"]].rename(columns={"Pct_Pelanggan": "% Pelanggan", "Pct_Omzet": "% Omzet"})
    cmp_df.index = [short_name(persona_by_cluster[c]) for c in cmp_df.index]
    st.bar_chart(cmp_df)

    st.subheader("Rekomendasi per persona")
    for c in profile.index:
        k = short_name(persona_by_cluster[c])
        with st.expander(persona_by_cluster[c]):
            rr = RECOMMENDATIONS.get(k, {})
            st.markdown(f"**Jenis promo:** {rr.get('promo', '-')}")
            st.markdown(f"**Kanal:** {rr.get('kanal', '-')}")
            st.markdown(f"**Target metrik:** {rr.get('metrik', '-')}")

# ---------------------------------------------------------------- Tab 3: batch
with tab_batch:
    st.subheader("Prediksi banyak pelanggan sekaligus")
    st.write(f"Unggah CSV dengan kolom: `{', '.join(FEATURES)}` (nilai mentah, belum di-log).")
    template = pd.DataFrame([[8, 10, 3740.07], [172, 1, 302.46]], columns=FEATURES)
    st.download_button("Unduh template CSV", template.to_csv(index=False), "template_rfm.csv", "text/csv")
    up = st.file_uploader("File CSV", type="csv")
    if up is not None:
        try:
            df_in = pd.read_csv(up)
            missing = [c for c in FEATURES if c not in df_in.columns]
            if missing:
                st.error(f"Kolom tidak ditemukan: {missing}")
            else:
                df_in = df_in[FEATURES].apply(pd.to_numeric, errors="coerce")
                bad = df_in.isna().any(axis=1) | (df_in < 0).any(axis=1)
                if bad.any():
                    st.warning(f"{int(bad.sum())} baris dibuang (kosong/non-numerik/negatif).")
                df_in = df_in[~bad]
                out = predict_batch(df_in, model, scaler, persona_by_cluster)
                st.dataframe(out, use_container_width=True)
                st.bar_chart(out["Persona"].map(short_name).value_counts())
                buf = io.StringIO()
                out.to_csv(buf, index=False)
                st.download_button("Unduh hasil", buf.getvalue(), "hasil_segmentasi.csv", "text/csv")
        except Exception as e:
            st.error(f"Gagal memproses file: {e}")

# ---------------------------------------------------------------- Tab 4: arsitektur
with tab_arch:
    st.subheader("Alur inferensi & arsitektur sistem")
    st.graphviz_chart(
        """
        digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2f7", fontname="Helvetica"];
          T [label="Data transaksi\\n(Online Retail)"];
          B [label="Batch RFM pipeline\\nclean → RFM → log1p → scaler.pkl"];
          M [label="model_kmeans.pkl\\n(K-Means, K=4)"];
          A [label="Aplikasi Streamlit\\n(input R,F,M → persona)"];
          C [label="Sistem CRM / Kampanye"];
          T -> B -> M -> A -> C; }
        """
    )
    st.code(
        "input_raw    = np.array([[recency, frequency, monetary]])\n"
        "input_log    = np.log1p(input_raw)\n"
        "input_scaled = scaler.transform(input_log)\n"
        "cluster_id   = model_kmeans.predict(input_scaled)[0]\n"
        "persona      = persona_mapping[cluster_id]   # dibaca dari CSV, bukan hardcode",
        language="python",
    )
