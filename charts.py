"""Grafik posisi pelanggan vs median tiap cluster (matplotlib)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from inference import COLORS, short_name  # noqa: E402

PANELS = [
    ("Median_Recency", "Recency (hari sejak belanja terakhir)", "Recency"),
    ("Median_Frequency", "Frequency (jumlah transaksi)", "Frequency"),
    ("Median_Monetary", "Monetary (total belanja, £)", "Monetary"),
]


def position_chart(raw, profile, assigned_cluster: int):
    """Tiga panel (R, F, M): median 4 cluster (bar) + nilai pelanggan (garis putus-putus)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    clusters = list(profile.index)
    labels = [short_name(profile.loc[c, "Persona"]) for c in clusters]

    for ax, (col, title, key) in zip(axes, PANELS):
        vals = [profile.loc[c, col] for c in clusters]
        colors = [
            COLORS.get(lbl, "#888888") if c == assigned_cluster else "#d3d6db"
            for c, lbl in zip(clusters, labels)
        ]
        ax.barh(labels, vals, color=colors, height=0.6)
        for y, v in enumerate(vals):
            ax.text(v, y, f" {v:,.0f}", va="center", fontsize=8, color="#444")
        cust = float(raw[key])
        ax.axvline(cust, color="#c0392b", linestyle="--", linewidth=1.6)
        ax.set_xscale("symlog", linthresh=1)  # aman untuk nilai 0 dan rentang lebar
        ax.set_title(title, fontsize=9)
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(left=0, right=max(max(vals), cust) * 3)
        ax.set_xlabel(f"--- Pelanggan ini: {cust:,.0f}", fontsize=8, color="#c0392b")
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.tight_layout()
    return fig


def pca_chart(ref, pca, centroids, persona_by_cluster, customer_scaled, assigned_cluster: int):
    """Scatter PCA 2D: 3.000 pelanggan training, centroid, dan posisi pelanggan input (bintang)."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for cid, grp in ref.groupby("Cluster"):
        name = short_name(persona_by_cluster[cid])
        ax.scatter(grp["PC1"], grp["PC2"], s=9, alpha=0.45, color=COLORS.get(name, "#888"), label=name, linewidths=0)
    ax.scatter(centroids[:, 0], centroids[:, 1], s=90, marker="X", color="black", label="Centroid", zorder=3)
    p = pca.transform(customer_scaled.to_frame().T.to_numpy())[0]
    ax.scatter([p[0]], [p[1]], s=260, marker="*", color="#c0392b", edgecolor="white", linewidths=1.2,
               label="Pelanggan ini", zorder=4)
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)", fontsize=9)
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)", fontsize=9)
    ax.set_title(f"Posisi pelanggan pada ruang PCA 2D (total varians {ev.sum()*100:.1f}%)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, markerscale=1.5, frameon=False, loc="best")
    fig.tight_layout()
    return fig
