"""Clustering Academic Project: K-Means, Hierarchical Agglomerative, and DBSCAN Segmentation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid", palette="deep")


def clustering_metrics(X_scaled: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    mask = labels != -1
    unique_clusters = set(labels[mask])
    if len(unique_clusters) < 2 or mask.sum() < 10:
        return {"n_clusters": len(unique_clusters), "noise_pct": round(float((labels == -1).mean() * 100), 2), "silhouette": None, "calinski_harabasz": None, "davies_bouldin": None}
    return {
        "n_clusters": len(unique_clusters),
        "noise_pct": round(float((labels == -1).mean() * 100), 2),
        "silhouette": round(float(silhouette_score(X_scaled[mask], labels[mask])), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled[mask], labels[mask])), 2),
        "davies_bouldin": round(float(davies_bouldin_score(X_scaled[mask], labels[mask])), 4),
    }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "student_customer_segmentation.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = [c for c in df.columns if c != "profile_id"]
    X_scaled = StandardScaler().fit_transform(df[feature_cols])

    # 1. Elbow + Silhouette sweep for KMeans
    k_values = list(range(2, 10))
    inertias, silhouettes = [], []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        lbls = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled, lbls)))

    best_k = k_values[int(np.argmax(silhouettes))]
    kmeans_best = KMeans(n_clusters=best_k, n_init=25, random_state=42)
    km_labels = kmeans_best.fit_predict(X_scaled)

    # 2. Hierarchical Agglomerative Clustering (Ward)
    agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled)

    # 3. DBSCAN with k-distance eps search
    nn = NearestNeighbors(n_neighbors=8).fit(X_scaled)
    distances, _ = nn.kneighbors(X_scaled)
    k_dists = np.sort(distances[:, -1])
    candidate_eps = [round(float(np.quantile(k_dists, q)), 3) for q in [0.85, 0.90, 0.94, 0.96]]
    best_db_labels = None
    best_db_eps = candidate_eps[0]
    best_db_sil = -1.0
    for eps in candidate_eps:
        db_lbls = DBSCAN(eps=eps, min_samples=8).fit_predict(X_scaled)
        m = clustering_metrics(X_scaled, db_lbls)
        if m["silhouette"] is not None and m["n_clusters"] >= 3 and m["silhouette"] > best_db_sil:
            best_db_sil = m["silhouette"]
            best_db_labels = db_lbls
            best_db_eps = eps
    if best_db_labels is None:
        best_db_labels = DBSCAN(eps=candidate_eps[-1], min_samples=8).fit_predict(X_scaled)
        best_db_eps = candidate_eps[-1]

    comparison = [
        {"algorithm": f"KMeans (k={best_k})", **clustering_metrics(X_scaled, km_labels)},
        {"algorithm": f"Agglomerative Ward (k={best_k})", **clustering_metrics(X_scaled, agg_labels)},
        {"algorithm": f"DBSCAN (eps={best_db_eps})", **clustering_metrics(X_scaled, best_db_labels)},
    ]
    comp_df = pd.DataFrame(comparison)
    comp_df.to_csv(out_dir / "clustering_comparison.csv", index=False)

    # Cluster Profiles (KMeans)
    profiled = df.assign(cluster=km_labels)
    cluster_profiles = profiled.groupby("cluster")[feature_cols].mean().round(2)
    cluster_profiles.to_csv(out_dir / "kmeans_cluster_profiles.csv")

    # Plot 1: Elbow & Silhouette Curves + DBSCAN k-Distance Graph
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(k_values, inertias, marker="o", linewidth=2)
    axes[0].set_title("K-Means Elbow Curve (Inertia)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Within-Cluster SSE")

    axes[1].plot(k_values, silhouettes, marker="s", color="#2ca02c", linewidth=2)
    axes[1].axvline(best_k, color="red", linestyle="--", label=f"Best k = {best_k}")
    axes[1].set_title("Silhouette Score vs. k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()

    axes[2].plot(k_dists, color="#9467bd", linewidth=1.8)
    axes[2].axhline(best_db_eps, color="red", linestyle="--", label=f"Selected eps = {best_db_eps}")
    axes[2].set_title("DBSCAN 8-NN Sorted Distance Curve")
    axes[2].set_xlabel("Sorted Sample Index")
    axes[2].set_ylabel("8th Nearest Neighbor Distance")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "elbow_silhouette_analysis.png", dpi=150)
    plt.close(fig)

    # Plot 2: Hierarchical Ward Dendrogram (sample of 150 for clarity)
    sample_idx = np.random.default_rng(42).choice(len(X_scaled), size=150, replace=False)
    Z = linkage(X_scaled[sample_idx], method="ward")
    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(Z, truncate_mode="lastp", p=24, leaf_rotation=45, leaf_font_size=9, ax=ax)
    ax.set_title("Hierarchical Clustering Dendrogram (Ward Linkage, Truncated)")
    ax.set_xlabel("Cluster Size / Sample Index")
    ax.set_ylabel("Ward Distance")
    fig.tight_layout()
    fig.savefig(out_dir / "hierarchical_dendrogram.png", dpi=150)
    plt.close(fig)

    # Plot 3: PCA 2D Cluster Projection & Normalized Cluster Profile Heatmap
    pca_2d = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    scatter = axes[0].scatter(pca_2d[:, 0], pca_2d[:, 1], c=km_labels, cmap="tab10", alpha=0.7, s=24)
    axes[0].set_title(f"PCA 2D Projection of K-Means Clusters (k={best_k})")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    fig.colorbar(scatter, ax=axes[0], label="Cluster")

    norm_profiles = (cluster_profiles - cluster_profiles.mean()) / cluster_profiles.std()
    sns.heatmap(norm_profiles, annot=cluster_profiles.values, fmt=".1f", cmap="RdYlGn", ax=axes[1])
    axes[1].set_title("K-Means Cluster Feature Profiles (Mean Values)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_dir / "pca_clusters_and_profile_heatmap.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "optimal_k_silhouette": int(best_k),
        "dbscan_eps": best_db_eps,
        "algorithms": comparison,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Comparison:")
    print(comp_df.to_string(index=False))
    return results


if __name__ == "__main__":
    run_pipeline()
