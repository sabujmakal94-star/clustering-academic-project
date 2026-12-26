from pathlib import Path
from src.train import run_pipeline


def test_clustering_academic_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    algos = {a["algorithm"].split(" ")[0]: a for a in results["algorithms"]}
    assert results["optimal_k_silhouette"] == 4
    assert algos["KMeans"]["silhouette"] >= 0.45

    for fname in [
        "metrics.json",
        "clustering_comparison.csv",
        "kmeans_cluster_profiles.csv",
        "elbow_silhouette_analysis.png",
        "hierarchical_dendrogram.png",
        "pca_clusters_and_profile_heatmap.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
