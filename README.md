# Clustering Academic Project

> **Data Science Masterclass — Project 12**

Unsupervised customer and learner segmentation comparing **K-Means** (Elbow inertia + Silhouette optimization), **Hierarchical Agglomerative Clustering** (Ward linkage dendrogram), and **DBSCAN** (k-distance density threshold & outlier detection).

## Dataset Overview
- **File:** `data/student_customer_segmentation.csv` (1,200 behavioral profiles, 7 columns)
- **Features:** `monthly_income_k`, `annual_spending_score`, `session_frequency_wk`, `avg_session_minutes`, `modules_completed`, `discount_sensitivity`

## Verified Clustering Evaluation

- **Optimal Silhouette Cluster Count:** `k = 4`
- **DBSCAN Selected `eps` (8-NN curve):** `0.505` (`4.42%` noise/outliers isolated)

| Algorithm | Clusters | Noise (%) | Silhouette Score | Calinski-Harabasz | Davies-Bouldin |
|---|---:|---:|---:|---:|---:|
| **KMeans (`k = 4`)** | 4 | 0.00% | **0.7072** | 4,693.12 | 0.4298 |
| Agglomerative Ward (`k = 4`) | 4 | 0.00% | 0.7064 | 4,638.19 | 0.4357 |
| DBSCAN (`eps = 0.505`) | 4 | 4.42% | 0.7345 | 6,589.03 | 0.3792 |

*(Note: DBSCAN metrics are computed over non-noise core/border points.)*

## Visualizations

![Elbow, Silhouette, and DBSCAN k-Distance](outputs/elbow_silhouette_analysis.png)
![Hierarchical Ward Dendrogram](outputs/hierarchical_dendrogram.png)
![PCA Clusters and Profile Heatmap](outputs/pca_clusters_and_profile_heatmap.png)

## Project Structure

```text
├── data/student_customer_segmentation.csv
├── notebooks/clustering_academic_project.ipynb
├── outputs/
│   ├── metrics.json
│   ├── clustering_comparison.csv
│   ├── kmeans_cluster_profiles.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
