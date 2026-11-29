"""The package partitions segments exactly as the article's SciPy listing does."""

from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from pipeline_clustering.clustering import cluster_segments


def test_package_matches_the_article_listing(small_features):
    df = small_features.copy()
    # Article listing ("Hierarchical Clustering with SciPy"), minus the Spark I/O.
    features = [
        "avg_wall_loss_pct",
        "max_wall_loss_pct",
        "anomaly_count",
        "critical_anomaly_count",
        "avg_cp_potential_mv",
        "cp_std_mv",
        "avg_soil_resistivity_ohm_cm",
        "years_since_last_ili",
        "operating_pressure_mpa",
    ]
    X = df[features].fillna(df[features].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    Z = linkage(X_scaled, method="ward")
    cluster_labels = fcluster(Z, t=5, criterion="maxclust")

    result = cluster_segments(small_features)
    assert (result.linkage_matrix == Z).all()
    # Same partition; only the cluster numbering differs.
    assert adjusted_rand_score(cluster_labels, result.frame["cluster_id"]) == 1.0
