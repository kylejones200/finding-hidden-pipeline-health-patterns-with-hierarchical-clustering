import numpy as np
from scipy.cluster.hierarchy import linkage

from pipeline_clustering.clustering import cluster_segments
from pipeline_clustering.plotting import (
    ABOVE_THRESHOLD_COLOR,
    color_links_by_cluster,
    plot_dendrogram,
    plot_spatial_clusters,
)


def test_links_inside_a_cluster_take_its_colour():
    points = np.array([[0.0], [0.1], [10.0], [10.1]])
    z = linkage(points, method="ward")
    colors = color_links_by_cluster(z, np.array([1, 1, 5, 5]))
    assert len(colors) == 4 + 3
    assert set(colors[4:6]) == {"#2ecc71", "#e74c3c"}  # the two within-cluster merges
    assert colors[6] == ABOVE_THRESHOLD_COLOR


def test_plots_write_files(small_features, tmp_path):
    result = cluster_segments(small_features)
    labels = result.frame["cluster_id"].to_numpy()
    dendro = plot_dendrogram(result.linkage_matrix, labels, tmp_path / "d.png")
    spatial = plot_spatial_clusters(result.frame, result.names, tmp_path / "s.png")
    assert dendro.stat().st_size > 0
    assert spatial.stat().st_size > 0
