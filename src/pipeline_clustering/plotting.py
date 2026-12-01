"""Figures: the operator dendrogram and a map of the clustered operators' incidents."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

from pipeline_clustering.config import CLUSTER, LATITUDE, LONGITUDE, OPERATOR, STYLE_PATH

DENDROGRAM_SIZE = (12.0, 5.5)  # inches
MAP_SIZE = (10.0, 6.0)  # inches
MARKERS = ("o", "s", "^", "D", "x", "v", "P", "*")
GREYS = ("0.0", "0.55", "0.3", "0.7", "0.0", "0.45", "0.2", "0.8")


def plot_dendrogram(tree: np.ndarray, n_clusters: int, path: Path) -> Path:
    """Draw the operator tree with the cut that gives the flat clusters.

    Args:
        tree: SciPy linkage matrix.
        n_clusters: Flat clusters.
        path: Output PNG.

    Returns:
        ``path``.
    """
    heights = np.sort(tree[:, 2])
    cut = (heights[-n_clusters] + heights[-n_clusters + 1]) / 2
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.style.context(STYLE_PATH):
        fig, ax = plt.subplots(figsize=DENDROGRAM_SIZE)
        dendrogram(tree, ax=ax, no_labels=True, link_color_func=lambda _: "black")
        ax.axhline(cut, color="0.5", linestyle="--", label=f"cut into {n_clusters} clusters")
        ax.set_xlabel("Operators")
        ax.set_ylabel("Ward linkage distance")
        ax.set_title("Operators clustered by their reported incidents, 2010-2025")
        ax.legend()
        fig.savefig(path, metadata={"Software": None})
        plt.close(fig)
    return path


def plot_incident_map(incidents: pd.DataFrame, operators: pd.DataFrame, path: Path) -> Path:
    """Draw the reported location of every incident of the clustered operators.

    Reports with a positive longitude, which lies outside the United States, are left out.

    Args:
        incidents: Incident rows.
        operators: Operator table with ``cluster_id``.
        path: Output PNG.

    Returns:
        ``path``.
    """
    located = incidents.merge(operators[[OPERATOR, CLUSTER]], on=OPERATOR)
    located = located[located[LONGITUDE] < 0]
    with plt.style.context(STYLE_PATH):
        fig, ax = plt.subplots(figsize=MAP_SIZE)
        for i, (cluster, part) in enumerate(located.groupby(CLUSTER)):
            ax.scatter(
                part[LONGITUDE],
                part[LATITUDE],
                s=14,
                marker=MARKERS[i % len(MARKERS)],
                color=GREYS[i % len(GREYS)],
                alpha=0.7,
                linewidths=0.6,
                label=f"cluster {cluster}",
            )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("Reported incident locations by operator cluster")
        ax.legend()
        fig.savefig(path, metadata={"Software": None})
        plt.close(fig)
    return path
