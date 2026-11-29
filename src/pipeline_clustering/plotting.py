"""The article's two figures: the dendrogram and the cluster map (shared article style)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; the CLI never opens a window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

from pipeline_clustering.config import (  # noqa: E402
    ARTICLE_PROFILES,
    CHAINAGE_KM,
    CLUSTER_ID,
    MAX_WALL_LOSS,
)

STYLE_PATH = Path(__file__).with_name("article.mplstyle")
DENDROGRAM_SIZE_INCHES = (12.0, 6.0)  # figsize from the article's listing
SPATIAL_SIZE_INCHES = (12.0, 4.0)  # figsize from the article's listing
ABOVE_THRESHOLD_COLOR = "gray"
MARKER_SIZE_POINTS = 30
MARKER_ALPHA = 0.7
MARKER_EDGE_WIDTH_POINTS = 0.3
UNMATCHED_COLOR = "0.5"
TITLE_PAD_POINTS = 15
SPINE_OFFSET_POINTS = 5


def offset_spines(ax: plt.Axes) -> None:
    """Move the left and bottom spines outward, as the article's listings do.

    Args:
        ax: Axes to adjust.
    """
    for side in ("left", "bottom"):
        ax.spines[side].set_position(("outward", SPINE_OFFSET_POINTS))


def color_links_by_cluster(z: np.ndarray, cluster_ids: np.ndarray) -> list[str]:
    """Colour each dendrogram link by the cluster all its leaves share, else gray.

    Flat clusters cut from the tree are subtrees, so every link inside a cluster
    gets that cluster's map colour and the links joining clusters stay gray.

    Args:
        z: SciPy linkage matrix.
        cluster_ids: Cluster id per leaf (the article's numbering).

    Returns:
        Colour per node id (leaves first, then one per merge).
    """
    node_cluster = [int(k) for k in cluster_ids]
    for left, right in z[:, :2].astype(int):
        same = node_cluster[left] == node_cluster[right]
        node_cluster.append(node_cluster[left] if same else -1)
    return [cluster_color(k) if k > 0 else ABOVE_THRESHOLD_COLOR for k in node_cluster]


def cluster_color(cluster_id: int) -> str:
    """Return the article's colour for a cluster id.

    Args:
        cluster_id: Cluster id (the article's numbering).

    Returns:
        Hex colour, or a gray for clusters beyond the article's five.
    """
    if cluster_id <= len(ARTICLE_PROFILES):
        return ARTICLE_PROFILES[cluster_id - 1].color
    return UNMATCHED_COLOR


def plot_dendrogram(z: np.ndarray, cluster_ids: np.ndarray, path: Path) -> Path:
    """Draw the full dendrogram with each flat cluster in its map colour.

    Args:
        z: SciPy linkage matrix.
        cluster_ids: Cluster id per leaf (the article's numbering).
        path: Output image path; parent folders are created.

    Returns:
        The path written.
    """
    plt.style.use(STYLE_PATH)
    colors = color_links_by_cluster(z, np.asarray(cluster_ids))
    fig, ax = plt.subplots(figsize=DENDROGRAM_SIZE_INCHES)
    dendrogram(z, ax=ax, no_labels=True, link_color_func=colors.__getitem__)
    ax.set_xlabel("Segment Index (sorted by similarity)")
    ax.set_ylabel("Linkage Distance")
    ax.set_title("Pipeline Segment Hierarchical Clustering Dendrogram", pad=TITLE_PAD_POINTS)
    offset_spines(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_spatial_clusters(df: pd.DataFrame, names: dict[int, str], path: Path) -> Path:
    """Scatter max wall loss against chainage, one colour per cluster.

    Args:
        df: Clustered segment table.
        names: Cluster name per ``cluster_id``.
        path: Output image path; parent folders are created.

    Returns:
        The path written.
    """
    plt.style.use(STYLE_PATH)
    fig, ax = plt.subplots(figsize=SPATIAL_SIZE_INCHES)
    for cluster_id, name in names.items():
        members = df[df[CLUSTER_ID] == cluster_id]
        ax.scatter(
            members[CHAINAGE_KM],
            members[MAX_WALL_LOSS],
            c=cluster_color(cluster_id),
            label=f"C{cluster_id}: {name}",
            s=MARKER_SIZE_POINTS,
            alpha=MARKER_ALPHA,
            edgecolors="black",
            linewidth=MARKER_EDGE_WIDTH_POINTS,
        )
    ax.set_xlabel("Chainage (km)")
    ax.set_ylabel("Max Wall Loss (%)")
    ax.set_title("Pipeline Segment Clusters by Location and Wall Loss", pad=TITLE_PAD_POINTS)
    ax.legend(loc="upper left", ncol=len(names))
    offset_spines(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
