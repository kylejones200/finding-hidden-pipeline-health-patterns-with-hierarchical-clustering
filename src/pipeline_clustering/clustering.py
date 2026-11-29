"""Hierarchical clustering, cluster profiles, locations, and migration over time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler

from pipeline_clustering.config import (
    ARTICLE_PROFILES,
    AVG_CP,
    AVG_WALL_LOSS,
    CHAINAGE_KM,
    CLUSTER_FEATURES,
    CLUSTER_ID,
    CLUSTERING_DATE,
    SEGMENT_ID,
    ClusterConfig,
)

SEGMENT_COUNT = "segment_count"
PREVIOUS_CLUSTER = "prev_cluster"
CURRENT_CLUSTER = "curr_cluster"
WALL_LOSS_INCREASE = "wall_loss_increase"
UNMATCHED_NAME = "Unmatched"


@dataclass(frozen=True)
class ClusteringResult:
    """Output of :func:`cluster_segments`.

    Attributes:
        frame: Input features with ``cluster_id`` in the article's numbering.
        linkage_matrix: SciPy linkage matrix ``Z``.
        names: Cluster name per ``cluster_id``.
    """

    frame: pd.DataFrame
    linkage_matrix: np.ndarray
    names: dict[int, str]


def scale_features(df: pd.DataFrame, features: tuple[str, ...] = CLUSTER_FEATURES) -> np.ndarray:
    """Fill gaps with each column's median, then standardise (the article's ``X_scaled``).

    Args:
        df: Segment feature table.
        features: Columns to cluster on.

    Returns:
        Standardised feature matrix, one row per segment.
    """
    x = df[list(features)].fillna(df[list(features)].median())
    return StandardScaler().fit_transform(x)


def cut_dendrogram(z: np.ndarray, n_clusters: int) -> np.ndarray:
    """Cut a linkage tree into at most ``n_clusters`` flat clusters (ids start at 1).

    Args:
        z: SciPy linkage matrix.
        n_clusters: Number of clusters (``fcluster`` ``maxclust``).

    Returns:
        Cluster id per segment, as ``fcluster`` numbers them.
    """
    return fcluster(z, t=n_clusters, criterion="maxclust")


def match_article_profiles(df: pd.DataFrame, labels: np.ndarray) -> dict[int, int]:
    """Renumber clusters so each matches the nearest of the article's named profiles.

    ``fcluster`` numbers clusters by tree order, which carries no meaning. The
    article reads clusters by profile (mean wall loss and CP), so each cluster is
    paired one-to-one with the closest article profile, distances scaled by the
    spread of the article's values. Clusters left over (when there are more
    clusters than profiles) get ids after the article's.

    Args:
        df: Segment feature table.
        labels: ``fcluster`` id per segment.

    Returns:
        Mapping from ``fcluster`` id to the article's cluster id (1-based).
    """
    means = df.groupby(labels)[[AVG_WALL_LOSS, AVG_CP]].mean()
    reference = np.array([[p.wall_loss_pct, p.cp_potential_mv] for p in ARTICLE_PROFILES])
    spread = reference.std(axis=0)
    cost = np.linalg.norm((means.to_numpy()[:, None, :] - reference[None, :, :]) / spread, axis=2)
    rows, cols = linear_sum_assignment(cost)
    mapping = {int(means.index[r]): int(c) + 1 for r, c in zip(rows, cols, strict=True)}
    extra = [int(k) for k in means.index if int(k) not in mapping]
    for offset, raw in enumerate(extra, start=len(ARTICLE_PROFILES) + 1):
        mapping[raw] = offset
    return mapping


def name_clusters(cluster_ids) -> dict[int, str]:
    """Return the article's name for each cluster id.

    Args:
        cluster_ids: Cluster ids in the article's numbering.

    Returns:
        Name per id; ids beyond the article's five are "Unmatched".
    """
    return {
        int(k): ARTICLE_PROFILES[k - 1].name if k <= len(ARTICLE_PROFILES) else UNMATCHED_NAME
        for k in sorted(set(cluster_ids))
    }


def cluster_segments(df: pd.DataFrame, config: ClusterConfig | None = None) -> ClusteringResult:
    """Scale features, build the Ward tree, cut it, and number clusters as the article does.

    Args:
        df: Segment feature table from :func:`build_segment_features`.
        config: Clustering settings; defaults to :class:`ClusterConfig`.

    Returns:
        Features with ``cluster_id``, the linkage matrix, and cluster names.
    """
    config = config or ClusterConfig()
    z = linkage(scale_features(df), method=config.linkage_method)
    labels = cut_dendrogram(z, config.n_clusters)
    mapping = match_article_profiles(df, labels)
    frame = df.assign(**{CLUSTER_ID: [mapping[int(k)] for k in labels]})
    return ClusteringResult(frame=frame, linkage_matrix=z, names=name_clusters(frame[CLUSTER_ID]))


def profile_clusters(
    df: pd.DataFrame, features: tuple[str, ...] = CLUSTER_FEATURES
) -> pd.DataFrame:
    """Mean of each feature per cluster plus the segment count (the article's profile table).

    Args:
        df: Clustered segment table.
        features: Columns to average.

    Returns:
        One row per ``cluster_id``.
    """
    profiles = df.groupby(CLUSTER_ID)[list(features)].mean()
    profiles[SEGMENT_COUNT] = df.groupby(CLUSTER_ID).size()
    return profiles


def tabulate_cluster_locations(df: pd.DataFrame, bin_km: float) -> pd.DataFrame:
    """Count segments of each cluster per chainage bin.

    Args:
        df: Clustered segment table.
        bin_km: Bin width (km).

    Returns:
        Rows are bin start (km), columns are cluster ids.
    """
    bins = (df[CHAINAGE_KM] // bin_km * bin_km).astype(int).rename("km_from")
    return pd.crosstab(bins, df[CLUSTER_ID])


def share_in_range(
    df: pd.DataFrame, cluster_id: int, start_km: float, end_km: float
) -> tuple[float, float]:
    """Measure how concentrated a cluster is in a stretch of pipeline.

    Args:
        df: Clustered segment table.
        cluster_id: Cluster to measure.
        start_km: Stretch start (km, inclusive).
        end_km: Stretch end (km, exclusive).

    Returns:
        (share of the cluster's segments inside the stretch,
        share of the stretch's segments in the cluster).
    """
    inside = (df[CHAINAGE_KM] >= start_km) & (df[CHAINAGE_KM] < end_km)
    member = df[CLUSTER_ID] == cluster_id
    return float((inside & member).sum() / member.sum()), float(
        (inside & member).sum() / inside.sum()
    )


def build_cluster_history(snapshots: dict[pd.Timestamp, pd.DataFrame]) -> pd.DataFrame:
    """Stack clustering runs into the article's ``gold.segment_cluster_history`` table.

    Args:
        snapshots: Clustered segment table per clustering date.

    Returns:
        Rows of ``segment_id, cluster_id, clustering_date, avg_wall_loss_pct,
        avg_cp_potential_mv``.
    """
    columns = [SEGMENT_ID, CLUSTER_ID, AVG_WALL_LOSS, AVG_CP]
    frames = [df[columns].assign(**{CLUSTERING_DATE: date}) for date, df in snapshots.items()]
    return pd.concat(frames, ignore_index=True)[
        [SEGMENT_ID, CLUSTER_ID, CLUSTERING_DATE, AVG_WALL_LOSS, AVG_CP]
    ]


def find_high_risk_transitions(
    history: pd.DataFrame, current_date: pd.Timestamp, config: ClusterConfig | None = None
) -> pd.DataFrame:
    """Segments that moved from Healthy to High Risk or Critical in one year.

    Pandas form of the article's "Flagging High-Risk Transitions" query.

    Args:
        history: Output of :func:`build_cluster_history`.
        current_date: The latest clustering date (the article's ``CURRENT_DATE()``).
        config: Lookback and cluster ids; defaults to :class:`ClusterConfig`.

    Returns:
        ``segment_id, prev_cluster, curr_cluster, wall_loss_increase`` sorted by
        wall loss increase, largest first.
    """
    config = config or ClusterConfig()
    previous_date = current_date - pd.Timedelta(days=config.transition_lookback_days)
    curr = history[history[CLUSTERING_DATE] == current_date]
    prev = history[history[CLUSTERING_DATE] == previous_date]
    joined = curr.merge(prev, on=SEGMENT_ID, suffixes=("_curr", "_prev"))
    transitions = pd.DataFrame(
        {
            SEGMENT_ID: joined[SEGMENT_ID],
            PREVIOUS_CLUSTER: joined[f"{CLUSTER_ID}_prev"],
            CURRENT_CLUSTER: joined[f"{CLUSTER_ID}_curr"],
            WALL_LOSS_INCREASE: joined[f"{AVG_WALL_LOSS}_curr"] - joined[f"{AVG_WALL_LOSS}_prev"],
        }
    )
    flagged = transitions[
        transitions[PREVIOUS_CLUSTER].isin(config.transition_from)
        & transitions[CURRENT_CLUSTER].isin(config.transition_to)
    ]
    return flagged.sort_values(WALL_LOSS_INCREASE, ascending=False).reset_index(drop=True)
