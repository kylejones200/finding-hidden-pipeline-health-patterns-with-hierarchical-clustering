"""Ward clustering of operators and three checks on whether the clusters mean anything."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from pipeline_clustering.config import (
    CAUSE_SHARES,
    CLUSTER,
    FEATURES,
    INCIDENTS,
    OPERATOR,
    YEAR,
    ClusterConfig,
)
from pipeline_clustering.phmsa import build_operator_features

INTERVAL_QUANTILES = (0.05, 0.5, 0.95)


def scale_features(operators: pd.DataFrame) -> np.ndarray:
    """Fill gaps with column medians and standardise the features.

    Args:
        operators: Operator table.

    Returns:
        Feature matrix, one row per operator.
    """
    x = operators[list(FEATURES)]
    return StandardScaler().fit_transform(x.fillna(x.median()))


def cluster_matrix(x: np.ndarray, n_clusters: int, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Build the linkage tree and cut it into flat clusters.

    Args:
        x: Standardised features.
        n_clusters: Clusters to cut.
        method: SciPy linkage method.

    Returns:
        ``(linkage matrix, cluster ids starting at 1)``.
    """
    tree = linkage(x, method=method)
    return tree, fcluster(tree, t=n_clusters, criterion="maxclust")


def profile_clusters(operators: pd.DataFrame) -> pd.DataFrame:
    """Return mean features, operators and reports per cluster.

    Args:
        operators: Operator table with ``cluster_id``.

    Returns:
        One row per cluster.
    """
    grouped = operators.groupby(CLUSTER)
    profiles = grouped[list(FEATURES)].mean()
    profiles.insert(0, "reports", grouped[INCIDENTS].sum())
    profiles.insert(0, "operators", grouped.size())
    return profiles


def describe_cluster(profile: pd.Series, overall: pd.Series) -> str:
    """Describe a cluster by the cause share furthest above the all-operator mean.

    Args:
        profile: Feature means of one cluster.
        overall: Feature means of all operators.

    Returns:
        Text such as ``corrosion 78% (all operators 20%)``.
    """
    lift = (profile[list(CAUSE_SHARES)] - overall[list(CAUSE_SHARES)]).astype(float)
    name = lift.idxmax()
    label = name.removeprefix("share_").replace("_", " ")
    return f"{label} {profile[name]:.0%} (all operators {overall[name]:.0%})"


def measure_silhouettes(x: np.ndarray, config: ClusterConfig) -> pd.Series:
    """Return the silhouette for each candidate number of clusters.

    Args:
        x: Standardised features.
        config: Candidates and linkage.

    Returns:
        Silhouette by cluster count.
    """
    values = {
        k: silhouette_score(x, cluster_matrix(x, k, config.linkage_method)[1])
        for k in config.candidate_clusters
    }
    return pd.Series(values)


def simulate_null_silhouettes(x: np.ndarray, config: ClusterConfig) -> np.ndarray:
    """Return silhouettes after shuffling every feature column independently.

    Shuffling keeps each feature's distribution and removes any grouping of operators.

    Args:
        x: Standardised features.
        config: Cluster count, resamples and seed.

    Returns:
        5%, 50% and 95% quantiles.
    """
    rng = np.random.default_rng(config.seed)
    values = []
    for _ in range(config.resamples):
        shuffled = np.column_stack([rng.permutation(column) for column in x.T])
        labels = cluster_matrix(shuffled, config.n_clusters, config.linkage_method)[1]
        values.append(silhouette_score(shuffled, labels))
    return np.quantile(values, INTERVAL_QUANTILES)


def measure_stability(
    incidents: pd.DataFrame, labels: pd.Series, config: ClusterConfig
) -> np.ndarray:
    """Recluster after resampling each operator's own reports and compare the labels.

    Args:
        incidents: Incident rows with flags.
        labels: Cluster id by operator id.
        config: Settings.

    Returns:
        5%, 50% and 95% quantiles of the adjusted Rand index (1 = same clusters, 0 = chance).
    """
    rng = np.random.default_rng(config.seed)
    kept = incidents[incidents[OPERATOR].isin(labels.index)].sort_values(OPERATOR, kind="stable")
    starts = kept.groupby(OPERATOR).indices
    values = []
    for _ in range(config.resamples):
        rows = np.concatenate([rng.choice(index, len(index)) for index in starts.values()])
        operators = build_operator_features(kept.iloc[rows], 1)
        x = scale_features(operators)
        again = cluster_matrix(x, config.n_clusters, config.linkage_method)[1]
        values.append(adjusted_rand_score(labels.loc[operators[OPERATOR]], again))
    return np.quantile(values, INTERVAL_QUANTILES)


def check_against_later_reports(
    incidents: pd.DataFrame, config: ClusterConfig
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Predict each operator's later cause mix from its earlier reports.

    Clusters are built from reports up to ``last_past_year``. The later cause shares are
    then predicted by the mean mix of the operator's cluster, by the operator's own earlier
    mix, and by the mix of all operators. The error is the total variation distance between
    predicted and later shares (0 = same mix, 1 = disjoint).

    Args:
        incidents: Incident rows with flags.
        config: Periods and cluster settings.

    Returns:
        Operators compared, and the mean error of each predictor.
    """
    past_rows = incidents[incidents[YEAR] <= config.last_past_year]
    later_rows = incidents[incidents[YEAR] > config.last_past_year]
    past = build_operator_features(past_rows, config.min_period_incidents).set_index(OPERATOR)
    later = build_operator_features(later_rows, config.min_period_incidents).set_index(OPERATOR)
    past[CLUSTER] = cluster_matrix(scale_features(past), config.n_clusters, config.linkage_method)[
        1
    ]
    shares = list(CAUSE_SHARES)
    common = past.index.intersection(later.index)
    truth = later.loc[common, shares].to_numpy()
    cluster_mean = past.groupby(CLUSTER)[shares].transform("mean")
    predictions = {
        "cluster mean": cluster_mean.loc[common].to_numpy(),
        "operator's own past": past.loc[common, shares].to_numpy(),
        "all-operator mean": np.tile(past[shares].mean().to_numpy(), (len(common), 1)),
    }
    errors = {
        name: float(np.abs(guess - truth).sum(axis=1).mean() / 2)
        for name, guess in predictions.items()
    }
    return past.loc[common].reset_index(), errors
