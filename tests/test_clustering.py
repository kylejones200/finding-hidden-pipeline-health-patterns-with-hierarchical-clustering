"""Clustering and its checks."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pipeline_clustering.clustering import (
    check_against_later_reports,
    cluster_matrix,
    measure_stability,
    profile_clusters,
    scale_features,
    simulate_null_silhouettes,
)
from pipeline_clustering.config import CLUSTER, OPERATOR, YEAR, ClusterConfig

CONFIG = ClusterConfig(n_clusters=3, resamples=10)


def test_ward_separates_two_obvious_groups():
    x = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 5.0], [5.1, 5.0], [5.0, 5.1]])
    labels = cluster_matrix(x, 2, "ward")[1]
    assert len(set(labels[:3])) == len(set(labels[3:])) == 1
    assert labels[0] != labels[3]


def test_profiles_count_every_operator(operators):
    labels = cluster_matrix(scale_features(operators), 3, "ward")[1]
    profiles = profile_clusters(operators.assign(**{CLUSTER: labels}))
    assert profiles["operators"].sum() == len(operators)


def test_earlier_clusters_do_not_use_later_reports(incidents):
    later = incidents[YEAR] > CONFIG.last_past_year
    changed = incidents.copy()
    changed.loc[later, "median_mop_psig"] = 1.0  # a clustering input, not a predicted share
    first, errors = check_against_later_reports(incidents, CONFIG)
    second, changed_errors = check_against_later_reports(changed, CONFIG)
    pd.testing.assert_frame_equal(first, second)
    assert errors == changed_errors
    assert all(0 <= e <= 1 for e in errors.values())


def test_stability_is_one_when_reports_never_vary(operators, incidents):
    first_rows = incidents.groupby(OPERATOR, as_index=False).first()
    repeated = pd.concat([first_rows] * 3, ignore_index=True)
    ids = pd.Index(first_rows[OPERATOR])
    x = scale_features(first_rows)
    labels = pd.Series(cluster_matrix(x, 3, "ward")[1], index=ids)
    assert measure_stability(repeated, labels, CONFIG) == pytest.approx(1.0)


def test_null_silhouettes_are_seeded(operators):
    x = scale_features(operators)
    first = simulate_null_silhouettes(x, CONFIG)
    np.testing.assert_array_equal(first, simulate_null_silhouettes(x, CONFIG))
    other = simulate_null_silhouettes(x, replace(CONFIG, seed=1))
    assert not np.array_equal(first, other)
