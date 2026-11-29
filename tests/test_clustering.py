import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from pipeline_clustering.clustering import (
    build_cluster_history,
    cluster_segments,
    find_high_risk_transitions,
    match_article_profiles,
    profile_clusters,
    scale_features,
    share_in_range,
    tabulate_cluster_locations,
)
from pipeline_clustering.config import ARTICLE_PROFILES, CLUSTER_FEATURES


def test_scale_features_fills_gaps_with_the_median(small_features):
    df = small_features.copy()
    df.loc[0, "cp_std_mv"] = np.nan
    x = scale_features(df)
    assert x.shape == (len(df), len(CLUSTER_FEATURES))
    assert not np.isnan(x).any()
    assert np.allclose(x.mean(axis=0), 0.0, atol=1e-9)


def test_match_article_profiles_pairs_clusters_with_the_nearest_profile():
    # fcluster ids 1..5 carry the article's profiles in reverse order.
    rows = [(p.wall_loss_pct, p.cp_potential_mv) for p in reversed(ARTICLE_PROFILES)]
    df = pd.DataFrame(rows, columns=["avg_wall_loss_pct", "avg_cp_potential_mv"])
    mapping = match_article_profiles(df, np.arange(1, 6))
    assert mapping == {1: 5, 2: 4, 3: 3, 4: 2, 5: 1}


def test_clusters_recover_the_simulated_regimes(article_features):
    result = cluster_segments(article_features)
    frame = result.frame
    assert sorted(result.names) == [1, 2, 3, 4, 5]
    assert result.names[1] == "Healthy"
    assert adjusted_rand_score(frame["true_regime"], frame["cluster_id"]) > 0.7
    # Article numbering: cluster k is the simulation's regime k - 1 for most segments.
    assert (frame["cluster_id"] == frame["true_regime"] + 1).mean() > 0.9


def test_cluster_profiles_are_close_to_the_article(article_features):
    profiles = profile_clusters(cluster_segments(article_features).frame)
    for cluster_id, ref in enumerate(ARTICLE_PROFILES, start=1):
        # Tolerances: 2 percentage points of wall loss, 25 mV of CP.
        assert abs(profiles.loc[cluster_id, "avg_wall_loss_pct"] - ref.wall_loss_pct) < 2.0
        assert abs(profiles.loc[cluster_id, "avg_cp_potential_mv"] - ref.cp_potential_mv) < 25.0


def test_profile_clusters_counts_every_segment(small_features):
    profiles = profile_clusters(cluster_segments(small_features).frame)
    assert profiles["segment_count"].sum() == len(small_features)
    assert profiles.loc[5, "avg_wall_loss_pct"] > profiles.loc[1, "avg_wall_loss_pct"]


def test_share_in_range_and_location_table():
    df = pd.DataFrame({"start_chainage_km": [0.0, 10.0, 60.0, 70.0], "cluster_id": [1, 1, 1, 2]})
    assert share_in_range(df, 1, 0.0, 50.0) == pytest.approx((2 / 3, 1.0))
    table = tabulate_cluster_locations(df, 50.0)
    assert table.loc[50, 1] == 1
    assert table.loc[50, 2] == 1


def test_find_high_risk_transitions_matches_the_article_query():
    old, new = pd.Timestamp("2024-10-01"), pd.Timestamp("2025-10-01")
    before = pd.DataFrame(
        {
            "segment_id": ["A", "B", "C", "D"],
            "cluster_id": [1, 1, 2, 1],
            "avg_wall_loss_pct": [5.0, 6.0, 18.0, 5.0],
            "avg_cp_potential_mv": -1000.0,
        }
    )
    after = before.assign(cluster_id=[3, 5, 5, 1], avg_wall_loss_pct=[20.0, 30.0, 25.0, 6.0])
    history = build_cluster_history({old: before, new: after})
    assert list(history.columns) == [
        "segment_id",
        "cluster_id",
        "clustering_date",
        "avg_wall_loss_pct",
        "avg_cp_potential_mv",
    ]
    flagged = find_high_risk_transitions(history, new)
    assert list(flagged["segment_id"]) == ["B", "A"]  # C started in cluster 2, D stayed healthy
    assert list(flagged["wall_loss_increase"]) == [24.0, 15.0]
