import numpy as np
import pandas as pd
import pytest

from pipeline_clustering.features import (
    aggregate_cp_features,
    aggregate_ili_features,
    aggregate_soil_features,
    build_segment_features,
)
from pipeline_clustering.simulate import BronzeTables

OLD, NEW = pd.Timestamp("2024-10-01"), pd.Timestamp("2025-10-01")


def ili_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "segment_id": ["A", "A", "A", "B", "A"],
            "inspection_date": [NEW, NEW, NEW, NEW, OLD],
            "metal_loss_pct": [10.0, 20.0, 36.0, 31.0, 90.0],
        }
    )


def test_ili_features_use_only_the_latest_run():
    out = aggregate_ili_features(ili_fixture()).set_index("segment_id")
    assert out.loc["A", "avg_wall_loss_pct"] == pytest.approx(22.0)
    assert out.loc["A", "max_wall_loss_pct"] == 36.0
    assert out.loc["A", "anomaly_count"] == 3
    assert out.loc["A", "critical_anomaly_count"] == 1  # only 36 > 30
    assert out.loc["B", "critical_anomaly_count"] == 1


def test_ili_features_as_of_selects_an_earlier_run():
    out = aggregate_ili_features(ili_fixture(), as_of=OLD).set_index("segment_id")
    assert list(out.index) == ["A"]
    assert out.loc["A", "max_wall_loss_pct"] == 90.0


def test_cp_features_keep_the_lookback_window_and_use_sample_std():
    cp = pd.DataFrame(
        {
            "segment_id": ["A"] * 4,
            "survey_date": pd.to_datetime(["2025-09-01", "2025-06-01", "2025-01-01", "2024-01-01"]),
            "cp_potential_mv": [-900.0, -1000.0, -1100.0, -500.0],
        }
    )
    out = aggregate_cp_features(cp, NEW, 365).iloc[0]
    assert out["avg_cp_potential_mv"] == pytest.approx(-1000.0)
    assert out["cp_std_mv"] == pytest.approx(100.0)  # sample std, as Spark STDDEV
    assert out["min_cp_potential_mv"] == -1100.0


def test_build_segment_features_drops_segments_without_ili():
    segments = pd.DataFrame(
        {
            "segment_id": ["A", "B", "C"],
            "segment_length_m": 250.0,
            "operating_pressure_mpa": 7.5,
            "coating_condition": "good",
            "years_since_last_ili": 3.0,
            "start_chainage_km": [0.0, 0.25, 0.5],
            "true_regime": 0,
        }
    )
    cp = pd.DataFrame({"segment_id": ["A"], "survey_date": [NEW], "cp_potential_mv": [-1000.0]})
    soil = pd.DataFrame({"segment_id": ["A", "A"], "resistivity_ohm_cm": [1000.0, 3000.0]})
    tables = BronzeTables(segments, ili_fixture(), cp, soil)
    out = build_segment_features(tables, NEW, 365)
    assert list(out["segment_id"]) == ["A", "B"]
    assert out.loc[0, "avg_soil_resistivity_ohm_cm"] == 2000.0
    assert np.isnan(out.loc[1, "avg_cp_potential_mv"])  # left join keeps B without CP


def test_soil_features_average_per_segment():
    soil = pd.DataFrame({"segment_id": ["A", "A", "B"], "resistivity_ohm_cm": [1.0, 3.0, 5.0]})
    out = aggregate_soil_features(soil).set_index("segment_id")["avg_soil_resistivity_ohm_cm"]
    assert out.to_dict() == {"A": 2.0, "B": 5.0}


def test_simulated_feature_table_has_one_row_per_segment(small_config, small_features):
    assert len(small_features) == small_config.n_segments
    assert small_features["avg_cp_potential_mv"].notna().all()
