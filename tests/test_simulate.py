import numpy as np
import pandas as pd

from pipeline_clustering.config import CRITICAL, HEALTHY, HIGH_RISK, SimulationConfig
from pipeline_clustering.simulate import PREVIOUS_REGIME, simulate_bronze_tables


def test_simulation_is_deterministic(small_config, small_tables):
    again = simulate_bronze_tables(small_config)
    pd.testing.assert_frame_equal(again.ili_anomalies, small_tables.ili_anomalies)
    pd.testing.assert_frame_equal(again.cp_surveys, small_tables.cp_surveys)


def test_every_segment_has_anomalies_in_both_ili_runs(small_config, small_tables):
    runs = small_tables.ili_anomalies.groupby("inspection_date")["segment_id"].nunique()
    assert len(runs) == 2
    assert (runs == small_config.n_segments).all()


def test_segments_cover_the_pipeline_length(small_config, small_tables):
    chainage = small_tables.segments["start_chainage_km"]
    assert chainage.min() == 0
    assert chainage.max() < small_config.pipeline_length_km
    assert np.allclose(small_tables.segments["segment_length_m"], 1250.0)  # 500 km / 400 segments


def test_only_healthy_segments_fail_and_they_fail_to_high_risk_or_critical(small_tables):
    seg = small_tables.segments
    changed = seg[seg["true_regime"] != seg[PREVIOUS_REGIME]]
    assert len(changed) > 0
    assert (changed[PREVIOUS_REGIME] == HEALTHY).all()
    assert changed["true_regime"].isin([HIGH_RISK, CRITICAL]).all()


def test_critical_regime_concentrates_in_the_river_crossing_zone():
    seg = simulate_bronze_tables(SimulationConfig()).segments
    critical = seg[seg["true_regime"] == CRITICAL]
    inside = critical["start_chainage_km"].between(150, 180, inclusive="left")
    assert inside.mean() > 0.4  # the 30 km zone holds 6% of the line
