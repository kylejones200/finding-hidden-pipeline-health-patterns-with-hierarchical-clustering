"""Shared fixtures: a small seeded simulation (offline, fast)."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from pipeline_clustering.config import SimulationConfig
from pipeline_clustering.features import build_segment_features
from pipeline_clustering.simulate import simulate_bronze_tables


@pytest.fixture(scope="session")
def small_config() -> SimulationConfig:
    return replace(SimulationConfig(), n_segments=400)


@pytest.fixture(scope="session")
def small_tables(small_config):
    return simulate_bronze_tables(small_config)


@pytest.fixture(scope="session")
def small_features(small_config, small_tables) -> pd.DataFrame:
    return build_segment_features(small_tables, pd.Timestamp(small_config.as_of_date), 365)


@pytest.fixture(scope="session")
def article_features() -> pd.DataFrame:
    """Features at the article's size (2,000 segments, 500 km)."""
    config = SimulationConfig()
    tables = simulate_bronze_tables(config)
    return build_segment_features(tables, pd.Timestamp(config.as_of_date), 365)
