"""Seeded stand-ins for the article's bronze tables (SIMULATED data).

The article reads ILI anomalies, CP surveys, soil resistivity, and segment
attributes from Databricks Delta tables that were never published. This module
generates tables with the same columns so the rest of the pipeline runs as
written. Each segment belongs to one of the article's five health regimes; the
regime is kept as ground truth in ``true_regime`` and is never a clustering input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pipeline_clustering.config import (
    ARTICLE_PROFILES,
    CHAINAGE_KM,
    COATING_CONDITION,
    CP_POTENTIAL_MV,
    CRITICAL,
    HEALTHY,
    HIGH_RISK,
    INSPECTION_DATE,
    METAL_LOSS_PCT,
    PRESSURE_MPA,
    RESISTIVITY_OHM_CM,
    SEGMENT_ID,
    SEGMENT_LENGTH_M,
    SURVEY_DATE,
    TRUE_REGIME,
    YEARS_SINCE_ILI,
    SimulationConfig,
)

PREVIOUS_REGIME = "true_regime_previous"
METERS_PER_KM = 1000.0
DAYS_PER_YEAR = 365
# Coating condition recorded for each regime (bronze.segments.coating_condition).
COATING_BY_REGIME = ("good", "degraded", "fair", "good", "poor")


@dataclass(frozen=True)
class BronzeTables:
    """The four source tables the article's SQL reads.

    Attributes:
        segments: One row per segment (``bronze.segments``).
        ili_anomalies: One row per ILI anomaly and run (``bronze.ili_anomalies``).
        cp_surveys: One row per CP reading (``bronze.cp_surveys``).
        soil: One row per soil resistivity measurement.
    """

    segments: pd.DataFrame
    ili_anomalies: pd.DataFrame
    cp_surveys: pd.DataFrame
    soil: pd.DataFrame


def draw_regimes(chainage_km: np.ndarray, config: SimulationConfig, rng) -> np.ndarray:
    """Draw each segment's health regime from the mix of the zone it lies in.

    Args:
        chainage_km: Segment start chainage (km).
        config: Simulation settings (zones and default mix).
        rng: NumPy random generator.

    Returns:
        Regime index per segment, in ``ARTICLE_PROFILES`` order.
    """
    probabilities = np.tile(np.asarray(config.default_zone), (len(chainage_km), 1))
    for zone in config.zones:
        inside = (chainage_km >= zone.start_km) & (chainage_km < zone.end_km)
        probabilities[inside] = zone.regime_probabilities
    cumulative = probabilities.cumsum(axis=1)
    draws = rng.random(len(chainage_km))[:, None]
    return np.minimum((draws > cumulative).sum(axis=1), len(ARTICLE_PROFILES) - 1)


def apply_failures(previous: np.ndarray, config: SimulationConfig, rng) -> np.ndarray:
    """Move a few previously Healthy segments to High Risk or Critical.

    Args:
        previous: Regime per segment at the previous ILI run.
        config: Simulation settings (``failure_probability``).
        rng: NumPy random generator.

    Returns:
        Regime per segment at the latest ILI run.
    """
    current = previous.copy()
    fails = (previous == HEALTHY) & (rng.random(len(previous)) < config.failure_probability)
    current[fails] = rng.choice([HIGH_RISK, CRITICAL], size=int(fails.sum()))
    return current


def simulate_anomalies(
    segment_ids: np.ndarray,
    mean_wall_loss_pct: np.ndarray,
    inspection_date: pd.Timestamp,
    config: SimulationConfig,
    rng,
) -> pd.DataFrame:
    """Simulate one ILI run: at least one anomaly per segment around its mean loss.

    Args:
        segment_ids: Segment identifiers.
        mean_wall_loss_pct: Segment mean wall loss for this run (percent).
        inspection_date: Date of the ILI run.
        config: Simulation settings.
        rng: NumPy random generator.

    Returns:
        Rows of ``segment_id, inspection_date, metal_loss_pct``.
    """
    counts = 1 + rng.poisson(config.anomalies_per_wall_loss_pct * mean_wall_loss_pct)
    means = np.repeat(mean_wall_loss_pct, counts)
    losses = rng.normal(means, config.anomaly_wall_loss_sd_pct)
    return pd.DataFrame(
        {
            SEGMENT_ID: np.repeat(segment_ids, counts),
            INSPECTION_DATE: inspection_date,
            METAL_LOSS_PCT: np.clip(losses, 0.0, config.max_wall_loss_pct),
        }
    )


def simulate_cp_surveys(
    segment_ids: np.ndarray,
    previous: np.ndarray,
    current: np.ndarray,
    previous_inspection: pd.Timestamp,
    as_of: pd.Timestamp,
    config: SimulationConfig,
    rng,
) -> pd.DataFrame:
    """Simulate periodic CP readings; a segment's regime switches after the previous ILI.

    Args:
        segment_ids: Segment identifiers.
        previous: Regime per segment up to the previous ILI run.
        current: Regime per segment after it.
        previous_inspection: Date of the previous ILI run.
        as_of: Date of the latest survey.
        config: Simulation settings.
        rng: NumPy random generator.

    Returns:
        Rows of ``segment_id, survey_date, cp_potential_mv``.
    """
    n_surveys = config.cp_surveys_per_year * config.cp_history_years
    step_days = DAYS_PER_YEAR // config.cp_surveys_per_year
    dates = as_of - pd.to_timedelta(np.arange(n_surveys) * step_days, unit="D")
    centers = np.array([p.cp_potential_mv for p in ARTICLE_PROFILES])
    level = rng.normal(0.0, config.segment_cp_sd_mv, len(segment_ids))
    after = np.asarray(dates > previous_inspection)
    regime = np.where(after[None, :], current[:, None], previous[:, None])
    readings = centers[regime] + level[:, None]
    noise_sd = np.asarray(config.survey_cp_sd_by_regime_mv)[regime]
    readings = readings + rng.normal(0.0, 1.0, readings.shape) * noise_sd
    return pd.DataFrame(
        {
            SEGMENT_ID: np.repeat(segment_ids, n_surveys),
            SURVEY_DATE: np.tile(dates.to_numpy(), len(segment_ids)),
            CP_POTENTIAL_MV: readings.ravel(),
        }
    )


def simulate_years_since_ili(config: SimulationConfig, rng) -> np.ndarray:
    """Years since each segment's previous ILI coverage, independent of its regime.

    Args:
        config: Simulation settings.
        rng: NumPy random generator.

    Returns:
        Years per segment, rounded to one decimal.
    """
    years = rng.normal(config.years_since_ili_mean, config.years_since_ili_sd, config.n_segments)
    return np.clip(years, config.years_since_ili_min, config.years_since_ili_max).round(1)


def simulate_bronze_tables(config: SimulationConfig | None = None) -> BronzeTables:
    """Generate the article's four bronze tables with a seeded generator.

    Args:
        config: Simulation settings; defaults to :class:`SimulationConfig`.

    Returns:
        The segments, ILI anomaly, CP survey, and soil tables.
    """
    config = config or SimulationConfig()
    rng = np.random.default_rng(config.seed)
    as_of = pd.Timestamp(config.as_of_date)
    previous_inspection = as_of - pd.Timedelta(days=config.inspection_interval_days)
    segment_km = config.pipeline_length_km / config.n_segments
    chainage = np.arange(config.n_segments) * segment_km
    segment_ids = np.array([f"SEG-{i:04d}" for i in range(config.n_segments)])

    previous = draw_regimes(chainage, config, rng)
    current = apply_failures(previous, config, rng)
    wall_centers = np.array([p.wall_loss_pct for p in ARTICLE_PROFILES])
    offset = rng.normal(0.0, config.segment_wall_loss_sd_pct, config.n_segments)
    growth = config.wall_loss_growth_pct_per_year * config.inspection_interval_days / DAYS_PER_YEAR
    wall_now = np.clip(wall_centers[current] + offset, 0.0, config.max_wall_loss_pct)
    wall_before = np.clip(wall_centers[previous] + offset - growth, 0.0, config.max_wall_loss_pct)

    ili = pd.concat(
        [
            simulate_anomalies(segment_ids, wall_before, previous_inspection, config, rng),
            simulate_anomalies(segment_ids, wall_now, as_of, config, rng),
        ],
        ignore_index=True,
    )
    cp = simulate_cp_surveys(
        segment_ids, previous, current, previous_inspection, as_of, config, rng
    )
    soil_centers = np.array([p.soil_resistivity_ohm_cm for p in ARTICLE_PROFILES])
    soil_values = rng.normal(soil_centers[current], config.soil_sd_ohm_cm)
    soil = pd.DataFrame(
        {
            SEGMENT_ID: segment_ids,
            RESISTIVITY_OHM_CM: np.clip(
                soil_values, config.soil_min_ohm_cm, config.soil_max_ohm_cm
            ),
        }
    )
    segments = pd.DataFrame(
        {
            SEGMENT_ID: segment_ids,
            CHAINAGE_KM: chainage,
            SEGMENT_LENGTH_M: segment_km * METERS_PER_KM,
            PRESSURE_MPA: rng.normal(
                config.pressure_mean_mpa, config.pressure_sd_mpa, len(chainage)
            ),
            COATING_CONDITION: np.array(COATING_BY_REGIME)[current],
            YEARS_SINCE_ILI: simulate_years_since_ili(config, rng),
            TRUE_REGIME: current,
            PREVIOUS_REGIME: previous,
        }
    )
    return BronzeTables(segments=segments, ili_anomalies=ili, cp_surveys=cp, soil=soil)
