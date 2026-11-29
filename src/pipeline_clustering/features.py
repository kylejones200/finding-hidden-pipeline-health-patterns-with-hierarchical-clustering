"""Segment feature table: the article's three SQL listings in pandas.

Each function mirrors one ``CREATE OR REPLACE TABLE`` statement. The article's
SQL uses ``CURRENT_DATE()``; here the date is a parameter (``as_of``) so a run is
reproducible and the same code builds last year's snapshot for the
cluster-migration section.
"""

from __future__ import annotations

import pandas as pd

from pipeline_clustering.config import (
    ANOMALY_COUNT,
    AVG_CP,
    AVG_SOIL,
    AVG_WALL_LOSS,
    CHAINAGE_KM,
    COATING_CONDITION,
    CP_POTENTIAL_MV,
    CP_STD,
    CRITICAL_ANOMALY_COUNT,
    CRITICAL_METAL_LOSS_PCT,
    INSPECTION_DATE,
    MAX_WALL_LOSS,
    METAL_LOSS_PCT,
    MIN_CP,
    PRESSURE_MPA,
    RESISTIVITY_OHM_CM,
    SEGMENT_ID,
    SEGMENT_LENGTH_M,
    SURVEY_DATE,
    TRUE_REGIME,
    YEARS_SINCE_ILI,
)
from pipeline_clustering.simulate import BronzeTables

SEGMENT_COLUMNS = (
    SEGMENT_ID,
    SEGMENT_LENGTH_M,
    PRESSURE_MPA,
    COATING_CONDITION,
    YEARS_SINCE_ILI,
    CHAINAGE_KM,
)


def aggregate_ili_features(
    ili_anomalies: pd.DataFrame,
    as_of: pd.Timestamp | None = None,
    critical_metal_loss_pct: float = CRITICAL_METAL_LOSS_PCT,
) -> pd.DataFrame:
    """Aggregate the latest ILI run per segment (``silver.segment_ili_features``).

    Args:
        ili_anomalies: Rows of ``segment_id, inspection_date, metal_loss_pct``.
        as_of: Ignore runs after this date; ``None`` uses every run.
        critical_metal_loss_pct: Metal loss above which an anomaly is critical (percent).

    Returns:
        One row per segment with average and maximum wall loss and anomaly counts.
    """
    runs = (
        ili_anomalies if as_of is None else ili_anomalies[ili_anomalies[INSPECTION_DATE] <= as_of]
    )
    latest = runs[runs[INSPECTION_DATE] == runs[INSPECTION_DATE].max()]
    critical = (latest[METAL_LOSS_PCT] > critical_metal_loss_pct).astype(int)
    return (
        latest.assign(_critical=critical)
        .groupby(SEGMENT_ID)
        .agg(
            **{
                AVG_WALL_LOSS: (METAL_LOSS_PCT, "mean"),
                MAX_WALL_LOSS: (METAL_LOSS_PCT, "max"),
                ANOMALY_COUNT: (METAL_LOSS_PCT, "size"),
                CRITICAL_ANOMALY_COUNT: ("_critical", "sum"),
            }
        )
        .reset_index()
    )


def aggregate_cp_features(
    cp_surveys: pd.DataFrame, as_of: pd.Timestamp, lookback_days: int
) -> pd.DataFrame:
    """Summarise CP readings from the last ``lookback_days`` (``silver.segment_cp_features``).

    Args:
        cp_surveys: Rows of ``segment_id, survey_date, cp_potential_mv``.
        as_of: End of the window (the article's ``CURRENT_DATE()``).
        lookback_days: Window length (days; the article: 365).

    Returns:
        One row per segment with mean, sample standard deviation, and minimum CP (mV).
    """
    start = as_of - pd.Timedelta(days=lookback_days)
    window = cp_surveys[(cp_surveys[SURVEY_DATE] >= start) & (cp_surveys[SURVEY_DATE] <= as_of)]
    return (
        window.groupby(SEGMENT_ID)
        .agg(
            **{
                AVG_CP: (CP_POTENTIAL_MV, "mean"),
                CP_STD: (CP_POTENTIAL_MV, "std"),
                MIN_CP: (CP_POTENTIAL_MV, "min"),
            }
        )
        .reset_index()
    )


def aggregate_soil_features(soil: pd.DataFrame) -> pd.DataFrame:
    """Average soil resistivity per segment (``silver.segment_soil_features``).

    Args:
        soil: Rows of ``segment_id, resistivity_ohm_cm``.

    Returns:
        One row per segment with ``avg_soil_resistivity_ohm_cm``.
    """
    return soil.groupby(SEGMENT_ID)[RESISTIVITY_OHM_CM].mean().rename(AVG_SOIL).reset_index()


def build_segment_features(
    tables: BronzeTables, as_of: pd.Timestamp, cp_lookback_days: int
) -> pd.DataFrame:
    """Join segment attributes with ILI, CP, and soil features (``silver.segment_features``).

    Segments without ILI data are dropped, as in the article's ``WHERE`` clause.
    The simulation's ``true_regime`` column is carried along for validation only.

    Args:
        tables: Bronze tables.
        as_of: Clustering date; ILI runs and CP readings after it are ignored.
        cp_lookback_days: CP survey window (days).

    Returns:
        One row per segment with every column of the article's feature table.
    """
    segments = tables.segments[[*SEGMENT_COLUMNS, TRUE_REGIME]]
    features = (
        segments.merge(
            aggregate_ili_features(tables.ili_anomalies, as_of), on=SEGMENT_ID, how="left"
        )
        .merge(
            aggregate_cp_features(tables.cp_surveys, as_of, cp_lookback_days),
            on=SEGMENT_ID,
            how="left",
        )
        .merge(aggregate_soil_features(tables.soil), on=SEGMENT_ID, how="left")
    )
    return features[features[AVG_WALL_LOSS].notna()].reset_index(drop=True)
