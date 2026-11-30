"""Read PHMSA incident reports and build one feature row per operator."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_clustering.config import (
    CAUSE,
    CAUSES,
    FEATURES,
    HCA,
    INCIDENTS,
    NAME,
    NUMERIC_COLUMNS,
    OPERATOR,
    PRESSURE,
    READ_COLUMNS,
    SHORE,
    STATION_PREFIXES,
    SYSTEM_PART,
    YEAR,
    ClusterConfig,
)


def hash_file(path: Path) -> str:
    """Return the SHA-256 of a file.

    Args:
        path: File to hash.

    Returns:
        Hexadecimal digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_incidents(path: Path, config: ClusterConfig) -> pd.DataFrame:
    """Read the needed columns of the tab-delimited export; contact columns stay unread.

    Args:
        path: PHMSA export.
        config: Last year kept.

    Returns:
        One row per incident report with numeric columns parsed.
    """
    frame = pd.read_csv(
        path, sep="\t", encoding="latin1", usecols=list(READ_COLUMNS), dtype=str, low_memory=False
    )
    frame = frame.apply(lambda column: column.str.strip()).replace("", np.nan)
    for name in NUMERIC_COLUMNS:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame[frame[YEAR] <= config.last_year].reset_index(drop=True)


def measure_fill_by_cause(incidents: pd.DataFrame) -> pd.DataFrame:
    """Return the share of usable values of every input column, by cause.

    A column filled for one cause and blank for others would put the cause into the
    features, so every column used must be near 1 in every row of this table.

    Args:
        incidents: Output of :func:`load_incidents`.

    Returns:
        Causes as rows, input columns as columns.
    """
    columns = [PRESSURE, HCA, SHORE, SYSTEM_PART]
    return incidents[columns].notna().groupby(incidents[CAUSE]).mean()


def add_incident_flags(incidents: pd.DataFrame) -> pd.DataFrame:
    """Add per-incident values whose operator means or medians are the features.

    Args:
        incidents: Output of :func:`load_incidents`.

    Returns:
        ``incidents`` with one 0/1 column per cause, pressure, and location flags.
    """
    flags = {f"share_{key}": (incidents[CAUSE] == value) for key, value in CAUSES.items()}
    flags |= {
        "median_mop_psig": incidents[PRESSURE],
        "share_hca": incidents[HCA].str.upper() == "YES",
        "share_offshore": incidents[SHORE] == "OFFSHORE",
        "share_station": incidents[SYSTEM_PART].fillna("").str.startswith(STATION_PREFIXES),
    }
    return incidents.assign(**{key: value.astype(float) for key, value in flags.items()})


def build_operator_features(incidents: pd.DataFrame, min_incidents: int) -> pd.DataFrame:
    """Aggregate incident reports to one row per operator.

    Args:
        incidents: Output of :func:`add_incident_flags`.
        min_incidents: Reports an operator needs.

    Returns:
        Operator id and latest name, report count and the features, sorted by operator id.
    """
    how = {name: "median" if name.startswith("median") else "mean" for name in FEATURES}
    grouped = incidents.sort_values(YEAR, kind="stable").groupby(OPERATOR)
    table = grouped.agg(how)
    table.insert(0, INCIDENTS, grouped.size())
    table.insert(0, NAME, grouped[NAME].last())
    return table[table[INCIDENTS] >= min_incidents].reset_index()
