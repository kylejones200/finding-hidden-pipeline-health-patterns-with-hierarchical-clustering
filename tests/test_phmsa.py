"""Loading and operator features."""

from __future__ import annotations

import pandas as pd
import pytest

from pipeline_clustering.config import (
    CAUSE_SHARES,
    INCIDENTS,
    READ_COLUMNS,
    YEAR,
    ClusterConfig,
)
from pipeline_clustering.phmsa import (
    add_incident_flags,
    build_operator_features,
    load_incidents,
    measure_fill_by_cause,
)

CONTACT_WORDS = (
    "EMAIL",
    "PHONE",
    "FAX",
    "PREPARE",
    "AUTHORIZER",
    "CONTACT",
    "ADDRESS",
    "NARRATIVE",
)
CAUSE_DEPENDENT = {
    "EXTERNALLY_COATED",
    "CP_ANNUAL_SURVEY_IND",
    "PIPE_DIAMETER",
    "PIPE_WALL_THICKNESS",
    "INSTALLATION_YEAR",
}


def test_only_listed_columns_are_read_and_none_holds_contacts(export):
    frame = load_incidents(export, ClusterConfig())
    assert set(frame.columns) == set(READ_COLUMNS)
    assert not [c for c in frame.columns if any(word in c for word in CONTACT_WORDS)]
    assert frame[YEAR].max() <= ClusterConfig().last_year


def test_no_input_is_filled_only_for_some_causes(incidents):
    assert not CAUSE_DEPENDENT & set(READ_COLUMNS)
    rates = measure_fill_by_cause(incidents)
    assert rates.min().min() > 0.98


def test_cause_shares_sum_to_one(operators):
    assert operators[list(CAUSE_SHARES)].sum(axis=1).to_numpy() == pytest.approx(1.0)


def test_operator_values_known():
    base = {
        "IYEAR": 2020.0,
        "MOP_PSIG": 800.0,
        "LOCATION_LATITUDE": 30.0,
        "LOCATION_LONGITUDE": -95.0,
        "OPERATOR_ID": "1",
        "NAME": "A",
        "CAUSE": "CORROSION FAILURE",
        "COULD_BE_HCA": "YES",
        "ON_OFF_SHORE": "ONSHORE",
        "SYSTEM_PART_INVOLVED": "ONSHORE PIPELINE, INCLUDING VALVE SITES",
    }
    second = base | {"CAUSE": "EQUIPMENT FAILURE", "COULD_BE_HCA": "NO", "MOP_PSIG": 1000.0}
    table = build_operator_features(add_incident_flags(pd.DataFrame([base, second])), 2)
    row = table.iloc[0]
    assert row[INCIDENTS] == 2
    assert row["share_corrosion"] == row["share_hca"] == 0.5
    assert row["median_mop_psig"] == 900.0
