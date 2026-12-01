"""Shared fixtures: real PHMSA reports of 14 operators, the columns the analysis reads."""

from __future__ import annotations

from pathlib import Path

import pytest

from pipeline_clustering.config import PHMSA_FILE, ClusterConfig
from pipeline_clustering.phmsa import add_incident_flags, build_operator_features, load_incidents


@pytest.fixture
def export() -> Path:
    """Path of the small PHMSA export."""
    return Path(__file__).parent / "fixtures" / PHMSA_FILE


@pytest.fixture
def incidents(export):
    """Incident rows with flags."""
    return add_incident_flags(load_incidents(export, ClusterConfig()))


@pytest.fixture
def operators(incidents):
    """Operator table."""
    return build_operator_features(incidents, ClusterConfig().min_incidents)
