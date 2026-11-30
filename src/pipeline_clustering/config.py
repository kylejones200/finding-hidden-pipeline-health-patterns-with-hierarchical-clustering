"""Settings and fixed facts for the PHMSA operator clustering."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"
FIGURES_DIR = REPO_ROOT / "figures"
DENDROGRAM_FILE = "operator_dendrogram.png"
MAP_FILE = "operator_incident_map.png"
STYLE_PATH = Path(__file__).with_name("article.mplstyle")

DATA_DIR_VARIABLE = "MEDIUM_DATA_DIR"  # folder that holds the PHMSA export
DEFAULT_DATA_DIR = REPO_ROOT / "data"
PHMSA_FILE = "incident_gas_transmission_gathering_jan2010_present.txt"
PHMSA_URL = (
    "https://www.phmsa.dot.gov/data-and-statistics/pipeline/"
    "distribution-transmission-gathering-lng-and-liquid-accident-and-incident-data"
)
# SHA-256 of the export behind output.log (PHMSA replaces the file as reports arrive).
PHMSA_SHA256 = "3dccc17a9c750afc7031e5333437eff325426c35d2d2fe90d3ba9b7f5fc2dc05"

# Columns read from the export. Contact, address and narrative columns are never read.
YEAR = "IYEAR"
OPERATOR = "OPERATOR_ID"
NAME = "NAME"
CAUSE = "CAUSE"
PRESSURE = "MOP_PSIG"
HCA = "COULD_BE_HCA"
SHORE = "ON_OFF_SHORE"
SYSTEM_PART = "SYSTEM_PART_INVOLVED"
LATITUDE = "LOCATION_LATITUDE"
LONGITUDE = "LOCATION_LONGITUDE"
NUMERIC_COLUMNS = (YEAR, PRESSURE, LATITUDE, LONGITUDE)
READ_COLUMNS = (*NUMERIC_COLUMNS, OPERATOR, NAME, CAUSE, HCA, SHORE, SYSTEM_PART)

# Cause categories of PHMSA form F 7100.2, Part G.
CAUSES = {
    "corrosion": "CORROSION FAILURE",
    "equipment": "EQUIPMENT FAILURE",
    "excavation": "EXCAVATION DAMAGE",
    "material_or_weld": "MATERIAL FAILURE OF PIPE OR WELD",
    "natural_force": "NATURAL FORCE DAMAGE",
    "incorrect_operation": "INCORRECT OPERATION",
    "other_outside_force": "OTHER OUTSIDE FORCE DAMAGE",
    "other_cause": "OTHER INCIDENT CAUSE",
}
CAUSE_SHARES = tuple(f"share_{name}" for name in CAUSES)
STATION_PREFIXES = ("ONSHORE COMPRESSOR STATION", "ONSHORE REGULATOR/METERING STATION")
FEATURES = (
    *CAUSE_SHARES,
    "median_mop_psig",
    "share_hca",
    "share_offshore",
    "share_station",
)
INCIDENTS = "n_incidents"
CLUSTER = "cluster_id"
PERCENT = 100.0


@dataclass(frozen=True)
class ClusterConfig:
    """Population, tree cut and checks."""

    min_incidents: int = 20
    """Reports an operator needs; shares from fewer reports are mostly noise."""
    n_clusters: int = 5
    """Flat clusters cut from the tree (article: 5)."""
    linkage_method: str = "ward"
    """SciPy linkage method (article)."""
    candidate_clusters: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
    """Cluster counts whose silhouette is reported."""
    resamples: int = 200
    """Incident bootstraps and feature permutations."""
    last_past_year: int = 2017
    """Incidents up to this year form the past in the time check; later ones the future."""
    min_period_incidents: int = 10
    """Reports an operator needs in each period of the time check."""
    last_year: int = 2025
    """Last complete year of the export behind the published log."""
    seed: int = 42
    """Random state."""


def resolve_export(flag: Path | None = None) -> Path:
    """Return the path of the PHMSA export.

    Args:
        flag: Path given on the command line, if any.

    Returns:
        ``flag``, or the export inside ``MEDIUM_DATA_DIR`` or ``data/``.

    Raises:
        FileNotFoundError: If the file is missing; the message says where to get it.
    """
    path = flag or Path(os.environ.get(DATA_DIR_VARIABLE, DEFAULT_DATA_DIR)) / PHMSA_FILE
    if not path.exists():
        raise FileNotFoundError(f"{PHMSA_FILE} not found; download it as described in {PHMSA_URL}")
    return path
