"""Settings, column names, and the article's cluster profiles.

Run settings an analyst might change live in frozen dataclasses; fixed facts
(column names, the article's published profiles) are module constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"
FIGURES_DIR = REPO_ROOT / "figures"
DENDROGRAM_FILE = "pipeline_dendrogram.png"
SPATIAL_FILE = "pipeline_clusters_spatial.png"

# Column names (bronze, silver, and gold tables in the article).
SEGMENT_ID = "segment_id"
CHAINAGE_KM = "start_chainage_km"
SEGMENT_LENGTH_M = "segment_length_m"
PRESSURE_MPA = "operating_pressure_mpa"
COATING_CONDITION = "coating_condition"
YEARS_SINCE_ILI = "years_since_last_ili"
INSPECTION_DATE = "inspection_date"
METAL_LOSS_PCT = "metal_loss_pct"
SURVEY_DATE = "survey_date"
CP_POTENTIAL_MV = "cp_potential_mv"
RESISTIVITY_OHM_CM = "resistivity_ohm_cm"
AVG_WALL_LOSS = "avg_wall_loss_pct"
MAX_WALL_LOSS = "max_wall_loss_pct"
ANOMALY_COUNT = "anomaly_count"
CRITICAL_ANOMALY_COUNT = "critical_anomaly_count"
AVG_CP = "avg_cp_potential_mv"
CP_STD = "cp_std_mv"
MIN_CP = "min_cp_potential_mv"
AVG_SOIL = "avg_soil_resistivity_ohm_cm"
CLUSTER_ID = "cluster_id"
CLUSTERING_DATE = "clustering_date"
TRUE_REGIME = "true_regime"  # simulation ground truth, never a clustering input

# The nine clustering features of the article's SciPy listing, in its order.
CLUSTER_FEATURES = (
    AVG_WALL_LOSS,
    MAX_WALL_LOSS,
    ANOMALY_COUNT,
    CRITICAL_ANOMALY_COUNT,
    AVG_CP,
    CP_STD,
    AVG_SOIL,
    YEARS_SINCE_ILI,
    PRESSURE_MPA,
)

# Metal loss above which an ILI anomaly counts as critical (percent of wall), from the SQL.
CRITICAL_METAL_LOSS_PCT = 30.0


@dataclass(frozen=True)
class ClusterProfile:
    """One named cluster from the article's "Cluster Profiling" section.

    Attributes:
        name: Cluster name used in the article's legend.
        wall_loss_pct: Mean wall loss of the cluster (percent of wall).
        cp_potential_mv: Mean CP potential (mV, more negative is better protection).
        soil_resistivity_ohm_cm: Typical soil resistivity (ohm-cm). The article
            describes it in words only (low/moderate/high); these values are the
            simulation's choice.
        color: Plot colour from the article's listing.
    """

    name: str
    wall_loss_pct: float
    cp_potential_mv: float
    soil_resistivity_ohm_cm: float
    color: str


# Clusters 1-5 as the article lists them (wall loss and CP from the article text).
ARTICLE_PROFILES = (
    ClusterProfile("Healthy", 5.2, -1050.0, 2100.0, "#2ecc71"),
    ClusterProfile("Moderate", 18.3, -980.0, 3800.0, "#f39c12"),
    ClusterProfile("High Risk", 22.7, -810.0, 7200.0, "#e67e22"),
    ClusterProfile("Stable", 14.5, -1100.0, 1600.0, "#3498db"),
    ClusterProfile("Critical", 28.4, -750.0, 9500.0, "#e74c3c"),
)
HEALTHY, MODERATE, HIGH_RISK, STABLE, CRITICAL = range(len(ARTICLE_PROFILES))


@dataclass(frozen=True)
class LocationZone:
    """A stretch of pipeline with its own mix of health regimes.

    Attributes:
        start_km: Zone start chainage (km, inclusive).
        end_km: Zone end chainage (km, exclusive).
        regime_probabilities: Probability of each regime in ``ARTICLE_PROFILES`` order.
    """

    start_km: float
    end_km: float
    regime_probabilities: tuple[float, ...]


@dataclass(frozen=True)
class SimulationConfig:
    """Seeded stand-in for the article's bronze ILI, CP, soil, and segment tables.

    Attributes:
        seed: Random seed.
        n_segments: Number of pipeline segments (the article: 2,000).
        pipeline_length_km: Pipeline length (km; the article: 500).
        as_of_date: Date of the latest ILI run and of the clustering (ISO date).
        inspection_interval_days: Days between the previous and the latest ILI run.
        cp_surveys_per_year: CP survey readings per segment per year.
        cp_history_years: Years of CP survey history simulated before ``as_of_date``.
        segment_wall_loss_sd_pct: Spread of segment mean wall loss around its regime (percent).
        anomaly_wall_loss_sd_pct: Spread of single anomalies around the segment mean (percent).
        anomalies_per_wall_loss_pct: Expected extra anomalies per percent of mean wall loss.
        segment_cp_sd_mv: Spread of segment CP level around its regime (mV).
        survey_cp_sd_by_regime_mv: Survey-to-survey CP reading noise per regime (mV);
            readings swing more where rectifiers or coating are failing.
        soil_sd_ohm_cm: Spread of soil resistivity around the regime (ohm-cm).
        soil_min_ohm_cm: Lower clip for soil resistivity (ohm-cm).
        soil_max_ohm_cm: Upper clip for soil resistivity (ohm-cm).
        max_wall_loss_pct: Upper clip for any wall loss value (percent).
        wall_loss_growth_pct_per_year: Mean yearly wall loss growth between ILI runs (percent).
        failure_probability: Chance that a Healthy segment drops to High Risk or Critical
            between ILI runs (a CP rectifier failure).
        pressure_mean_mpa: Mean operating pressure (MPa).
        pressure_sd_mpa: Spread of operating pressure (MPa).
        years_since_ili_mean: Mean years since a segment's previous ILI coverage (years).
        years_since_ili_sd: Spread of years since previous ILI coverage (years).
        years_since_ili_min: Lower clip for years since previous ILI coverage (years).
        years_since_ili_max: Upper clip for years since previous ILI coverage (years).
        default_zone: Regime mix outside the named zones.
        zones: Named stretches from the article's map discussion: Healthy dominates
            km 0-100 and Critical concentrates at km 150-180.
    """

    seed: int = 42
    n_segments: int = 2000
    pipeline_length_km: float = 500.0
    as_of_date: str = "2025-10-01"
    inspection_interval_days: int = 365
    cp_surveys_per_year: int = 4
    cp_history_years: int = 2
    segment_wall_loss_sd_pct: float = 1.5
    anomaly_wall_loss_sd_pct: float = 3.0
    anomalies_per_wall_loss_pct: float = 0.2
    segment_cp_sd_mv: float = 20.0
    survey_cp_sd_by_regime_mv: tuple[float, ...] = (15.0, 25.0, 45.0, 15.0, 60.0)
    soil_sd_ohm_cm: float = 400.0
    soil_min_ohm_cm: float = 500.0
    soil_max_ohm_cm: float = 12000.0
    max_wall_loss_pct: float = 60.0
    wall_loss_growth_pct_per_year: float = 0.8
    failure_probability: float = 0.03
    pressure_mean_mpa: float = 7.5
    pressure_sd_mpa: float = 0.3
    years_since_ili_mean: float = 3.0
    years_since_ili_sd: float = 1.0
    years_since_ili_min: float = 0.5
    years_since_ili_max: float = 7.0
    default_zone: tuple[float, ...] = (0.42, 0.23, 0.05, 0.28, 0.02)
    zones: tuple[LocationZone, ...] = field(
        default=(
            LocationZone(0.0, 100.0, (0.85, 0.03, 0.02, 0.10, 0.0)),
            LocationZone(150.0, 180.0, (0.05, 0.15, 0.10, 0.10, 0.60)),
        )
    )


@dataclass(frozen=True)
class ClusterConfig:
    """Hierarchical clustering settings from the article.

    Attributes:
        n_clusters: Clusters cut from the dendrogram (``fcluster`` ``maxclust``).
        linkage_method: SciPy linkage method (Ward minimises within-cluster variance).
        transition_lookback_days: Gap between the two clusterings compared (days).
        transition_from: Cluster ids a segment leaves (1 = Healthy).
        transition_to: Cluster ids that flag a high-risk transition (3 = High Risk, 5 = Critical).
        location_bin_km: Chainage bin width for the cluster-by-location table (km).
        top_transitions: Number of flagged transitions written to the log.
    """

    n_clusters: int = len(ARTICLE_PROFILES)
    linkage_method: str = "ward"
    transition_lookback_days: int = 365
    transition_from: tuple[int, ...] = (HEALTHY + 1,)
    transition_to: tuple[int, ...] = (HIGH_RISK + 1, CRITICAL + 1)
    location_bin_km: float = 50.0
    top_transitions: int = 5
