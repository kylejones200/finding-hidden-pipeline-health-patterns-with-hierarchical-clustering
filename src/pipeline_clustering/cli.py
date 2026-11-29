"""Command line entry point: features, clustering, profiles, map, and migration."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from pipeline_clustering.clustering import (
    build_cluster_history,
    cluster_segments,
    find_high_risk_transitions,
    profile_clusters,
    share_in_range,
    tabulate_cluster_locations,
)
from pipeline_clustering.config import (
    ARTICLE_PROFILES,
    AVG_CP,
    AVG_WALL_LOSS,
    CRITICAL,
    DENDROGRAM_FILE,
    FIGURES_DIR,
    HEALTHY,
    OUTPUT_LOG,
    REPO_ROOT,
    SPATIAL_FILE,
    TRUE_REGIME,
    ClusterConfig,
    SimulationConfig,
)
from pipeline_clustering.features import build_segment_features
from pipeline_clustering.plotting import plot_dendrogram, plot_spatial_clusters
from pipeline_clustering.simulate import simulate_bronze_tables

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
ARTICLE_MEAN_WALL_LOSS_PCT = 12.0  # "The average wall loss is 12%" (article introduction)
PROFILE_DECIMALS = 2  # the article prints cluster_profiles.round(2)
MIN_CLUSTERS = 2

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser; defaults come from the config dataclasses.

    Returns:
        Configured parser.
    """
    sim = SimulationConfig()
    clu = ClusterConfig()
    parser = argparse.ArgumentParser(
        prog="pipeline-clustering",
        description="Hierarchical clustering of pipeline segment health (simulated ILI/CP/soil).",
    )
    parser.add_argument("--seed", type=int, default=sim.seed, help="random seed")
    parser.add_argument("--n-segments", type=int, default=sim.n_segments, help="segments")
    parser.add_argument(
        "--length-km", type=float, default=sim.pipeline_length_km, help="pipeline length (km)"
    )
    parser.add_argument("--as-of", default=sim.as_of_date, help="clustering date (ISO)")
    parser.add_argument("--n-clusters", type=int, default=clu.n_clusters, help="flat clusters")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR, help="figure folder")
    parser.add_argument("--no-figures", action="store_true", help="skip writing figures")
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"file that receives a copy of every reported line (default: {OUTPUT_LOG.name})",
    )
    return parser


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def display_path(path: Path) -> Path:
    """Show a path relative to the repository root when it lies inside it.

    Args:
        path: Path to report.

    Returns:
        ``path`` relative to ``REPO_ROOT``, or unchanged when outside it.
    """
    resolved = path.resolve()
    return resolved.relative_to(REPO_ROOT) if resolved.is_relative_to(REPO_ROOT) else path


def log_frame(frame: pd.DataFrame) -> None:
    """Log a table one line at a time.

    Args:
        frame: Table to log.
    """
    for line in frame.to_string().splitlines():
        logger.info("%s", line)


def log_profile_comparison(profiles: pd.DataFrame, names: dict[int, str]) -> None:
    """Log each cluster's wall loss and CP next to the article's values.

    Args:
        profiles: Output of :func:`profile_clusters`.
        names: Cluster name per id.
    """
    logger.info("cluster          segments  wall loss % (article)  CP mV (article)")
    for cluster_id, row in profiles.iterrows():
        known = cluster_id <= len(ARTICLE_PROFILES)
        ref = ARTICLE_PROFILES[cluster_id - 1] if known else None
        logger.info(
            "C%d %-12s %8d  %6.1f (%s)  %8.0f (%s)",
            cluster_id,
            names[cluster_id],
            row["segment_count"],
            row[AVG_WALL_LOSS],
            f"{ref.wall_loss_pct:.1f}" if ref else "-",
            row[AVG_CP],
            f"{ref.cp_potential_mv:,.0f}" if ref else "-",
        )


def run(args: argparse.Namespace) -> int:
    """Simulate the tables, build features, cluster, and report.

    Args:
        args: Output of :func:`build_parser`'s ``parse_args``.

    Returns:
        Process exit code.
    """
    if args.n_clusters < MIN_CLUSTERS:
        logger.error("--n-clusters must be at least %d", MIN_CLUSTERS)
        return 2
    sim = replace(
        SimulationConfig(),
        seed=args.seed,
        n_segments=args.n_segments,
        pipeline_length_km=args.length_km,
        as_of_date=args.as_of,
    )
    clu = replace(ClusterConfig(), n_clusters=args.n_clusters)
    as_of = pd.Timestamp(sim.as_of_date)
    previous = as_of - pd.Timedelta(days=clu.transition_lookback_days)

    logger.info(
        "SIMULATED data: seeded stand-in for the article's ILI, CP, soil, and segment "
        "tables (seed %d)",
        sim.seed,
    )
    tables = simulate_bronze_tables(sim)
    features = build_segment_features(tables, as_of, clu.transition_lookback_days)
    logger.info(
        "segments: %d over %.0f km, clustered as of %s; ILI anomalies in latest run: %d",
        len(features),
        sim.pipeline_length_km,
        as_of.date(),
        int(features["anomaly_count"].sum()),
    )
    logger.info(
        "mean wall loss: %.1f%% (article: %.0f%%)",
        features[AVG_WALL_LOSS].mean(),
        ARTICLE_MEAN_WALL_LOSS_PCT,
    )

    result = cluster_segments(features, clu)
    clustered = result.frame
    profiles = profile_clusters(clustered)
    logger.info("")
    logger.info("Cluster Profiles:")
    log_frame(profiles.round(PROFILE_DECIMALS))
    logger.info("")
    log_profile_comparison(profiles, result.names)
    logger.info(
        "adjusted Rand index vs simulated regimes: %.3f",
        adjusted_rand_score(clustered[TRUE_REGIME], clustered["cluster_id"]),
    )

    logger.info("")
    logger.info("segments per cluster and %.0f km of chainage:", clu.location_bin_km)
    log_frame(tabulate_cluster_locations(clustered, clu.location_bin_km))
    zone_healthy, zone_critical = sim.zones
    _, healthy_share = share_in_range(
        clustered, HEALTHY + 1, zone_healthy.start_km, zone_healthy.end_km
    )
    critical_share, _ = share_in_range(
        clustered, CRITICAL + 1, zone_critical.start_km, zone_critical.end_km
    )
    logger.info(
        "Healthy share of km %.0f-%.0f: %.0f%%; Critical segments inside km %.0f-%.0f: %.0f%%",
        zone_healthy.start_km,
        zone_healthy.end_km,
        100 * healthy_share,
        zone_critical.start_km,
        zone_critical.end_km,
        100 * critical_share,
    )

    previous_features = build_segment_features(tables, previous, clu.transition_lookback_days)
    previous_clustered = cluster_segments(previous_features, clu).frame
    history = build_cluster_history({previous: previous_clustered, as_of: clustered})
    flagged = find_high_risk_transitions(history, as_of, clu)
    logger.info("")
    logger.info(
        "high-risk transitions %s -> %s (cluster %s to %s): %d segments",
        previous.date(),
        as_of.date(),
        "/".join(map(str, clu.transition_from)),
        "/".join(map(str, clu.transition_to)),
        len(flagged),
    )
    log_frame(flagged.head(clu.top_transitions).round(PROFILE_DECIMALS))

    if not args.no_figures:
        dendro = plot_dendrogram(
            result.linkage_matrix,
            clustered["cluster_id"].to_numpy(),
            args.figures_dir / DENDROGRAM_FILE,
        )
        spatial = plot_spatial_clusters(clustered, result.names, args.figures_dir / SPATIAL_FILE)
        logger.info("")
        logger.info("figures: %s, %s", display_path(dendro), display_path(spatial))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the analysis and write ``output.log``.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        return run(args)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
