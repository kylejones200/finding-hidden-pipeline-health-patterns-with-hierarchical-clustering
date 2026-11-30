"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from pipeline_clustering.clustering import (
    check_against_later_reports,
    cluster_matrix,
    describe_cluster,
    measure_silhouettes,
    measure_stability,
    profile_clusters,
    scale_features,
    simulate_null_silhouettes,
)
from pipeline_clustering.config import (
    CLUSTER,
    DENDROGRAM_FILE,
    FEATURES,
    FIGURES_DIR,
    INCIDENTS,
    LONGITUDE,
    MAP_FILE,
    NAME,
    OPERATOR,
    OUTPUT_LOG,
    PERCENT,
    PHMSA_SHA256,
    YEAR,
    ClusterConfig,
    resolve_export,
)
from pipeline_clustering.phmsa import (
    add_incident_flags,
    build_operator_features,
    hash_file,
    load_incidents,
    measure_fill_by_cause,
)
from pipeline_clustering.plotting import plot_dendrogram, plot_incident_map

LOG_FORMAT = "%(message)s"
NAMES_SHOWN = 3  # largest operators listed per cluster
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser; defaults come from :class:`ClusterConfig`.

    Returns:
        Configured parser.
    """
    config = ClusterConfig()
    parser = argparse.ArgumentParser(prog="pipeline-clustering")
    parser.add_argument("--phmsa", type=Path, default=None, help="path of the PHMSA export")
    parser.add_argument("--n-clusters", type=int, default=config.n_clusters)
    parser.add_argument("--min-incidents", type=int, default=config.min_incidents)
    parser.add_argument("--seed", type=int, default=config.seed)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--output-log", type=Path, default=OUTPUT_LOG)
    return parser


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log``.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to close.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    return handler


def log_table(table: pd.DataFrame, decimals: int = 2) -> None:
    """Log a table line by line.

    Args:
        table: Table to print.
        decimals: Decimals shown.
    """
    for line in table.round(decimals).to_string().splitlines():
        logger.info("  %s", line.rstrip())


def report_input(path: Path, incidents: pd.DataFrame, operators: pd.DataFrame, least: int) -> None:
    """Log what was read and the fill rate of every input column.

    Args:
        path: PHMSA export.
        incidents: Incident rows.
        operators: Operator table.
        least: Reports an operator needs.
    """
    digest = hash_file(path)
    logger.info("PHMSA gas transmission and gathering incident reports")
    logger.info(
        "Export SHA-256 %s (%s)",
        digest,
        "the recorded export" if digest == PHMSA_SHA256 else "differs from the recorded export",
    )
    logger.info(
        "%d incidents %d-%d by %d operators; %d operators with at least %d reports hold %d of them",
        len(incidents),
        incidents[YEAR].min(),
        incidents[YEAR].max(),
        incidents[OPERATOR].nunique(),
        len(operators),
        least,
        operators[INCIDENTS].sum(),
    )
    clustered = incidents[incidents[OPERATOR].isin(operators[OPERATOR])]
    logger.info(
        "%d of them have no negative longitude and are left off the map",
        int((~(clustered[LONGITUDE] < 0)).sum()),
    )
    logger.info("Share of usable values of every input column, by cause:")
    log_table(measure_fill_by_cause(incidents))


def report_clusters(operators: pd.DataFrame) -> None:
    """Log the cluster profiles and the largest members.

    Args:
        operators: Operator table with ``cluster_id``.
    """
    profiles = profile_clusters(operators)
    logger.info("Cluster profiles (means of operator values):")
    log_table(profiles.T)
    overall = operators[list(FEATURES)].mean()
    for cluster, profile in profiles.iterrows():
        members = operators[operators[CLUSTER] == cluster].nlargest(NAMES_SHOWN, INCIDENTS)
        logger.info("Cluster %d: %s", cluster, describe_cluster(profile, overall))
        for row in members.itertuples():
            logger.info(
                "    %s: %d reports, corrosion %.0f%%",
                getattr(row, NAME),
                getattr(row, INCIDENTS),
                PERCENT * row.share_corrosion,
            )


def report_checks(
    x, incidents: pd.DataFrame, operators: pd.DataFrame, config: ClusterConfig
) -> None:
    """Log silhouettes, the shuffled-feature null, stability and the time check.

    Args:
        x: Standardised features.
        incidents: Incident rows with flags.
        operators: Operator table with ``cluster_id``.
        config: Settings.
    """
    silhouettes = measure_silhouettes(x, config)
    logger.info(
        "Silhouette by number of clusters: %s",
        ", ".join(f"{k}: {value:.3f}" for k, value in silhouettes.items()),
    )
    null = simulate_null_silhouettes(x, config)
    value = silhouettes[config.n_clusters]
    logger.info(
        "%d clusters: silhouette %.3f; with every feature shuffled, median %.3f "
        "(5-95%% %.3f-%.3f): the observed value %s the shuffled range",
        config.n_clusters,
        value,
        null[1],
        null[0],
        null[2],
        "is above" if value > null[2] else "is not above",
    )
    low, middle, high = measure_stability(incidents, operators.set_index(OPERATOR)[CLUSTER], config)
    logger.info(
        "Stability: resampling each operator's reports %d times and reclustering gives an adjusted "
        "Rand index of %.2f (5-95%% %.2f-%.2f)",
        config.resamples,
        middle,
        low,
        high,
    )
    compared, errors = check_against_later_reports(incidents, config)
    logger.info(
        "Time check: clusters from reports up to %d, cause mix of %d operators in %d-%d",
        config.last_past_year,
        len(compared),
        config.last_past_year + 1,
        config.last_year,
    )
    for name, error in errors.items():
        logger.info("  predicted by %-20s total variation distance %.3f", name, error)
    best = min(errors, key=errors.get)
    logger.info("  smallest error: %s", best)


def main(argv: list[str] | None = None) -> int:
    """Run the analysis.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    config = replace(
        ClusterConfig(),
        n_clusters=args.n_clusters,
        min_incidents=args.min_incidents,
        seed=args.seed,
    )
    handler = configure_logging(args.output_log)
    try:
        path = resolve_export(args.phmsa)
        incidents = add_incident_flags(load_incidents(path, config))
        operators = build_operator_features(incidents, config.min_incidents)
        report_input(path, incidents, operators, config.min_incidents)
        x = scale_features(operators)
        tree, labels = cluster_matrix(x, config.n_clusters, config.linkage_method)
        operators = operators.assign(**{CLUSTER: labels})
        report_clusters(operators)
        report_checks(x, incidents, operators, config)
        if not args.no_figures:
            plot_dendrogram(tree, config.n_clusters, args.figures_dir / DENDROGRAM_FILE)
            plot_incident_map(incidents, operators, args.figures_dir / MAP_FILE)
        return 0
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
