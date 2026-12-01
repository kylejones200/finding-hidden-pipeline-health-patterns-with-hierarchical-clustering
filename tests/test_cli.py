"""End-to-end run on the small real export."""

from __future__ import annotations

import pytest

from pipeline_clustering import cli
from pipeline_clustering.config import DENDROGRAM_FILE, MAP_FILE, resolve_export


def run(export, folder):
    args = ["--phmsa", str(export), "--n-clusters", "3", "--figures-dir", str(folder)]
    assert cli.main([*args, "--output-log", str(folder / "output.log")]) == 0
    return [(folder / n).read_bytes() for n in ("output.log", DENDROGRAM_FILE, MAP_FILE)]


def test_cli_reports_and_reruns_identically(export, tmp_path):
    first = run(export, tmp_path)
    assert run(export, tmp_path) == first
    text = first[0].decode()
    for line in ("Silhouette", "Stability", "Time check", "smallest error"):
        assert line in text
    assert str(export.parent) not in text


def test_missing_export_names_the_source(tmp_path):
    with pytest.raises(FileNotFoundError, match="phmsa.dot.gov"):
        resolve_export(tmp_path / "missing.txt")
