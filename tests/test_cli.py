import logging

from pipeline_clustering import cli


def test_cli_writes_the_report_and_figures(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    log = tmp_path / "out" / "output.log"
    args = ["--n-segments", "300", "--figures-dir", str(tmp_path), "--output-log", str(log)]
    assert cli.main(args) == 0
    text = log.read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("SIMULATED data")
    assert "Cluster Profiles:" in text
    assert "high-risk transitions" in text
    assert (tmp_path / "pipeline_dendrogram.png").stat().st_size > 0
    assert (tmp_path / "pipeline_clusters_spatial.png").stat().st_size > 0
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)


def test_cli_rejects_fewer_than_two_clusters(tmp_path):
    args = ["--n-clusters", "1", "--no-figures", "--output-log", str(tmp_path / "o.log")]
    assert cli.main(args) == 2
