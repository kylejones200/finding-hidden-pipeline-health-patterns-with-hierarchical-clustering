# Finding Hidden Pipeline Health Patterns with Hierarchical Clustering

Companion code for the Medium article
[Finding Hidden Pipeline Health Patterns with Hierarchical Clustering](https://medium.com/@kyle-t-jones/finding-hidden-pipeline-health-patterns-with-hierarchical-clustering-e9d3d08e2931).
The post as published is in [`article.md`](article.md).

## What the code computes

Ward clustering of gas transmission and gathering operators by the incidents they reported to PHMSA
from 2010 to 2025, and three checks on whether the clusters mean anything:

- **Features** per operator with at least 20 reports: the share of each of PHMSA's eight cause
  categories, median maximum operating pressure, and the shares of reports that were in a high
  consequence area, offshore, or at a compressor, regulator or metering station.
- **No gaps that depend on the cause.** Every input column is filled for every cause; the log prints
  the table. Coating, cathodic protection, pipe size and installation year are filled for some causes
  more than others, so they are not read.
- **Checks**: silhouette against shuffled features, stability under resampling of each operator's
  reports, and whether clusters built on 2010-2017 predict the cause mix of 2018-2025.

The table describes operators' reported incidents. It holds no inspection, cathodic protection or
soil measurements and says nothing about the condition of pipe that did not fail. Shares do not
account for how many miles an operator runs.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
# download the PHMSA export into data/ (see data/README.md)
uv run python -m pipeline_clustering   # output.log and figures/
uv run pytest -q                       # offline, no download needed
```

`--phmsa FILE` or `MEDIUM_DATA_DIR=FOLDER` reads the export from elsewhere.

## Results

1,983 incidents by 257 operators; 28 operators with at least 20 reports hold 1,335 of them. From
[`output.log`](output.log):

| Check | Result |
| --- | --- |
| Silhouette, 5 clusters | 0.185; shuffled features median 0.127 (5-95% 0.092-0.172) |
| Silhouette by cluster count | best at 3 (0.403), then 2 (0.383) |
| Adjusted Rand index under resampling, 5 clusters | median 0.29 (5-95% 0.15-0.61) |
| Error predicting 2018-2025 cause mix, 19 operators | all-operator mean 0.333, cluster mean 0.353, operator's own past 0.371 |

Two groups stand apart: three operators with 73-88% corrosion reports, and two with mostly
excavation damage. The other three clusters are weakly separated and change when reports are
resampled. Clusters from 2010-2017 reports predict later cause mixes worse than the mean of all
operators.

![Operator dendrogram](figures/operator_dendrogram.png)

![Incident locations by operator cluster](figures/operator_incident_map.png)

## Data

PHMSA Gas Transmission and Gathering Incident Data, January 2010 to present (public). The file has
staff contacts, so it is git-ignored and only the listed columns are read. `tests/fixtures/` holds
those columns for 14 operators.

## Layout

```
src/pipeline_clustering/   config, phmsa, clustering, plotting, cli
tests/                     offline tests on a real fixture
data/README.md             how to get the export
```

## License

MIT, see [LICENSE](LICENSE).
