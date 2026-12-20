"""Rebuild supplementary figures and summaries from read-only simulation results."""

import json
from pathlib import Path
import sys

from experiments.binary_replication import report as binary_replication
from experiments.population_size import run as population_size
from experiments.retention_validation import report as retention_validation


def rebuild(results, output):
    source = results / "population_size"
    if (source / "config.json").is_file():
        config = json.loads((source / "config.json").read_text())
        records = population_size.read_results(source, config)
        destination = output / source.name
        destination.mkdir(parents=True, exist_ok=True)
        population_size.summarize(destination, config, records)
        population_size.plot(output, config, records)

    source = results / "binary_replication"
    if (source / "config.json").is_file():
        config, records = binary_replication.load(source)
        destination = output / source.name
        destination.mkdir(parents=True, exist_ok=True)
        binary_replication.summarize(destination, config, records)
        binary_replication.plot(output, config, records)

    source = results / "retention_validation"
    if (source / "config.json").is_file():
        config = json.loads((source / "config.json").read_text())
        records = retention_validation.summarize(source, config, output / source.name)
        retention_validation.plot(output, config, records)


if __name__ == "__main__":
    rebuild(*map(Path, sys.argv[1:]))
