"""Compare a complete simulation rerun and rebuilt figure tables with the archive."""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "src/results"
ABLATION = ROOT / "media/ca1_ablation/revised"
EVIDENCE = ROOT / "article/main/evidence"


def compare_arrays(reference, rebuilt):
    with np.load(reference) as expected, np.load(rebuilt) as actual:
        if expected.files != actual.files:
            raise AssertionError(f"Different array names in {rebuilt}")
        for name in expected.files:
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=f"{rebuilt}: {name}")


def compare_json(reference, rebuilt, keys=None):
    expected = json.loads(reference.read_text())
    actual = json.loads(rebuilt.read_text())
    if keys is not None:
        expected = {key: expected[key] for key in keys}
        actual = {key: actual[key] for key in keys}
    if actual != expected:
        raise AssertionError(f"Different values in {rebuilt}")


def compare_table(reference, rebuilt):
    # Ignore platform-specific newline encodings in tabular source data.
    if reference.read_text() != rebuilt.read_text():
        raise AssertionError(f"Different values in {rebuilt}")


def verify(results, figures):
    binary = results / "binary"
    validation = json.loads((binary / "validation.json").read_text())
    if not validation["exact_source_match"] or not (binary / "panel_data.pt").is_file():
        raise AssertionError("The historical binary panel replay is missing or failed")

    for folder in ("figure_2", "remapping_dynamics", "figure3_circular_heatmap", "figure_3"):
        relative = Path("preprint") / folder / "arrays.npz"
        compare_arrays(REFERENCE / relative, results / relative)
    relative = Path("preprint/figure4_parameter_sensitivity/source_data.csv")
    compare_table(REFERENCE / relative, results / relative)

    for rule in ("base", "err2"):
        relative = Path("retention_evolution") / rule
        compare_json(REFERENCE / relative / "history.json", results / relative / "history.json")
        for setting in ("baseline", "optimized"):
            arrays = relative / setting / "arrays.npz"
            compare_arrays(REFERENCE / arrays, results / arrays)

    followups = {
        "binary_replication": ("seed_*/inputs.npz", "seed_*/arrays.npz"),
        "population_size": ("ca1_*/seed_*/arrays.npz",),
        "retention_validation": ("development/ca1_*/seed_*/*.npz", "test/ca1_*/seed_*/*.npz"),
    }
    for experiment, patterns in followups.items():
        reference = REFERENCE / experiment
        rebuilt = results / experiment
        for pattern in patterns:
            for path in sorted(reference.glob(pattern)):
                compare_arrays(path, rebuilt / path.relative_to(reference))
        compare_json(reference / "summary.json", rebuilt / "summary.json")

    reference = REFERENCE / "retention_validation"
    rebuilt = results / "retention_validation"
    compare_json(reference / "history.json", rebuilt / "history.json")
    compare_json(reference / "selected.json", rebuilt / "selected.json",
                 keys=("parameters", "development_metrics", "history_sha256", "candidates_evaluated"))

    for phase in ("pilot", "full"):
        compare_json(ABLATION / phase / "summary.json", results / "ca1_ablation" / phase / "summary.json")
        for path in sorted((ABLATION / phase).glob("seed_*.npz")):
            compare_arrays(path, results / "ca1_ablation" / phase / path.name)
    compare_table(EVIDENCE / "dose_summary.csv", results / "ca1_ablation/dose/dose_summary.csv")

    compare_json(EVIDENCE / "assignment_summary.json", figures / "assignment_summary.json")
    compare_table(EVIDENCE / "assignment_source_data.csv", figures / "assignment_source_data.csv")
    compare_table(EVIDENCE / "dose_summary.csv", figures / "ca1_ablation/dose_summary.csv")
    for experiment in followups:
        compare_json(REFERENCE / experiment / "summary.json", figures / experiment / "summary.json")
    print("Historical binary replay, simulation arrays, parameter searches, summaries and figure tables match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "runs/results")
    parser.add_argument("--figures", type=Path, default=ROOT / "runs/figures")
    args = parser.parse_args()
    verify(args.results, args.figures)
