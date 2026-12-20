"""Reproduce the CA1 manuscript from the repository root."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "src/results"
EXPERIMENTS = {
    "binary": ("binary.recompute_panel_data", "binary", "--out"),
    "cue-exchange": ("cue_exchange", "preprint/figure_2", "--output"),
    "exchange-events": ("exchange_events", "preprint/remapping_dynamics", "--output"),
    "track-map": ("figure3_circular_heatmap", "preprint/figure3_circular_heatmap", None),
    "dropout": ("input_dropout", "preprint/figure_3", "--output"),
    "sensitivity": ("figure4_parameter_sensitivity", "preprint/figure4_parameter_sensitivity", None),
    "retention": ("retention_evolution.search", "retention_evolution", "--output"),
    "population-size": ("population_size.run", "population_size", "--output"),
    "binary-replication": ("binary_replication.run", "binary_replication", "--output"),
    "retention-validation": ("retention_validation.run", "retention_validation", "--output"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    sim = commands.add_parser("simulate", help="run the published protocol into a separate results directory")
    sim.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    sim.add_argument("--workers", type=int, default=1, help="parallel retention candidates")
    sim.add_argument("--results", type=Path, default=ROOT / "runs/results")
    for action in ("figures", "evaluate"):
        cmd = commands.add_parser(action, help="use saved arrays or the results of a complete rerun")
        cmd.add_argument("--results", type=Path, default=REFERENCE)
        cmd.add_argument("--out", type=Path, default=ROOT / "runs" / action)
    args = parser.parse_args()
    results = args.results.resolve()
    out = getattr(args, "out", ROOT / "runs/plots").resolve()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), MPLBACKEND="Agg",
               KAM_PLOTS=str(out), KAM_RESULTS=str(results))
    env.setdefault("MPLCONFIGDIR", str(ROOT / "runs/matplotlib"))

    def run(module, *options):
        subprocess.run([sys.executable, "-m", "experiments." + module, *map(str, options)],
                       cwd=ROOT, env=env, check=True)

    if args.action == "simulate":
        if results == REFERENCE:
            parser.error("Choose a results directory distinct from the manuscript reference data.")
        names = EXPERIMENTS if args.experiment == "all" else [args.experiment]
        for name in names:
            module, folder, flag = EXPERIMENTS[name]
            options = [flag, results / folder] if flag else []
            if name == "retention":
                options.extend(["--workers", args.workers])
            run(module, *options)
            if name in ("binary-replication", "retention-validation"):
                package = name.replace("-", "_")
                run(package + ".report", "--output", results / folder)
                run(package + ".audit", "--output", results / folder)
        return
    out.mkdir(parents=True, exist_ok=True)
    if args.action == "evaluate":
        run("evaluate_paper", results, out / "summary.json")
        return
    run("binary.reproduce_panels", "--data", results / "binary/panel_data.pt", "--out", out / "panels")
    run("binary.compose_figures", "--panels", out / "panels", "--out", out)
    run("figure3_paper_ready")
    run("figure4_rule_diagram")
    run("figure4_paper_ready")
    if (results / "population_size/config.json").exists():
        run("population_size.run", "--plot-only", "--config", results / "population_size/config.json",
            "--output", results / "population_size", "--figure-output", out)
    for package in ("binary_replication", "retention_validation"):
        if (results / package / "summary.json").exists():
            run(package + ".report", "--output", results / package, "--figure-output", out)
    for suffix in ("pdf", "png"):
        subprocess.run(["rsvg-convert", "-b", "white", "-f", suffix,
                        *(["-w", "2200"] if suffix == "png" else []),
                        "-o", out / f"figure_4.{suffix}", out / "figure_4.svg"], check=True)


if __name__ == "__main__":
    main()
