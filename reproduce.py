"""Reproduce the CA1 manuscript from the repository root."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "src/results"
ABLATION_REFERENCE = ROOT / "media/ca1_ablation/revised"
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
    "ca1-ablation": ("ca1_ablation.run", "ca1_ablation", "--out"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    sim = commands.add_parser("simulate", help="run the published protocol into a separate results directory")
    sim.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    sim.add_argument("--workers", type=int, default=1, help="parallel retention candidates")
    sim.add_argument("--results", type=Path, default=ROOT / "runs/results")
    paper = commands.add_parser("paper", help="build the current manuscript with the archived figure files")
    paper.add_argument("--out", type=Path, default=ROOT / "runs/paper")
    for action in ("figures", "evaluate"):
        cmd = commands.add_parser(action, help="use saved arrays or the results of a complete rerun")
        cmd.add_argument("--results", type=Path, default=REFERENCE)
        cmd.add_argument("--out", type=Path, default=ROOT / "runs" / action)
    args = parser.parse_args()
    out = getattr(args, "out", ROOT / "runs/plots").resolve()
    if args.action == "paper":
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["latexmk", "-cd", "-pdf", f"-outdir={out}",
                        "-interaction=nonstopmode", "-halt-on-error",
                        str(ROOT / "article/main/main.tex")], cwd=ROOT, check=True)
        print(out / "main.pdf")
        return
    results = args.results.resolve()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), MPLBACKEND="Agg",
               KAM_PLOTS=str(out), KAM_RESULTS=str(results))
    env.setdefault("MPLCONFIGDIR", str(ROOT / "runs/matplotlib"))

    def run(module, *options):
        subprocess.run([sys.executable, "-m", "experiments." + module, *map(str, options)],
                       cwd=ROOT, env=env, check=True)

    if args.action == "simulate":
        if results == REFERENCE or results.is_relative_to(REFERENCE):
            parser.error("Choose a simulation directory outside the manuscript reference data.")
        names = EXPERIMENTS if args.experiment == "all" else [args.experiment]
        for name in names:
            module, folder, flag = EXPERIMENTS[name]
            destination = results / folder
            options = [flag, destination] if flag else []
            if name == "retention":
                options.extend(["--workers", args.workers])
            if name == "ca1-ablation":
                run(module, "pilot", *options)
                run(module, "full", *options)
                run("ca1_ablation.plot_dose", "--archive", destination / "full",
                    "--out", destination / "dose")
                continue
            run(module, *options)
            if name in ("binary-replication", "retention-validation"):
                package = name.replace("-", "_")
                run(package + ".report", "--output", destination)
                run(package + ".audit", "--output", destination)
            if name == "population-size":
                run("population_size.audit", destination)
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
    run("rebuild_followup_figures", results, out)
    if (results / "binary_replication/config.json").is_file():
        run("binary.paper_controls", "--input", results / "binary_replication", "--output", out)
    ablation = (ABLATION_REFERENCE if results == REFERENCE else results / "ca1_ablation") / "full"
    if (ablation / "summary.json").is_file():
        run("ca1_ablation.plot_dose", "--archive", ablation, "--out", out / "ca1_ablation")
    for suffix in ("pdf", "png"):
        subprocess.run(["rsvg-convert", "-b", "white", "-f", suffix,
                        *(["-w", "2200"] if suffix == "png" else []),
                        "-o", out / f"figure_4.{suffix}", out / "figure_4.svg"], check=True)


if __name__ == "__main__":
    main()
