"""One-factor validation sensitivity followed by one locked retrospective test."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "reference": [], "small_step": ["hybrid.cycle_step=0.15"], "medium_step": ["hybrid.cycle_step=0.3"],
    "clipped": ["hybrid.cycle_clip=2.0"], "sqrt_class_weight": ["train.positive_weight_power=0.5"],
    "unweighted": ["train.positive_weight_power=0.0"],
}


def run(output, settings):
    command = [sys.executable, "-u", str(ROOT/"scripts/run_hybrids.py"), "--config",
               str(ROOT/"configs/confirmatory/alternating.yaml"), "--output", str(output)]
    for override in settings:
        command.extend(("--set", override))
    subprocess.run(command, cwd=ROOT, check=True)
    return json.loads((output/"seed_42/research_summary.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    results = []
    for variant, settings in VARIANTS.items():
        summary = run(output/variant, settings)
        metric = summary["models"]["alternating_residual"]["val"]["quality"]["average_precision"]
        results.append({"variant": variant, "settings": settings, "validation_ap": metric})
    selected = max(results, key=lambda row: row["validation_ap"])
    (output/"locked_alternating_selection.json").write_text(json.dumps({"selected": selected, "comparisons": results}, indent=2)+"\n")
    run(output/"selected-test", [*selected["settings"], "evaluation.test=true"])


if __name__ == "__main__":
    main()
