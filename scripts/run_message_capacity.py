"""Run a staged validation-only capacity search, then retest locked variants."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.artifacts import json_write
from fraudgnn.config import load_config, merge
from check_message_study import verify
from run_message_study import assignments


GRAPH_FAMILIES = {"full", "decay_relation_fixed", "sage", "relational_sage"}


def run_stage(base, destination, models, budget, seeds, epochs, allow_test=False):
    phase = "final" if allow_test else "screening"
    plan = base["capacity"]
    stopping_minimum = base["train"].get("early_stopping_min_epochs", 1) if allow_test else max(1, epochs-2)
    options = {
        "train": {"epochs": epochs, "early_stopping_min_epochs": stopping_minimum},
        "evaluation": {"max_targets": base["evaluation"]["max_targets"] if allow_test else plan["validation_targets"],
                       "test": allow_test},
    }
    config = merge(base, {"experiment": {"phase_overrides": {phase: options}}})
    config["experiment"]["models"] = models
    config["experiment"]["capacity_stage"] = destination.parent.name if destination.name.startswith("w") else destination.name
    destination.mkdir(parents=True, exist_ok=True)
    spec = destination/"resolved_plan.yaml"
    data = yaml.safe_dump(config, sort_keys=False)
    if spec.exists() and spec.read_text() != data:
        raise ValueError(f"{destination}: existing trial plan differs; choose another output directory")
    spec.write_text(data)
    paths = [destination/f"seed_{seed}" for seed in seeds]
    pending = []
    for seed, path in zip(seeds, paths):
        if not (path/"research_summary.json").is_file():
            if path.exists():
                interrupted = destination/"interrupted"
                interrupted.mkdir(exist_ok=True)
                path.rename(interrupted/f"{path.name}_{time.time_ns()}")
            pending.append(seed)
    if pending:
        command = [sys.executable, "-u", str(ROOT/"scripts/run_message_study.py"), "--config", str(spec),
                   "--phase", phase, "--budget", str(budget), "--output", str(destination),
                   "--seeds", *map(str, pending), "--models", *models]
        subprocess.run(command, cwd=ROOT, check=True)
    for path in paths:
        verify(path, budget)
    summaries = [json.loads((path/"research_summary.json").read_text()) for path in paths]
    return {name: sum(summary["models"][name]["val"]["quality"]["average_precision"] for summary in summaries)/len(seeds)
            for name in models}


def width_variants(base_models, families, width):
    return {f"w{width}_{family}": merge(base_models[family], {"model": {"hidden": width}, "capacity_family": family})
            for family in families}


def winner(scores, variants, families, minimum_width=0):
    eligible = (name for name in scores if variants[name]["capacity_family"] in families
                and variants[name]["model"]["hidden"] >= minimum_width)
    return max(eligible, key=lambda name: (scores[name], -variants[name]["model"]["hidden"], name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/message_passing/capacity.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width-only", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()
    base = merge(load_config(args.config), assignments(args.overrides))
    output = args.output.resolve()
    plan, catalog = base["capacity"], base["experiment"]["models"]
    width_specs, width_scores = {}, {}
    for width in plan["widths"]:
        families = plan["width_models"]
        if width in plan["bipartite_widths"]:
            families = families+plan["bipartite_models"]
        variants = width_variants(catalog, families, width)
        width_specs.update(variants)
        width_scores.update(run_stage(base, output/"width"/f"w{width}", variants, plan["validation_budget"],
                                      plan["width_seeds"], plan["width_epochs"]))

    direct, mlps = {"full", "decay_relation_fixed"}, {"mlp_history"}
    widest = max(plan["widths"])
    for families, bracket in ((direct, plan["wider_models"]), (mlps, ["mlp_history"])):
        chosen = winner(width_scores, width_specs, families)
        if width_specs[chosen]["model"]["hidden"] == widest:
            for width in plan["extend_widths_if_best_at_upper_bound"]:
                new = width_variants(catalog, bracket, width)
                variants = {name: trial for name, trial in new.items() if name not in width_specs}
                if not variants:
                    continue
                suffix = "graph" if families == direct else "tabular"
                width_specs.update(variants)
                width_scores.update(run_stage(base, output/"extension"/f"w{width}_{suffix}", variants,
                                              plan["validation_budget"], plan["width_seeds"], plan["width_epochs"]))
    json_write(output/"width_scores.json", width_scores)
    if args.width_only:
        return

    minimum_width = min(width for width in plan["widths"] if width > min(plan["widths"]))
    graph_anchor = winner(width_scores, width_specs, direct, minimum_width)
    mlp_anchor = winner(width_scores, width_specs, mlps, minimum_width)
    refinements = {}
    roles = (
        ("graph", width_specs[graph_anchor], plan["graph_refinements"]),
        ("mlp", width_specs[mlp_anchor], plan["mlp_refinements"]),
    )
    for family, anchor, options in roles:
        for name, changes in options.items():
            refinements[f"{family}_{name}"] = merge(anchor, changes)
    if "decay" in width_specs[graph_anchor]["model"]:
        decay_alternative = {"decay": "uniform"}
    else:
        decay_alternative = catalog["decay_relation_fixed"]["model"]
    refinements["graph_decay_alternative"] = merge(width_specs[graph_anchor], {"model": decay_alternative})
    embedded_name = winner(width_scores, width_specs, {"mlp_embeddings"}, minimum_width)
    for size in plan["categorical_embedding_widths"]:
        refinements[f"embedded_dim_{size}"] = merge(width_specs[embedded_name], {"model": {"embedding_dim": size}})
    refined_scores = run_stage(base, output/"refinement", refinements, plan["validation_budget"],
                               plan["refinement_seeds"], plan["refinement_epochs"])
    chosen_graph = winner(refined_scores, refinements, direct)
    chosen_mlp = winner(refined_scores, refinements, mlps | {"mlp_embeddings"})
    wide = refinements[chosen_graph]
    common = {key: value for key, value in wide["model"].items() if key in {"hidden", "head_layers", "dropout"}}
    matched = {"model": common, "train": wide.get("train", {})}
    final = {"wide_graph": wide, "tuned_mlp": refinements[chosen_mlp],
             "wide_neighbors": merge(wide, {"model": {"embeddings": False}}),
             **{f"matched_{role}": merge(catalog[name], matched)
                for role, name in (("root", "root_only"), ("entities", "entity_only"), ("mlp_history", "mlp_history"))}}
    # Native GraphSAGE is promoted only if it led the equal-length width screen.
    best_screen_graph = winner(width_scores, width_specs, GRAPH_FAMILIES, minimum_width)
    if width_specs[best_screen_graph]["capacity_family"] in plan["bipartite_models"]:
        final["wide_bipartite"] = width_specs[best_screen_graph]
    lock = {
        "width_validation_ap": width_scores, "refinement_validation_ap": refined_scores,
        "graph_anchor": graph_anchor, "mlp_anchor": mlp_anchor,
        "selected_graph": chosen_graph, "selected_mlp": chosen_mlp,
        "bipartite_promotion": best_screen_graph if "wide_bipartite" in final else None,
        "stage_epochs": {"width": plan["width_epochs"], "refinement": plan["refinement_epochs"],
                         "final": base["train"]["epochs"]},
        "final_trials": final,
    }
    lockfile = output/"capacity_selection.json"
    if lockfile.is_file() and json.loads(lockfile.read_text()) != lock:
        raise ValueError("The capacity lock differs from a prior run")
    json_write(lockfile, lock)
    base["experiment"]["capacity_selection"] = lock
    run_stage(base, output/"final", final, plan["final_budget"], plan["final_seeds"], base["train"]["epochs"], allow_test=True)


if __name__ == "__main__":
    main()
