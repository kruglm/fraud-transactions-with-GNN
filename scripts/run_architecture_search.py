"""Run a staged architecture search, with a validation lock before test inference."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.artifacts import json_write
from fraudgnn.config import load_config, merge
from run_message_capacity import run_stage
from run_message_study import assignments


def tagged(spec, role, axis, value, parent=None):
    return {**spec, "search_role": role, "search_axis": axis, "search_value": value, "search_parent": parent}


def prior_models(base):
    models = base["experiment"]["models"]
    prior = json.loads((ROOT/"results/message_passing/capacity/capacity_selection.json").read_text())["final_trials"]
    return {**models, **{name: prior[name] for name in ("wide_graph", "wide_neighbors", "tuned_mlp")}}


def core_trials(base):
    models = prior_models(base)
    defaults = base["architecture_search"]["neighborhood"]

    def neural(role, axis, value, **model):
        return tagged({"family": "neural", "model": merge(defaults, model)}, role, axis, value)

    aggregation = {
        kind: {"neighbor_aggregation": kind} for kind in ("mean", "sum", "attention", "gru", "transformer")
    }
    aggregation.update({"weighted_mean": {"decay": "fixed"},
                        "attention_decay": {"neighbor_aggregation": "attention", "decay": "fixed"},
                        "relation_attention": {"relation_mix": "attention"}})
    neighbors = {f"neighbor_{kind}": neural("neighbor", "aggregation", kind, **settings)
                 for kind, settings in aggregation.items()}
    hybrids = {f"hybrid_{mode}": neural("hybrid", "entity_merge", mode, embeddings=True, entity_merge=mode)
               for mode in ("mean", "concat", "attention", "weights")}
    hybrids["hybrid_frequency"] = neural("hybrid", "entity_merge", "frequency", embeddings=True, entity_frequency=True)
    hybrids["hybrid_temporal_attention"] = neural("hybrid", "aggregation", "attention_decay", embeddings=True,
                                                 neighbor_aggregation="attention", decay="fixed")
    classical = {}
    for mode, operator in (("homo", "sage"), ("homo", "gatv2"), ("homo", "gin"), ("homo", "graphconv"),
                           ("relational", "sage"), ("relational", "gatv2"), ("relational", "graphconv")):
        variant = merge(models["sage"], {"model": {"mode": mode, "operator": operator, "aggregation": "auto",
                                                   "hidden": 64, "sampling": {"fanout": [-1, 5]}}})
        classical[f"{mode}_{operator}"] = tagged(variant, "classical", "operator", f"{mode}_{operator}")
    temporal = {f"prior_{name}": tagged(models[name], "temporal", "prior", name)
                for name in ("wide_graph", "wide_neighbors", "decay_relation_fixed", "decay_relation_learned")}
    controls = {}
    for width in (64, 128):
        for role, embeddings in (("root", False), ("entity", True)):
            controls[f"{role}_{width}"] = neural(role, "width", width, hidden=width, embeddings=embeddings,
                                                  temporal_depth=0)
    for name in ("mlp_raw", "mlp_embeddings", "tuned_mlp"):
        variant = merge(models[name], {"model": {"hidden": models[name]["model"].get("hidden", 64)}})
        controls[name] = tagged(variant, "mlp", "control", name)
    return {"aggregation": neighbors, "entity_merge": hybrids, "classical": classical,
            "temporal": temporal, "controls": controls}


def ranked(scores, variants, role):
    candidates = [name for name, spec in variants.items() if spec["search_role"] == role]
    return sorted(candidates, key=lambda name: (-scores[name], variants[name]["model"].get("hidden", 64), name))


def adjust(anchor, axis, value, *, model=None, train=None):
    name, spec = anchor
    updated = merge(spec, {"model": model or {}, "train": train or {}})
    return tagged(updated, spec["search_role"], axis, value, name)


def axis_trials(base, specs, scores):
    plan = base["architecture_search"]
    nr = ranked(scores, specs, "neighbor")[0]
    hy = ranked(scores, specs, "hybrid")[0]
    roots = ranked(scores, specs, "root")[0]
    anchor, embedded, root = (nr, specs[nr]), (hy, specs[hy]), (roots, specs[roots])
    widths = {f"{variant[1]['search_role']}_width_{width}": adjust(variant, "width", width, model={"hidden": width})
              for variant in (anchor, embedded, root) for width in plan["widths"]}
    depths = {}
    for depth in plan["depths"]:
        sharing = ("shared",) if depth == 1 else ("shared", "independent", "partial")
        for mode in sharing:
            depths[f"neighbor_depth_{depth}_{mode}"] = adjust(anchor, "depth", depth, model={
                "temporal_depth": depth, "depth_sharing": mode}, train={"batch_size": 128, "eval_batch_size": 128})
    fanouts = {f"neighbor_fanout_{size}": adjust(anchor, "fanout", size, model={"temporal_fanout": size},
                                               train={"eval_batch_size": 128, "batch_size": 128})
               for size in plan["fanouts"]}
    if plan.get("relation_fanout"):
        fanouts["typed_fanout"] = adjust(anchor, "sampling", "per_relation", model={"temporal_relation_fanout": plan["relation_fanout"]})
    methods = {
        "random": {"temporal_sampler": "random"}, "stratified": {"temporal_sampler": "stratified"},
        "mixed": {"temporal_sampler": "mixed"},
        "2nd_fanout_3": {"temporal_depth": 2, "temporal_deeper_fanout": 3},
    }
    time_modes = {mode: {"time_encoding": mode} for mode in ("none", "log", "fourier", "learned")}
    time_modes.update({"horizon_24": {"horizon_hours": 24}, "horizon_168": {"horizon_hours": 168}})
    decay_anchor = anchor
    if anchor[1]["model"]["neighbor_aggregation"] in {"gru", "transformer"}:
        decay_anchor = ("neighbor_weighted_mean", specs["neighbor_weighted_mean"])
    temporal = {f"encoding_{mode}": adjust(anchor, "time_encoding", mode, model=settings)
                for mode, settings in time_modes.items()}
    for kind, changes in {"fixed_relation": {"decay": "fixed", "tau_by_relation": {
            "default": 24, "card1": 168, "card2": 168, "P_emaildomain": 168}},
            "learned_shared": {"decay": "learned", "per_relation_tau": False},
            "learned_relation": {"decay": "learned", "per_relation_tau": True}}.items():
        temporal[f"decay_{kind}"] = adjust(decay_anchor, "decay", kind, model=changes)
    mixes = {mode: {"relation_mix": mode} for mode in ("mean", "sum", "weights", "attention")}
    mixes.update({"relation_separate": {"relation_transform": "separate"}, "no_relation_types": {"relation_types": False}})
    relation = {f"mix_{mode}": adjust(anchor, "relation", mode, model=settings) for mode, settings in mixes.items()}
    untyped_anchor = anchor if anchor[1]["model"]["neighbor_aggregation"] not in {"gru", "transformer"} else (
        "neighbor_mean", specs["neighbor_mean"])
    relation["mix_untyped"] = adjust(untyped_anchor, "relation", "untyped", model={
        "relation_mix": "untyped", "relation_types": False, "relation_transform": "shared"})
    fusion = {f"root_{mode}": adjust(anchor, "root_fusion", mode, model={"root_fusion": mode})
              for mode in ("sum", "concat", "gate")}
    fusion.update({"residual_off": adjust(anchor, "residual", False, model={"residual": False}),
                   "normalization_off": adjust(anchor, "normalization", "none", model={"normalization": "none"})})
    embedding = {f"entity_dim_{size}": adjust(embedded, "entity_dim", size, model={"entity_dim": size})
                 for size in plan["entity_dims"]}
    optimization = {f"opt_{name}": adjust(anchor, "optimization", name, **changes)
                    for name, changes in plan["optimization"].items()}
    return dict(width=widths, depth=depths, fanout=fanouts, time=temporal, relation=relation, fusion=fusion,
                sampling={f"sample_{mode}": adjust(anchor, "sampling", mode, model=settings)
                          for mode, settings in methods.items()}, entity_dim=embedding, optimization=optimization)


def refinement_trials(base, screened, scores):
    result = {}
    optimizers = {name: score for name, score in scores.items() if screened[name]["search_axis"] == "optimization"}
    best_opt = max(optimizers, key=lambda name: (optimizers[name], name))
    options = base["architecture_search"]["optimization"][screened[best_opt]["search_value"]]
    depth_options = [name for name in screened if screened[name]["search_axis"] == "depth" and screened[name]["search_value"] > 1]
    deep = max(depth_options, key=lambda name: (scores[name], -screened[name]["search_value"], name), default=None)
    best_depth = screened[deep]["search_value"] if deep else None
    for role, quota in (("neighbor", 4), ("hybrid", 3), ("classical", 2), ("temporal", 2),
                        ("root", 3), ("entity", 2), ("mlp", 2)):
        candidates = ranked(scores, screened, role)
        if role == "neighbor" and best_depth is not None:
            candidates = [name for name in candidates if screened[name]["search_axis"] != "depth"
                          or screened[name]["search_value"] <= best_depth]
        best, *other = candidates
        result[role] = {}
        distinct = set()
        for candidate in (best, *other):
            spec = screened[candidate]
            identity = json.dumps({key: value for key, value in spec.items() if not key.startswith("search_")}, sort_keys=True)
            if identity not in distinct:
                result[role][candidate] = spec
                distinct.add(identity)
            if len(distinct) == quota:
                break
        if options and role in {"classical", "temporal", "hybrid", "root", "entity", "mlp"}:
            result[role][f"{role}_optimized"] = adjust((best, screened[best]), "optimization_transfer",
                                                        screened[best_opt]["search_value"], **options)
    # Keep one paired depth/sharing contrast at the longer training budget.
    depth = result["neighbor"]
    if deep is not None:
        depth["neighbor_depth_1_shared"] = screened["neighbor_depth_1_shared"]
        for name in depth_options:
            if screened[name]["search_value"] == best_depth:
                depth[name] = screened[name]
        # A wider deep model tests an interaction between the two one-factor sweeps.
        # The depth limit keeps the larger activation tensors practical on a T4.
        ceiling = 128 if best_depth <= 2 else 96
        widths = [name for name in screened if screened[name]["search_role"] == "neighbor"
                  and screened[name]["search_axis"] == "width" and 64 < screened[name]["search_value"] <= ceiling]
        if widths:
            width = screened[max(widths, key=scores.get)]["search_value"]
            depth["neighbor_wider_deep"] = adjust((deep, screened[deep]), "interaction", "width_depth",
                                                   model={"hidden": width})
    for name in ("neighbor_mean", "neighbor_weighted_mean", "neighbor_attention", "neighbor_attention_decay",
                 "neighbor_transformer"):
        depth[name] = screened[name]
    wide_neighbors = [name for name in screened if screened[name]["search_role"] == "neighbor"
                      and screened[name]["search_axis"] == "width" and screened[name]["search_value"] >= 192]
    if wide_neighbors:
        widest_candidate = max(wide_neighbors, key=scores.get)
        depth[widest_candidate] = screened[widest_candidate]
    hybrid_widths = [name for name in screened if screened[name]["search_role"] == "hybrid"
                     and screened[name]["search_axis"] == "width"]
    entity_dims = [name for name in screened if screened[name]["search_axis"] == "entity_dim"]
    if hybrid_widths and entity_dims:
        width = max(hybrid_widths, key=scores.get)
        dim = screened[max(entity_dims, key=scores.get)]["search_value"]
        if dim != screened[width]["model"]["entity_dim"]:
            result["hybrid"]["hybrid_width_entity_dim"] = adjust((width, screened[width]), "interaction",
                                                                 "width_entity_dim", model={"entity_dim": dim})
    return result


def finalists(base, variants, scores, parameter_counts):
    names = {"root": "root_only", "entity": "entity_only", "neighbor": "neighbor_only", "hybrid": "full_gnn",
             "mlp": "best_mlp", "classical": "best_classical", "temporal": "legacy_temporal"}
    selected = {role: ranked(scores, variants, role)[0] for role in names}
    final = {name: variants[selected[role]] for role, name in names.items()}
    models = base["experiment"]["models"]
    final["lgb_history"] = tagged(models["lightgbm_history"], "tree", "control", "history")
    final["catboost"] = tagged(models["catboost_raw"], "tree", "control", "raw")
    matched = (selected["neighbor"], final["neighbor_only"])
    hybrid = final["full_gnn"]["model"]
    entity_settings = {key: hybrid[key] for key in ("entity_dim", "entity_merge", "entity_frequency") if key in hybrid}
    final["matched_root"] = adjust(matched, "matched_factorial", "root", model={"temporal_depth": 0})
    final["matched_entity"] = adjust(matched, "matched_factorial", "entity", model={
        **entity_settings, "temporal_depth": 0, "embeddings": True})
    final["matched_full"] = adjust(matched, "matched_factorial", "full", model={**entity_settings, "embeddings": True})
    roots = ranked(scores, variants, "root")
    reference = parameter_counts.get(selected["neighbor"])
    if reference and all(parameter_counts.get(name) for name in roots):
        same_size = min(roots, key=lambda name: (abs(parameter_counts[name]-reference), -scores[name], name))
        if same_size != selected["root"]:
            selected["parameter_matched_root"] = same_size
            final["parameter_matched_root"] = variants[same_size]
    return selected, final


def locked_write(path, document):
    if path.exists() and json.loads(path.read_text()) != document:
        raise ValueError(f"{path} differs from the computed selection")
    json_write(path, document)


def run_groups(base, output, groups, phase):
    settings = base["architecture_search"][phase]
    options = {"validation_score_fraction": 0.5, "validation_stop_max_targets": settings["targets"]}
    profile = merge(base, {"capacity": {"validation_targets": settings["targets"]},
                           "experiment": {"collect_history_slices": False, "phase_overrides": {"screening": {"evaluation": options}}}})
    scores, variants, counts = {}, {}, {}
    for name, group in groups.items():
        chunk_size = 1 if name == "depth" else 9
        for start in range(0, len(group), chunk_size):
            chunk = dict(list(group.items())[start:start+chunk_size])
            stage = output/f"{name}_{start//chunk_size+1}"
            print(f"{stage}: {len(chunk)} trials × {len(settings['seeds'])} seeds", flush=True)
            scores.update(run_stage(profile, stage, chunk, settings["budget"], settings["seeds"], settings["epochs"]))
            variants.update(chunk)
            summary_path = stage/f"seed_{settings['seeds'][0]}"/"research_summary.json"
            for candidate, result in json.loads(summary_path.read_text())["models"].items():
                counts[candidate] = result["training"].get("trainable_parameters")
    return variants, scores, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT/"configs/architecture_search/profile.yaml", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--until", choices=("core", "screening", "refinement", "final"), default="final")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    base = merge(load_config(args.config), assignments(args.set))
    output = args.output.resolve()
    plan = base["architecture_search"]
    cores, scores, counts = run_groups(base, output/"A", core_trials(base), "screening")
    locked_write(output/"screening_core.json", {"models": cores, "scores": scores, "trainable_parameters": counts})
    if args.until == "core":
        return
    scopes, expansion_scores, expansion_counts = run_groups(base, output/"A", axis_trials(base, cores, scores), "screening")
    screened, scores = cores | scopes, scores | expansion_scores
    locked_write(output/"screening.json", {"models": screened, "scores": scores,
                                         "trainable_parameters": counts | expansion_counts})
    if args.until == "screening":
        return
    refined, scores, counts = run_groups(base, output/"B", refinement_trials(base, screened, scores), "refinement")
    refinement = output/"refinement.json"
    locked_write(refinement, {"models": refined, "scores": scores, "trainable_parameters": counts})
    if args.until == "refinement":
        return
    selected, final = finalists(base, refined, scores, counts)
    locked_write(output/"architecture_lock.json", {
        "criterion": "highest mean early-window validation AP across refinement seeds per role, then smaller width and name",
        "selected": selected, "finalists": final, "refinement_sha256": hashlib.sha256(refinement.read_bytes()).hexdigest(),
    })
    # The legacy test is scored only after this immutable lock. Full validation
    # scores are saved so that both untouched late windows can be reconstructed.
    options = {"validation_windows": plan["final"]["validation_windows"]}
    final_config = merge(base, {"capacity": {"validation_targets": plan["refinement"]["targets"]},
                               "train": {"track_active_parameters": True}, "evaluation": {"max_targets": None},
                               "experiment": {"phase_overrides": {"final": {"evaluation": options}}}})
    run_stage(final_config, output/"C"/"locked", final, plan["final"]["budget"], plan["final"]["seeds"],
              final_config["train"]["epochs"], allow_test=True)


if __name__ == "__main__":
    main()
