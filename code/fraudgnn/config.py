import copy
from pathlib import Path

import yaml


def merge(base, overrides):
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path, parents=()):
    path = Path(path).resolve()
    if path in parents:
        raise ValueError(f"Circular configuration inheritance: {path}")
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    inheritance = values.pop("extends", [])
    if isinstance(inheritance, str):
        inheritance = [inheritance]
    config = {}
    for parent in inheritance:
        config = merge(config, load_config(path.parent / parent, (*parents, path)))
    return merge(config, values)


def relations(config):
    resolved = []
    for item in config["graph"]["relations"]:
        if isinstance(item, str):
            item = {"name": item, "columns": [item]}
        name = item["name"]
        columns = item["columns"]
        missing = item.get("missing", config["graph"]["missing"])
        if not name or name == "transaction" or not columns:
            raise ValueError(f"Invalid relation: {item}")
        if missing not in {"drop", "node"}:
            raise ValueError(f"Invalid missing policy for {name}: {missing}")
        resolved.append((name, tuple(columns), missing))
    if len({name for name, _, _ in resolved}) != len(resolved):
        raise ValueError("Relation names must be unique")
    return resolved
