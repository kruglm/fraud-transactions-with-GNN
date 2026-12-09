"""Resolve every experiment profile and expand every plan without accessing data."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"code")]

from fraudgnn.config import load_config, relations
from fraudgnn.data import validate_protocol
from run import variants


def main():
    total = 0
    for path in sorted((ROOT/"configs").rglob("*.yaml")):
        value = load_config(path)
        if "base" in value:
            resolved = list(variants(SimpleNamespace(config=None, plan=path)))
            if not resolved:
                raise ValueError(f"Empty experiment plan: {path}")
        elif "protocol" in value:
            resolved = [value]
        else:
            continue
        for config in resolved:
            validate_protocol(config)
            relations(config)
            model = config["model"]
            if len(model["sampling"]["fanout"]) < model["layers"] or min(model["sampling"]["fanout"]) < 0:
                raise ValueError(f"Invalid fanout in {path}")
            total += 1
    print(f"Validated {total} resolved experiment configurations")


if __name__ == "__main__":
    main()
