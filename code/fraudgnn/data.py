import hashlib
import json
import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from filelock import FileLock

from .config import relations

FILES = ("train_transaction.csv", "train_identity.csv")
METADATA = {"TransactionID", "TransactionDT", "isFraud"}
COURSEWORK_RELATIONS = (
    "card1", "card2", "card3", "card4", "card5", "card6",
    "ProductCD", "addr1", "addr2", "P_emaildomain", "R_emaildomain",
)
CATEGORY_COLUMNS = set(COURSEWORK_RELATIONS) | {
    "DeviceType", "DeviceInfo", "id_12", "id_15", "id_16", "id_23", "id_27",
    "id_28", "id_29", "id_30", "id_31", "id_33", "id_34", "id_35",
    "id_36", "id_37", "id_38",
} | {f"M{i}" for i in range(1, 10)}
NUMERICAL_PATTERN = re.compile(r"(?:[VCD]|dist|id_)\d+$")
ARRAYS = ("ids", "times", "labels", "numeric", "category", "entities", "amount", "missing_count")
SPLITS = ("train", "val", "test")
CACHE_VERSION = 4


@dataclass
class Prepared:
    manifest: dict
    ids: np.ndarray
    times: np.ndarray
    labels: np.ndarray
    numeric: np.ndarray
    category: np.ndarray
    entities: np.ndarray
    amount: np.ndarray
    missing_count: np.ndarray | None = None
    logit_offset: np.ndarray | None = None
    relation_context: np.ndarray | None = None
    edge_risk: np.ndarray | None = None
    residual_clip: float | None = None
    extra_numeric: np.ndarray | None = None
    extra_scale: tuple[np.ndarray, np.ndarray] | None = None

    def rows(self, split, limit=None):
        start, stop = self.manifest["splits"][split]
        if limit is None:
            return np.arange(start, stop, dtype=np.int64)
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("max_targets must be a positive integer")
        if limit >= stop-start:
            return np.arange(start, stop, dtype=np.int64)
        return np.linspace(start, stop-1, limit, dtype=np.int64)

    @property
    def train_end(self):
        return self.manifest["splits"]["train"][1]


def prefix_boundary(times, end, fraction):
    if not 0 < fraction <= 1:
        raise ValueError("A training prefix fraction must be in (0, 1]")
    if fraction == 1:
        return end
    cut = int(np.searchsorted(times[:end], times[int(end*fraction)], side="left"))
    if cut <= 0 or cut >= end:
        raise ValueError("Training prefix and its chronological holdout must both be nonempty")
    return cut


def split_bounds(times, fractions=(0.6, 0.2, 0.2), keep_ties=True, boundaries=None):
    if len(times) < 3 or np.any(times[1:] < times[:-1]):
        raise ValueError("Expected at least three transactions in chronological order")
    if boundaries is None:
        if len(fractions) != 3 or min(fractions) <= 0 or not np.isclose(sum(fractions), 1):
            raise ValueError("Expected three positive split fractions summing to one")
        boundaries = (fractions[0], sum(fractions[:2]), 1.0)
    if len(boundaries) != 3 or not 0 < boundaries[0] < boundaries[1] < boundaries[2] <= 1:
        raise ValueError("Train, validation and test endpoints must increase within (0, 1]")
    cuts = [int(len(times)*end) for end in boundaries]
    if keep_ties:
        cuts = [int(np.searchsorted(times, times[i], side="left")) if i < len(times) else i for i in cuts]
    boundaries = [0, *cuts]
    if not all(a < b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("At least one empty split after applying the time boundaries")
    return {name: [a, b] for name, a, b in zip(SPLITS, boundaries, boundaries[1:])}


@contextmanager
def _csv_stream(path):
    if path.is_file():
        with path.open("rb") as stream:
            yield stream
    else:
        archive = path.with_suffix(path.suffix + ".zip")
        if not archive.is_file():
            raise FileNotFoundError(f"{path} missing. Run scripts/download_data.py or use the synthetic profile.")
        with ZipFile(archive) as source:
            names = [name for name in source.namelist() if PurePosixPath(name).name == path.name]
            if len(names) != 1:
                raise ValueError(f"{archive} must contain exactly one {path.name}")
            with source.open(names[0]) as stream:
                yield stream


def _read(path, categorical):
    with _csv_stream(path) as stream:
        columns = pd.read_csv(stream, nrows=0).columns
    dtypes = {
        name: "string" if name in categorical else "float32"
        for name in columns
        if name in categorical or NUMERICAL_PATTERN.fullmatch(name) or name == "TransactionAmt"
    }
    dtypes["TransactionID"] = "int64"
    with _csv_stream(path) as stream:
        return pd.read_csv(stream, dtype=dtypes)


def _fingerprint(paths):
    hashes = {}
    for path in paths:
        with _csv_stream(path) as stream:
            hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def validate_protocol(config):
    options = config["data"]
    if options["name"] not in {"ieee-cis", "synthetic", "handbook"}:
        raise ValueError(f"Unknown dataset: {options['name']}")
    if config["protocol"] not in {"temporal", "coursework"}:
        raise ValueError(f"Unknown protocol: {config['protocol']}")
    fit_scope = options["preprocessing"]["fit_scope"]
    if fit_scope not in {"train", "all"} or (config["protocol"] == "temporal" and fit_scope != "train"):
        raise ValueError("The temporal protocol requires train-only preprocessing")
    if config["protocol"] == "temporal" and not options["split"]["keep_time_ties"]:
        raise ValueError("The temporal protocol requires strictly separated split timestamps")


def prepare(config):
    start = time.perf_counter()
    validate_protocol(config)
    options = config["data"]
    preprocessing = options["preprocessing"]
    rels = relations(config)
    paths = [Path(options["path"]) / name for name in FILES]
    hashes = _fingerprint(paths)
    identity = {
        "version": CACHE_VERSION, "dataset": options["name"], "sha256": hashes,
        "preprocessing": preprocessing, "split": options["split"],
        "relations": [(name, columns) for name, columns, _ in rels],
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(options["cache"])
    target = cache / key
    hit = target.is_dir()
    if not hit:
        cache.mkdir(parents=True, exist_ok=True)
        with FileLock(cache / f"{key}.lock"):
            hit = target.is_dir()
            if not hit:
                temporary = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=cache))
                try:
                    _prepare_files(paths, temporary, options, identity, rels)
                    temporary.rename(target)
                finally:
                    shutil.rmtree(temporary, ignore_errors=True)
    metadata = json.loads((target / "manifest.json").read_text())
    dataset = Prepared(metadata, *(np.load(target / f"{name}.npy", mmap_mode="r") for name in ARRAYS))
    return dataset, {"cache_key": key, "cache_hit": hit, "preprocessing_s": time.perf_counter() - start}


def _prepare_files(paths, target, options, identity, rels):
    prep = options["preprocessing"]
    explicit = set(prep.get("categorical", []))
    if explicit & METADATA:
        raise ValueError("Metadata cannot be a categorical feature")
    forced = CATEGORY_COLUMNS | explicit
    for _, columns, _ in rels:
        if set(columns) & METADATA:
            raise ValueError("IDs, time and labels cannot define graph relations")
        forced.update(columns)
    tx, identity_table = (_read(path, forced) for path in paths)
    if not METADATA.issubset(tx.columns) or "TransactionAmt" not in tx:
        raise ValueError("Transaction table lacks required metadata or TransactionAmt")
    if METADATA.intersection(identity_table.columns) != {"TransactionID"}:
        raise ValueError("Identity table must not contain labels or timestamps")
    if set(tx.columns).intersection(identity_table.columns) != {"TransactionID"}:
        raise ValueError("Overlapping source columns other than TransactionID")
    if not tx["TransactionID"].is_unique or not identity_table["TransactionID"].is_unique:
        raise ValueError("TransactionID must be unique in both tables")
    if options["name"] == "ieee-cis" and len(tx) != 590_540:
        raise ValueError(f"Expected 590540 IEEE-CIS transactions, found {len(tx)}")
    if not tx["isFraud"].isin([0, 1]).all() or not np.isfinite(tx["TransactionDT"]).all():
        raise ValueError("Expected binary labels and finite timestamps")

    order = np.lexsort((tx["TransactionID"].to_numpy(), tx["TransactionDT"].to_numpy()))
    times = tx["TransactionDT"].to_numpy(dtype=np.float64)[order]
    split = options["split"]
    splits = split_bounds(times, split["fractions"], split["keep_time_ties"], split.get("boundaries"))
    end = splits["test"][1]
    times, order = times[:end], order[:end]
    ids = tx["TransactionID"].to_numpy()[order]
    labels = tx["isFraud"].to_numpy(dtype=np.uint8)[order]
    amount = tx["TransactionAmt"].to_numpy(dtype=np.float32)[order]
    identity_rows = pd.Index(identity_table["TransactionID"]).get_indexer(ids)
    fraction = prep.get("fit_train_fraction", 1.0)
    if prep["fit_scope"] == "all" and fraction != 1.0:
        raise ValueError("A training prefix requires fit_scope=train")
    fit_end = prefix_boundary(times, splits["train"][1], fraction) if prep["fit_scope"] == "train" else len(ids)

    source = {name: tx for name in tx if name not in METADATA}
    source.update({name: identity_table for name in identity_table if name not in METADATA})
    unknown_columns = forced.intersection(explicit | {c for _, cols, _ in rels for c in cols}) - set(source)
    if unknown_columns:
        raise ValueError(f"Unknown feature columns: {sorted(unknown_columns)}")
    excluded = set(prep.get("exclude", []))
    feature_names = [name for name in source if name not in excluded]
    categorical = [
        name for name in feature_names
        if name in forced or not pd.api.types.is_numeric_dtype(source[name][name].dtype)
    ]
    numerical = [name for name in feature_names if name not in categorical]
    if prep.get("include_time", True):
        numerical.insert(0, "TransactionDT")
    add_missing = prep.get("numeric_missing_indicator", False)
    method = prep.get("numeric_impute", "median")
    if method not in {"zero", "median"}:
        raise ValueError("numeric_impute must be zero or median")

    def get_column(name):
        values = source[name][name]
        if source[name] is tx:
            return values.iloc[order].reset_index(drop=True)
        return values.reindex(identity_rows).reset_index(drop=True)

    numeric_names = numerical + ([f"is_missing_{name}" for name in numerical] if add_missing else [])
    matrix = np.lib.format.open_memmap(
        target / "numeric.npy", mode="w+", dtype=np.float32, fortran_order=True, shape=(len(ids), len(numeric_names)),
    )
    missing_counts = np.zeros(len(ids), dtype=np.int16)
    numeric_stats = {}
    for index, name in enumerate(numerical):
        values = times.astype(np.float32) if name == "TransactionDT" else pd.to_numeric(
            get_column(name), errors="coerce",
        ).to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
        missing = ~np.isfinite(values)
        missing_counts += missing
        observed = values[:fit_end][~missing[:fit_end]]
        fill = float(np.median(observed)) if method == "median" and len(observed) else 0.0
        values[missing] = fill
        mean = float(values[:fit_end].mean(dtype=np.float64))
        scale = float(values[:fit_end].std(dtype=np.float64))
        scale = scale if scale >= 1e-9 else 1.0
        if prep.get("scale", True):
            values = (values - mean) / scale
        matrix[:, index] = values
        if add_missing:
            matrix[:, len(numerical) + index] = missing
        numeric_stats[name] = {
            "missing_count": int(missing.sum()), "fill": fill, "mean": mean, "scale": scale,
        }
    matrix.flush()
    del matrix

    entity_columns = {c for _, columns, _ in rels for c in columns}
    category_matrix = np.lib.format.open_memmap(
        target / "category.npy", mode="w+", dtype=np.int32, fortran_order=True, shape=(len(ids), len(categorical)),
    )
    category_stats = {}
    category_maps = {}
    entity_codes = {}
    oov_policy = prep.get("unknown_category", "separate")
    if oov_policy not in {"separate", "as_missing"}:
        raise ValueError(f"Unknown category policy: {oov_policy}")
    oov_code = 0 if oov_policy == "separate" else 1
    for name in dict.fromkeys([*categorical, *sorted(entity_columns)]):
        values = get_column(name).astype("string")
        codes, vocabulary = pd.factorize(values, sort=False)
        if name in entity_columns:
            entity_codes[name] = codes.astype(np.int32)
        if name not in categorical:
            continue
        vocab_size = int(codes[:fit_end].max(initial=-1)) + 1
        train_vocab_size = int(codes[:splits["train"][1]].max(initial=-1)) + 1
        missing = codes == -1
        missing_counts += missing
        oov = codes >= vocab_size
        category_matrix[:, len(category_stats)] = np.where(missing, 1, np.where(oov, oov_code, codes + 2))
        category_maps[name] = vocabulary[:vocab_size].tolist()
        novel = {}
        for split, (lo, hi) in splits.items():
            novel[split] = {
                "new": int((codes[lo:hi] >= train_vocab_size).sum()),
                "observed": int((~missing[lo:hi]).sum()),
            }
        category_stats[name] = {
            "missing_count": int(missing.sum()), "cardinality": len(vocabulary),
            "fit_cardinality": vocab_size, "train_cardinality": train_vocab_size, "novel": novel,
        }
    category_matrix.flush()
    del category_matrix

    entities = np.empty((len(ids), len(rels)), dtype=np.int32)
    for index, (_, columns, _) in enumerate(rels):
        if len(columns) == 1:
            entities[:, index] = entity_codes[columns[0]]
        else:
            parts = [entity_codes[c] for c in columns]
            valid = np.logical_and.reduce([column >= 0 for column in parts])
            composite = pd.MultiIndex.from_arrays([column[valid] for column in parts])
            entities[:, index] = -1
            entities[valid, index] = pd.factorize(composite, sort=False)[0]

    for name, array in (("ids", ids), ("times", times), ("labels", labels), ("entities", entities), ("amount", amount), ("missing_count", missing_counts)):
        np.save(target / f"{name}.npy", array, allow_pickle=False)
    manifest = {
        **identity, "splits": splits, "fit_end": fit_end, "numeric_names": numeric_names, "categorical_names": categorical,
        "numeric_stats": numeric_stats, "category_stats": category_stats, "category_maps": category_maps,
        "source_features": len(source), "identity_rows": len(identity_table),
        "transactions_with_identity": int((identity_rows >= 0).sum()),
    }
    (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
