"""Package exact cohorts, predictions, and run metadata for private access."""
import argparse
import hashlib
import os
import tarfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--include-checkpoints", action="store_true")
    args = parser.parse_args()
    formats = (".json", ".yaml", ".csv.gz", ".npz")
    if args.include_checkpoints:
        formats += (".pt", ".pkl")
    files = [p for p in sorted(args.runs.rglob("*")) if p.is_file() and not p.is_symlink() and p.name.endswith(formats)]
    if not any(path.name.endswith("test_predictions.csv.gz") for path in files):
        raise ValueError("The result directory has no test predictions")
    args.archive.parent.mkdir(exist_ok=True, parents=True)
    descriptor = os.open(args.archive, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream, tarfile.open(fileobj=stream, mode="w:gz", compresslevel=2) as archive:
            for path in files:
                archive.add(path, arcname=path.relative_to(args.runs), recursive=False)
    except BaseException:
        args.archive.unlink()
        raise
    with args.archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"{digest}  {args.archive.name}")


if __name__ == "__main__":
    main()
