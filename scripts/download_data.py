"""Download the two official IEEE-CIS inputs or unpack an existing Kaggle archive."""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = ("train_transaction.csv", "train_identity.csv")


def extract(archives, output):
    output.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        with ZipFile(archive) as source:
            for info in source.infolist():
                name = PurePosixPath(info.filename).name
                if name not in FILES or (output / name).exists():
                    continue
                with tempfile.NamedTemporaryFile(dir=output, delete=False) as target:
                    path = Path(target.name)
                    try:
                        with source.open(info) as member:
                            shutil.copyfileobj(member, target)
                        target.close()
                        path.replace(output / name)
                    finally:
                        path.unlink(missing_ok=True)
    missing = [name for name in FILES if not (output / name).is_file()]
    if missing:
        raise ValueError(f"CSV files missing after extraction: {missing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/raw/ieee-cis")
    parser.add_argument("--archive", type=Path, nargs="+")
    args = parser.parse_args()
    if args.archive:
        extract(args.archive, args.out)
    elif not all((args.out / name).is_file() for name in FILES):
        kaggle = shutil.which("kaggle")
        if not kaggle:
            parser.error("Install the optional Kaggle CLI or provide --archive.")
        with tempfile.TemporaryDirectory() as work:
            for name in FILES:
                if not (args.out / name).exists():
                    subprocess.run(
                        [kaggle, "competitions", "download", "-c", "ieee-fraud-detection", "-f", name, "-p", work],
                        check=True,
                    )
            extract(Path(work).glob("*.zip"), args.out)
    print(args.out)


if __name__ == "__main__":
    main()
