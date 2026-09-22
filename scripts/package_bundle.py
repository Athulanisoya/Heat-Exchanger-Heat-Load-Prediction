"""Create a flat, reproducible release archive from a validated local bundle."""

import argparse
from pathlib import Path
import zipfile
from heat_exchanger.inference.service import InferenceService
from heat_exchanger.reporting.artifacts import sha256


def package(source, destination):
    InferenceService(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source.iterdir()):
            if path.is_file():
                info = zipfile.ZipInfo(path.name, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, path.read_bytes())
    digest = sha256(destination)
    destination.with_suffix(".sha256").write_text(digest + "\n")
    print(f"{digest}  {destination.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    package(args.source, args.destination)
