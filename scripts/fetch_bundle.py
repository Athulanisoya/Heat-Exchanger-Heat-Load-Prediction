"""Build-time download of a pinned, trusted GitHub Release bundle."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen
import zipfile


def fetch(url, checksum, destination):
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != "github.com"
        or "/releases/download/" not in parsed.path
    ):
        raise ValueError("Use an immutable HTTPS GitHub Release asset URL")
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("ARTIFACT_SHA256 must be a pinned SHA256 digest")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        archive = Path(temporary) / "bundle.zip"
        with urlopen(url, timeout=90) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != checksum:
            raise ValueError("Release checksum mismatch")
        staging = Path(temporary) / "extracted"
        staging.mkdir()
        with zipfile.ZipFile(archive) as zipped:
            names = zipped.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate archive members")
            for member in zipped.infolist():
                if not re.fullmatch(r"[a-zA-Z0-9_.-]+", member.filename) or member.is_dir():
                    raise ValueError("Bundle must contain flat regular files")
                with (
                    zipped.open(member) as source,
                    (staging / member.filename).open("wb") as output,
                ):
                    shutil.copyfileobj(source, output)
        from heat_exchanger.inference.service import InferenceService

        InferenceService(staging)
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=os.getenv("ARTIFACT_URL", ""))
    parser.add_argument("--sha256", default=os.getenv("ARTIFACT_SHA256", ""))
    parser.add_argument("--output", type=Path, default=Path("artifacts/deployed"))
    args = parser.parse_args()
    fetch(args.url, args.sha256, args.output)
