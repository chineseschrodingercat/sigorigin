"""Restore only the known analytical inputs from a local historical replay ZIP."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def checksum(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def main(archive):
    expected = json.loads((ROOT / "replay_input_hashes.json").read_text())
    with ZipFile(archive) as bundle, tempfile.TemporaryDirectory(dir=ROOT) as staging:
        temporary = Path(staging)
        targets = []
        for name, digest in expected.items():
            target = (ROOT / name).resolve()
            if not target.is_relative_to(ROOT):
                raise ValueError(f"Invalid input name {name}")
            if target.exists():
                if checksum(target) != digest:
                    raise ValueError(f"Existing file differs from the archived input: {name}")
                continue
            staged = temporary / name
            staged.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as src, staged.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            if checksum(staged) != digest:
                raise ValueError(f"Input checksum mismatch: {name}")
            targets.append((staged, target))
        for staged, target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(target)
    print(f"Verified {len(expected)} analytical files, restored {len(targets)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    main(parser.parse_args().archive)
