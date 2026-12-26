from __future__ import annotations

import hashlib
import shutil
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"

KILLOURHY_FILENAME = "DSL-StrongPasswordData.csv"
KILLOURHY_URL = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
KILLOURHY_SHA256 = "b11d23538b1865fa6ecf4e8b78567caa312e9c1027604bb022fcc6ad7eaa7a33"

BALABIT_DIRNAME = "balabit-mouse-dynamics"
BALABIT_URL = "https://github.com/balabit/Mouse-Dynamics-Challenge.git"
BALABIT_COMMIT = "d00d6f779254a2a917deeab4a5b7a9e8643bd91e"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_killourhy() -> Path:
    destination = RAW / KILLOURHY_FILENAME
    if destination.exists() and _sha256(destination) == KILLOURHY_SHA256:
        print(f"killourhy: present ({destination})")
        return destination

    RAW.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(KILLOURHY_URL, timeout=120) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)

    actual = _sha256(destination)
    if actual != KILLOURHY_SHA256:
        destination.unlink(missing_ok=True)
        raise SystemExit(f"killourhy: checksum mismatch (got {actual})")
    print(f"killourhy: downloaded ({destination})")
    return destination


def ensure_balabit() -> Path:
    destination = RAW / BALABIT_DIRNAME
    if destination.exists():
        head = subprocess.check_output(
            ["git", "-C", str(destination), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != BALABIT_COMMIT:
            raise SystemExit(f"balabit: existing checkout is {head}, expected {BALABIT_COMMIT}")
        print(f"balabit: present ({destination} @ {head[:12]})")
        return destination

    RAW.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "clone", "--depth", "1", BALABIT_URL, str(destination)])
    head = subprocess.check_output(
        ["git", "-C", str(destination), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != BALABIT_COMMIT:
        raise SystemExit(
            f"balabit: cloned HEAD {head}, expected {BALABIT_COMMIT}; "
            f"delete {destination} to retry"
        )
    print(f"balabit: cloned ({destination} @ {head[:12]})")
    return destination


def main() -> None:
    ensure_killourhy()
    ensure_balabit()


if __name__ == "__main__":
    main()
