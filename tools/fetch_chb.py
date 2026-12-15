"""Fetch a predefined CHB-MIT 1.0.0 subset, checking the PhysioNet digests."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet.org/files/chbmit/1.0.0/"
INDEX = "f1698efeb9fef887e55cedf6eda13386d9a888db663aec48b2aa194b7b753d2b"


def subjects(records: str) -> list[str]:
    first = {}
    for key in records.split():
        case = key.split("/")[0]
        if case != "chb21":  # A second admission of chb01
            first.setdefault(case, key)
    if len(first) != 23 or set(first) != {f"chb{i:02d}" for i in range(1, 25) if i != 21}:
        raise ValueError("Unexpected CHB-MIT case list")
    return sorted(first.values())


def download(root: Path, name: str, expected: str) -> Path:
    dest = root / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".partial")
    subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "480", "--connect-timeout",
                    "30", "-o", str(tmp), BASE + name], check=True)
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
        raise ValueError("Checksum mismatch " + name)
    tmp.replace(dest)
    print("Checked", name, flush=True)
    return dest


def obtain(root: Path) -> None:
    listing = download(root, "SHA256SUMS.txt", INDEX)
    digests = {name: h for h, name in (line.split() for line in listing.read_text().splitlines())}
    keys = download(root, "RECORDS-WITH-SEIZURES", digests["RECORDS-WITH-SEIZURES"])
    records = subjects(keys.read_text())
    names = [r.split("/")[0] for r in records]
    files = [f"{n}/{n}-summary.txt" for n in names] + records
    with ThreadPoolExecutor(3) as workers:
        list(workers.map(lambda k: download(root, k, digests[k]), files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    obtain(parser.parse_args().directory)
