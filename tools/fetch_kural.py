"""Download only the public Kural signal, header, event and class files."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from public_timing import GOLD

RELEASE = "https://data.nemar.org/nm001001/v1.0.3/"
SHEET = "https://zenodo.org/records/4688758/files/Demographics_%26_gold_standard.xlsx"
DIGEST = "ec6038eea233e71f9028f369ca108a06dcb18892086e707718c3095cb526353d"


def fetch(path: Path, url: str) -> bytes:
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(path.suffix+".partial")
        subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "120", "-o",
                        str(tmp), url], check=True)
        tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).digest()


def obtain(folder: Path) -> None:
    keys = sorted(f"sub-{j:02d}/eeg/sub-{j:02d}_task-clinical_{ext}" for j in range(1,101)
                  for ext in ("eeg.eeg", "eeg.vhdr", "events.tsv"))
    h = hashlib.sha256()
    with ThreadPoolExecutor(3) as pool:
        for digest in pool.map(lambda key: fetch(folder/"kural"/key, RELEASE+key),keys):
            h.update(digest)
    if h.hexdigest()!=DIGEST or fetch(folder/"gold.xlsx",SHEET).hex()!=GOLD:
        raise ValueError("Kural download does not match the study release")
    print("Checked 300 signal, header and event files and the gold standard")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    obtain(parser.parse_args().directory)
