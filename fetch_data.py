"""Download the exact evaluation snapshot paired with this code."""

import argparse
from pathlib import Path

from reproduce import ROOT, verify_files

REVISION = "e2a61e9c8ca5ddba5085db57a8182c82713a7475"
DATASET = "yoonLM/CarryKV"


def fetch(destination):
    from huggingface_hub import snapshot_download

    names = [s.split("  ", 1)[1] for s in (ROOT / "data.sha256").read_text().splitlines()]
    snapshot_download(
        repo_id=DATASET,
        repo_type="dataset",
        revision=REVISION,
        local_dir=destination,
        allow_patterns=names,
        max_workers=4,
    )
    verify_files(destination)
    print(f"Checked {len(names)} files in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    fetch(parser.parse_args().data)
